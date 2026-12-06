#pragma once
// Runs a compiled Program (see runtime/executor.h) on an OpenCL device (Adreno on the phones).
// Same graph, same memory plan: one device arena, values are sub-buffers at the planned offsets.
// The queue is in-order and nothing blocks until a value is read back, so a training step is
// forward + backward + optimizer enqueued back to back.
#include <cstdint>
#include <memory>
#include <chrono>
#include <vector>

#include "backends/adreno/cl_api.h"
#include "runtime/executor.h"

namespace aic {

class IndexGpu;  // index_gpu.h

struct GpuSGD { float lr = 0.1f, momentum = 0.0f, weight_decay = 0.0f; };
struct GpuAdamW { float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0.01f; };

// fp16 conversion used for frozen-weight storage (round to nearest even). Exposed so tests can build
// CPU references from exactly the weights the GPU holds.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

class AdrenoExecutor {
 public:
  struct Options {
    // Frozen weights (Params without a gradient) that are only the right operand of fast-path matmuls (M == 1 or M % 8 == 0, N % 4 == 0)
    // are stored as fp16: half the memory and bandwidth, which is what decoding a big language model needs. The price is a rounding of
    // those weights (relative error about 2^-11 = 5e-4 on the products, against 1e-7 for fp32) that depends on the batch size, because
    // only some batch sizes take the fast path. false keeps every weight in fp32, so the results match the CPU executor to float
    // rounding at any batch size: for small models (PointNet, classifiers) and wherever the two backends are compared.
    bool fp16_frozen_weights = true;
  };
  // `p` must be compiled with a plan aligned for the device: use program_alignment_floats(dev).
  AdrenoExecutor(Program p, cl::Device& dev) : AdrenoExecutor(std::move(p), dev, Options()) {}
  AdrenoExecutor(Program p, cl::Device& dev, const Options& options);
  ~AdrenoExecutor();
  AdrenoExecutor(const AdrenoExecutor&) = delete;
  AdrenoExecutor& operator=(const AdrenoExecutor&) = delete;

  static int64_t program_alignment_floats(const cl::Device& dev);

  void set_param(int node, const Tensor& t);
  Tensor get_param(int node);
  void set_input(int node, const Tensor& t);
  void run();                       // forward + backward, no host synchronisation
  float loss();                     // reads the loss back (synchronises)
  Tensor read(int node);            // read a kept value (loss / gradient / extra_keep)
  // Rows [row0, row0 + rows) of a rank-2 kept value, without reading the rest.
  Tensor read_rows(int node, int64_t row0, int64_t rows);

  void use_sgd(GpuSGD cfg);
  void use_adamw(GpuAdamW cfg);
  // Profiling: when on, run() synchronises after every node and accumulates wall time per node (ms).
  void set_profile(bool on) { profile_ = on; node_ms_.assign(prog_.graph.size(), 0.0); }
  const std::vector<double>& node_ms() const { return node_ms_; }
  size_t launches() const { return dev_.launch_count(); }
  // Graphics-friendly pacing: the GPU gets work in short bursts (about `slice_ms` long) with a pause after
  // each so the compositor / other apps get their turn, and big GEMMs are cut into shorter kernels.
  // `share` is the fraction of time the GPU is kept busy (0.2..1); 1 turns pacing off.
  struct Pacing { double share = 1.0; double slice_ms = 6.0; };
  void set_pacing(Pacing p);
  const Pacing& pacing() const { return pacing_; }
  void set_lr(float lr) { sgd_.lr = lr; adamw_.lr = lr; }  // for schedules / warmup
  float train_step();               // run + optimizer update + loss read
  // Gradient accumulation and clipping. After each run(): accumulate_grads(w) adds w * (that run's gradients) to
  // private buffers (the first call after an update overwrites them). grad_norm() is the L2 norm of the
  // accumulated gradients (syncs); apply_update(scale) multiplies them by `scale` (e.g. clip / norm) and steps the optimizer.
  void accumulate_grads(float weight);
  double grad_norm();
  void apply_update(float scale = 1.0f);
  const Program& program() const { return prog_; }

 private:
  void launch_matmul(const Node& n, int id);
  // 2-D GEMM launch, cut into row slices when pacing is on and the kernel would run longer than the slice budget.
  void launch_gemm2d(const char* kernel, std::initializer_list<cl::Arg> args, size_t gx, size_t gy, std::vector<size_t> local, double flops);
  void maybe_yield();
  void optimizer_update(const std::vector<cl::cl_mem>& grads);  // one optimizer step from the given gradient buffers (one per param_grads entry)               // pacing: after enough queued work, wait for it and pause
  cl::cl_mem transposed_a(int node, int M, int K);  // [K][M] copy of a [M][K] activation, cached within one run()
  size_t bytes(int node) const;
  Program prog_;
  cl::Device& dev_;
  cl::cl_mem arena_ = nullptr;
  std::vector<cl::cl_mem> buf_;          // per node; sub-buffers or external buffers
  std::vector<char> external_;           // 1 = Input/Param (own buffer), 0 = sub-buffer of the arena
  cl::cl_mem scratch_a_ = nullptr, scratch_b_ = nullptr, scratch_r_ = nullptr;
  std::vector<cl::cl_mem> node_scratch_;  // per node: planned scratch region inside the arena (nullptr = none), see MemoryPlan::scratch_offset
  std::unique_ptr<IndexGpu> index_;      // gather / scatter / segment / mask ops (index_gpu.h)
  enum class Opt { None, SGD, AdamW } opt_ = Opt::None;
  GpuSGD sgd_; GpuAdamW adamw_;
  std::vector<cl::cl_mem> hw_, hwt_;     // fp16 copies of frozen weights: as stored / transposed ([in][out])
  std::vector<char> half_only_;          // 1 = the weight lives only as fp16 (no fp32 buffer)
  std::vector<cl::cl_mem> bt_;           // per node: transposed copy of a frozen weight (right operand of x W^T)
  std::vector<cl::cl_mem> state1_, state2_;
  long step_ = 0;
  struct TSlot { cl::cl_mem buf = nullptr; int node = -1; uint64_t used = 0; };
  TSlot tslot_[3];
  uint64_t tclock_ = 0;
  size_t tcap_floats_ = 0;
  std::vector<cl::cl_mem> gacc_;         // accumulated gradients (lazily allocated)
  cl::cl_mem gnorm_ = nullptr;           // per-parameter sum of squares
  bool gacc_fresh_ = true;
  bool profile_ = false;
  Pacing pacing_;
  bool pace_on_ = false;
  size_t batch_start_ = 0, batch_n_ = 16;              // launches in the current burst / burst size (adapts to slice_ms)
  double batch_flops_ = 0, gflops_est_ = 300.0;        // GEMM flops queued in the burst / measured GEMM speed (GFLOP/s)
  std::chrono::steady_clock::time_point batch_t0_;
  std::vector<double> node_ms_;
};

}  // namespace aic
