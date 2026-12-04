#pragma once
// Runs a compiled Program (see runtime/executor.h) on an OpenCL device (Adreno on the phones).
// Same graph, same memory plan: one device arena, values are sub-buffers at the planned offsets.
// The queue is in-order and nothing blocks until a value is read back, so a training step is
// forward + backward + optimizer enqueued back to back.
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/adreno/cl_api.h"
#include "runtime/executor.h"

namespace aic {

struct GpuSGD { float lr = 0.1f, momentum = 0.0f, weight_decay = 0.0f; };
struct GpuAdamW { float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0.01f; };

// fp16 conversion used for frozen-weight storage (round to nearest even). Exposed so tests can build
// CPU references from exactly the weights the GPU holds.
uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

class AdrenoExecutor {
 public:
  // `p` must be compiled with a plan aligned for the device: use program_alignment_floats(dev).
  AdrenoExecutor(Program p, cl::Device& dev);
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
  void set_lr(float lr) { sgd_.lr = lr; adamw_.lr = lr; }  // for schedules / warmup
  float train_step();               // run + optimizer update + loss read
  const Program& program() const { return prog_; }

 private:
  void launch_matmul(const Node& n, int id);
  cl::cl_mem transposed_a(int node, int M, int K);  // [K][M] copy of a [M][K] activation, cached within one run()
  size_t bytes(int node) const;
  Program prog_;
  cl::Device& dev_;
  cl::cl_mem arena_ = nullptr;
  std::vector<cl::cl_mem> buf_;          // per node; sub-buffers or external buffers
  std::vector<char> external_;           // 1 = Input/Param (own buffer), 0 = sub-buffer of the arena
  cl::cl_mem scratch_a_ = nullptr, scratch_b_ = nullptr, scratch_r_ = nullptr;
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
  bool profile_ = false;
  std::vector<double> node_ms_;
};

}  // namespace aic
