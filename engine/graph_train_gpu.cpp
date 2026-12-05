// OpenCL backend of engine/graph_train: registers itself with the trainer when this file is linked (the GPU test suite and the
// aic_lora tool). The CPU-only test suite does not link it, so engine/graph_train.cpp itself needs no OpenCL symbol.
#include "backends/adreno/adreno_executor.h"
#include "engine/graph_train.h"
#include "engine/runner.h"

namespace aic::engine {

namespace {

class GpuExec final : public GraphExec {
 public:
  GpuExec(Program p, cl::Device& dev, const AdrenoExecutor::Pacing& pacing) : ex_(std::move(p), dev) { ex_.set_pacing(pacing); }
  void set_param(int node, const Tensor& t) override { ex_.set_param(node, t); }
  Tensor get_param(int node) override { return ex_.get_param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override { return ex_.read(node); }
  float train_step() override { return ex_.train_step(); }
  void set_adamw(const AdamWConfig& c) override { ex_.use_adamw({c.lr, c.beta1, c.beta2, c.eps, c.weight_decay}); }

 private:
  AdrenoExecutor ex_;
};

class GpuBackend final : public GraphBackend {
 public:
  explicit GpuBackend(Session& s) : s_(s) {}
  std::string name() const override { return "opencl:" + s_.dev->name(); }
  int64_t align_floats() const override { return AdrenoExecutor::program_alignment_floats(*s_.dev); }
  std::unique_ptr<GraphExec> make(Program p) override { return std::make_unique<GpuExec>(std::move(p), *s_.dev, s_.pacing); }

 private:
  Session& s_;
};

const bool registered = [] {
  register_gpu_backend([](Session& s) -> std::unique_ptr<GraphBackend> { return std::make_unique<GpuBackend>(s); });
  return true;
}();

}  // namespace

}  // namespace aic::engine
