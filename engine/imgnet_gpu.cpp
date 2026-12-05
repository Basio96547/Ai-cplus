// OpenCL backend of the image-network trainers (engine/imgnet_train.h): the same compiled Program as the CPU backend, run by the
// AdrenoExecutor (Adreno on the phones, any OpenCL device on a PC).
#include <stdexcept>

#include "backends/adreno/adreno_executor.h"
#include "engine/imgnet_train.h"

namespace aic::engine {

namespace {

class GpuProgram final : public ImgProgram {
 public:
  GpuProgram(Program p, Session& s) : gpu_(std::make_unique<AdrenoExecutor>(std::move(p), *s.dev)) { gpu_->set_pacing(s.pacing); }
  void set_param(int node, const Tensor& t) override { gpu_->set_param(node, t); }
  Tensor get_param(int node) override { return gpu_->get_param(node); }
  void set_input(int node, const Tensor& t) override { gpu_->set_input(node, t); }
  void run() override { gpu_->run(); }
  Tensor read(int node) override { return gpu_->read(node); }
  void use_adamw(float lr, float wd) override { gpu_->use_adamw({lr, 0.9f, 0.999f, 1e-8f, wd}); }
  void set_lr(float lr) override { gpu_->set_lr(lr); }
  float step() override { return gpu_->train_step(); }

 private:
  std::unique_ptr<AdrenoExecutor> gpu_;
};

class GpuBackend final : public ImgBackend {
 public:
  explicit GpuBackend(Session& s) : s_(s) {}
  std::string name() const override { return "gpu (" + s_.dev->name() + ")"; }
  std::unique_ptr<ImgProgram> compile(const nn::ImgNetModel& m, bool train, const std::vector<int>& keep) override {
    const int64_t align = AdrenoExecutor::program_alignment_floats(*s_.dev);
    return std::make_unique<GpuProgram>(train ? aic::compile(m.g, m.loss, keep, align, true) : aic::compile(m.g, m.result, keep, align, false), s_);
  }

 private:
  Session& s_;
};

}  // namespace

std::unique_ptr<ImgBackend> make_gpu_backend(Session& session) {
  if (!session.dev) throw std::runtime_error("no OpenCL device in the session");
  return std::make_unique<GpuBackend>(session);
}

}  // namespace aic::engine
