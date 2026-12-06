// OpenCL device glue of the image classifier pipeline (engine/imgcls.h): one compiled graph on the Adreno executor.
// Kept apart from engine/imgcls.cpp so that file links into the CPU test suite without OpenCL.
#include "engine/imgcls.h"

#include <stdexcept>

#include "backends/adreno/adreno_executor.h"
#include "engine/runner.h"

namespace aic::engine {

namespace {

class GpuExec final : public ImgExec {
 public:
  GpuExec(Session& s, Graph g, int loss, std::vector<int> keep, bool with_backward)
      : dev_(s.dev->name()),
        ex_(compile(std::move(g), loss, std::move(keep), AdrenoExecutor::program_alignment_floats(*s.dev), with_backward), *s.dev),
        backward_(with_backward) {
    ex_.set_pacing(s.pacing);
  }
  void set_param(int node, const Tensor& t) override { ex_.set_param(node, t); }
  Tensor get_param(int node) override { return ex_.get_param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override { return ex_.read(node); }
  float loss() override { return ex_.loss(); }
  void use_adamw(float lr, float wd) override {
    if (!backward_) throw std::logic_error("gpu: this program has no backward pass");
    GpuAdamW c;
    c.lr = lr;
    c.weight_decay = wd;
    ex_.use_adamw(c);
  }
  void set_lr(float lr) override { ex_.set_lr(lr); }
  float train_step() override { return ex_.train_step(); }
  std::string name() const override { return "OpenCL " + dev_; }
  double arena_mb() const override { return static_cast<double>(ex_.program().plan.arena_floats) * 4 / 1048576.0; }

 private:
  std::string dev_;
  AdrenoExecutor ex_;
  bool backward_;
};

}  // namespace

ImgExecFactory gpu_img_exec_factory(Session& session) {
  Session* s = &session;  // the session outlives every executor made from it (callers keep it for the whole run)
  return [s](Graph g, int loss, std::vector<int> keep, bool with_backward) -> std::unique_ptr<ImgExec> {
    return std::make_unique<GpuExec>(*s, std::move(g), loss, std::move(keep), with_backward);
  };
}

}  // namespace aic::engine
