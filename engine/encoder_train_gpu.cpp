#include <stdexcept>

#include "backends/adreno/adreno_executor.h"
#include "engine/encoder_train.h"
#include "runtime/executor.h"

// The OpenCL side of engine/encoder_train.h. The trainer itself (engine/encoder_train.cpp) only sees EncoderExec, so it is the same
// code on the host executor and on the GPU. Compiled into the library but not the CPU test suite (it needs the OpenCL headers).
namespace aic::engine {

namespace {

class GpuExec final : public EncoderExec {
 public:
  GpuExec(Session& s, Graph g, int root, const std::vector<int>& keep, bool with_backward)
      : gpu_(std::make_unique<AdrenoExecutor>(compile(std::move(g), root, keep, AdrenoExecutor::program_alignment_floats(*s.dev), with_backward), *s.dev)) {
    gpu_->set_pacing(s.pacing);
  }
  std::string name() const override { return "opencl"; }
  void set_param(int node, const Tensor& t) override { gpu_->set_param(node, t); }
  Tensor get_param(int node) override { return gpu_->get_param(node); }
  void set_input(int node, const Tensor& t) override { gpu_->set_input(node, t); }
  void run() override { gpu_->run(); }
  Tensor read(int node) override { return gpu_->read(node); }
  float loss() override { return gpu_->loss(); }
  void use_adamw(float lr, float wd) override { gpu_->use_adamw({lr, 0.9f, 0.999f, 1e-8f, wd}); }
  void set_lr(float lr) override { gpu_->set_lr(lr); }
  float train_step() override { return gpu_->train_step(); }
  void accumulate_grads(float w) override { gpu_->accumulate_grads(w); }
  double grad_norm() override { return gpu_->grad_norm(); }
  void apply_update(float scale) override { gpu_->apply_update(scale); }
  size_t arena_floats() const override { return gpu_->program().plan.arena_floats; }
  size_t naive_floats() const override { return gpu_->program().plan.naive_floats; }

 private:
  std::unique_ptr<AdrenoExecutor> gpu_;
};

}  // namespace

ExecFactory make_gpu_exec_factory(Session& s) {
  Session* session = &s;  // the factory must not outlive the session, like every runner built from it
  return [session](Graph g, int root, const std::vector<int>& keep, bool bw) -> std::unique_ptr<EncoderExec> {
    return std::make_unique<GpuExec>(*session, std::move(g), root, keep, bw);
  };
}

EncoderTrainResult train_encoder(Session& session, const EncoderTrainSpec& spec, const EventSink& sink, Control& control) {
  return train_encoder_on(spec.cpu ? make_cpu_exec_factory() : make_gpu_exec_factory(session), spec, sink, control);
}

std::vector<EncoderPrediction> predict_encoder(Session& session, const EncoderPredictSpec& spec) {
  return predict_encoder_on(spec.cpu ? make_cpu_exec_factory() : make_gpu_exec_factory(session), spec);
}

}  // namespace aic::engine
