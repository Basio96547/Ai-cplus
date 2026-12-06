// OpenCL backend of the audio classifiers (see engine/audio_train.h): an AdrenoExecutor behind the AudioExec interface.
// This file needs the OpenCL runtime (so it carries no CPU-suite marker); the rest of the audio engine links without it.
#include <cmath>
#include <stdexcept>

#include "engine/audio_train.h"
#include "engine/runner.h"

namespace aic::engine {

namespace {

class GpuExec final : public AudioExec {
 public:
  GpuExec(Program p, Session& s) : ex_(std::move(p), *s.dev) { ex_.set_pacing(s.pacing); }
  void set_param(int node, const Tensor& t) override { ex_.set_param(node, t); }
  Tensor get_param(int node) override { return ex_.get_param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  double loss() override { return ex_.loss(); }
  Tensor read(int node) override { return ex_.read(node); }
  void use_adamw(float lr, float wd) override {
    GpuAdamW c;
    c.lr = lr;
    c.weight_decay = wd;
    ex_.use_adamw(c);
  }
  void set_lr(float lr) override { ex_.set_lr(lr); }
  double train_step(double clip, double* grad_norm) override {
    if (clip <= 0) return ex_.train_step();
    ex_.run();
    ex_.accumulate_grads(1.0f);
    const double loss = ex_.loss();
    const double gn = ex_.grad_norm();
    if (!std::isfinite(gn)) throw std::runtime_error("the gradient norm became non-finite: lower the learning rate");
    if (grad_norm) *grad_norm = gn;
    ex_.apply_update(gn > clip ? static_cast<float>(clip / gn) : 1.0f);
    return loss;
  }

 private:
  AdrenoExecutor ex_;
};

}  // namespace

AudioBackend gpu_audio_backend(Session& session) {
  AudioBackend b;
  b.name = "opencl";
  b.align_floats = AdrenoExecutor::program_alignment_floats(*session.dev);
  Session* s = &session;
  b.make = [s](Program p) { return std::unique_ptr<AudioExec>(new GpuExec(std::move(p), *s)); };
  return b;
}

AudioBackend open_gpu_audio_backend(double gpu_share, double slice_ms) {
  auto s = std::make_shared<Session>(open_session(gpu_share, slice_ms));
  AudioBackend b = gpu_audio_backend(*s);
  b.name = "opencl: " + s->dev->name();
  const auto inner = b.make;
  b.make = [s, inner](Program p) { return inner(std::move(p)); };  // the closure owns the session
  return b;
}

AudioTrainResult train_audio_classifier(Session& session, const AudioTrainSpec& spec, const EventSink& sink, Control& control) {
  return train_audio_classifier(gpu_audio_backend(session), spec, sink, control);
}

AudioModel open_audio_model(Session& session, const std::string& dir, int batch) {
  return AudioModel(dir, gpu_audio_backend(session), batch);
}

}  // namespace aic::engine
