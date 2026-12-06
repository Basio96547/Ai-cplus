// OpenCL side of the OCR trainer: the AdrenoExecutor as an OcrDevice, plus the Session-based entry points. The training loop,
// data, evaluation and model files are in engine/ocr_core.cpp (CPU-testable).
#include <cmath>
#include <limits>
#include <stdexcept>

#include "backends/adreno/adreno_executor.h"
#include "engine/ocr.h"
#include "engine/runner.h"

namespace aic::engine {

namespace {

class GpuRunner final : public OcrRunner {
 public:
  GpuRunner(Program p, Session& s, const OcrOptimizer& o) : ex_(std::move(p), *s.dev), train_(!ex_.program().param_grads.empty()) {
    ex_.set_pacing(s.pacing);
    if (train_) ex_.use_adamw({1e-3f, o.beta1, o.beta2, o.eps, o.weight_decay});
  }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void set_param(int node, const Tensor& t) override { ex_.set_param(node, t); }
  Tensor get_param(int node) override { return ex_.get_param(node); }
  Tensor read(int node) override { return ex_.read(node); }
  void run() override { ex_.run(); }
  size_t launches() const override { return ex_.launches(); }
  float step(float lr, double clip, double* grad_norm) override {
    if (!train_) throw std::runtime_error("ocr: step() on an inference program");
    ex_.set_lr(lr);
    if (clip <= 0) {
      if (grad_norm) *grad_norm = std::numeric_limits<double>::quiet_NaN();
      return ex_.train_step();
    }
    ex_.run();
    ex_.accumulate_grads(1.0f);
    const double gn = ex_.grad_norm();
    if (grad_norm) *grad_norm = gn;
    const float loss = ex_.loss();
    if (!std::isfinite(gn)) return loss;  // poisoned step: no update
    ex_.apply_update(gn > clip ? static_cast<float>(clip / gn) : 1.0f);
    return loss;
  }

 private:
  AdrenoExecutor ex_;
  bool train_;
};

class GpuDevice final : public OcrDevice {
 public:
  explicit GpuDevice(Session& s) : s_(s) {}
  std::string name() const override { return s_.dev->name(); }
  int64_t align_floats() const override { return AdrenoExecutor::program_alignment_floats(*s_.dev); }
  std::unique_ptr<OcrRunner> make_runner(Program p, const OcrOptimizer& o) override { return std::make_unique<GpuRunner>(std::move(p), s_, o); }

 private:
  Session& s_;
};

}  // namespace

std::unique_ptr<OcrDevice> make_gpu_ocr_device(Session& session) { return std::make_unique<GpuDevice>(session); }

OcrResult train_ocr(Session& session, const OcrSpec& spec, const EventSink& sink, Control& control) {
  if (spec.device == "cpu") return train_ocr_cpu(spec, sink, control);
  if (spec.device != "gpu") throw std::runtime_error("ocr: device must be gpu or cpu");
  auto dev = make_gpu_ocr_device(session);
  return train_ocr_on(*dev, spec, sink, control);
}

std::vector<OcrPrediction> predict_ocr(Session& session, const OcrModel& model, const std::vector<io::Image>& images, int beam, const std::string& device) {
  if (device == "cpu") {
    auto dev = make_cpu_ocr_device();
    return predict_ocr_on(*dev, model, images, beam);
  }
  if (device != "gpu") throw std::runtime_error("ocr: device must be gpu or cpu");
  auto dev = make_gpu_ocr_device(session);
  return predict_ocr_on(*dev, model, images, beam);
}

}  // namespace aic::engine
