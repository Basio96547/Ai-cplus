// PointNet on the OpenCL device: the PointsDevice of engine/points_train.h backed by AdrenoExecutor. The training / evaluation loop
// itself is shared with the CPU path (engine/points_core.cpp).
#include "engine/points_train.h"

#include <stdexcept>

#include "backends/adreno/adreno_executor.h"

namespace aic::engine {

namespace {

class GpuPointsDevice final : public PointsDevice {
 public:
  // Frozen weights stay fp32 (AdrenoExecutor::Options): the evaluation / prediction graphs would otherwise round their fully connected
  // weights to fp16 whenever the batch size takes the fast matmul path (1, 8, 16, ...), so the same model gave logits that differ from the
  // CPU's by ~5e-4 relative, and differ between batch sizes. PointNet is small (3.5 M parameters = 14 MB): fp32 costs nothing that matters.
  GpuPointsDevice(Session& s, Program p, const PointsOptim& o, bool train) : gpu_(std::move(p), *s.dev, fp32_weights()) {
    gpu_.set_pacing(s.pacing);
    if (!train) return;
    if (o.kind == "adamw") gpu_.use_adamw({o.lr, 0.9f, 0.999f, 1e-8f, o.weight_decay});
    else gpu_.use_sgd({o.lr, o.momentum, o.weight_decay});
  }
  void set_param(int node, const Tensor& t) override { gpu_.set_param(node, t); }
  Tensor get_param(int node) override { return gpu_.get_param(node); }
  void set_input(int node, const Tensor& t) override { gpu_.set_input(node, t); }
  void run() override { gpu_.run(); }
  float train_step() override { return gpu_.train_step(); }
  Tensor read(int node) override { return gpu_.read(node); }
  void set_lr(float lr) override { gpu_.set_lr(lr); }

 private:
  static AdrenoExecutor::Options fp32_weights() {
    AdrenoExecutor::Options o;
    o.fp16_frozen_weights = false;
    return o;
  }
  AdrenoExecutor gpu_;
};

}  // namespace

PointsDeviceFactory gpu_points_device(Session& session) {
  return [&session](const nn::PointNetModel& m, bool train, const PointsOptim& o) -> std::unique_ptr<PointsDevice> {
    if (!session.dev) throw std::runtime_error("no OpenCL device in this session");
    return std::make_unique<GpuPointsDevice>(session, compile(m.g, train ? m.loss : m.logits, m.keep(), AdrenoExecutor::program_alignment_floats(*session.dev), train), o, train);
  };
}

PointsResult train_points(Session& session, const PointsSpec& spec, const EventSink& sink, Control& control) {
  return run_points_training(spec, sink, control, gpu_points_device(session), session.dev ? session.dev->name() : "opencl");
}

std::vector<PointsPrediction> predict_points(Session& session, const PointsPredictSpec& spec, const EventSink& sink, Control& control) {
  return run_points_predict(spec, sink, control, gpu_points_device(session));
}

}  // namespace aic::engine
