// PointNet on the OpenCL device: the PointsDevice of engine/points_train.h backed by AdrenoExecutor. The training / evaluation loop
// itself is shared with the CPU path (engine/points_core.cpp).
#include "engine/points_train.h"

#include <stdexcept>

#include "backends/adreno/adreno_executor.h"

namespace aic::engine {

namespace {

class GpuPointsDevice final : public PointsDevice {
 public:
  GpuPointsDevice(Session& s, Program p, const PointsOptim& o, bool train) : gpu_(std::move(p), *s.dev) {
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
  AdrenoExecutor gpu_;
};

PointsDeviceFactory gpu_factory(Session& session) {
  return [&session](const nn::PointNetModel& m, bool train, const PointsOptim& o) -> std::unique_ptr<PointsDevice> {
    if (!session.dev) throw std::runtime_error("no OpenCL device in this session");
    return std::make_unique<GpuPointsDevice>(session, compile(m.g, train ? m.loss : m.logits, m.keep(), AdrenoExecutor::program_alignment_floats(*session.dev), train), o, train);
  };
}

}  // namespace

PointsResult train_points(Session& session, const PointsSpec& spec, const EventSink& sink, Control& control) {
  return run_points_training(spec, sink, control, gpu_factory(session), session.dev ? session.dev->name() : "opencl");
}

std::vector<PointsPrediction> predict_points(Session& session, const PointsPredictSpec& spec, const EventSink& sink, Control& control) {
  return run_points_predict(spec, sink, control, gpu_factory(session));
}

}  // namespace aic::engine
