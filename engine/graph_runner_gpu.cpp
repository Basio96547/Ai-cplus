#include "engine/graph_runner_gpu.h"

#include <stdexcept>

namespace aic::engine {

namespace {

class GpuRunner : public GraphRunner {
 public:
  GpuRunner(Program p, Session& s) : gpu_(std::move(p), *s.dev) { gpu_.set_pacing(s.pacing); }
  void set_param(int node, const Tensor& t) override { gpu_.set_param(node, t); }
  void set_input(int node, const Tensor& t) override { gpu_.set_input(node, t); }
  void run() override { gpu_.run(); }
  Tensor read(int node) override { return gpu_.read(node); }

 private:
  AdrenoExecutor gpu_;
};

}  // namespace

RunnerFactory gpu_runner_factory(Session& session) {
  Session* s = &session;
  return [s](Graph g, std::vector<int> keep) -> std::unique_ptr<GraphRunner> {
    if (keep.empty()) throw std::invalid_argument("runner: nothing to keep");
    const int first = keep.front();
    return std::make_unique<GpuRunner>(compile(std::move(g), first, std::move(keep), AdrenoExecutor::program_alignment_floats(*s->dev), false), *s);
  };
}

}  // namespace aic::engine
