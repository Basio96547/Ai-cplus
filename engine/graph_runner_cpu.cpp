// aic:cpu-only (no OpenCL: linked into the CPU test suite)
#include <cstring>
#include <stdexcept>

#include "engine/graph_runner.h"
#include "runtime/executor.h"

namespace aic::engine {

namespace {

class CpuRunner : public GraphRunner {
 public:
  explicit CpuRunner(Program p) : ex_(std::move(p)) {}
  void set_param(int node, const Tensor& t) override {
    Tensor& dst = ex_.param(node);
    if (t.shape() != dst.shape()) throw std::invalid_argument("runner: parameter shape mismatch");
    dst = t;
  }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor out(ex_.program().graph.node(node).shape);
    std::memcpy(out.data(), ex_.value(node), out.numel() * sizeof(float));
    return out;
  }

 private:
  Executor ex_;
};

}  // namespace

RunnerFactory cpu_runner_factory() {
  return [](Graph g, std::vector<int> keep) -> std::unique_ptr<GraphRunner> {
    if (keep.empty()) throw std::invalid_argument("runner: nothing to keep");
    const int first = keep.front();
    return std::make_unique<CpuRunner>(compile(std::move(g), first, std::move(keep), 16, false));
  };
}

void load_runner_params(const io::SafetensorsFile& st, const std::string& prefix, const Graph& g, const std::map<std::string, int>& params, GraphRunner& runner) {
  for (const auto& [name, id] : params) {
    const std::string file_name = prefix + name;
    const auto it = st.tensors().find(file_name);
    if (it == st.tensors().end()) throw std::runtime_error("checkpoint is missing " + file_name);
    const std::vector<int64_t>& want = g.node(id).shape;
    if (it->second.shape != want) {
      auto dims = [](const std::vector<int64_t>& s) {
        std::string r = "[";
        for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
        return r + "]";
      };
      throw std::runtime_error("shape mismatch for " + file_name + ": checkpoint " + dims(it->second.shape) + ", model " + dims(want));
    }
    runner.set_param(id, st.load(file_name));
  }
}

}  // namespace aic::engine
