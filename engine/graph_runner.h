#pragma once
// A compiled forward program with its parameters, behind one small interface, so the code above it (loading a checkpoint,
// preprocessing, batching, ranking) is the same for the OpenCL device (the app) and the CPU executor (tests, machines
// without a GPU) and can be tested without a device.
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/safetensors.h"

namespace aic::engine {

class GraphRunner {
 public:
  virtual ~GraphRunner() = default;
  virtual void set_param(int node, const Tensor& t) = 0;  // throws std::invalid_argument for a wrong shape
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;
  virtual Tensor read(int node) = 0;  // a node listed in `keep` when the runner was made; valid after run()
};

// Compiles `g` as a forward-only program in which the nodes of `keep` stay readable, and returns a runner for it.
using RunnerFactory = std::function<std::unique_ptr<GraphRunner>(Graph g, std::vector<int> keep)>;

RunnerFactory cpu_runner_factory();  // engine/graph_runner_cpu.cpp

// Copies every parameter of `params` (checkpoint name without `prefix` -> node) from the safetensors file into the runner.
// Throws std::runtime_error naming the tensor (and both shapes) for a missing or mis-shaped one.
void load_runner_params(const io::SafetensorsFile& st, const std::string& prefix, const Graph& g, const std::map<std::string, int>& params,
                        GraphRunner& runner);

}  // namespace aic::engine
