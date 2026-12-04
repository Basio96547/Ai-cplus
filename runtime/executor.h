#pragma once
#include <memory>
#include <utility>
#include <vector>

#include "compiler/autodiff.h"
#include "compiler/memory_planner.h"
#include "core/graph.h"
#include "core/tensor.h"

namespace aic {

// A compiled training step: forward + backward graph and its static memory plan.
struct Program {
  Graph graph;
  int loss = -1;
  std::vector<std::pair<int, int>> param_grads;  // (param node, gradient node)
  MemoryPlan plan;
};

// Differentiates `g` w.r.t. `loss` and plans memory. Everything the run needs is decided here.
// `extra_keep` lists additional values (e.g. logits) that must be readable after run().
// `with_backward = false` builds a forward-only program (inference / evaluation): no gradients, no
// trainable-parameter requirement, and the activation memory is not kept for a backward pass.
Program compile(Graph g, int loss, std::vector<int> extra_keep = {}, int64_t align_floats = 16, bool with_backward = true);

// Runs a Program on the CPU. One arena allocation, no allocations per step.
class Executor {
 public:
  explicit Executor(Program p);
  Tensor& param(int node);                       // parameter storage (caller initialises)
  void set_input(int node, const Tensor& t);     // copy a batch into an input binding
  void run();                                    // forward + backward
  float loss() const;
  const float* value(int node) const;            // valid for loss / gradient nodes after run()
  const Program& program() const { return prog_; }

 private:
  float* ptr(int node);
  const float* ptr(int node) const;
  Program prog_;
  std::vector<float> arena_;
  std::vector<Tensor> ext_;  // Input/Param storage, indexed by node id (empty for others)
};

}  // namespace aic
