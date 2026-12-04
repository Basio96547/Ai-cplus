#pragma once
#include <utility>
#include <vector>

#include "core/graph.h"

namespace aic {

struct GradResult {
  // (param node, gradient node) for every trainable parameter that influences the loss.
  std::vector<std::pair<int, int>> param_grads;
};

// Appends backward nodes to `g` for the scalar `loss`. Gradients are produced only for
// trainable params and for the intermediate values that lead to them: frozen params and
// plain inputs get no gradient nodes at all, which is what makes head-only / LoRA cheap.
GradResult build_backward(Graph& g, int loss);

}  // namespace aic
