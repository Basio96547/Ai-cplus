#pragma once
// Backward rules of the CTC loss (called from compiler/autodiff.cpp and compiler/autodiff_loss.cpp).
#include <vector>

#include "compiler/autodiff_loss.h"
#include "core/graph.h"

namespace aic {

// `n` is a CtcLoss node that is (a leaf of) the root loss: its seed is `gain` (1 unless it sits in a weighted sum of losses).
// Per-sample ([B], reduction none) nodes cannot be a root unless B == 1.
void ctc_leaf_backward(Graph& g, const Node& n, float gain, const std::vector<char>& needs, const GradAccumulate& accumulate);

// `n` is a CtcLoss node inside the graph with upstream gradient node `dy` ([B] for reduction none, [1] otherwise).
void ctc_node_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate);

}  // namespace aic
