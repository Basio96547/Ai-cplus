#pragma once
// Backward rules of the index family (see core/index_ops.h), called from build_backward.
#include <utility>
#include <vector>

#include "core/graph.h"

namespace aic {

// Appends the backward nodes of forward node `id` (an op of the index family, copy `n` of the node) given the
// gradient node `dy` of its output. `needs[i]` tells which forward values need a gradient; nothing is emitted for
// the others (frozen weights, id and mask Inputs). Returns (input value, contribution) pairs to accumulate.
std::vector<std::pair<int, int>> index_backward(Graph& g, const Node& n, int id, int dy, const std::vector<char>& needs);

}  // namespace aic
