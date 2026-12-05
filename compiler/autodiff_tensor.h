#pragma once
// Backward rules of the "tensor" op family (see core/tensor_ops.h). Called by build_backward for
// AIC_TENSOR_OP_CASES nodes; the rules only append graph nodes, nothing runs until the program executes.
#include <functional>
#include <vector>

#include "core/graph.h"

namespace aic {

// `n` is a copy of forward node `i` (add_node may reallocate the node vector), `dy` the node holding d(loss)/d(i),
// `needs[v]` tells whether input v leads to a trainable parameter, `accumulate(target, contribution)` adds a gradient.
void tensor_backward(Graph& g, const Node& n, int i, int dy, const std::vector<char>& needs,
                     const std::function<void(int, int)>& accumulate);

}  // namespace aic
