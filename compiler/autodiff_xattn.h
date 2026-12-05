#pragma once
// Backward rule of the xattn op (core/xattn.h), called from build_backward.
#include <functional>
#include <vector>

#include "core/graph.h"

namespace aic {

// `n` is a copy of forward node `id` (Op::XAttn), `dy` the gradient node of its output. Emits only what is needed:
// no node for a frozen input or for lens. Contributions go through `accumulate(target, gradient node)`.
void xattn_backward(Graph& g, const Node& n, int id, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate);

}  // namespace aic
