#pragma once
// Backward rules of the vision family (pooling, normalisation, resampling, padding), called from build_backward.
#include <functional>
#include <vector>

#include "core/graph.h"

namespace aic {

// Appends the backward nodes of the forward vision node `i` (incoming gradient `dy`). `needs[v]` tells which
// values need a gradient (frozen params and plain inputs get none); `accumulate(target, grad)` adds a gradient.
void vision_backward(Graph& g, int i, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate);

}  // namespace aic
