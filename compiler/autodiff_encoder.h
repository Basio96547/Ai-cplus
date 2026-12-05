#pragma once
// Backward rules of the encoder ops (LayerNorm, Gelu, AttnBidir), called from build_backward.
#include <functional>
#include <vector>

#include "core/graph.h"

namespace aic {

// Appends the backward nodes of the forward encoder node `i` (incoming gradient `dy`). `needs[v]` tells which values need a
// gradient (frozen params and plain inputs get none: nothing is computed for them); `accumulate(target, grad)` adds one.
//   LayerNorm  -> LayerNormGradX / LayerNormGradGamma / SumRows        Gelu -> GeluGrad
//   AttnBidir  -> AttnBidirLse + AttnRowDot (+ AttnBidirGradQ / K / V for the inputs that need a gradient)
// The lens input of AttnBidir never gets a gradient. Nothing here keeps a forward value alive by hand: the planner extends the
// life of every value a backward node reads (compiler/memory_planner.cpp), so x of a LayerNorm / Gelu and q, k, v, the context
// of an attention stay in the arena until their gradient nodes have run, and no longer.
void encoder_backward(Graph& g, int i, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate);

}  // namespace aic
