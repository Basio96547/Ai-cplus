#pragma once
// CPU kernels of the xattn op family (cross-attention; definitions: core/xattn.h). Every output element is computed by one
// loop over its inputs in a fixed order (the backward is written as gathers, no accumulation across threads), so the
// result does not depend on the number of threads.
#include "core/graph.h"

namespace aic::cpu {

// Runs one node of the family. `in[i]` is the data of n.in[i], `out` the node's own buffer.
void run_xattn_node(const Node& n, const float* const* in, float* out);

}  // namespace aic::cpu
