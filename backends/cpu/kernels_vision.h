#pragma once
// CPU reference kernels of the vision family (pooling, normalisation, resampling, padding; NCHW), forward and
// backward. They are the oracle for the OpenCL kernels, so the backward passes deliberately use the other
// formulation (scatter into the input here, gather per input pixel on the GPU): two independent derivations that
// must agree. Statistics are accumulated in double; every window/index rule follows PyTorch (core/vision.h).
#include "core/graph.h"

namespace aic::cpu::k {

// Runs one node of the vision family: `in` are the node's inputs in order, `out` has room for n.shape.
// Shapes come from the graph; throws std::logic_error for a node that is not a vision op.
void run_vision(const Graph& g, const Node& n, const float* const* in, float* out);

}  // namespace aic::cpu::k
