#pragma once
// Dispatch of the xattn-family nodes (cross-attention) on the OpenCL device. Kernels: kernels_xattn_src.cpp; semantics:
// core/xattn.h. Called by AdrenoExecutor so that file only carries the case labels.
#include <functional>
#include <stdexcept>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Rough floating-point work of the node (forward = 4 B Tq Tk H D: scores and the weighted sum). Used for pacing.
double xattn_flops(const Node& n);

// Throws std::runtime_error if the node cannot run on the GPU: head size above 128 or more than 1536 keys (one score row
// per work-group lives in local memory). The executor calls it for every node when it is created.
void xattn_check_gpu_limits(const Node& n);

// Enqueues the kernels of one xattn-family node. `in[i]` are the buffers of n.in[i], `out` the node's own buffer.
// `slices` > 1 cuts the launch into that many pieces of consecutive rows, calling `between()` after each (pacing: a long
// attention kernel must not hold the GPU for longer than the slice budget).
void launch_xattn_node(cl::Device& dev, const Node& n, const cl::cl_mem* in, cl::cl_mem out, int slices, const std::function<void()>& between);

}  // namespace aic
