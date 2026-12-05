#pragma once
// Dispatch of the CTC loss nodes on the OpenCL device (kernels: backends/adreno/kernels_ctc_src.cpp). Called by AdrenoExecutor.
#include <cstddef>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Floats of the executor's shared scratch buffer the node needs (0 for any op but the CTC ops).
size_t ctc_shared_scratch(const Graph& g, const Node& n);

// Enqueues the kernels of one CtcLoss / CtcLossGrad node. `in[i]` are the buffers of n.in[i], `out` the node's own buffer,
// `shared` the executor's shared scratch and `planned` the planner's scratch region of this node (CtcLossGrad only).
void launch_ctc_node(cl::Device& dev, const Graph& g, const Node& n, cl::cl_mem out, const cl::cl_mem* in, cl::cl_mem shared, cl::cl_mem planned);

}  // namespace aic
