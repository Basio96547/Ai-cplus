#pragma once
// Dispatch of the fused recurrent sequence nodes on the OpenCL device (kernels: backends/adreno/kernels_rnn_src.cpp). Called by AdrenoExecutor.
#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Enqueues the kernel of one RnnSeq / RnnSeqGrad node. `in[i]` are the buffers of n.in[i], `out` the node's own buffer.
void launch_rnn_node(cl::Device& dev, const Graph& g, const Node& n, cl::cl_mem out, const cl::cl_mem* in);

}  // namespace aic
