#pragma once
// Enqueues one node of the convolution family on the OpenCL device (kernels: kernels_conv_src.cpp). Kept out of
// adreno_executor.cpp so the executor only needs a dispatch line.
#include <vector>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// `buf` holds the device buffer of every graph node; `scratch` is the node's planned scratch region
// (node_scratch_floats(g, id) floats) or nullptr when the node needs none.
void launch_conv_node(cl::Device& dev, const Graph& g, int id, const std::vector<cl::cl_mem>& buf, cl::cl_mem scratch);

}  // namespace aic
