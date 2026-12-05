#pragma once
// OpenCL launches of the "tensor" op family (core/tensor_ops.h); the kernels are in kernels_tensor_src.cpp.
#include <vector>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Enqueues node `n` (id `id`, one of AIC_TENSOR_OP_CASES); `buf[v]` is the device buffer of node v.
void launch_tensor_op(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl::cl_mem>& buf);

}  // namespace aic
