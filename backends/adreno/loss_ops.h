#pragma once
// Dispatch of the loss-family nodes on the OpenCL device (kernels: backends/adreno/kernels_loss_src.cpp). Called by
// AdrenoExecutor; kept out of adreno_executor.cpp so that file only carries the case labels.
#include <cstddef>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Floats of the executor's shared scratch buffer the node needs (per-row results, log-sum-exps, valid counts).
size_t loss_scratch_floats(const Graph& g, const Node& n);

// Enqueues the kernels of one loss-family node. `in[i]` are the buffers of n.in[i], `out` the node's own buffer and
// `scratch` the shared scratch buffer (at least loss_scratch_floats(g, n) floats). Throws std::runtime_error if the node
// cannot run (never for shapes the builders accept).
void launch_loss_node(cl::Device& dev, const Graph& g, const Node& n, cl::cl_mem out, const cl::cl_mem* in, cl::cl_mem scratch);

}  // namespace aic
