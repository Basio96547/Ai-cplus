#pragma once
// Launcher of the vision-family OpenCL kernels (kernels_vision_src.cpp): maps one graph node to its kernel
// launches. Kept out of adreno_executor.cpp so the executor only needs one case group and one scratch-size line.
#include <vector>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Floats of device scratch the node needs between its kernels (0 for any op that is not a vision op). The executor
// sizes its shared scratch buffer with the maximum over all nodes.
size_t vision_scratch_floats(const Graph& g, const Node& n);

// Enqueues the kernels of vision node `id`. bufs[v] is the device buffer of node v; `scratch` holds at least
// vision_scratch_floats(g, n) floats. Throws std::logic_error for a node that is not a vision op.
void launch_vision(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl::cl_mem>& bufs, cl::cl_mem scratch);

}  // namespace aic
