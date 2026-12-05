#pragma once
// Dispatch of the encoder backward nodes on the OpenCL device (kernels: backends/adreno/kernels_encoder_src.cpp). Called by
// AdrenoExecutor; kept out of adreno_executor.cpp so that file only carries the case labels.
#include <cstddef>
#include <vector>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"

namespace aic {

// Floats of the executor's shared scratch buffer the node needs (LayerNormGradGamma: mean, correction and 1/std of every row).
size_t encoder_scratch_floats(const Graph& g, const Node& n);

// Enqueues the kernels of one encoder backward node (LayerNormGradX / LayerNormGradGamma / GeluGrad / AttnBidirLse /
// AttnBidirGradQ / K / V). `buf[i]` is the buffer of node i. Throws std::invalid_argument when head_dim > 128 or T > 1024.
void launch_encoder_node(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl::cl_mem>& buf, cl::cl_mem scratch);

}  // namespace aic
