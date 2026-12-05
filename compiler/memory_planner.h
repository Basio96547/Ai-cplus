#pragma once
#include <cstddef>
#include <vector>

#include "core/graph.h"

namespace aic {

struct MemoryPlan {
  std::vector<int64_t> offset;  // in floats; -1 for external values (Input/Param) and aliases
  std::vector<int64_t> scratch_offset;  // in floats; -1 when the node needs no scratch (see node_scratch_floats)
  size_t arena_floats = 0;      // planned arena size
  size_t naive_floats = 0;      // size if every value had its own buffer
};

// Liveness-based static planner: values whose lifetimes do not overlap share memory. Nodes that need transient
// scratch (core/conv_geom.h: node_scratch_floats) get a region that is live only while the node runs, so the
// arena accounts for it and it can reuse the memory of dead activations.
// `keep` lists values (loss, gradients) that must survive to the end of the run.
// `align_floats`: offset alignment in floats (16 = 64 B for the CPU; GPU backends pass what the
// device needs for sub-buffers, e.g. 64 = 256 B).
MemoryPlan plan_memory(const Graph& g, const std::vector<int>& keep, int64_t align_floats = 16);

}  // namespace aic
