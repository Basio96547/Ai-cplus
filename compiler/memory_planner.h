#pragma once
#include <cstddef>
#include <vector>

#include "core/graph.h"

namespace aic {

struct MemoryPlan {
  std::vector<int64_t> offset;  // in floats; -1 for external values (Input/Param) and aliases
  size_t arena_floats = 0;      // planned arena size
  size_t naive_floats = 0;      // size if every value had its own buffer
};

// Liveness-based static planner: values whose lifetimes do not overlap share memory.
// `keep` lists values (loss, gradients) that must survive to the end of the run.
MemoryPlan plan_memory(const Graph& g, const std::vector<int>& keep);

}  // namespace aic
