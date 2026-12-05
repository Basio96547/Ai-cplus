#pragma once
// Shared rules of the "index" op family (gather_rows, scatter_add, segment_softmax, segment_max, masked_fill, where).
//
// Index tensors (row ids, segment ids) are float32 Inputs holding integer values, exactly like the ids of
// Embedding. float32 stores integers exactly up to 2^24, so every extent of an index op is limited to that.
//   * a value in [0, bound)        : a row / segment id
//   * a negative value (e.g. -1)   : padding. The entry is ignored everywhere: gather gives a zero row, scatter and the
//                                    segment ops skip it, it receives no gradient. Static shapes need this for the last,
//                                    shorter mini-batch.
//   * anything else (>= bound, NaN, inf, a fraction): a bug in the caller. Executor::set_input and
//                                    AdrenoExecutor::set_input reject it with a readable std::runtime_error, so it never
//                                    reaches a kernel. As a second line of defence the CPU kernels throw on it and the
//                                    OpenCL kernels / plan builder treat it like padding (memory-safe, never read or
//                                    written out of range).
// Masks (masked_fill, where) are Inputs holding exactly 0 or 1; set_input rejects other values.
#include <cstdint>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic {

constexpr int64_t kMaxIndexExtent = int64_t{1} << 24;  // largest row / segment / entry count (float32 holds integers exactly up to here)
constexpr int64_t kMaxIndexElems = INT32_MAX;          // kernels count elements with 32-bit ints

// Row an index value selects: [0, bound) -> that row, anything else (padding, NaN, out of range) -> -1.
// Non-integers are truncated toward zero; the host validation rejects them before they get here.
inline int64_t index_row(float v, int64_t bound) {
  return (v >= 0.0f && v < static_cast<float>(bound)) ? static_cast<int64_t>(v) : -1;
}

// What an op demands of its input `slot` when that input is an index tensor: the exclusive bound of the ids it may
// hold (>= 0), or -1 when the slot is not an index input. `negative_ok` tells whether negative ids mean padding.
struct IndexUse { int64_t bound = -1; bool negative_ok = true; };
IndexUse index_use(const Graph& g, const Node& n, size_t slot);
// True when input `slot` of `n` is a 0/1 mask.
bool is_mask_use(const Node& n, size_t slot);

// Host-side validation of the values bound to Input `node` against every consumer in the graph (index bounds, masks).
// Throws std::runtime_error with the input's name, the position and the offending value. No-op for other inputs.
void validate_index_input(const Graph& g, int node, const Tensor& t);

// Deterministic CSR view of an index tensor: entries grouped by destination row, in ascending entry order inside a row,
// so a sequential walk reproduces the order of the CPU reference. Invalid entries (padding, out of range) are left out.
// Rows with more than `chunk` entries are "heavy": their entries are cut into chunks of `chunk` entries that the GPU sums
// in parallel (partial sums) and then combines in chunk order, so a hub node with 100k edges does not serialise one
// thread. Everything is a pure function of the index values: no atomics, the same result on every run.
constexpr int kIndexChunk = 256;
struct IndexPlan {
  int64_t bound = 0;                  // number of rows
  int chunk = kIndexChunk;
  std::vector<int32_t> offsets;       // [bound + 1] first position of each row in perm
  std::vector<int32_t> perm;          // entry ids ordered by (row, entry id); only valid entries
  std::vector<int32_t> heavy_row;     // [n_heavy] rows with more than `chunk` entries
  std::vector<int32_t> heavy_c0;      // [n_heavy + 1] prefix sums: heavy row h owns chunks [heavy_c0[h], heavy_c0[h+1])
  std::vector<int32_t> chunk_beg, chunk_end;  // [n_chunks] range of each chunk in perm
};
IndexPlan build_index_plan(const float* idx, int64_t entries, int64_t bound, int chunk = kIndexChunk);
// Upper bounds on the sizes of a plan for `entries` entries (so device buffers can be allocated once).
inline int64_t index_plan_max_chunks(int64_t entries, int chunk = kIndexChunk) { return 2 * (entries / chunk) + 2; }
inline int64_t index_plan_max_heavy(int64_t entries, int chunk = kIndexChunk) { return entries / chunk + 1; }

}  // namespace aic
