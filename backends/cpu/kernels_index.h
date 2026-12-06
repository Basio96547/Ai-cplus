#pragma once
// CPU reference kernels of the index family (gather / scatter / segment / mask ops), see core/index_ops.h for the
// id and padding conventions. They are the oracle for the OpenCL kernels, so they are written for clarity and
// accuracy: sums run over the entries in ascending entry order with a double accumulator.
// An id that is neither a valid row nor padding (>= bound, NaN, inf) throws std::runtime_error.
#include <cstdint>

namespace aic::cpu::k {

// y[e,:] = x[idx[e],:]; a negative id gives a zero row.
void gather_rows(const float* x, const float* idx, float* y, int64_t N, int64_t E, int64_t F);
// out[r,:] = sum of src[e,:] over the entries with idx[e] == r (zero for rows nobody points to).
void scatter_add(const float* src, const float* idx, float* out, int64_t E, int64_t n_out, int64_t F);
// Softmax over the entries sharing a segment id, independently for every column. A segment whose scores are all -inf
// (fully masked) and entries with a negative id get 0.
void segment_softmax(const float* x, const float* seg, float* y, int64_t E, int64_t H, int64_t n_seg);
// dx[e,h] = y[e,h] * (dy[e,h] - sum_{e' in segment} y[e',h] dy[e',h])
void segment_softmax_grad(const float* y, const float* dy, const float* seg, float* dx, int64_t E, int64_t H, int64_t n_seg);
// out[s,:] = max over the entries of segment s (0 for an empty segment).
void segment_max(const float* src, const float* seg, float* out, int64_t E, int64_t F, int64_t n_seg);
// The gradient of a (segment, column) is split evenly among all the entries that attain its maximum (torch scatter_reduce "amax").
void segment_max_grad(const float* src, const float* seg, const float* dy, float* dsrc, int64_t E, int64_t F, int64_t n_seg);
// Masks hold exactly 0 or 1 (non-zero counts as set); the flag of element i is mask[i / inner].
void masked_fill(const float* x, const float* mask, float value, float* y, int64_t n, int64_t inner);
void where_select(const float* mask, const float* a, const float* b, float* y, int64_t n, int64_t inner);
// dx[i] = dy[i] where (mask[i / inner] != 0) == keep_masked, else 0.
void mask_keep(const float* mask, const float* dy, float* dx, int64_t n, int64_t inner, bool keep_masked);

}  // namespace aic::cpu::k
