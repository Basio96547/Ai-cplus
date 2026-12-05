// OpenCL C kernels of the index family (gather / scatter / segment / mask ops). Compiled together with kKernelSource
// (backends/adreno/cl_api.cpp passes both strings to one program), so every name here starts with ix_ / IX_.
//
// Determinism without float atomics. Scatter-style ops are written as gathers over a CSR view of the index tensor that the
// host builds in set_input (core/index_ops.h, IndexPlan): offsets[row], perm[] = entry ids grouped by row in ascending
// order. One work-item owns one (row, column) output and walks its entries in that fixed order, so the result is identical
// on every run and, for rows with at most C entries, in the very same order as the CPU reference. A row with more than C
// entries (a hub node with 100k edges) would serialise one work-item, so those "heavy" rows are cut into chunks of C entries:
// ix_*_chunk computes one partial result per (chunk, column) in parallel, ix_*_heavy combines the partials of a row in chunk
// order. Both passes are fixed-order, hence deterministic too (only the float rounding differs from a purely sequential sum).
// No local memory, no barriers, no work-group size assumptions: every kernel guards its global id.
namespace aic::cl {
extern const char* const kIndexKernelSource;
const char* const kIndexKernelSource = R"CLC(
// Row an id selects, or -1 for padding / anything out of [0, bound) (NaN fails both comparisons): never trust an id.
inline int ix_row(const float v, const int bound) { return (v >= 0.0f && v < (float)bound) ? (int)v : -1; }

// ---- gather: y[e,:] = x[idx[e],:] (zero row for padding) ---------------------------------------------------------
__kernel void ix_gather(const int E, const int F, const int N, __global const float* x, __global const float* idx, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)E * (size_t)F) return;
  const int e = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  const int r = ix_row(idx[e], N);
  y[id] = r < 0 ? 0.0f : x[(size_t)r * (size_t)F + (size_t)f];
}

// ---- row sums (scatter_add; also the dot products of the softmax backward when mul != 0) ------------------------
// out[r,f] = sum over the entries of row r of a[e,f] (* b[e,f]). Rows with more than C entries are left to ix_sum_heavy.
__kernel void ix_sum_light(const int F, const int B, const int C, __global const int* off, __global const int* perm,
                           __global const float* a, __global const float* b, const int mul, __global float* out) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)B * (size_t)F) return;
  const int r = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  const int lo = off[r], hi = off[r + 1];
  if (hi - lo > C) return;
  float s = 0.0f;
  for (int j = lo; j < hi; ++j) {
    const size_t p = (size_t)perm[j] * (size_t)F + (size_t)f;
    s += mul ? a[p] * b[p] : a[p];
  }
  out[id] = s;
}
__kernel void ix_sum_chunk(const int F, const int T, __global const int* cbeg, __global const int* cend, __global const int* perm,
                           __global const float* a, __global const float* b, const int mul, __global float* part) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)T * (size_t)F) return;
  const int c = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  float s = 0.0f;
  for (int j = cbeg[c]; j < cend[c]; ++j) {
    const size_t p = (size_t)perm[j] * (size_t)F + (size_t)f;
    s += mul ? a[p] * b[p] : a[p];
  }
  part[id] = s;
}
__kernel void ix_sum_heavy(const int F, const int NH, __global const int* hrow, __global const int* hc0, __global const float* part,
                           __global float* out) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NH * (size_t)F) return;
  const int h = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  float s = 0.0f;
  for (int c = hc0[h]; c < hc0[h + 1]; ++c) s += part[(size_t)c * (size_t)F + (size_t)f];
  out[(size_t)hrow[h] * (size_t)F + (size_t)f] = s;
}

// ---- segment max with the index of the first maximal entry (ties: lowest entry id, as on the CPU) ----------------
// val[r,f] = max, arg[r,f] = entry id of its first occurrence as a float (-1 and value 0 for an empty row).
__kernel void ix_max_light(const int F, const int B, const int C, __global const int* off, __global const int* perm,
                           __global const float* src, __global float* val, __global float* arg) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)B * (size_t)F) return;
  const int r = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  const int lo = off[r], hi = off[r + 1];
  if (hi - lo > C) return;
  float best = 0.0f; int bi = -1;
  for (int j = lo; j < hi; ++j) {
    const float v = src[(size_t)perm[j] * (size_t)F + (size_t)f];
    if (bi < 0 || v > best) { best = v; bi = perm[j]; }
  }
  val[id] = best; arg[id] = (float)bi;
}
__kernel void ix_max_chunk(const int F, const int T, __global const int* cbeg, __global const int* cend, __global const int* perm,
                           __global const float* src, __global float* pval, __global float* parg) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)T * (size_t)F) return;
  const int c = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  float best = 0.0f; int bi = -1;
  for (int j = cbeg[c]; j < cend[c]; ++j) {
    const float v = src[(size_t)perm[j] * (size_t)F + (size_t)f];
    if (bi < 0 || v > best) { best = v; bi = perm[j]; }
  }
  pval[id] = best; parg[id] = (float)bi;
}
__kernel void ix_max_heavy(const int F, const int NH, __global const int* hrow, __global const int* hc0, __global const float* pval,
                           __global const float* parg, __global float* val, __global float* arg) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NH * (size_t)F) return;
  const int h = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  float best = 0.0f; float bi = -1.0f;
  for (int c = hc0[h]; c < hc0[h + 1]; ++c) {
    const float v = pval[(size_t)c * (size_t)F + (size_t)f];
    if (bi < 0.0f || v > best) { best = v; bi = parg[(size_t)c * (size_t)F + (size_t)f]; }  // strict: the earlier chunk wins ties
  }
  const size_t o = (size_t)hrow[h] * (size_t)F + (size_t)f;
  val[o] = best; arg[o] = bi;
}
// dsrc[e,f] = dy[seg[e],f] if e is the first maximal entry of its segment in column f, else 0.
__kernel void ix_max_grad(const int E, const int F, const int B, __global const float* seg, __global const float* arg,
                          __global const float* dy, __global float* dsrc) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)E * (size_t)F) return;
  const int e = (int)(id / (size_t)F), f = (int)(id % (size_t)F);
  const int r = ix_row(seg[e], B);
  dsrc[id] = (r >= 0 && arg[(size_t)r * (size_t)F + (size_t)f] == (float)e) ? dy[(size_t)r * (size_t)F + (size_t)f] : 0.0f;
}

// ---- segment softmax statistics: m = max, z = sum exp(x - m) per (segment, column); z = 0 when the max is -inf --------
__kernel void ix_sm_light(const int H, const int B, const int C, __global const int* off, __global const int* perm,
                          __global const float* x, __global float* m, __global float* z) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)B * (size_t)H) return;
  const int r = (int)(id / (size_t)H), h = (int)(id % (size_t)H);
  const int lo = off[r], hi = off[r + 1];
  if (hi - lo > C) return;
  float mx = -INFINITY;
  for (int j = lo; j < hi; ++j) mx = fmax(mx, x[(size_t)perm[j] * (size_t)H + (size_t)h]);
  float s = 0.0f;
  if (mx != -INFINITY) for (int j = lo; j < hi; ++j) s += exp(x[(size_t)perm[j] * (size_t)H + (size_t)h] - mx);
  m[id] = mx; z[id] = s;
}
__kernel void ix_sm_chunk(const int H, const int T, __global const int* cbeg, __global const int* cend, __global const int* perm,
                          __global const float* x, __global float* pm, __global float* pz) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)T * (size_t)H) return;
  const int c = (int)(id / (size_t)H), h = (int)(id % (size_t)H);
  float mx = -INFINITY;
  for (int j = cbeg[c]; j < cend[c]; ++j) mx = fmax(mx, x[(size_t)perm[j] * (size_t)H + (size_t)h]);
  float s = 0.0f;
  if (mx != -INFINITY) for (int j = cbeg[c]; j < cend[c]; ++j) s += exp(x[(size_t)perm[j] * (size_t)H + (size_t)h] - mx);
  pm[id] = mx; pz[id] = s;
}
__kernel void ix_sm_heavy(const int H, const int NH, __global const int* hrow, __global const int* hc0, __global const float* pm,
                          __global const float* pz, __global float* m, __global float* z) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NH * (size_t)H) return;
  const int k = (int)(id / (size_t)H), h = (int)(id % (size_t)H);
  float mx = -INFINITY;
  for (int c = hc0[k]; c < hc0[k + 1]; ++c) mx = fmax(mx, pm[(size_t)c * (size_t)H + (size_t)h]);
  float s = 0.0f;
  if (mx != -INFINITY) for (int c = hc0[k]; c < hc0[k + 1]; ++c) {
    const float pc = pm[(size_t)c * (size_t)H + (size_t)h];
    if (pc != -INFINITY) s += pz[(size_t)c * (size_t)H + (size_t)h] * exp(pc - mx);
  }
  const size_t o = (size_t)hrow[k] * (size_t)H + (size_t)h;
  m[o] = mx; z[o] = s;
}
__kernel void ix_sm_apply(const int E, const int H, const int B, __global const float* seg, __global const float* x,
                          __global const float* m, __global const float* z, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)E * (size_t)H) return;
  const int e = (int)(id / (size_t)H), h = (int)(id % (size_t)H);
  const int r = ix_row(seg[e], B);
  float v = 0.0f;
  if (r >= 0) { const size_t o = (size_t)r * (size_t)H + (size_t)h; if (z[o] > 0.0f) v = exp(x[id] - m[o]) / z[o]; }
  y[id] = v;
}
// dx = y * (dy - dot[seg]), dot = sum over the segment of y * dy (ix_sum_* with mul)
__kernel void ix_sm_grad(const int E, const int H, const int B, __global const float* seg, __global const float* y,
                         __global const float* dy, __global const float* dot, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)E * (size_t)H) return;
  const int e = (int)(id / (size_t)H), h = (int)(id % (size_t)H);
  const int r = ix_row(seg[e], B);
  dx[id] = r < 0 ? 0.0f : y[id] * (dy[id] - dot[(size_t)r * (size_t)H + (size_t)h]);
}

// ---- masks: the flag of element i is mask[i / inner] -------------------------------------------------------------
__kernel void ix_masked_fill(const int n, const int inner, const float value, __global const float* x, __global const float* mask,
                             __global float* y) {
  const size_t i = get_global_id(0);
  if (i >= (size_t)n) return;
  y[i] = mask[i / (size_t)inner] != 0.0f ? value : x[i];
}
__kernel void ix_where(const int n, const int inner, __global const float* mask, __global const float* a, __global const float* b,
                       __global float* y) {
  const size_t i = get_global_id(0);
  if (i >= (size_t)n) return;
  y[i] = mask[i / (size_t)inner] != 0.0f ? a[i] : b[i];
}
__kernel void ix_mask_keep(const int n, const int inner, const int keep_masked, __global const float* mask, __global const float* dy,
                           __global float* dx) {
  const size_t i = get_global_id(0);
  if (i >= (size_t)n) return;
  dx[i] = ((mask[i / (size_t)inner] != 0.0f) == (keep_masked != 0)) ? dy[i] : 0.0f;
}
)CLC";
}  // namespace aic::cl
