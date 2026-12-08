// OpenCL C kernels of the xattn family (cross-attention; semantics in core/xattn.h, CPU reference in
// backends/cpu/kernels_xattn.cpp). Compiled into the same program as kKernelSource (cl_api.cpp passes every source string
// to one clCreateProgram), so every name starts with xa_ / XA_.
//
// One XA_WG-lane work-group per (query row, head) for the forward, lse and dq kernels, one per (key row, head) for dk / dv:
// no atomics, a fixed summation order, one score row (up to XA_MAXT keys) in local memory. The group keeps ONE query head
// (D <= XA_MAXD) in local memory and every lane walks its own keys, so the K / V traffic is the same as for the existing
// attn_* kernels. Every lane of a group reaches every barrier: nothing that depends on lens[] returns early.
// The host may cut a launch into slices of query rows (pacing, see xattn_launch.cpp): `R0` is the first row of the slice,
// get_group_id() counts from the start of the slice.
namespace aic::cl {
extern const char* const kXAttnKernelSource;
const char* const kXAttnKernelSource = R"CLC(
#define XA_WG 64
#define XA_MAXD 128
#define XA_MAXT 1536
#define XA_CAUSAL 1
#define XA_LENS 2
inline float xa_wg_max(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = XA_WG / 2; o > 0; o >>= 1) { if (l < o) red[l] = fmax(red[l], red[l + o]); barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
inline float xa_wg_sum(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = XA_WG / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
// Real keys of sequence b: the float count rounded and clamped to 0..Tk (NaN = 0), the same rule as xattn_valid_keys() on the CPU.
inline int xa_nv(__global const float* lens, const int flags, const int b, const int Tk) {
  if (!(flags & XA_LENS)) return Tk;
  const float lf = lens[b];
  return lf > 0.0f ? (int)fmin(lf + 0.5f, (float)Tk) : 0;
}
// dot(a[0..D), b[0..D)) with a in local memory and b in global memory; float4 steps when D is a multiple of 4
inline float xa_dot_lg(__local const float* a, __global const float* b, const int D) {
  float s = 0.0f;
  if ((D & 3) == 0) {
    for (int d = 0; d < D; d += 4) s += dot(vload4(d >> 2, a), vload4(d >> 2, b));
  } else {
    for (int d = 0; d < D; ++d) s += a[d] * b[d];
  }
  return s;
}

// Scaled scores of one (query row, head) for the visible keys [0, lim) into p[], then exp(score - max) in place.
// Returns the row sum in *se_out and the max in *mx_out; lim == 0 leaves se = 0, max = -inf.
inline void xa_probs(const int id, const int R0, const int Tq, const int Tk, const int H, const int D, const int flags, const float sc,
                     __global const float* q, __global const float* k, __global const float* lens, __local float* qs, __local float* p,
                     __local float* red, int* lim_out, float* mx_out, float* se_out) {
  const int l = get_local_id(0);
  const int r = R0 + id / H, h = id % H, b = r / Tq, i = r % Tq;
  const int nv = xa_nv(lens, flags, b, Tk);
  const int lim = (flags & XA_CAUSAL) ? min(nv, i + 1) : nv;
  for (int d = l; d < D; d += XA_WG) qs[d] = q[(size_t)r * H * D + (size_t)h * D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int s = l; s < lim; s += XA_WG) {
    const float a = sc * xa_dot_lg(qs, k + (size_t)(b * Tk + s) * H * D + (size_t)h * D, D);
    p[s] = a; mx = fmax(mx, a);
  }
  mx = xa_wg_max(red, mx);
  float se = 0.0f;
  for (int s = l; s < lim; s += XA_WG) { const float e = exp(p[s] - mx); p[s] = e; se += e; }
  se = xa_wg_sum(red, se);
  barrier(CLK_LOCAL_MEM_FENCE);  // every p[s] written above is visible to every lane
  *lim_out = lim; *mx_out = mx; *se_out = se;
}

__kernel void xa_fwd(const int R0, const int NG, const int Tq, const int Tk, const int H, const int D, const int flags, const float sc,
                     __global const float* q, __global const float* k, __global const float* v, __global const float* lens, __global float* o) {
  const int id = get_group_id(0); if (id >= NG) return;
  const int l = get_local_id(0);
  const int r = R0 + id / H, h = id % H, b = r / Tq;
  __local float qs[XA_MAXD]; __local float p[XA_MAXT]; __local float red[XA_WG];
  int lim; float mx, se;
  xa_probs(id, R0, Tq, Tk, H, D, flags, sc, q, k, lens, qs, p, red, &lim, &mx, &se);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < lim; ++s) {
    __global const float* vv = v + (size_t)(b * Tk + s) * H * D + (size_t)h * D;
    const float ps = p[s];
    if (l < D) a0 += ps * vv[l];
    if (l + XA_WG < D) a1 += ps * vv[l + XA_WG];
  }
  const size_t ob = (size_t)r * H * D + (size_t)h * D;
  if (l < D) o[ob + l] = lim > 0 ? a0 / se : 0.0f;
  if (l + XA_WG < D) o[ob + l + XA_WG] = lim > 0 ? a1 / se : 0.0f;
}
// log-sum-exp of every score row (0 for a row without keys)
__kernel void xa_lse(const int R0, const int NG, const int Tq, const int Tk, const int H, const int D, const int flags, const float sc,
                     __global const float* q, __global const float* k, __global const float* lens, __global float* lse) {
  const int id = get_group_id(0); if (id >= NG) return;
  __local float qs[XA_MAXD]; __local float p[XA_MAXT]; __local float red[XA_WG];
  int lim; float mx, se;
  xa_probs(id, R0, Tq, Tk, H, D, flags, sc, q, k, lens, qs, p, red, &lim, &mx, &se);
  if (get_local_id(0) == 0) lse[(size_t)R0 * H + id] = lim > 0 ? mx + log(se) : 0.0f;
}
__kernel void xa_rowdot(const int n, const int H, const int D, __global const float* dO, __global const float* O, __global float* out) {
  const int id = get_global_id(0); if (id >= n) return;
  const size_t o = (size_t)(id / H) * H * D + (size_t)(id % H) * D;
  float s = 0.0f; for (int d = 0; d < D; ++d) s += dO[o + d] * O[o + d];
  out[id] = s;
}
// dq = scale * sum_j dS_j k_j with dS_j = P_j (dO . v_j - rowdot)
__kernel void xa_gq(const int R0, const int NG, const int Tq, const int Tk, const int H, const int D, const int flags, const float sc,
                    __global const float* q, __global const float* k, __global const float* v, __global const float* lens,
                    __global const float* lse, __global const float* dO, __global const float* rd, __global float* dq) {
  const int id = get_group_id(0); if (id >= NG) return;
  const int l = get_local_id(0);
  const int r = R0 + id / H, h = id % H, b = r / Tq, i = r % Tq;
  const int nv = xa_nv(lens, flags, b, Tk);
  const int lim = (flags & XA_CAUSAL) ? min(nv, i + 1) : nv;
  const size_t o = (size_t)r * H * D + (size_t)h * D;
  __local float qs[XA_MAXD]; __local float dos[XA_MAXD]; __local float ds[XA_MAXT];
  for (int d = l; d < D; d += XA_WG) { qs[d] = q[o + d]; dos[d] = dO[o + d]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float lv = lse[r * H + h], rv = rd[r * H + h];
  for (int s = l; s < lim; s += XA_WG) {
    const size_t kb = (size_t)(b * Tk + s) * H * D + (size_t)h * D;
    ds[s] = exp(sc * xa_dot_lg(qs, k + kb, D) - lv) * (xa_dot_lg(dos, v + kb, D) - rv) * sc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < lim; ++s) {
    __global const float* kk = k + (size_t)(b * Tk + s) * H * D + (size_t)h * D;
    const float w = ds[s];
    if (l < D) a0 += w * kk[l];
    if (l + XA_WG < D) a1 += w * kk[l + XA_WG];
  }
  if (l < D) dq[o + l] = a0;
  if (l + XA_WG < D) dq[o + l + XA_WG] = a1;
}
// dk (want_k != 0) or dv: one group per (key row, head). Lanes take chunks of XA_WG queries that see the key (all of them, or
// the ones at or after it with the causal flag), compute one weight each, and then every lane accumulates its own output
// dimension over the chunk. A key at or beyond lens[b] gets zeros.
__kernel void xa_gkv(const int R0, const int NG, const int Tq, const int Tk, const int H, const int D, const int flags, const float sc,
                     const int want_k, __global const float* q, __global const float* k, __global const float* v, __global const float* lens,
                     __global const float* lse, __global const float* dO, __global const float* rd, __global float* out) {
  const int id = get_group_id(0); if (id >= NG) return;
  const int l = get_local_id(0);
  const int row = R0 + id / H, h = id % H, b = row / Tk, j = row % Tk;
  const int nv = xa_nv(lens, flags, b, Tk);
  const int i0 = (flags & XA_CAUSAL) ? j : 0;
  const int nq = j < nv ? Tq - i0 : 0;
  const size_t kb = (size_t)row * H * D + (size_t)h * D;
  __local float ks[XA_MAXD]; __local float vs[XA_MAXD]; __local float wl[XA_WG];
  for (int d = l; d < D; d += XA_WG) { ks[d] = k[kb + d]; vs[d] = want_k ? v[kb + d] : 0.0f; }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int base = 0; base < nq; base += XA_WG) {
    const int i = i0 + base + l;
    float w = 0.0f;
    if (base + l < nq) {
      const size_t qo = (size_t)(b * Tq + i) * H * D + (size_t)h * D;
      float a = 0.0f, dp = 0.0f;
      for (int d = 0; d < D; ++d) { a += q[qo + d] * ks[d]; if (want_k) dp += dO[qo + d] * vs[d]; }
      const float pr = exp(a * sc - lse[(b * Tq + i) * H + h]);
      w = want_k ? pr * (dp - rd[(b * Tq + i) * H + h]) * sc : pr;
    }
    wl[l] = w;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int cnt = min(XA_WG, nq - base);
    for (int jj = 0; jj < cnt; ++jj) {
      const size_t qo = (size_t)(b * Tq + i0 + base + jj) * H * D + (size_t)h * D;
      if (l < D) a0 += wl[jj] * (want_k ? q[qo + l] : dO[qo + l]);
      if (l + XA_WG < D) a1 += wl[jj] * (want_k ? q[qo + l + XA_WG] : dO[qo + l + XA_WG]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l < D) out[kb + l] = a0;
  if (l + XA_WG < D) out[kb + l + XA_WG] = a1;
}
)CLC";
}  // namespace aic::cl
