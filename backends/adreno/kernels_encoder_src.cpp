// OpenCL C kernels of the encoder backward (LayerNorm, exact GELU, bidirectional masked attention). Compiled in the same
// program as kKernelSource (backends/adreno/kernels_src.cpp, which defines LNW, WG, MAXD, MAXT, ln_sum2, wg_max and wg_sum), so it
// must be listed after it in cl_api.cpp. Dispatch: backends/adreno/encoder_gpu.cpp. Oracle: backends/cpu/kernels_encoder.cpp.
//
// Same limits as the forward attention: head_dim D <= 128 (MAXD) and T <= 1024 (MAXT). Every barrier is reached by every lane
// of a group (no early return that depends on lens[] or dO), the way the forward kernels do it.
//
// Padding: a key row s >= lens[b] gets exactly 0 in dk / dv and is never read. A query row whose dO slice is exactly zero (the
// padded rows of a real batch) is skipped everywhere, so junk or NaN in a padded row of q cannot reach any gradient.
namespace aic::cl {
extern const char* const kEncoderKernelSource;
const char* const kEncoderKernelSource = R"CLC(
// ---- LayerNorm backward ----
// Row statistics with the same arithmetic as the forward kernel (mean, then centred sums, then the correction c of the float
// mean): the backward must see the xhat the forward produced.
__kernel void ln_stats(const int R, const int H, const float eps, __global const float* x, __global float* stats) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float2 red_m[LNW], red_v[LNW];  // one array per sum (see ln_sum2 in kernels_src.cpp)
  __global const float* xr = x + (size_t)r * H;
  float s = 0.0f; for (int j = l; j < H; j += LNW) s += xr[j];
  const float mean = ln_sum2(red_m, (float2)(s, 0.0f)).x / (float)H;
  float sd = 0.0f, sq = 0.0f;
  for (int j = l; j < H; j += LNW) { const float d = xr[j] - mean; sd += d; sq += d * d; }
  const float2 t = ln_sum2(red_v, (float2)(sd, sq));
  const float c = t.x / (float)H;
  if (l == 0) {
    stats[(size_t)r * 3] = mean;
    stats[(size_t)r * 3 + 1] = c;
    stats[(size_t)r * 3 + 2] = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps);
  }
}
// dx = rs * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat)), dxhat = dy * gamma. One LNW-lane group per row.
__kernel void layernorm_gx(const int R, const int H, const float eps, __global const float* x, __global const float* gamma,
                           __global const float* dy, __global float* dx) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float2 red_m[LNW], red_v[LNW], red_g[LNW];  // one array per sum (see ln_sum2 in kernels_src.cpp)
  __global const float* xr = x + (size_t)r * H;
  __global const float* dr = dy + (size_t)r * H;
  float s = 0.0f; for (int j = l; j < H; j += LNW) s += xr[j];
  const float mean = ln_sum2(red_m, (float2)(s, 0.0f)).x / (float)H;
  float sd = 0.0f, sq = 0.0f;
  for (int j = l; j < H; j += LNW) { const float d = xr[j] - mean; sd += d; sq += d * d; }
  const float2 t = ln_sum2(red_v, (float2)(sd, sq));
  const float c = t.x / (float)H;
  const float rs = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps);
  float a = 0.0f, b = 0.0f;
  for (int j = l; j < H; j += LNW) {
    const float xh = ((xr[j] - mean) - c) * rs, dxh = dr[j] * gamma[j];
    a += dxh; b += dxh * xh;
  }
  const float2 u = ln_sum2(red_g, (float2)(a, b));
  const float ma = u.x / (float)H, mb = u.y / (float)H;
  for (int j = l; j < H; j += LNW) {
    const float xh = ((xr[j] - mean) - c) * rs, dxh = dr[j] * gamma[j];
    dx[(size_t)r * H + j] = rs * (dxh - ma - xh * mb);
  }
}
// dgamma[j] = sum_r dy[r,j] * xhat[r,j]. Work-group (32 columns x 8 row slices): neighbouring lanes read neighbouring columns,
// the 8 slices of rows meet in local memory.
__kernel void layernorm_gw(const int R, const int H, __global const float* x, __global const float* dy,
                           __global const float* stats, __global float* dgamma) {
  const int lx = get_local_id(0), ly = get_local_id(1);
  const int j = get_group_id(0) * 32 + lx;
  __local float part[8][32];
  float acc = 0.0f;
  if (j < H)
    for (int r = ly; r < R; r += 8) {
      const float xh = ((x[(size_t)r * H + j] - stats[(size_t)r * 3]) - stats[(size_t)r * 3 + 1]) * stats[(size_t)r * 3 + 2];
      acc += dy[(size_t)r * H + j] * xh;
    }
  part[ly][lx] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ly == 0 && j < H) {
    float t = part[0][lx];
    for (int i = 1; i < 8; ++i) t += part[i][lx];
    dgamma[j] = t;
  }
}

// ---- GELU backward: Phi(x) + x phi(x), Phi through erfc as in the forward kernel ----
__kernel void gelu_grad(const int n, __global const float* x, __global const float* dy, __global float* dx) {
  const int i = get_global_id(0); if (i >= n) return;
  const float v = x[i];
  float g;
  if (isnan(v)) g = v;
  else if (isinf(v)) g = v > 0.0f ? 1.0f : 0.0f;  // the limits; x * phi(x) would be inf * 0
  else g = 0.5f * erfc(-v * 0.70710678118654752f) + v * 0.39894228040143268f * exp(-0.5f * v * v);
  dx[i] = dy[i] * g;
}

// ---- bidirectional attention backward. One WG-lane group per (row, head) [lse, dq] or per (key row, head) [dk, dv]. ----
inline int bidir_nv(__global const float* lens, const int b, const int T) {
  const float lf = lens[b];
  return lf > 0.0f ? (int)fmin(lf + 0.5f, (float)T) : 0;
}
// log-sum-exp of the masked scores of every (row, head); 0 when the sequence has no valid key.
__kernel void attn_bidir_lse(const int R, const int T, const int H, const int D, __global const float* q, __global const float* k,
                             __global const float* lens, __global float* lse) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, b = r / T;
  const int nv = bidir_nv(lens, b, T);
  const size_t ob = (size_t)r * H * D + (size_t)h * D;
  __local float qs[MAXD]; __local float p[MAXT]; __local float red[WG];
  const float sc = rsqrt((float)D);
  for (int d = l; d < D; d += WG) qs[d] = q[ob + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int s = l; s < nv; s += WG) {
    __global const float* kk = k + (size_t)(b * T + s) * H * D + (size_t)h * D;
    float a = 0.0f; for (int d = 0; d < D; ++d) a += qs[d] * kk[d];
    a *= sc; p[s] = a; mx = fmax(mx, a);
  }
  mx = wg_max(red, mx);
  float se = 0.0f;
  for (int s = l; s < nv; s += WG) se += exp(p[s] - mx);
  se = wg_sum(red, se);
  if (l == 0) lse[id] = nv > 0 ? mx + log(se) : 0.0f;
}
__kernel void attn_bidir_gq(const int R, const int T, const int H, const int D, __global const float* q, __global const float* k,
                            __global const float* v, __global const float* lens, __global const float* lse, __global const float* dO,
                            __global const float* rd, __global float* dq) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, b = r / T;
  const int nv = bidir_nv(lens, b, T);
  const size_t ob = (size_t)r * H * D + (size_t)h * D;
  __local float qs[MAXD]; __local float dos[MAXD]; __local float ds[MAXT]; __local float red[WG];
  const float sc = rsqrt((float)D);
  float nzs = 0.0f;
  for (int d = l; d < D; d += WG) { qs[d] = q[ob + d]; dos[d] = dO[ob + d]; nzs += fabs(dos[d]); }
  nzs = wg_sum(red, nzs);  // also the barrier that publishes qs / dos
  const int nk = nzs != 0.0f ? nv : 0;  // NaN != 0: a poisoned gradient is propagated, not hidden
  const float lv = lse[id], rv = rd[id];
  for (int s = l; s < nk; s += WG) {
    __global const float* kk = k + (size_t)(b * T + s) * H * D + (size_t)h * D;
    __global const float* vv = v + (size_t)(b * T + s) * H * D + (size_t)h * D;
    float a = 0.0f, dp = 0.0f;
    for (int d = 0; d < D; ++d) { a += qs[d] * kk[d]; dp += dos[d] * vv[d]; }
    ds[s] = exp(a * sc - lv) * (dp - rv) * sc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < nk; ++s) {
    __global const float* kk = k + (size_t)(b * T + s) * H * D + (size_t)h * D;
    const float w = ds[s];
    if (l < D) a0 += w * kk[l];
    if (l + WG < D) a1 += w * kk[l + WG];
  }
  if (l < D) dq[ob + l] = a0;
  if (l + WG < D) dq[ob + l + WG] = a1;
}
// dk: key row srow = b*T + s collects dS(r, s) * q_r over every query row r of its sequence (padded ones too: they attend to the
// valid keys). Lanes take chunks of WG query rows, the chunk's weights meet in local memory, then every lane accumulates its own
// output dimension. A weight that is exactly 0 is skipped so the q row behind it is never read.
__kernel void attn_bidir_gk(const int R, const int T, const int H, const int D, __global const float* q, __global const float* k,
                            __global const float* v, __global const float* lens, __global const float* lse, __global const float* dO,
                            __global const float* rd, __global float* dk) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int srow = id / H, h = id % H, s = srow % T, b0 = srow - s, b = srow / T;
  const int nq = s < bidir_nv(lens, b, T) ? T : 0;  // a padded key row gets exactly 0
  const float sc = rsqrt((float)D);
  const size_t kb = (size_t)srow * H * D + (size_t)h * D;
  __local float ks[MAXD]; __local float vs[MAXD]; __local float dsl[WG];
  for (int d = l; d < D; d += WG) { ks[d] = k[kb + d]; vs[d] = v[kb + d]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int base = 0; base < nq; base += WG) {
    const int t = base + l;
    float w = 0.0f;
    if (t < nq) {
      const int r = b0 + t;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      float dp = 0.0f, nzs = 0.0f;
      for (int d = 0; d < D; ++d) { dp += dO[o + d] * vs[d]; nzs += fabs(dO[o + d]); }
      if (nzs != 0.0f) {
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += q[o + d] * ks[d];
        w = exp(a * sc - lse[r * H + h]) * (dp - rd[r * H + h]) * sc;
      }
    }
    dsl[l] = w;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int cnt = min(WG, nq - base);
    for (int j = 0; j < cnt; ++j) {
      const float wj = dsl[j];
      if (wj != 0.0f) {
        const size_t o = (size_t)(b0 + base + j) * H * D + (size_t)h * D;
        if (l < D) a0 += wj * q[o + l];
        if (l + WG < D) a1 += wj * q[o + l + WG];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l < D) dk[kb + l] = a0;
  if (l + WG < D) dk[kb + l + WG] = a1;
}
__kernel void attn_bidir_gv(const int R, const int T, const int H, const int D, __global const float* q, __global const float* k,
                            __global const float* lens, __global const float* lse, __global const float* dO, __global float* dv) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int srow = id / H, h = id % H, s = srow % T, b0 = srow - s, b = srow / T;
  const int nq = s < bidir_nv(lens, b, T) ? T : 0;
  const float sc = rsqrt((float)D);
  const size_t kb = (size_t)srow * H * D + (size_t)h * D;
  __local float ks[MAXD]; __local float pl[WG];
  for (int d = l; d < D; d += WG) ks[d] = k[kb + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int base = 0; base < nq; base += WG) {
    const int t = base + l;
    float w = 0.0f;
    if (t < nq) {
      const int r = b0 + t;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      float nzs = 0.0f;
      for (int d = 0; d < D; ++d) nzs += fabs(dO[o + d]);
      if (nzs != 0.0f) {
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += q[o + d] * ks[d];
        w = exp(a * sc - lse[r * H + h]);
      }
    }
    pl[l] = w;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int cnt = min(WG, nq - base);
    for (int j = 0; j < cnt; ++j) {
      const float wj = pl[j];
      if (wj != 0.0f) {
        const size_t o = (size_t)(b0 + base + j) * H * D + (size_t)h * D;
        if (l < D) a0 += wj * dO[o + l];
        if (l + WG < D) a1 += wj * dO[o + l + WG];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l < D) dv[kb + l] = a0;
  if (l + WG < D) dv[kb + l + WG] = a1;
}
)CLC";
}  // namespace aic::cl
