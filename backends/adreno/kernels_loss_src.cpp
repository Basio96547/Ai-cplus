// OpenCL C kernels of the loss family (l2_normalize, bce, label-smoothed CE, KL distillation, InfoNCE, triplet, Huber,
// cosine embedding, seq_logprob, DPO). Compiled in the same program as kKernelSource (backends/adreno/kernels_src.cpp);
// every name starts with loss_ so the sources never collide. Dispatch: backends/adreno/loss_ops.cpp. Oracle: the CPU
// kernels in backends/cpu/kernels_loss.cpp (same formulas, same conventions: core/graph_loss.h).
//
// Layout of the work: one 256-lane work-group per row (or per column), lanes stride over the row and reduce through
// 1 KB of local memory; per-row results go to a scratch buffer and a single-group kernel sums them in a fixed order, so
// the result is deterministic and needs no float atomics. Rows whose label / mask makes them ignored return before the
// first barrier, which is uniform across the group (every lane reads the same label).
namespace aic::cl {
extern const char* const kLossKernelSource;
const char* const kLossKernelSource = R"CLC(
#define LOSS_LW 256

inline float loss_rsum(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = LOSS_LW / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
inline float loss_rmax(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = LOSS_LW / 2; o > 0; o >>= 1) { if (l < o) red[l] = fmax(red[l], red[l + o]); barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
// A label is a class id when 0 <= lab < V (NaN is not): anything else is ignored.
inline int loss_lab_ok(float lab, int V) { return lab >= 0.0f && lab < (float)V; }
inline float loss_softplus(float x) { return fmax(x, 0.0f) + log1p(exp(-fabs(x))); }
inline float loss_sigmoid(float x) { return x >= 0.0f ? 1.0f / (1.0f + exp(-x)) : exp(x) / (1.0f + exp(x)); }

// out[0] = scale * sum(sc[0..n)) / (mode == 1 ? max(sum(sc[n..2n)), 1) : 1); one work-group of 256, fixed summation order.
__kernel void loss_finish(const int n, const float scale, const int mode, __global const float* sc, __global float* out) {
  __local float red[LOSS_LW];
  const int l = get_local_id(0);
  float a = 0.0f, c = 0.0f;
  for (int i = l; i < n; i += LOSS_LW) { a += sc[i]; if (mode == 1) c += sc[(size_t)n + i]; }
  a = loss_rsum(red, a);
  c = loss_rsum(red, c);
  if (l == 0) out[0] = scale * a / (mode == 1 ? fmax(c, 1.0f) : 1.0f);
}
// sc[ofs] = number of valid rows. mode 0: labels in [0,V); 1: vec > 0; 2: all R rows.
__kernel void loss_count(const int R, const int V, const int mode, __global const float* vec, __global float* sc, const int ofs) {
  __local float red[LOSS_LW];
  const int l = get_local_id(0);
  float c = 0.0f;
  for (int i = l; i < R; i += LOSS_LW) c += mode == 2 ? 1.0f : (mode == 0 ? (loss_lab_ok(vec[i], V) ? 1.0f : 0.0f) : (vec[i] > 0.0f ? 1.0f : 0.0f));
  c = loss_rsum(red, c);
  if (l == 0) sc[ofs] = c;
}

// ---- l2_normalize ------------------------------------------------------------------------------------------------
__kernel void loss_l2norm_fwd(const int R, const int D, const float eps, __global const float* x, __global float* y) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* xr = x + (size_t)r * D;
  float ss = 0.0f;
  for (int j = l; j < D; j += LOSS_LW) ss += xr[j] * xr[j];
  ss = loss_rsum(red, ss);
  const float denom = fmax(sqrt(ss), eps);
  for (int j = l; j < D; j += LOSS_LW) y[(size_t)r * D + j] = xr[j] / denom;
}
__kernel void loss_l2norm_bwd(const int R, const int D, const float eps, __global const float* x, __global const float* dy, __global float* dx) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* xr = x + (size_t)r * D;
  __global const float* g = dy + (size_t)r * D;
  float ss = 0.0f;
  for (int j = l; j < D; j += LOSS_LW) ss += xr[j] * xr[j];
  ss = loss_rsum(red, ss);
  const float n = sqrt(ss);
  if (n < eps) {  // clamped row: y = x / eps, the norm does not depend on x
    for (int j = l; j < D; j += LOSS_LW) dx[(size_t)r * D + j] = g[j] / eps;
    return;
  }
  float dot = 0.0f;
  for (int j = l; j < D; j += LOSS_LW) dot += xr[j] / n * g[j];
  dot = loss_rsum(red, dot);
  for (int j = l; j < D; j += LOSS_LW) dx[(size_t)r * D + j] = (g[j] - xr[j] / n * dot) / n;
}

// ---- bce_with_logits ---------------------------------------------------------------------------------------------
__kernel void loss_bce_fwd(const int n, const int C, const int has_pw, __global const float* x, __global const float* t, __global const float* pw, __global float* sc) {
  const int i = get_global_id(0); if (i >= n) return;
  const float w = has_pw ? pw[i % C] : 1.0f;
  sc[i] = (1.0f - t[i]) * x[i] + (1.0f + (w - 1.0f) * t[i]) * loss_softplus(-x[i]);
}
__kernel void loss_bce_bwd(const int n, const int C, const int has_pw, const int which, __global const float* x, __global const float* t, __global const float* pw, __global float* d) {
  const int i = get_global_id(0); if (i >= n) return;
  const float w = has_pw ? pw[i % C] : 1.0f;
  const float g = which == 0 ? (1.0f + (w - 1.0f) * t[i]) * loss_sigmoid(x[i]) - w * t[i]
                             : (w - 1.0f) * loss_softplus(-x[i]) - x[i];
  d[i] = g / (float)n;
}

// ---- softmax_ce_ls -----------------------------------------------------------------------------------------------
// sc[r] = row loss, sc[R + r] = 1 for a valid row. Loss = logsumexp - (1-eps) x_y - eps mean(x).
__kernel void loss_cels_row(const int R, const int V, const float eps, __global const float* lg, __global const float* lab, __global float* sc) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  if (!loss_lab_ok(lab[r], V)) { if (l == 0) { sc[r] = 0.0f; sc[(size_t)R + r] = 0.0f; } return; }
  __global const float* x = lg + (size_t)r * V;
  float mx = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) mx = fmax(mx, x[c]);
  mx = loss_rmax(red, mx);
  float se = 0.0f, sx = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) { se += exp(x[c] - mx); sx += x[c]; }
  se = loss_rsum(red, se);
  sx = loss_rsum(red, sx);
  if (l == 0) { sc[r] = mx + log(se) - (1.0f - eps) * x[(int)lab[r]] - eps * sx / (float)V; sc[(size_t)R + r] = 1.0f; }
}
__kernel void loss_cels_bwd(const int R, const int V, const float eps, __global const float* lg, __global const float* lab, __global const float* sc, const int ofs, __global float* d) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global float* o = d + (size_t)r * V;
  if (!loss_lab_ok(lab[r], V)) { for (int c = l; c < V; c += LOSS_LW) o[c] = 0.0f; return; }
  __global const float* x = lg + (size_t)r * V;
  float mx = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) mx = fmax(mx, x[c]);
  mx = loss_rmax(red, mx);
  float se = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) se += exp(x[c] - mx);
  se = loss_rsum(red, se);
  const float nv = fmax(sc[ofs], 1.0f);
  const int y = (int)lab[r];
  for (int c = l; c < V; c += LOSS_LW) o[c] = (exp(x[c] - mx) / se - (c == y ? 1.0f - eps : 0.0f) - eps / (float)V) / nv;
}

// ---- kl_div_logits -----------------------------------------------------------------------------------------------
// Exponents are (x - max) * invT: exact where it matters (near the maximum) however small T is.
__kernel void loss_kl_row(const int R, const int V, const float invT, const int has_mask, __global const float* s, __global const float* t, __global const float* mask, __global float* sc) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  if (has_mask && !(mask[r] > 0.0f)) { if (l == 0) { sc[r] = 0.0f; sc[(size_t)R + r] = 0.0f; } return; }
  __global const float* sr = s + (size_t)r * V;
  __global const float* tr = t + (size_t)r * V;
  float ms = -INFINITY, mt = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) { ms = fmax(ms, sr[c]); mt = fmax(mt, tr[c]); }
  ms = loss_rmax(red, ms);
  mt = loss_rmax(red, mt);
  float zs = 0.0f, zt = 0.0f, w = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) {
    const float ds = (sr[c] - ms) * invT, dt = (tr[c] - mt) * invT;
    const float et = exp(dt);
    zs += exp(ds);
    zt += et;
    if (et > 0.0f) w += et * (dt - ds);  // p_t == 0 contributes 0 even where log p_s = -inf
  }
  zs = loss_rsum(red, zs);
  zt = loss_rsum(red, zt);
  w = loss_rsum(red, w);
  if (l == 0) { sc[r] = w / zt - log(zt) + log(zs); sc[(size_t)R + r] = 1.0f; }
}
__kernel void loss_kl_bwd(const int R, const int V, const float invT, const float T, const int has_mask, __global const float* s, __global const float* t, __global const float* mask, __global const float* sc, const int ofs, __global float* d) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global float* o = d + (size_t)r * V;
  if (has_mask && !(mask[r] > 0.0f)) { for (int c = l; c < V; c += LOSS_LW) o[c] = 0.0f; return; }
  __global const float* sr = s + (size_t)r * V;
  __global const float* tr = t + (size_t)r * V;
  float ms = -INFINITY, mt = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) { ms = fmax(ms, sr[c]); mt = fmax(mt, tr[c]); }
  ms = loss_rmax(red, ms);
  mt = loss_rmax(red, mt);
  float zs = 0.0f, zt = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) { zs += exp((sr[c] - ms) * invT); zt += exp((tr[c] - mt) * invT); }
  zs = loss_rsum(red, zs);
  zt = loss_rsum(red, zt);
  const float nv = fmax(sc[ofs], 1.0f);
  for (int c = l; c < V; c += LOSS_LW) o[c] = T * (exp((sr[c] - ms) * invT) / zs - exp((tr[c] - mt) * invT) / zt) / nv;
}

// ---- contrastive_ce (InfoNCE on the similarity matrix) -----------------------------------------------------------
// Per row i of [S1 | S2] (and per column j of S1) the kernels write sc[i] (sc[B + j]):
//   fwd == 0: the log-sum-exp lse = m + log1p(R), where m is the maximum and R the sum of exp(S - m) over every entry but
//             the first maximal one (that entry contributes exactly exp(0) = 1);
//   fwd == 1: the loss term lse - S_ii as (m - S_ii) + log1p(R). Both summands are non-negative, so nothing cancels: the
//             plain lse - S_ii loses all the digits of a loss near zero (identical a and b at a low temperature give
//             1e-4 from two numbers of size 10, i.e. 3e-4 relative error in float32).
// The loss and the gradient sum are then taken from these in a fixed order (loss_cce_finish / loss_cce_grad1/2).
__kernel void loss_cce_rowlse(const int B, const int M, const int has_bank, const int fwd, __global const float* S1, __global const float* S2, __global float* sc) {
  const int i = get_group_id(0); if (i >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  float mx = -INFINITY;
  for (int j = l; j < B; j += LOSS_LW) mx = fmax(mx, S1[(size_t)i * B + j]);
  if (has_bank) for (int m = l; m < M; m += LOSS_LW) mx = fmax(mx, S2[(size_t)i * M + m]);
  mx = loss_rmax(red, mx);
  float k = -INFINITY;  // minus the position of the first maximal entry
  for (int j = l; j < B; j += LOSS_LW) if (S1[(size_t)i * B + j] == mx) k = fmax(k, -(float)j);
  if (has_bank) for (int m = l; m < M; m += LOSS_LW) if (S2[(size_t)i * M + m] == mx) k = fmax(k, -(float)(B + m));
  k = loss_rmax(red, k);
  float se = 0.0f;
  for (int j = l; j < B; j += LOSS_LW) if (-(float)j != k) se += exp(S1[(size_t)i * B + j] - mx);
  if (has_bank) for (int m = l; m < M; m += LOSS_LW) if (-(float)(B + m) != k) se += exp(S2[(size_t)i * M + m] - mx);
  se = loss_rsum(red, se);
  if (l == 0) sc[i] = fwd ? (mx - S1[(size_t)i * B + i]) + log1p(se) : mx + log1p(se);
}
__kernel void loss_cce_collse(const int B, const int fwd, __global const float* S1, __global float* sc) {
  const int j = get_group_id(0); if (j >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  float mx = -INFINITY;
  for (int i = l; i < B; i += LOSS_LW) mx = fmax(mx, S1[(size_t)i * B + j]);
  mx = loss_rmax(red, mx);
  float k = -INFINITY;
  for (int i = l; i < B; i += LOSS_LW) if (S1[(size_t)i * B + j] == mx) k = fmax(k, -(float)i);
  k = loss_rmax(red, k);
  float se = 0.0f;
  for (int i = l; i < B; i += LOSS_LW) if (-(float)i != k) se += exp(S1[(size_t)i * B + j] - mx);
  se = loss_rsum(red, se);
  if (l == 0) sc[B + j] = fwd ? (mx - S1[(size_t)j * B + j]) + log1p(se) : mx + log1p(se);
}
// out = (sum of the row terms [+ the column terms]) / (B or 2B), the terms being sc[i] = lse_i - S_ii (loss_cce_*lse, fwd = 1).
__kernel void loss_cce_finish(const int B, const int sym, __global const float* sc, __global float* out) {
  __local float red[LOSS_LW];
  const int l = get_local_id(0);
  float a = 0.0f;
  for (int i = l; i < B; i += LOSS_LW) { a += sc[i]; if (sym) a += sc[B + i]; }
  a = loss_rsum(red, a);
  if (l == 0) out[0] = a / ((sym ? 2.0f : 1.0f) * (float)B);
}
__kernel void loss_cce_grad1(const int B, const int sym, __global const float* S1, __global const float* sc, __global float* d) {
  const size_t id = get_global_id(0); if (id >= (size_t)B * B) return;
  const int i = (int)(id / B), j = (int)(id % B);
  const float wr = (sym ? 0.5f : 1.0f) / (float)B, wc = 0.5f / (float)B, dg = i == j ? 1.0f : 0.0f;
  float g = wr * (exp(S1[id] - sc[i]) - dg);
  if (sym) g += wc * (exp(S1[id] - sc[B + j]) - dg);
  d[id] = g;
}
__kernel void loss_cce_grad2(const int B, const int M, const int sym, __global const float* S2, __global const float* sc, __global float* d) {
  const size_t id = get_global_id(0); if (id >= (size_t)B * M) return;
  const int i = (int)(id / M);
  d[id] = (sym ? 0.5f : 1.0f) / (float)B * exp(S2[id] - sc[i]);
}

// ---- triplet -----------------------------------------------------------------------------------------------------
// Euclidean: d = ||x - y + 1e-6|| (F.pairwise_distance); cosine: d = 1 - cos with each norm clamped to 1e-8.
__kernel void loss_triplet_row(const int B, const int D, const float margin, const int cosine, __global const float* a, __global const float* p, __global const float* n, __global float* sc) {
  const int r = get_group_id(0); if (r >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* A = a + (size_t)r * D; __global const float* P = p + (size_t)r * D; __global const float* N = n + (size_t)r * D;
  float loss;
  if (!cosine) {
    float sp = 0.0f, sn = 0.0f;
    for (int j = l; j < D; j += LOSS_LW) { const float u = A[j] - P[j] + 1e-6f, v = A[j] - N[j] + 1e-6f; sp += u * u; sn += v * v; }
    sp = loss_rsum(red, sp);
    sn = loss_rsum(red, sn);
    loss = fmax(sqrt(sp) - sqrt(sn) + margin, 0.0f);
  } else {
    float aa = 0.0f, pp = 0.0f, nn = 0.0f, ap = 0.0f, an = 0.0f;
    for (int j = l; j < D; j += LOSS_LW) { aa += A[j] * A[j]; pp += P[j] * P[j]; nn += N[j] * N[j]; ap += A[j] * P[j]; an += A[j] * N[j]; }
    aa = loss_rsum(red, aa); pp = loss_rsum(red, pp); nn = loss_rsum(red, nn); ap = loss_rsum(red, ap); an = loss_rsum(red, an);
    const float ca = fmax(sqrt(aa), 1e-8f), cp = fmax(sqrt(pp), 1e-8f), cn = fmax(sqrt(nn), 1e-8f);
    loss = fmax((1.0f - ap / (ca * cp)) - (1.0f - an / (ca * cn)) + margin, 0.0f);
  }
  if (l == 0) sc[r] = loss;
}
// which: 0 anchor, 1 positive, 2 negative
__kernel void loss_triplet_bwd(const int B, const int D, const float margin, const int cosine, const int which, __global const float* a, __global const float* p, __global const float* n, __global float* d) {
  const int r = get_group_id(0); if (r >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* A = a + (size_t)r * D; __global const float* P = p + (size_t)r * D; __global const float* N = n + (size_t)r * D;
  __global float* o = d + (size_t)r * D;
  const float inv = 1.0f / (float)B;
  if (!cosine) {
    float sp = 0.0f, sn = 0.0f;
    for (int j = l; j < D; j += LOSS_LW) { const float u = A[j] - P[j] + 1e-6f, v = A[j] - N[j] + 1e-6f; sp += u * u; sn += v * v; }
    sp = loss_rsum(red, sp);
    sn = loss_rsum(red, sn);
    const float dap = sqrt(sp), dan = sqrt(sn);
    const int active = dap - dan + margin > 0.0f;
    for (int j = l; j < D; j += LOSS_LW) {
      const float tp = dap > 0.0f ? (A[j] - P[j] + 1e-6f) / dap : 0.0f, tn = dan > 0.0f ? (A[j] - N[j] + 1e-6f) / dan : 0.0f;
      const float g = which == 0 ? inv * (tp - tn) : (which == 1 ? -inv * tp : inv * tn);
      o[j] = active ? g : 0.0f;
    }
  } else {
    float aa = 0.0f, pp = 0.0f, nn = 0.0f, ap = 0.0f, an = 0.0f;
    for (int j = l; j < D; j += LOSS_LW) { aa += A[j] * A[j]; pp += P[j] * P[j]; nn += N[j] * N[j]; ap += A[j] * P[j]; an += A[j] * N[j]; }
    aa = loss_rsum(red, aa); pp = loss_rsum(red, pp); nn = loss_rsum(red, nn); ap = loss_rsum(red, ap); an = loss_rsum(red, an);
    const float na = sqrt(aa), np = sqrt(pp), nn_ = sqrt(nn);
    const float ca = fmax(na, 1e-8f), cp = fmax(np, 1e-8f), cn = fmax(nn_, 1e-8f);
    const float csp = ap / (ca * cp), csn = an / (ca * cn);
    const int active = csn - csp + margin > 0.0f;  // (1 - csp) - (1 - csn) + margin
    for (int j = l; j < D; j += LOSS_LW) {
      float g;
      // d cos(x,y)/dx = (y^ - cos x^) / ||x||  (y^ / 1e-8 when ||x|| is clamped); loss = cos_an - cos_ap + margin
      if (which == 0) {
        const float gp = na >= 1e-8f ? (P[j] / cp - csp * A[j] / ca) / na : P[j] / cp / 1e-8f;
        const float gn = na >= 1e-8f ? (N[j] / cn - csn * A[j] / ca) / na : N[j] / cn / 1e-8f;
        g = inv * (gn - gp);
      } else if (which == 1) {
        g = -inv * (np >= 1e-8f ? (A[j] / ca - csp * P[j] / cp) / np : A[j] / ca / 1e-8f);
      } else {
        g = inv * (nn_ >= 1e-8f ? (A[j] / ca - csn * N[j] / cn) / nn_ : A[j] / ca / 1e-8f);
      }
      o[j] = active ? g : 0.0f;
    }
  }
}

// ---- huber / smooth L1 -------------------------------------------------------------------------------------------
__kernel void loss_huber_fwd(const int n, const float q, const int smooth, __global const float* p, __global const float* t, __global float* sc) {
  const int i = get_global_id(0); if (i >= n) return;
  const float r = fabs(p[i] - t[i]);
  sc[i] = smooth ? (r < q ? 0.5f * r * r / q : r - 0.5f * q) : (r <= q ? 0.5f * r * r : q * (r - 0.5f * q));
}
__kernel void loss_huber_bwd(const int n, const float q, const int smooth, const int which, __global const float* p, __global const float* t, __global float* d) {
  const int i = get_global_id(0); if (i >= n) return;
  const float r = p[i] - t[i];
  float g;
  if (smooth) g = fabs(r) < q ? r / q : (r > 0.0f ? 1.0f : (r < 0.0f ? -1.0f : 0.0f));
  else g = fmax(-q, fmin(q, r));
  d[i] = (which == 0 ? g : -g) / (float)n;
}

// ---- cosine_embedding_loss ---------------------------------------------------------------------------------------
__kernel void loss_cosemb_row(const int B, const int D, const float margin, __global const float* x1, __global const float* x2, __global const float* y, __global float* sc) {
  const int r = get_group_id(0); if (r >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* u = x1 + (size_t)r * D; __global const float* v = x2 + (size_t)r * D;
  float dot = 0.0f, m1 = 0.0f, m2 = 0.0f;
  for (int j = l; j < D; j += LOSS_LW) { dot += u[j] * v[j]; m1 += u[j] * u[j]; m2 += v[j] * v[j]; }
  dot = loss_rsum(red, dot); m1 = loss_rsum(red, m1); m2 = loss_rsum(red, m2);
  const float cs = dot / sqrt((m1 + 1e-12f) * (m2 + 1e-12f));
  if (l == 0) sc[r] = y[r] == 1.0f ? 1.0f - cs : (y[r] == -1.0f ? fmax(cs - margin, 0.0f) : 0.0f);
}
// which 0: dx1, 1: dx2
__kernel void loss_cosemb_bwd(const int B, const int D, const float margin, const int which, __global const float* x1, __global const float* x2, __global const float* y, __global float* d) {
  const int r = get_group_id(0); if (r >= B) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global const float* u = which == 0 ? x1 + (size_t)r * D : x2 + (size_t)r * D;  // differentiated input
  __global const float* v = which == 0 ? x2 + (size_t)r * D : x1 + (size_t)r * D;
  float dot = 0.0f, m1 = 0.0f, m2 = 0.0f;
  for (int j = l; j < D; j += LOSS_LW) { dot += u[j] * v[j]; m1 += u[j] * u[j]; m2 += v[j] * v[j]; }
  dot = loss_rsum(red, dot); m1 = loss_rsum(red, m1); m2 = loss_rsum(red, m2);
  m1 += 1e-12f; m2 += 1e-12f;
  const float denom = sqrt(m1 * m2), cs = dot / denom;
  float w = 0.0f;
  if (y[r] == 1.0f) w = -1.0f; else if (y[r] == -1.0f && cs > margin) w = 1.0f;
  w /= (float)B;
  for (int j = l; j < D; j += LOSS_LW) d[(size_t)r * D + j] = w * (v[j] / denom - cs * u[j] / m1);
}

// ---- seq_logprob -------------------------------------------------------------------------------------------------
__kernel void loss_seq_row(const int R, const int V, __global const float* lg, __global const float* lab, __global float* sc) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  if (!loss_lab_ok(lab[r], V)) { if (l == 0) sc[r] = 0.0f; return; }
  __global const float* x = lg + (size_t)r * V;
  float mx = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) mx = fmax(mx, x[c]);
  mx = loss_rmax(red, mx);
  float se = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) se += exp(x[c] - mx);
  se = loss_rsum(red, se);
  if (l == 0) sc[r] = x[(int)lab[r]] - (mx + log(se));
}
// out[s] = sum of the T row log-probs of sequence s, in order
__kernel void loss_seq_sum(const int S, const int T, __global const float* sc, __global float* out) {
  const int s = get_global_id(0); if (s >= S) return;
  float a = 0.0f;
  for (int t = 0; t < T; ++t) a += sc[(size_t)s * T + t];
  out[s] = a;
}
__kernel void loss_seq_bwd(const int R, const int V, const int T, __global const float* lg, __global const float* lab, __global const float* dy, __global float* d) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float red[LOSS_LW];
  __global float* o = d + (size_t)r * V;
  if (!loss_lab_ok(lab[r], V)) { for (int c = l; c < V; c += LOSS_LW) o[c] = 0.0f; return; }
  __global const float* x = lg + (size_t)r * V;
  float mx = -INFINITY;
  for (int c = l; c < V; c += LOSS_LW) mx = fmax(mx, x[c]);
  mx = loss_rmax(red, mx);
  float se = 0.0f;
  for (int c = l; c < V; c += LOSS_LW) se += exp(x[c] - mx);
  se = loss_rsum(red, se);
  const float g = dy[r / T];
  const int y = (int)lab[r];
  for (int c = l; c < V; c += LOSS_LW) o[c] = g * ((c == y ? 1.0f : 0.0f) - exp(x[c] - mx) / se);
}

// ---- dpo ---------------------------------------------------------------------------------------------------------
// z = beta ((pi_c - ref_c) - (pi_r - ref_r)); loss = mean (1-ls) softplus(-z) + ls softplus(z). Packed layout: the rejected
// half starts at index B of the same buffers (ofs = B), otherwise ofs = 0 and pir / rfr are separate buffers.
__kernel void loss_dpo_fwd(const int B, const int ofs, const float beta, const float ls, __global const float* pic, __global const float* pir, __global const float* rfc, __global const float* rfr, __global float* out) {
  __local float red[LOSS_LW];
  const int l = get_local_id(0);
  float a = 0.0f;
  for (int i = l; i < B; i += LOSS_LW) {
    const float z = beta * ((pic[i] - rfc[i]) - (pir[i + ofs] - rfr[i + ofs]));
    a += (1.0f - ls) * loss_softplus(-z) + ls * loss_softplus(z);
  }
  a = loss_rsum(red, a);
  if (l == 0) out[0] = a / (float)B;
}
// which 0: d pi_c (B), 1: d pi_r (B), 2: both halves of one [2B] gradient (packed)
__kernel void loss_dpo_bwd(const int B, const int ofs, const float beta, const float ls, const int which, __global const float* pic, __global const float* pir, __global const float* rfc, __global const float* rfr, __global float* d) {
  const int i = get_global_id(0); if (i >= B) return;
  const float z = beta * ((pic[i] - rfc[i]) - (pir[i + ofs] - rfr[i + ofs]));
  const float dz = -(1.0f - ls) * loss_sigmoid(-z) + ls * loss_sigmoid(z);
  const float g = beta * dz / (float)B;
  if (which == 1) d[i] = -g; else d[i] = g;
  if (which == 2) d[B + i] = -g;
}
)CLC";
}  // namespace aic::cl
