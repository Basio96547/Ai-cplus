// OpenCL C kernels for the Adreno backend (fp32). Written to be portable OpenCL 1.2 so they can
// be validated against the CPU kernels on any OpenCL device (PoCL on a PC) before running on Adreno.
namespace aic::cl {
extern const char* const kKernelSource;
const char* const kKernelSource = R"CLC(
// ---- GEMM -------------------------------------------------------------------------------
// Fast path: C[M,N] = At^T * B with At stored [K][M], B stored [K][N]. Each work-item computes an
// 8x4 block (measured 7x faster than a plain tiled kernel on Adreno 830). Needs M%8==0, N%4==0.
__kernel void gemm_blocked(const int M, const int K, const int N, __global const float* At,
                           __global const float* B, __global float* C) {
  const int col = get_global_id(0), row = get_global_id(1);
  float4 c0 = (float4)(0.0f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
  for (int k = 0; k < K; ++k) {
    const float4 b = vload4(col, B + (size_t)k * N);
    const float4 a0 = vload4(row * 2, At + (size_t)k * M);
    const float4 a1 = vload4(row * 2 + 1, At + (size_t)k * M);
    c0 += a0.s0 * b; c1 += a0.s1 * b; c2 += a0.s2 * b; c3 += a0.s3 * b;
    c4 += a1.s0 * b; c5 += a1.s1 * b; c6 += a1.s2 * b; c7 += a1.s3 * b;
  }
  __global float* o = C + (size_t)(8 * row) * N;
  vstore4(c0, col, o); vstore4(c1, col, o + N); vstore4(c2, col, o + 2 * N); vstore4(c3, col, o + 3 * N);
  vstore4(c4, col, o + 4 * N); vstore4(c5, col, o + 5 * N); vstore4(c6, col, o + 6 * N); vstore4(c7, col, o + 7 * N);
}
// Same, with B (a frozen weight) stored as fp16: half the memory and bandwidth, fp32 accumulation.
__kernel void gemm_blocked_h(const int M, const int K, const int N, __global const float* At,
                             __global const half* B, __global float* C) {
  const int col = get_global_id(0), row = get_global_id(1);
  float4 c0 = (float4)(0.0f), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
  for (int k = 0; k < K; ++k) {
    const float4 b = vload_half4(col, B + (size_t)k * N);
    const float4 a0 = vload4(row * 2, At + (size_t)k * M);
    const float4 a1 = vload4(row * 2 + 1, At + (size_t)k * M);
    c0 += a0.s0 * b; c1 += a0.s1 * b; c2 += a0.s2 * b; c3 += a0.s3 * b;
    c4 += a1.s0 * b; c5 += a1.s1 * b; c6 += a1.s2 * b; c7 += a1.s3 * b;
  }
  __global float* o = C + (size_t)(8 * row) * N;
  vstore4(c0, col, o); vstore4(c1, col, o + N); vstore4(c2, col, o + 2 * N); vstore4(c3, col, o + 3 * N);
  vstore4(c4, col, o + 4 * N); vstore4(c5, col, o + 5 * N); vstore4(c6, col, o + 6 * N); vstore4(c7, col, o + 7 * N);
}
// One-row product y[1,N] = x[1,K] W[K,N] with W fp16 (decoding: memory bound). Work-group (16 x 16): 16 column quads x
// 16 interleaved K slices, reduced through local memory. N % 4 == 0.
__kernel void gemv_h(const int K, const int N, __global const float* x, __global const half* W, __global float* y) {
  const int cx = get_global_id(0), lx = get_local_id(0), ly = get_local_id(1);
  const int nq = N / 4;
  float4 acc = (float4)(0.0f);
  if (cx < nq) for (int k = ly; k < K; k += 16) acc += x[k] * vload_half4(cx, W + (size_t)k * N);
  __local float4 part[16][16];
  part[ly][lx] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ly == 0 && cx < nq) {
    float4 t = part[0][lx];
    for (int j = 1; j < 16; ++j) t += part[j][lx];
    vstore4(t, cx, y);
  }
}
// Skinny products (N = LoRA rank, long K): the blocked kernels would launch only M/8 x N/4 threads, so the
// GPU idles at full clock. Here one 64-lane group handles one output row, lanes split K and reduce in local
// memory. Handles any M, both transpose flags; N fixed per kernel (4, 8, 16).
#define SKW 64
#define SKINNY(NAME, NN) \
__kernel void NAME(const int M, const int K, const int N, const int ta, const int tb, \
                   __global const float* A, __global const float* B, __global float* C) { \
  const int m = get_group_id(0); if (m >= M) return; \
  const int l = get_local_id(0); \
  __local float red[NN][SKW]; \
  float acc[NN]; \
  for (int j = 0; j < NN; ++j) acc[j] = 0.0f; \
  for (int k = l; k < K; k += SKW) { \
    const float a = ta ? A[(size_t)k * M + m] : A[(size_t)m * K + k]; \
    if (tb) { for (int j = 0; j < NN; ++j) acc[j] += a * B[(size_t)j * K + k]; } \
    else { for (int j = 0; j < NN; ++j) acc[j] += a * B[(size_t)k * NN + j]; } \
  } \
  for (int j = 0; j < NN; ++j) red[j][l] = acc[j]; \
  barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = SKW / 2; o > 0; o >>= 1) { \
    if (l < o) for (int j = 0; j < NN; ++j) red[j][l] += red[j][l + o]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  if (l < NN) C[(size_t)m * NN + l] = red[l][0]; \
}
SKINNY(gemm_skinny4, 4)
SKINNY(gemm_skinny8, 8)
SKINNY(gemm_skinny16, 16)
// Any shape, any transpose flags: one output per work-item.
__kernel void gemm_generic(const int M, const int K, const int N, const int ta, const int tb,
                           __global const float* A, __global const float* B, __global float* C) {
  const int j = get_global_id(0), i = get_global_id(1);
  if (i >= M || j >= N) return;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += (ta ? A[(size_t)k * M + i] : A[(size_t)i * K + k]) * (tb ? B[(size_t)j * K + k] : B[(size_t)k * N + j]);
  C[(size_t)i * N + j] = acc;
}
// out[c][r] = in[r][c]; in is [R][Cc]
__kernel void transpose(const int R, const int Cc, __global const float* in, __global float* out) {
  const int c = get_global_id(0), r = get_global_id(1);
  if (r < R && c < Cc) out[(size_t)c * R + r] = in[(size_t)r * Cc + c];
}

// ---- elementwise / small ops -------------------------------------------------------------
__kernel void add_bias(const int M, const int N, __global const float* x, __global const float* b, __global float* y) {
  const int i = get_global_id(0); if (i < M * N) y[i] = x[i] + b[i % N];
}
__kernel void sum_rows(const int M, const int N, __global const float* dy, __global float* out) {
  const int j = get_global_id(0); if (j >= N) return;
  float s = 0.0f; for (int i = 0; i < M; ++i) s += dy[(size_t)i * N + j]; out[j] = s;
}
__kernel void add(const int n, __global const float* a, __global const float* b, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = a[i] + b[i]; }
__kernel void copy_buf(const int n, __global const float* x, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = x[i]; }
__kernel void relu(const int n, __global const float* x, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = fmax(0.0f, x[i]); }
__kernel void relu_grad(const int n, __global const float* x, __global const float* dy, __global float* dx) { const int i = get_global_id(0); if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f; }
__kernel void tanh_fwd(const int n, __global const float* x, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = tanh(x[i]); }
__kernel void tanh_grad(const int n, __global const float* y, __global const float* dy, __global float* dx) { const int i = get_global_id(0); if (i < n) dx[i] = dy[i] * (1.0f - y[i] * y[i]); }

// out[0] = scale * sum(in[0..n)); launched with one work-group of 256.
__kernel void reduce_sum_scale(const int n, const float scale, __global const float* in, __global float* out) {
  __local float sh[256];
  const int t = get_local_id(0);
  float acc = 0.0f;
  for (int i = t; i < n; i += 256) acc += in[i];
  sh[t] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 128; s > 0; s >>= 1) { if (t < s) sh[t] += sh[t + s]; barrier(CLK_LOCAL_MEM_FENCE); }
  if (t == 0) out[0] = sh[0] * scale;
}
// Softmax cross-entropy over wide rows (vocab-sized): one 256-lane work-group per row.
#define CEW 256
// Reused reduction arrays: every lane STORES the total it read (red[l] = r) before the barrier that lets the next reduction
// overwrite red. On an Adreno 830 (compiler E031.47) a 256-lane group that only read red[0], hit the barrier and then had lane 0
// write the next sum into red[0] returned a wrong total about once in 500 launches of 4096 groups: the read looks still in flight
// at the barrier. Storing the value makes the load complete first; that variant never failed (dln_w256_consume in
// kernels_diag_src.cpp, tests/test_gpu_determinism.cpp). Lane 0 writes back the bits red[0] already holds. (Skipping lane 0 with
// if (l) is not an option: PoCL 5 then miscomputed the loss kernels.)
inline float ce_max(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = CEW / 2; o > 0; o >>= 1) { if (l < o) red[l] = fmax(red[l], red[l + o]); barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;
}
inline float ce_sum(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = CEW / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
__kernel void ce_rows(const int B, const int C, __global const float* lg, __global const float* lab, __global float* rowloss) {
  const int b = get_group_id(0); if (b >= B) return;
  const int l = get_local_id(0);
  __local float red[CEW];
  __global const float* r = lg + (size_t)b * C;
  float mx = -INFINITY; for (int c = l; c < C; c += CEW) mx = fmax(mx, r[c]);
  mx = ce_max(red, mx);
  float se = 0.0f; for (int c = l; c < C; c += CEW) se += exp(r[c] - mx);
  se = ce_sum(red, se);
  // labels < 0 are ignored (masked prompt tokens); the mean is over the valid rows
  float nv = 0.0f; for (int i = l; i < B; i += CEW) nv += lab[i] >= 0.0f ? 1.0f : 0.0f;
  nv = ce_sum(red, nv);
  if (l == 0) rowloss[b] = lab[b] < 0.0f ? 0.0f : (log(se) + mx - r[(int)lab[b]]) / fmax(nv, 1.0f);
}
__kernel void ce_grad(const int B, const int C, __global const float* lg, __global const float* lab, __global float* d) {
  const int b = get_group_id(0); if (b >= B) return;
  const int l = get_local_id(0);
  __local float red[CEW];
  __global const float* r = lg + (size_t)b * C;
  float mx = -INFINITY; for (int c = l; c < C; c += CEW) mx = fmax(mx, r[c]);
  mx = ce_max(red, mx);
  float se = 0.0f; for (int c = l; c < C; c += CEW) se += exp(r[c] - mx);
  se = ce_sum(red, se);
  float nv = 0.0f; for (int i = l; i < B; i += CEW) nv += lab[i] >= 0.0f ? 1.0f : 0.0f;
  nv = fmax(ce_sum(red, nv), 1.0f);
  const int y = (int)lab[b];
  for (int c = l; c < C; c += CEW) d[(size_t)b * C + c] = y < 0 ? 0.0f : (exp(r[c] - mx) / se - (c == y ? 1.0f : 0.0f)) / nv;
}
__kernel void sqdiff(const int n, __global const float* p, __global const float* t, __global float* out) { const int i = get_global_id(0); if (i < n) { const float d = p[i] - t[i]; out[i] = d * d; } }
__kernel void mse_grad(const int n, __global const float* p, __global const float* t, __global float* d) { const int i = get_global_id(0); if (i < n) d[i] = 2.0f / (float)n * (p[i] - t[i]); }

// ---- conv / pool (NCHW, naive reference-quality kernels; gather form so no atomics are needed) ----
__kernel void conv2d(const int N, const int C, const int H, const int W, const int F, const int KH, const int KW,
                     const int pad, const int OH, const int OW, __global const float* x, __global const float* w,
                     __global const float* b, __global float* y) {
  const int id = get_global_id(0); if (id >= N * F * OH * OW) return;
  const int ox = id % OW, oy = (id / OW) % OH, f = (id / (OW * OH)) % F, n = id / (OW * OH * F);
  float acc = b[f];
  for (int c = 0; c < C; ++c) for (int ky = 0; ky < KH; ++ky) {
    const int iy = oy + ky - pad; if (iy < 0 || iy >= H) continue;
    for (int kx = 0; kx < KW; ++kx) { const int ix = ox + kx - pad; if (ix < 0 || ix >= W) continue;
      acc += x[((n * C + c) * H + iy) * W + ix] * w[((f * C + c) * KH + ky) * KW + kx]; }
  }
  y[id] = acc;
}
__kernel void conv2d_gx(const int N, const int C, const int H, const int W, const int F, const int KH, const int KW,
                        const int pad, const int OH, const int OW, __global const float* w, __global const float* dy, __global float* dx) {
  const int id = get_global_id(0); if (id >= N * C * H * W) return;
  const int ix = id % W, iy = (id / W) % H, c = (id / (W * H)) % C, n = id / (W * H * C);
  float acc = 0.0f;
  for (int f = 0; f < F; ++f) for (int ky = 0; ky < KH; ++ky) {
    const int oy = iy + pad - ky; if (oy < 0 || oy >= OH) continue;
    for (int kx = 0; kx < KW; ++kx) { const int ox = ix + pad - kx; if (ox < 0 || ox >= OW) continue;
      acc += dy[((n * F + f) * OH + oy) * OW + ox] * w[((f * C + c) * KH + ky) * KW + kx]; }
  }
  dx[id] = acc;
}
__kernel void conv2d_gw(const int N, const int C, const int H, const int W, const int F, const int KH, const int KW,
                        const int pad, const int OH, const int OW, __global const float* x, __global const float* dy, __global float* dw) {
  const int id = get_global_id(0); if (id >= F * C * KH * KW) return;
  const int kx = id % KW, ky = (id / KW) % KH, c = (id / (KW * KH)) % C, f = id / (KW * KH * C);
  float acc = 0.0f;
  for (int n = 0; n < N; ++n) for (int oy = 0; oy < OH; ++oy) {
    const int iy = oy + ky - pad; if (iy < 0 || iy >= H) continue;
    for (int ox = 0; ox < OW; ++ox) { const int ix = ox + kx - pad; if (ix < 0 || ix >= W) continue;
      acc += dy[((n * F + f) * OH + oy) * OW + ox] * x[((n * C + c) * H + iy) * W + ix]; }
  }
  dw[id] = acc;
}
__kernel void conv2d_gb(const int N, const int F, const int OHW, __global const float* dy, __global float* db) {
  const int f = get_global_id(0); if (f >= F) return;
  float acc = 0.0f; for (int n = 0; n < N; ++n) for (int i = 0; i < OHW; ++i) acc += dy[((size_t)n * F + f) * OHW + i];
  db[f] = acc;
}
__kernel void maxpool2(const int NC, const int H, const int W, __global const float* x, __global float* y) {
  const int OH = H / 2, OW = W / 2, id = get_global_id(0); if (id >= NC * OH * OW) return;
  const int ox = id % OW, oy = (id / OW) % OH, nc = id / (OW * OH);
  __global const float* p = x + (size_t)nc * H * W + 2 * oy * W + 2 * ox;
  y[id] = fmax(fmax(p[0], p[1]), fmax(p[W], p[W + 1]));
}
// The gradient goes to the first maximum in scan order (same tie rule as the CPU kernel).
__kernel void maxpool2_grad(const int NC, const int H, const int W, __global const float* x, __global const float* dy, __global float* dx) {
  const int id = get_global_id(0); if (id >= NC * H * W) return;
  const int ix = id % W, iy = (id / W) % H, nc = id / (W * H);
  const int OH = H / 2, OW = W / 2, oy = iy / 2, ox = ix / 2;
  __global const float* p = x + (size_t)nc * H * W + 2 * oy * W + 2 * ox;
  int best = 0; float bv = p[0];
  if (p[1] > bv) { bv = p[1]; best = 1; }
  if (p[W] > bv) { bv = p[W]; best = 2; }
  if (p[W + 1] > bv) { best = 3; }
  const int chosen = best == 0 ? 0 : best == 1 ? 1 : best == 2 ? W : W + 1;
  const int here = (iy - 2 * oy) * W + (ix - 2 * ox);
  dx[id] = (here == chosen) ? dy[((size_t)nc * OH + oy) * OW + ox] : 0.0f;
}

// ---- GEMM for C = A * B^T (A [M][K], B [N][K], K,M,N multiples of 4): 4x4 outputs per work-item ----
// Both operands are read along K with float4 loads, so the weight matrices stored in the Hugging Face
// [out][in] layout (and the tied embedding) are used directly, with no transposed copy.
__kernel void gemm_nt(const int M, const int K, const int N, __global const float* A, __global const float* B, __global float* C) {
  const int col = get_global_id(0), row = get_global_id(1);
  const int k4 = K / 4;
  float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
  float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
  __global const float4* a0 = (__global const float4*)(A + (size_t)(4 * row + 0) * K);
  __global const float4* a1 = (__global const float4*)(A + (size_t)(4 * row + 1) * K);
  __global const float4* a2 = (__global const float4*)(A + (size_t)(4 * row + 2) * K);
  __global const float4* a3 = (__global const float4*)(A + (size_t)(4 * row + 3) * K);
  __global const float4* b0 = (__global const float4*)(B + (size_t)(4 * col + 0) * K);
  __global const float4* b1 = (__global const float4*)(B + (size_t)(4 * col + 1) * K);
  __global const float4* b2 = (__global const float4*)(B + (size_t)(4 * col + 2) * K);
  __global const float4* b3 = (__global const float4*)(B + (size_t)(4 * col + 3) * K);
  for (int k = 0; k < k4; ++k) {
    const float4 x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
    const float4 y0 = b0[k], y1 = b1[k], y2 = b2[k], y3 = b3[k];
    c00 += dot(x0, y0); c01 += dot(x0, y1); c02 += dot(x0, y2); c03 += dot(x0, y3);
    c10 += dot(x1, y0); c11 += dot(x1, y1); c12 += dot(x1, y2); c13 += dot(x1, y3);
    c20 += dot(x2, y0); c21 += dot(x2, y1); c22 += dot(x2, y2); c23 += dot(x2, y3);
    c30 += dot(x3, y0); c31 += dot(x3, y1); c32 += dot(x3, y2); c33 += dot(x3, y3);
  }
  __global float* o = C + (size_t)(4 * row) * N;
  vstore4((float4)(c00, c01, c02, c03), col, o);
  vstore4((float4)(c10, c11, c12, c13), col, o + N);
  vstore4((float4)(c20, c21, c22, c23), col, o + 2 * N);
  vstore4((float4)(c30, c31, c32, c33), col, o + 3 * N);
}

// ---- transformer ops -----------------------------------------------------------------------
__kernel void mul(const int n, __global const float* a, __global const float* b, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = a[i] * b[i]; }
__kernel void scale_k(const int n, __global const float* x, const float s, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = x[i] * s; }
__kernel void silu(const int n, __global const float* x, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = x[i] / (1.0f + exp(-x[i])); }
__kernel void silu_grad(const int n, __global const float* x, __global const float* dy, __global float* dx) {
  const int i = get_global_id(0); if (i >= n) return;
  const float s = 1.0f / (1.0f + exp(-x[i])); dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s));
}
inline float row_inv_rms(__global const float* x, const int H, const float eps) {
  float ss = 0.0f; for (int j = 0; j < H; ++j) ss += x[j] * x[j];
  return rsqrt(ss / (float)H + eps);
}
__kernel void rmsnorm(const int R, const int H, const float eps, __global const float* x, __global const float* w, __global float* y) {
  const int r = get_global_id(0); if (r >= R) return;
  const float rs = row_inv_rms(x + (size_t)r * H, H, eps);
  for (int j = 0; j < H; ++j) y[(size_t)r * H + j] = x[(size_t)r * H + j] * rs * w[j];
}
__kernel void rmsnorm_gx(const int R, const int H, const float eps, __global const float* x, __global const float* w,
                         __global const float* dy, __global float* dx) {
  const int r = get_global_id(0); if (r >= R) return;
  __global const float* xr = x + (size_t)r * H;
  const float rs = row_inv_rms(xr, H, eps);
  float dot_ = 0.0f; for (int j = 0; j < H; ++j) dot_ += dy[(size_t)r * H + j] * w[j] * (xr[j] * rs);
  const float m = dot_ / (float)H;
  for (int j = 0; j < H; ++j) dx[(size_t)r * H + j] = rs * (dy[(size_t)r * H + j] * w[j] - xr[j] * rs * m);
}
__kernel void rms_rs(const int R, const int H, const float eps, __global const float* x, __global float* rs) {
  const int r = get_global_id(0); if (r < R) rs[r] = row_inv_rms(x + (size_t)r * H, H, eps);
}
__kernel void rmsnorm_gw(const int R, const int H, __global const float* x, __global const float* dy, __global const float* rs, __global float* dw) {
  const int j = get_global_id(0); if (j >= H) return;
  float acc = 0.0f; for (int r = 0; r < R; ++r) acc += dy[(size_t)r * H + j] * x[(size_t)r * H + j] * rs[r];
  dw[j] = acc;
}
// Inverse frequency of pair i, with the optional HF rope_scaling (same formulas as core/rope.h: kind 1 = linear, 2 = llama3).
inline float rope_freq(const int i, const int D, const float theta, const int kind, const float fac, const float lo_wl, const float hi_wl) {
  const float f = pow(theta, -2.0f * (float)i / (float)D);
  if (kind == 1) return f / fac;
  if (kind != 2) return f;
  const float wl = 6.28318530717958647692f / f;
  if (wl < hi_wl) return f;
  if (wl > lo_wl) return f / fac;
  const float smooth = (1.0f / wl - 1.0f / lo_wl) / (1.0f / hi_wl - 1.0f / lo_wl);
  return (1.0f - smooth) * f / fac + smooth * f;
}
__kernel void rope(const int R, const int T, const int nh, const int D, const int inverse, const float theta,
                   const int kind, const float fac, const float lo_wl, const float hi_wl,
                   __global const float* x, __global float* y) {
  const int half_ = D / 2, id = get_global_id(0); if (id >= R * nh * half_) return;
  const int i = id % half_, h = (id / half_) % nh, r = id / (half_ * nh);
  const float ang = (float)(r % T) * rope_freq(i, D, theta, kind, fac, lo_wl, hi_wl);
  const float c = cos(ang), s = inverse ? -sin(ang) : sin(ang);
  const size_t base = (size_t)r * nh * D + (size_t)h * D;
  const float x1 = x[base + i], x2 = x[base + i + half_];
  y[base + i] = x1 * c - x2 * s;
  y[base + i + half_] = x2 * c + x1 * s;
}
// ---- gradient accumulation / clipping ----
__kernel void grad_acc(const int n, const float w, const int first, __global const float* g, __global float* acc) {
  const int i = get_global_id(0); if (i >= n) return;
  acc[i] = (first ? 0.0f : acc[i]) + w * g[i];
}
__kernel void sumsq_k(const int n, __global const float* x, __global float* out, const int slot) {  // one 256-lane group
  const int l = get_local_id(0);
  float s = 0.0f; for (int i = l; i < n; i += 256) s += x[i] * x[i];
  __local float red[256]; red[l] = s; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  if (l == 0) out[slot] = red[0];
}
// ---- KV-cache decoding (one token per run) ----
__kernel void rope_pos(const int R, const int nh, const int D, const float theta, const int kind, const float fac, const float lo_wl,
                       const float hi_wl, __global const float* pos, __global const float* x, __global float* y) {
  const int half_ = D / 2, id = get_global_id(0); if (id >= R * nh * half_) return;
  const int i = id % half_, h = (id / half_) % nh, r = id / (half_ * nh);
  const float ang = ((float)((int)pos[0]) + (float)r) * rope_freq(i, D, theta, kind, fac, lo_wl, hi_wl);
  const float c = cos(ang), s = sin(ang);
  const size_t base = (size_t)r * nh * D + (size_t)h * D;
  const float x1 = x[base + i], x2 = x[base + i + half_];
  y[base + i] = x1 * c - x2 * s;
  y[base + i + half_] = x2 * c + x1 * s;
}
__kernel void kv_write(const int kvd, __global const float* k, __global const float* v, __global const float* pos,
                       __global float* kc, __global float* vc, __global float* dummy) {
  const int i = get_global_id(0);
  const size_t row = (size_t)((int)pos[0]);
  if (i < kvd) { kc[row * kvd + i] = k[i]; vc[row * kvd + i] = v[i]; }
  if (i == 0) dummy[0] = 0.0f;
}
__kernel void embedding(const int R, const int H, __global const float* table, __global const float* ids, __global float* y) {
  const int id = get_global_id(0); if (id >= R * H) return;
  y[id] = table[(size_t)(int)ids[id / H] * H + id % H];
}

// ---- attention (causal, grouped-query). Row r = b*T + t; one work-item per (row, head) unless noted. ----
#define MAXD 128
#define WG 64      // attention kernels: one work-group of WG lanes per (row, head) or (key row, kv head)
#define MAXT 1024  // longest sequence the forward/dq kernels keep their score row for (local memory)
inline float wg_max(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = WG / 2; o > 0; o >>= 1) { if (l < o) red[l] = fmax(red[l], red[l + o]); barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
inline float wg_sum(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = WG / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
// Shared by attn_fwd / attn_lse: softmax statistics of one (row, head). Leaves exp(score - max) in p[0..t].
inline void att_probs(const int id, const int R, const int T, const int H, const int KV, const int D, __global const float* q,
                      __global const float* k, __local float* qs, __local float* p, __local float* red, float* mx_out, float* se_out) {
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, t = r % T, b0 = r - t, kv = h / (H / KV);
  const float sc = rsqrt((float)D);
  for (int d = l; d < D; d += WG) qs[d] = q[(size_t)r * H * D + (size_t)h * D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int s = l; s <= t; s += WG) {
    __global const float* kk = k + (size_t)(b0 + s) * KV * D + (size_t)kv * D;
    float a = 0.0f; for (int d = 0; d < D; ++d) a += qs[d] * kk[d];
    a *= sc; p[s] = a; mx = fmax(mx, a);
  }
  mx = wg_max(red, mx);
  float se = 0.0f;
  for (int s = l; s <= t; s += WG) { const float e = exp(p[s] - mx); p[s] = e; se += e; }
  se = wg_sum(red, se);
  *mx_out = mx; *se_out = se;
}
__kernel void attn_lse(const int R, const int T, const int H, const int KV, const int D, __global const float* q, __global const float* k, __global float* lse) {
  const int id = get_group_id(0); if (id >= R * H) return;
  __local float qs[MAXD]; __local float p[MAXT]; __local float red[WG];
  float mx, se;
  att_probs(id, R, T, H, KV, D, q, k, qs, p, red, &mx, &se);
  if (get_local_id(0) == 0) lse[id] = mx + log(se);
}
__kernel void attn_fwd(const int R, const int T, const int H, const int KV, const int D, __global const float* q,
                       __global const float* k, __global const float* v, __global float* o) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, t = r % T, b0 = r - t, kv = h / (H / KV);
  __local float qs[MAXD]; __local float p[MAXT]; __local float red[WG];
  float mx, se;
  att_probs(id, R, T, H, KV, D, q, k, qs, p, red, &mx, &se);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s <= t; ++s) {
    __global const float* vv = v + (size_t)(b0 + s) * KV * D + (size_t)kv * D;
    const float ps = p[s];
    if (l < D) a0 += ps * vv[l];
    if (l + WG < D) a1 += ps * vv[l + WG];
  }
  const size_t ob = (size_t)r * H * D + (size_t)h * D;
  if (l < D) o[ob + l] = a0 / se;
  if (l + WG < D) o[ob + l + WG] = a1 / se;
}
// Decoding: the single query row at position pos[0] attends to cache rows 0..pos[0]. One group per head.
__kernel void attn_dec(const int H, const int KV, const int D, __global const float* q, __global const float* kc,
                       __global const float* vc, __global const float* pos, __global float* o) {
  const int h = get_group_id(0); if (h >= H) return;
  const int l = get_local_id(0);
  const int t = (int)pos[0], kv = h / (H / KV);
  __local float qs[MAXD]; __local float p[MAXT]; __local float red[WG];
  const float sc = rsqrt((float)D);
  for (int d = l; d < D; d += WG) qs[d] = q[(size_t)h * D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY;
  for (int s = l; s <= t; s += WG) {
    __global const float* kk = kc + (size_t)s * KV * D + (size_t)kv * D;
    float a = 0.0f; for (int d = 0; d < D; ++d) a += qs[d] * kk[d];
    a *= sc; p[s] = a; mx = fmax(mx, a);
  }
  mx = wg_max(red, mx);
  float se = 0.0f;
  for (int s = l; s <= t; s += WG) { const float e = exp(p[s] - mx); p[s] = e; se += e; }
  se = wg_sum(red, se);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s <= t; ++s) {
    __global const float* vv = vc + (size_t)s * KV * D + (size_t)kv * D;
    const float ps = p[s];
    if (l < D) a0 += ps * vv[l];
    if (l + WG < D) a1 += ps * vv[l + WG];
  }
  if (l < D) o[(size_t)h * D + l] = a0 / se;
  if (l + WG < D) o[(size_t)h * D + l + WG] = a1 / se;
}
__kernel void attn_rowdot(const int R, const int H, const int D, __global const float* dO, __global const float* O, __global float* out) {
  const int id = get_global_id(0); if (id >= R * H) return;
  const size_t o = (size_t)(id / H) * H * D + (size_t)(id % H) * D;
  float s = 0.0f; for (int d = 0; d < D; ++d) s += dO[o + d] * O[o + d];
  out[id] = s;
}
__kernel void attn_gq(const int R, const int T, const int H, const int KV, const int D, __global const float* q, __global const float* k,
                      __global const float* v, __global const float* lse, __global const float* dO, __global const float* rd, __global float* dq) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, t = r % T, b0 = r - t, kv = h / (H / KV);
  const float sc = rsqrt((float)D);
  const size_t o = (size_t)r * H * D + (size_t)h * D;
  __local float qs[MAXD]; __local float dos[MAXD]; __local float ds[MAXT];
  for (int d = l; d < D; d += WG) { qs[d] = q[o + d]; dos[d] = dO[o + d]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float lv = lse[id], rv = rd[id];
  for (int s = l; s <= t; s += WG) {
    __global const float* kk = k + (size_t)(b0 + s) * KV * D + (size_t)kv * D;
    __global const float* vv = v + (size_t)(b0 + s) * KV * D + (size_t)kv * D;
    float a = 0.0f, dp = 0.0f;
    for (int d = 0; d < D; ++d) { a += qs[d] * kk[d]; dp += dos[d] * vv[d]; }
    ds[s] = exp(a * sc - lv) * (dp - rv) * sc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s <= t; ++s) {
    __global const float* kk = k + (size_t)(b0 + s) * KV * D + (size_t)kv * D;
    const float w = ds[s];
    if (l < D) a0 += w * kk[l];
    if (l + WG < D) a1 += w * kk[l + WG];
  }
  if (l < D) dq[o + l] = a0;
  if (l + WG < D) dq[o + l + WG] = a1;
}
// dk / dv: one work-group per (key row, kv head); lanes take chunks of WG (query, head-in-group) pairs
// (no atomics), then every lane accumulates its own output dimension over the chunk.
__kernel void attn_gk(const int R, const int T, const int H, const int KV, const int D, __global const float* q, __global const float* k,
                      __global const float* v, __global const float* lse, __global const float* dO, __global const float* rd, __global float* dk) {
  const int id = get_group_id(0); if (id >= R * KV) return;
  const int l = get_local_id(0);
  const int srow = id / KV, kv = id % KV, s = srow % T, b0 = srow - s, G = H / KV;
  const float sc = rsqrt((float)D);
  __local float ks[MAXD]; __local float vs[MAXD]; __local float dsl[WG];
  for (int d = l; d < D; d += WG) { ks[d] = k[(size_t)srow * KV * D + (size_t)kv * D + d]; vs[d] = v[(size_t)srow * KV * D + (size_t)kv * D + d]; }
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  const int npairs = (T - s) * G;
  for (int base = 0; base < npairs; base += WG) {
    const int i = base + l;
    float w = 0.0f;
    if (i < npairs) {
      const int h = kv * G + i % G, r = b0 + s + i / G;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      float a = 0.0f, dp = 0.0f;
      for (int d = 0; d < D; ++d) { a += q[o + d] * ks[d]; dp += dO[o + d] * vs[d]; }
      w = exp(a * sc - lse[r * H + h]) * (dp - rd[r * H + h]) * sc;
    }
    dsl[l] = w;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int cnt = min(WG, npairs - base);
    for (int j = 0; j < cnt; ++j) {
      const int ii = base + j, h = kv * G + ii % G, r = b0 + s + ii / G;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      if (l < D) a0 += dsl[j] * q[o + l];
      if (l + WG < D) a1 += dsl[j] * q[o + l + WG];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const size_t ob = (size_t)srow * KV * D + (size_t)kv * D;
  if (l < D) dk[ob + l] = a0;
  if (l + WG < D) dk[ob + l + WG] = a1;
}
__kernel void attn_gv(const int R, const int T, const int H, const int KV, const int D, __global const float* q, __global const float* k,
                      __global const float* lse, __global const float* dO, __global float* dv) {
  const int id = get_group_id(0); if (id >= R * KV) return;
  const int l = get_local_id(0);
  const int srow = id / KV, kv = id % KV, s = srow % T, b0 = srow - s, G = H / KV;
  const float sc = rsqrt((float)D);
  __local float ks[MAXD]; __local float pl[WG];
  for (int d = l; d < D; d += WG) ks[d] = k[(size_t)srow * KV * D + (size_t)kv * D + d];
  barrier(CLK_LOCAL_MEM_FENCE);
  float a0 = 0.0f, a1 = 0.0f;
  const int npairs = (T - s) * G;
  for (int base = 0; base < npairs; base += WG) {
    const int i = base + l;
    float w = 0.0f;
    if (i < npairs) {
      const int h = kv * G + i % G, r = b0 + s + i / G;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      float a = 0.0f;
      for (int d = 0; d < D; ++d) a += q[o + d] * ks[d];
      w = exp(a * sc - lse[r * H + h]);
    }
    pl[l] = w;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int cnt = min(WG, npairs - base);
    for (int j = 0; j < cnt; ++j) {
      const int ii = base + j, h = kv * G + ii % G, r = b0 + s + ii / G;
      const size_t o = (size_t)r * H * D + (size_t)h * D;
      if (l < D) a0 += pl[j] * dO[o + l];
      if (l + WG < D) a1 += pl[j] * dO[o + l + WG];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const size_t ob = (size_t)srow * KV * D + (size_t)kv * D;
  if (l < D) dv[ob + l] = a0;
  if (l + WG < D) dv[ob + l + WG] = a1;
}

// ---- encoder ops (BERT / XLM-R), forward only ------------------------------------------------------
// LayerNorm: one LNW-lane work-group per row (any H: lanes stride over the row, partial sums meet in local memory).
// Mean first, then the centred sums. The second pass also sums the residual d = x - mean: its total / H is how far the
// float mean is from the true one (rounding in the long first sum), and removing it keeps nearly constant rows
// (BERT's eps is 1e-12) from turning that rounding into an offset amplified by 1/sqrt(eps). Not the E[x^2]-E[x]^2 shortcut:
// sum(d^2)/H - c^2 only subtracts a term that is tiny next to the variance.
//
// Local memory: every ln_sum2 call gets its OWN array and no array is written again after its total was read. On an Adreno 830
// (compiler E031.47) a 256-lane group that reused one array (total read by every lane, barrier, next sum written into the same
// array) returned a wrong row about once in 500 launches of 4096 rows, although the barrier makes that reuse legal OpenCL;
// with one array per sum, 128 lanes or fewer, it never did (tests/test_gpu_determinism.cpp, kernels_diag_src.cpp). Hence no
// trailing barrier: nothing that follows writes the array.
#define LNW 256
inline float2 ln_sum2(__local float2* red, float2 v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = LNW / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  return red[0];
}
__kernel void layernorm(const int R, const int H, const float eps, __global const float* x, __global const float* gamma,
                        __global const float* beta, __global float* y) {
  const int r = get_group_id(0); if (r >= R) return;
  const int l = get_local_id(0);
  __local float2 red_m[LNW], red_v[LNW];  // one array per sum (see ln_sum2)
  __global const float* xr = x + (size_t)r * H;
  float s = 0.0f; for (int j = l; j < H; j += LNW) s += xr[j];
  const float mean = ln_sum2(red_m, (float2)(s, 0.0f)).x / (float)H;
  float sd = 0.0f, sq = 0.0f;
  for (int j = l; j < H; j += LNW) { const float d = xr[j] - mean; sd += d; sq += d * d; }
  const float2 t = ln_sum2(red_v, (float2)(sd, sq));
  const float c = t.x / (float)H;
  const float rs = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps);
  for (int j = l; j < H; j += LNW) y[(size_t)r * H + j] = ((xr[j] - mean) - c) * rs * gamma[j] + beta[j];
}
// Exact GELU, 0.5*x*(1+erf(x/sqrt 2)) written as 0.5*x*erfc(-x/sqrt 2): same value, but the negative tail keeps its
// relative precision instead of cancelling in 1+erf. The fp32 argument -x/sqrt 2 carries a 6e-8 relative error that erfc
// amplifies by 2*z^2 (1e-5 at x = -14); that only matters where gelu(x) < 1e-35. e == 0 (x below ~-14 in fp32) also
// keeps x = -inf at its limit 0.
__kernel void gelu(const int n, __global const float* x, __global float* y) {
  const int i = get_global_id(0); if (i >= n) return;
  const float v = x[i], e = erfc(-v * 0.70710678118654752f);
  y[i] = e == 0.0f ? 0.0f : 0.5f * v * e;
}
// Bidirectional self-attention with a key padding mask, one WG-lane group per (query row, head). Row r = b*T + t; keys
// s >= lens[b] are masked. Padded query rows attend to the valid keys too (finite output); lens[b] == 0 gives zeros.
// Same rounding/clamping of the float count as the CPU kernel. Local memory: D <= MAXD and T <= MAXT scores (< 5 KB).
__kernel void attn_bidir(const int R, const int T, const int H, const int D, __global const float* q, __global const float* k,
                         __global const float* v, __global const float* lens, __global float* o) {
  const int id = get_group_id(0); if (id >= R * H) return;
  const int l = get_local_id(0);
  const int r = id / H, h = id % H, b = r / T;
  const float lf = lens[b];
  const int nv = lf > 0.0f ? (int)fmin(lf + 0.5f, (float)T) : 0;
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
  for (int s = l; s < nv; s += WG) { const float e = exp(p[s] - mx); p[s] = e; se += e; }
  se = wg_sum(red, se);
  float a0 = 0.0f, a1 = 0.0f;
  for (int s = 0; s < nv; ++s) {
    __global const float* vv = v + (size_t)(b * T + s) * H * D + (size_t)h * D;
    const float ps = p[s];
    if (l < D) a0 += ps * vv[l];
    if (l + WG < D) a1 += ps * vv[l + WG];
  }
  // nv == 0: no key was visited, so a0 = a1 = 0 and se = 0; the output is zeros, not 0/0. No early return above: every lane
  // must reach every barrier (a return that depends on lens[] ahead of them is what OpenCL runtimes cannot always compile)
  if (l < D) o[ob + l] = nv > 0 ? a0 / se : 0.0f;
  if (l + WG < D) o[ob + l + WG] = nv > 0 ? a1 / se : 0.0f;
}

// ---- optimizers (same math as train/optimizer.cpp) ----------------------------------------------
__kernel void sgd_update(const int n, __global float* w, __global const float* g, __global float* v,
                         const float lr, const float mom, const float wd) {
  const int i = get_global_id(0); if (i >= n) return;
  v[i] = mom * v[i] + (g[i] + wd * w[i]);
  w[i] -= lr * v[i];
}
__kernel void adamw_update(const int n, __global float* w, __global const float* g, __global float* m, __global float* v,
                           const float lr, const float b1, const float b2, const float eps, const float wd,
                           const float bc1, const float bc2) {
  const int i = get_global_id(0); if (i >= n) return;
  m[i] = b1 * m[i] + (1.0f - b1) * g[i];
  v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
  w[i] -= lr * (m[i] / bc1 / (sqrt(v[i] / bc2) + eps) + wd * w[i]);
}
)CLC";
}  // namespace aic::cl
