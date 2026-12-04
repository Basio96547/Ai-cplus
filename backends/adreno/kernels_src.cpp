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
__kernel void ce_rows(const int B, const int C, __global const float* lg, __global const float* lab, __global float* rowloss) {
  const int b = get_global_id(0); if (b >= B) return;
  __global const float* r = lg + (size_t)b * C;
  float mx = r[0]; for (int c = 1; c < C; ++c) mx = fmax(mx, r[c]);
  float se = 0.0f; for (int c = 0; c < C; ++c) se += exp(r[c] - mx);
  rowloss[b] = log(se) + mx - r[(int)lab[b]];
}
__kernel void ce_grad(const int B, const int C, __global const float* lg, __global const float* lab, __global float* d) {
  const int b = get_global_id(0); if (b >= B) return;
  __global const float* r = lg + (size_t)b * C;
  float mx = r[0]; for (int c = 1; c < C; ++c) mx = fmax(mx, r[c]);
  float se = 0.0f; for (int c = 0; c < C; ++c) se += exp(r[c] - mx);
  const int y = (int)lab[b];
  for (int c = 0; c < C; ++c) d[(size_t)b * C + c] = (exp(r[c] - mx) / se - (c == y ? 1.0f : 0.0f)) / (float)B;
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
