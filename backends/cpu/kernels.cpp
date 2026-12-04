#include "backends/cpu/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace aic::cpu::k {

void gemm(const float* a, const float* b, float* c, int64_t M, int64_t K, int64_t N, bool ta, bool tb) {
  std::memset(c, 0, sizeof(float) * static_cast<size_t>(M * N));
  for (int64_t i = 0; i < M; ++i)
    for (int64_t k = 0; k < K; ++k) {
      const float av = ta ? a[k * M + i] : a[i * K + k];
      for (int64_t j = 0; j < N; ++j) c[i * N + j] += av * (tb ? b[j * K + k] : b[k * N + j]);
    }
}

void add_bias(const float* x, const float* b, float* y, int64_t M, int64_t N) {
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) y[i * N + j] = x[i * N + j] + b[j];
}

void sum_rows(const float* dy, float* out, int64_t M, int64_t N) {
  std::memset(out, 0, sizeof(float) * static_cast<size_t>(N));
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) out[j] += dy[i * N + j];
}

void add(const float* a, const float* b, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = a[i] + b[i]; }
void relu(const float* x, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = std::max(0.0f, x[i]); }
void relu_grad(const float* x, const float* dy, float* dx, int64_t n) { for (int64_t i = 0; i < n; ++i) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f; }
void tanh_fwd(const float* x, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = std::tanh(x[i]); }
void tanh_grad(const float* y, const float* dy, float* dx, int64_t n) { for (int64_t i = 0; i < n; ++i) dx[i] = dy[i] * (1.0f - y[i] * y[i]); }
void copy(const float* x, float* y, int64_t n) { std::memcpy(y, x, sizeof(float) * static_cast<size_t>(n)); }

float softmax_ce(const float* lg, const float* labels, int64_t B, int64_t C) {
  double total = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    const float* r = lg + b * C;
    const float mx = *std::max_element(r, r + C);
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(r[c]) - mx);
    total += std::log(se) + mx - r[static_cast<int64_t>(labels[b])];
  }
  return static_cast<float>(total / static_cast<double>(B));
}

void softmax_ce_grad(const float* lg, const float* labels, float* d, int64_t B, int64_t C) {
  for (int64_t b = 0; b < B; ++b) {
    const float* r = lg + b * C;
    const float mx = *std::max_element(r, r + C);
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(r[c]) - mx);
    for (int64_t c = 0; c < C; ++c) {
      const double p = std::exp(static_cast<double>(r[c]) - mx) / se;
      d[b * C + c] = static_cast<float>((p - (c == static_cast<int64_t>(labels[b]) ? 1.0 : 0.0)) / static_cast<double>(B));
    }
  }
}

float mse(const float* p, const float* t, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) { const double d = static_cast<double>(p[i]) - t[i]; s += d * d; }
  return static_cast<float>(s / static_cast<double>(n));
}
void mse_grad(const float* p, const float* t, float* d, int64_t n) {
  const float c = 2.0f / static_cast<float>(n);
  for (int64_t i = 0; i < n; ++i) d[i] = c * (p[i] - t[i]);
}

// y[n,f,oy,ox] = b[f] + sum_{c,ky,kx} x[n,c,oy+ky-pad,ox+kx-pad] * w[f,c,ky,kx]
void conv2d(const float* x, const float* w, const float* b, float* y, const ConvDims& d) {
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f)
      for (int64_t oy = 0; oy < d.OH; ++oy)
        for (int64_t ox = 0; ox < d.OW; ++ox) {
          float acc = b[f];
          for (int64_t c = 0; c < d.C; ++c)
            for (int64_t ky = 0; ky < d.KH; ++ky) {
              const int64_t iy = oy + ky - d.pad;
              if (iy < 0 || iy >= d.H) continue;
              for (int64_t kx = 0; kx < d.KW; ++kx) {
                const int64_t ix = ox + kx - d.pad;
                if (ix < 0 || ix >= d.W) continue;
                acc += x[((n * d.C + c) * d.H + iy) * d.W + ix] * w[((f * d.C + c) * d.KH + ky) * d.KW + kx];
              }
            }
          y[((n * d.F + f) * d.OH + oy) * d.OW + ox] = acc;
        }
}

void conv2d_gx(const float* w, const float* dy, float* dx, const ConvDims& d) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(d.N * d.C * d.H * d.W));
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f)
      for (int64_t oy = 0; oy < d.OH; ++oy)
        for (int64_t ox = 0; ox < d.OW; ++ox) {
          const float g = dy[((n * d.F + f) * d.OH + oy) * d.OW + ox];
          for (int64_t c = 0; c < d.C; ++c)
            for (int64_t ky = 0; ky < d.KH; ++ky) {
              const int64_t iy = oy + ky - d.pad;
              if (iy < 0 || iy >= d.H) continue;
              for (int64_t kx = 0; kx < d.KW; ++kx) {
                const int64_t ix = ox + kx - d.pad;
                if (ix < 0 || ix >= d.W) continue;
                dx[((n * d.C + c) * d.H + iy) * d.W + ix] += g * w[((f * d.C + c) * d.KH + ky) * d.KW + kx];
              }
            }
        }
}

void conv2d_gw(const float* x, const float* dy, float* dw, const ConvDims& d) {
  std::memset(dw, 0, sizeof(float) * static_cast<size_t>(d.F * d.C * d.KH * d.KW));
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f)
      for (int64_t oy = 0; oy < d.OH; ++oy)
        for (int64_t ox = 0; ox < d.OW; ++ox) {
          const float g = dy[((n * d.F + f) * d.OH + oy) * d.OW + ox];
          for (int64_t c = 0; c < d.C; ++c)
            for (int64_t ky = 0; ky < d.KH; ++ky) {
              const int64_t iy = oy + ky - d.pad;
              if (iy < 0 || iy >= d.H) continue;
              for (int64_t kx = 0; kx < d.KW; ++kx) {
                const int64_t ix = ox + kx - d.pad;
                if (ix < 0 || ix >= d.W) continue;
                dw[((f * d.C + c) * d.KH + ky) * d.KW + kx] += g * x[((n * d.C + c) * d.H + iy) * d.W + ix];
              }
            }
        }
}

void conv2d_gb(const float* dy, float* db, const ConvDims& d) {
  std::memset(db, 0, sizeof(float) * static_cast<size_t>(d.F));
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f)
      for (int64_t i = 0; i < d.OH * d.OW; ++i) db[f] += dy[(n * d.F + f) * d.OH * d.OW + i];
}

void maxpool2(const float* x, float* y, int64_t N, int64_t C, int64_t H, int64_t W) {
  const int64_t OH = H / 2, OW = W / 2;
  for (int64_t nc = 0; nc < N * C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const float* p = x + nc * H * W + 2 * oy * W + 2 * ox;
        y[(nc * OH + oy) * OW + ox] = std::max(std::max(p[0], p[1]), std::max(p[W], p[W + 1]));
      }
}

// Gradient goes to the first maximum in scan order (ties are measure-zero for real data).
void maxpool2_grad(const float* x, const float* dy, float* dx, int64_t N, int64_t C, int64_t H, int64_t W) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(N * C * H * W));
  const int64_t OH = H / 2, OW = W / 2;
  for (int64_t nc = 0; nc < N * C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t base = nc * H * W + 2 * oy * W + 2 * ox;
        const int64_t cand[4] = {base, base + 1, base + W, base + W + 1};
        int64_t best = cand[0];
        for (int i = 1; i < 4; ++i) if (x[cand[i]] > x[best]) best = cand[i];
        dx[best] += dy[(nc * OH + oy) * OW + ox];
      }
}

}  // namespace aic::cpu::k
