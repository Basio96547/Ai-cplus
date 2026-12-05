#include "backends/cpu/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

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
  int64_t valid = 0;
  for (int64_t b = 0; b < B; ++b) {
    if (labels[b] < 0) continue;  // ignored (masked) row
    ++valid;
    const float* r = lg + b * C;
    const float mx = *std::max_element(r, r + C);
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(r[c]) - mx);
    total += std::log(se) + mx - r[static_cast<int64_t>(labels[b])];
  }
  return static_cast<float>(total / static_cast<double>(std::max<int64_t>(valid, 1)));
}

void softmax_ce_grad(const float* lg, const float* labels, float* d, int64_t B, int64_t C) {
  int64_t valid = 0;
  for (int64_t b = 0; b < B; ++b) valid += labels[b] >= 0;
  const double nv = static_cast<double>(std::max<int64_t>(valid, 1));
  for (int64_t b = 0; b < B; ++b) {
    if (labels[b] < 0) { for (int64_t c = 0; c < C; ++c) d[b * C + c] = 0.0f; continue; }
    const float* r = lg + b * C;
    const float mx = *std::max_element(r, r + C);
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(r[c]) - mx);
    for (int64_t c = 0; c < C; ++c) {
      const double p = std::exp(static_cast<double>(r[c]) - mx) / se;
      d[b * C + c] = static_cast<float>((p - (c == static_cast<int64_t>(labels[b]) ? 1.0 : 0.0)) / nv);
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


// ---- transformer ops ------------------------------------------------------------------------
void mul(const float* a, const float* b, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = a[i] * b[i]; }
void scale(const float* x, float s, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = x[i] * s; }
void silu(const float* x, float* y, int64_t n) { for (int64_t i = 0; i < n; ++i) y[i] = x[i] / (1.0f + std::exp(-x[i])); }
void silu_grad(const float* x, const float* dy, float* dx, int64_t n) {
  for (int64_t i = 0; i < n; ++i) { const float s = 1.0f / (1.0f + std::exp(-x[i])); dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s)); }
}

static inline float inv_rms(const float* x, int64_t H, float eps) {
  double ss = 0.0;
  for (int64_t j = 0; j < H; ++j) ss += static_cast<double>(x[j]) * x[j];
  return static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(H) + eps));
}

// y = x * rsqrt(mean(x^2) + eps) * w
void rmsnorm(const float* x, const float* w, float* y, int64_t R, int64_t H, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float rs = inv_rms(x + r * H, H, eps);
    for (int64_t j = 0; j < H; ++j) y[r * H + j] = x[r * H + j] * rs * w[j];
  }
}
// dx = r * (dxhat - xhat * mean(dxhat * xhat)),  dxhat = dy * w
void rmsnorm_gx(const float* x, const float* w, const float* dy, float* dx, int64_t R, int64_t H, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float* xr = x + r * H; const float rs = inv_rms(xr, H, eps);
    double dot = 0.0;
    for (int64_t j = 0; j < H; ++j) dot += static_cast<double>(dy[r * H + j]) * w[j] * (xr[j] * rs);
    const float m = static_cast<float>(dot / static_cast<double>(H));
    for (int64_t j = 0; j < H; ++j) dx[r * H + j] = rs * (dy[r * H + j] * w[j] - xr[j] * rs * m);
  }
}
void rmsnorm_gw(const float* x, const float* dy, float* dw, int64_t R, int64_t H, float eps) {
  std::memset(dw, 0, sizeof(float) * static_cast<size_t>(H));
  for (int64_t r = 0; r < R; ++r) {
    const float rs = inv_rms(x + r * H, H, eps);
    for (int64_t j = 0; j < H; ++j) dw[j] += dy[r * H + j] * x[r * H + j] * rs;
  }
}

// ---- encoder ops (BERT / XLM-R) -------------------------------------------------------------------
// Row statistics in double: BERT's eps is 1e-12, so a nearly constant row has var ~ eps and float accumulation (or the
// E[x^2]-E[x]^2 shortcut) would leave only rounding noise. Mean first, then the centred sum of squares; population variance.
void layernorm(const float* x, const float* gamma, const float* beta, float* y, int64_t R, int64_t H, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float* xr = x + r * H;
    double sum = 0.0;
    for (int64_t j = 0; j < H; ++j) sum += xr[j];
    const double mean = sum / static_cast<double>(H);
    double ss = 0.0;
    for (int64_t j = 0; j < H; ++j) { const double d = xr[j] - mean; ss += d * d; }
    const double rs = 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps));
    for (int64_t j = 0; j < H; ++j) y[r * H + j] = static_cast<float>((xr[j] - mean) * rs * gamma[j] + beta[j]);
  }
}

// 0.5*x*(1+erf(x/sqrt 2)), written as 0.5*x*erfc(-x/sqrt 2): the same number, but the negative tail keeps its relative
// precision instead of cancelling in 1+erf (in double, 1+erf is already exactly 0 below x = -8.4). erfc underflows for x < ~-38.
void gelu(const float* x, float* y, int64_t n) {
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  for (int64_t i = 0; i < n; ++i) {
    const double v = x[i], e = std::erfc(-v * kInvSqrt2);
    y[i] = static_cast<float>(e == 0.0 ? 0.0 : 0.5 * v * e);  // e == 0 also keeps x = -inf at its limit 0 instead of NaN
  }
}

// Number of valid keys of a sequence: the float count rounded, clamped to 0..T (NaN counts as 0). The OpenCL kernel
// uses the same rule so padded batches behave identically on both backends.
static inline int valid_keys(float len, int T) {
  if (!(len > 0.0f)) return 0;
  return len >= static_cast<float>(T) ? T : static_cast<int>(len + 0.5f);
}
// Self-attention without a causal mask. Row r = b*T + t; head h uses columns h*D..h*D+D-1 of q/k/v. Keys s >= lens[b]
// are padding and get no weight; a padded query row still attends to the valid keys (so it stays finite), and a
// sequence with no valid key yields zeros. Score/softmax/value sums in double.
void attn_bidir(const float* q, const float* k, const float* v, const float* lens, float* o, const BidirDims& a) {
  const int64_t stride = static_cast<int64_t>(a.H) * a.D;
  const double sc = 1.0 / std::sqrt(static_cast<double>(a.D));
  std::vector<double> p(static_cast<size_t>(a.T)), acc(static_cast<size_t>(a.D));
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b = r / a.T;
    const int nv = valid_keys(lens[b], a.T);
    for (int h = 0; h < a.H; ++h) {
      const float* qq = q + r * stride + h * a.D;
      float* out = o + r * stride + h * a.D;
      if (nv == 0) { for (int d = 0; d < a.D; ++d) out[d] = 0.0f; continue; }
      double mx = -INFINITY;
      for (int s = 0; s < nv; ++s) {
        const float* kk = k + (b * a.T + s) * stride + h * a.D;
        double dot = 0.0;
        for (int d = 0; d < a.D; ++d) dot += static_cast<double>(qq[d]) * kk[d];
        p[static_cast<size_t>(s)] = dot * sc;
        mx = std::max(mx, p[static_cast<size_t>(s)]);
      }
      double z = 0.0;
      for (int s = 0; s < nv; ++s) { p[static_cast<size_t>(s)] = std::exp(p[static_cast<size_t>(s)] - mx); z += p[static_cast<size_t>(s)]; }
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int s = 0; s < nv; ++s) {
        const float* vv = v + (b * a.T + s) * stride + h * a.D;
        for (int d = 0; d < a.D; ++d) acc[static_cast<size_t>(d)] += p[static_cast<size_t>(s)] * vv[d];
      }
      for (int d = 0; d < a.D; ++d) out[d] = static_cast<float>(acc[static_cast<size_t>(d)] / z);
    }
  }
}

// Rotate-half RoPE (Llama/HF layout): pairs (i, i + D/2), angle = pos * inv_freq(i) (core/rope.h, with optional HF rope_scaling);
// row position = row % T.
void rope(const float* x, float* y, int64_t R, int T, int nh, int D, float theta, bool inverse, const RopeScaling& sc) {
  const int half = D / 2;
  std::vector<float> invf(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) invf[static_cast<size_t>(i)] = rope_inv_freq(i, D, theta, sc);
  for (int64_t r = 0; r < R; ++r) {
    const int pos = static_cast<int>(r % T);
    for (int h = 0; h < nh; ++h)
      for (int i = 0; i < half; ++i) {
        const float ang = static_cast<float>(pos) * invf[static_cast<size_t>(i)];
        const float c = std::cos(ang), s = inverse ? -std::sin(ang) : std::sin(ang);
        const float* p = x + r * nh * D + h * D; float* o = y + r * nh * D + h * D;
        const float x1 = p[i], x2 = p[i + half];
        o[i] = x1 * c - x2 * s;
        o[i + half] = x2 * c + x1 * s;
      }
  }
}

static inline float att_score(const float* q, const float* k, int D, float sc);
void rope_pos(const float* x, const float* pos, float* y, int64_t R, int nh, int D, float theta, const RopeScaling& sc) {
  const int half = D / 2, p0 = static_cast<int>(pos[0]);
  std::vector<float> invf(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) invf[static_cast<size_t>(i)] = rope_inv_freq(i, D, theta, sc);
  for (int64_t r = 0; r < R; ++r)
    for (int h = 0; h < nh; ++h)
      for (int i = 0; i < half; ++i) {
        const float ang = static_cast<float>(p0 + r) * invf[static_cast<size_t>(i)];
        const float c = std::cos(ang), s = std::sin(ang);
        const float* p = x + r * nh * D + h * D; float* o = y + r * nh * D + h * D;
        const float x1 = p[i], x2 = p[i + half];
        o[i] = x1 * c - x2 * s;
        o[i + half] = x2 * c + x1 * s;
      }
}
void kv_write(const float* k, const float* v, const float* pos, float* kc, float* vc, int64_t kvd) {
  const int64_t row = static_cast<int64_t>(pos[0]);
  std::memcpy(kc + row * kvd, k, sizeof(float) * static_cast<size_t>(kvd));
  std::memcpy(vc + row * kvd, v, sizeof(float) * static_cast<size_t>(kvd));
}
void attn_decode(const float* q, const float* kc, const float* vc, const float* pos, float* o, int H, int KV, int D) {
  const int t = static_cast<int>(pos[0]), g = H / KV; const float sc = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<float> p(static_cast<size_t>(t) + 1);
  for (int h = 0; h < H; ++h) {
    const float* qq = q + h * D; const int kv = h / g;
    float mx = -INFINITY;
    for (int s = 0; s <= t; ++s) { p[static_cast<size_t>(s)] = att_score(qq, kc + static_cast<int64_t>(s) * KV * D + kv * D, D, sc); mx = std::max(mx, p[static_cast<size_t>(s)]); }
    float z = 0.0f;
    for (int s = 0; s <= t; ++s) { p[static_cast<size_t>(s)] = std::exp(p[static_cast<size_t>(s)] - mx); z += p[static_cast<size_t>(s)]; }
    float* out = o + h * D;
    for (int d = 0; d < D; ++d) out[d] = 0.0f;
    for (int s = 0; s <= t; ++s) {
      const float* vv = vc + static_cast<int64_t>(s) * KV * D + kv * D;
      for (int d = 0; d < D; ++d) out[d] += p[static_cast<size_t>(s)] / z * vv[d];
    }
  }
}

void embedding(const float* table, const float* ids, float* y, int64_t R, int64_t H) {
  for (int64_t r = 0; r < R; ++r) std::memcpy(y + r * H, table + static_cast<int64_t>(ids[r]) * H, sizeof(float) * static_cast<size_t>(H));
}

// Causal GQA attention. Row r = b*T + t; head h reads kv head h / (H/KV); keys s <= t of the same sequence.
static inline float att_score(const float* q, const float* k, int D, float sc) {
  float a = 0.0f;
  for (int d = 0; d < D; ++d) a += q[d] * k[d];
  return a * sc;
}
void attn_lse(const float* q, const float* k, float* lse, const AttnDims& a) {
  const float sc = 1.0f / std::sqrt(static_cast<float>(a.D)); const int g = a.H / a.KV;
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b0 = r - r % a.T; const int t = static_cast<int>(r % a.T);
    for (int h = 0; h < a.H; ++h) {
      const float* qq = q + r * a.H * a.D + h * a.D; const int kv = h / g;
      float mx = -INFINITY;
      for (int s = 0; s <= t; ++s) mx = std::max(mx, att_score(qq, k + (b0 + s) * a.KV * a.D + kv * a.D, a.D, sc));
      double se = 0.0;
      for (int s = 0; s <= t; ++s) se += std::exp(static_cast<double>(att_score(qq, k + (b0 + s) * a.KV * a.D + kv * a.D, a.D, sc)) - mx);
      lse[r * a.H + h] = mx + static_cast<float>(std::log(se));
    }
  }
}
void attn_fwd(const float* q, const float* k, const float* v, float* o, const AttnDims& a) {
  std::vector<float> lse(static_cast<size_t>(a.R * a.H));
  attn_lse(q, k, lse.data(), a);
  const float sc = 1.0f / std::sqrt(static_cast<float>(a.D)); const int g = a.H / a.KV;
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b0 = r - r % a.T; const int t = static_cast<int>(r % a.T);
    for (int h = 0; h < a.H; ++h) {
      const float* qq = q + r * a.H * a.D + h * a.D; const int kv = h / g;
      float* out = o + r * a.H * a.D + h * a.D;
      for (int d = 0; d < a.D; ++d) out[d] = 0.0f;
      for (int s = 0; s <= t; ++s) {
        const float p = std::exp(att_score(qq, k + (b0 + s) * a.KV * a.D + kv * a.D, a.D, sc) - lse[r * a.H + h]);
        const float* vv = v + (b0 + s) * a.KV * a.D + kv * a.D;
        for (int d = 0; d < a.D; ++d) out[d] += p * vv[d];
      }
    }
  }
}
void attn_rowdot(const float* dO, const float* O, float* out, const AttnDims& a) {
  for (int64_t r = 0; r < a.R; ++r)
    for (int h = 0; h < a.H; ++h) {
      float s = 0.0f; const int64_t o = r * a.H * a.D + h * a.D;
      for (int d = 0; d < a.D; ++d) s += dO[o + d] * O[o + d];
      out[r * a.H + h] = s;
    }
}
// dS(t,s) = P(t,s) * (dO_t . v_s - rowdot_t);  dq = sc * sum_s dS k_s;  dk_s = sc * sum_t dS q_t;  dv_s = sum_t P dO_t
void attn_gq(const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd, float* dq, const AttnDims& a) {
  const float sc = 1.0f / std::sqrt(static_cast<float>(a.D)); const int g = a.H / a.KV;
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b0 = r - r % a.T; const int t = static_cast<int>(r % a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t o = r * a.H * a.D + h * a.D; const int kv = h / g;
      for (int d = 0; d < a.D; ++d) dq[o + d] = 0.0f;
      for (int s = 0; s <= t; ++s) {
        const float* kk = k + (b0 + s) * a.KV * a.D + kv * a.D; const float* vv = v + (b0 + s) * a.KV * a.D + kv * a.D;
        const float p = std::exp(att_score(q + o, kk, a.D, sc) - lse[r * a.H + h]);
        float dp = 0.0f; for (int d = 0; d < a.D; ++d) dp += dO[o + d] * vv[d];
        const float ds = p * (dp - rd[r * a.H + h]) * sc;
        for (int d = 0; d < a.D; ++d) dq[o + d] += ds * kk[d];
      }
    }
  }
}
void attn_gk(const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd, float* dk, const AttnDims& a) {
  const float sc = 1.0f / std::sqrt(static_cast<float>(a.D)); const int g = a.H / a.KV;
  std::memset(dk, 0, sizeof(float) * static_cast<size_t>(a.R * a.KV * a.D));
  for (int64_t r = 0; r < a.R; ++r) {  // r is the query row
    const int64_t b0 = r - r % a.T; const int t = static_cast<int>(r % a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t o = r * a.H * a.D + h * a.D; const int kv = h / g;
      for (int s = 0; s <= t; ++s) {
        const float* kk = k + (b0 + s) * a.KV * a.D + kv * a.D; const float* vv = v + (b0 + s) * a.KV * a.D + kv * a.D;
        float* dkk = dk + (b0 + s) * a.KV * a.D + kv * a.D;
        const float p = std::exp(att_score(q + o, kk, a.D, sc) - lse[r * a.H + h]);
        float dp = 0.0f; for (int d = 0; d < a.D; ++d) dp += dO[o + d] * vv[d];
        const float ds = p * (dp - rd[r * a.H + h]) * sc;
        for (int d = 0; d < a.D; ++d) dkk[d] += ds * q[o + d];
      }
    }
  }
}
void attn_gv(const float* q, const float* k, const float* lse, const float* dO, float* dv, const AttnDims& a) {
  const float sc = 1.0f / std::sqrt(static_cast<float>(a.D)); const int g = a.H / a.KV;
  std::memset(dv, 0, sizeof(float) * static_cast<size_t>(a.R * a.KV * a.D));
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b0 = r - r % a.T; const int t = static_cast<int>(r % a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t o = r * a.H * a.D + h * a.D; const int kv = h / g;
      for (int s = 0; s <= t; ++s) {
        const float p = std::exp(att_score(q + o, k + (b0 + s) * a.KV * a.D + kv * a.D, a.D, sc) - lse[r * a.H + h]);
        float* dvv = dv + (b0 + s) * a.KV * a.D + kv * a.D;
        for (int d = 0; d < a.D; ++d) dvv[d] += p * dO[o + d];
      }
    }
  }
}

}  // namespace aic::cpu::k
