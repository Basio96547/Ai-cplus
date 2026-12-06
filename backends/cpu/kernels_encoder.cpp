#include "backends/cpu/kernels_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace aic::cpu::k {

namespace {
// Row statistics exactly as the forward kernel computes them: mean first, then the centred sum of squares.
struct RowStats { double mean, rs; };
inline RowStats row_stats(const float* x, int64_t H, float eps) {
  double sum = 0.0;
  for (int64_t j = 0; j < H; ++j) sum += x[j];
  const double mean = sum / static_cast<double>(H);
  double ss = 0.0;
  for (int64_t j = 0; j < H; ++j) { const double d = x[j] - mean; ss += d * d; }
  return {mean, 1.0 / std::sqrt(ss / static_cast<double>(H) + static_cast<double>(eps))};
}
}  // namespace

void layernorm_gx(const float* x, const float* gamma, const float* dy, float* dx, int64_t R, int64_t H, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float* xr = x + r * H;
    const float* dr = dy + r * H;
    const RowStats st = row_stats(xr, H, eps);
    double a = 0.0, b = 0.0;  // sum(dxhat), sum(dxhat * xhat)
    for (int64_t j = 0; j < H; ++j) {
      const double xh = (xr[j] - st.mean) * st.rs, dxh = static_cast<double>(dr[j]) * gamma[j];
      a += dxh;
      b += dxh * xh;
    }
    const double ma = a / static_cast<double>(H), mb = b / static_cast<double>(H);
    for (int64_t j = 0; j < H; ++j) {
      const double xh = (xr[j] - st.mean) * st.rs, dxh = static_cast<double>(dr[j]) * gamma[j];
      dx[r * H + j] = static_cast<float>(st.rs * (dxh - ma - xh * mb));
    }
  }
}

void layernorm_gw(const float* x, const float* dy, float* dgamma, int64_t R, int64_t H, float eps) {
  std::vector<double> acc(static_cast<size_t>(H), 0.0);
  for (int64_t r = 0; r < R; ++r) {
    const RowStats st = row_stats(x + r * H, H, eps);
    for (int64_t j = 0; j < H; ++j) acc[static_cast<size_t>(j)] += static_cast<double>(dy[r * H + j]) * ((x[r * H + j] - st.mean) * st.rs);
  }
  for (int64_t j = 0; j < H; ++j) dgamma[j] = static_cast<float>(acc[static_cast<size_t>(j)]);
}

void gelu_grad(const float* x, const float* dy, float* dx, int64_t n) {
  constexpr double kInvSqrt2 = 0.70710678118654752440, kInvSqrt2Pi = 0.39894228040143267794;
  for (int64_t i = 0; i < n; ++i) {
    const double v = x[i];
    double g;
    if (std::isnan(v)) g = v;
    else if (std::isinf(v)) g = v > 0 ? 1.0 : 0.0;  // the limits; x * phi(x) would be inf * 0
    else g = 0.5 * std::erfc(-v * kInvSqrt2) + v * kInvSqrt2Pi * std::exp(-0.5 * v * v);
    dx[i] = static_cast<float>(dy[i] * g);
  }
}

// ---- attention ---------------------------------------------------------------------------------------------------
void attn_bidir_lse(const float* q, const float* k, const float* lens, float* lse, const BidirDims& a) {
  const int64_t stride = static_cast<int64_t>(a.H) * a.D;
  const double sc = 1.0 / std::sqrt(static_cast<double>(a.D));
  std::vector<double> s(static_cast<size_t>(a.T));
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b = r / a.T;
    const int nv = bidir_valid_keys(lens[b], a.T);
    for (int h = 0; h < a.H; ++h) {
      float& out = lse[r * a.H + h];
      if (nv == 0) { out = 0.0f; continue; }  // no weights exist; the gradient kernels never read it
      const float* qq = q + r * stride + h * a.D;
      double mx = -INFINITY;
      for (int j = 0; j < nv; ++j) {
        const float* kk = k + (b * a.T + j) * stride + h * a.D;
        double dot = 0.0;
        for (int d = 0; d < a.D; ++d) dot += static_cast<double>(qq[d]) * kk[d];
        s[static_cast<size_t>(j)] = dot * sc;
        mx = std::max(mx, s[static_cast<size_t>(j)]);
      }
      double z = 0.0;
      for (int j = 0; j < nv; ++j) z += std::exp(s[static_cast<size_t>(j)] - mx);
      out = static_cast<float>(mx + std::log(z));
    }
  }
}

namespace {
inline double score(const float* q, const float* k, int D, double sc) {
  double dot = 0.0;
  for (int d = 0; d < D; ++d) dot += static_cast<double>(q[d]) * k[d];
  return dot * sc;
}
// A head slice of dO that is exactly zero (the padded rows of a real batch: nothing downstream reads them) contributes exactly
// zero to every gradient (dS = P * (0 - 0)), so it is skipped without looking at q: junk or NaN in a padded query row can
// neither poison the gradient of the valid rows nor produce a non-zero gradient for itself.
inline bool all_zero(const float* x, int D) {
  for (int d = 0; d < D; ++d) if (x[d] != 0.0f) return false;
  return true;
}
}  // namespace

void attn_bidir_gq(const float* q, const float* k, const float* v, const float* lens, const float* lse, const float* dO, const float* rowdot, float* dq,
                   const BidirDims& a) {
  const int64_t stride = static_cast<int64_t>(a.H) * a.D;
  const double sc = 1.0 / std::sqrt(static_cast<double>(a.D));
  std::vector<double> acc(static_cast<size_t>(a.D));
  for (int64_t r = 0; r < a.R; ++r) {
    const int64_t b = r / a.T;
    const int nv = bidir_valid_keys(lens[b], a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t o = r * stride + h * a.D;
      std::fill(acc.begin(), acc.end(), 0.0);
      const int nkeys = all_zero(dO + o, a.D) ? 0 : nv;
      for (int j = 0; j < nkeys; ++j) {
        const int64_t kr = (b * a.T + j) * stride + h * a.D;
        const double p = std::exp(score(q + o, k + kr, a.D, sc) - lse[r * a.H + h]);
        double dp = 0.0;
        for (int d = 0; d < a.D; ++d) dp += static_cast<double>(dO[o + d]) * v[kr + d];
        const double ds = p * (dp - rowdot[r * a.H + h]) * sc;
        for (int d = 0; d < a.D; ++d) acc[static_cast<size_t>(d)] += ds * k[kr + d];
      }
      for (int d = 0; d < a.D; ++d) dq[o + d] = static_cast<float>(acc[static_cast<size_t>(d)]);
    }
  }
}

void attn_bidir_gk(const float* q, const float* k, const float* v, const float* lens, const float* lse, const float* dO, const float* rowdot, float* dk,
                   const BidirDims& a) {
  const int64_t stride = static_cast<int64_t>(a.H) * a.D;
  const double sc = 1.0 / std::sqrt(static_cast<double>(a.D));
  std::vector<double> acc(static_cast<size_t>(a.D));
  for (int64_t sr = 0; sr < a.R; ++sr) {  // sr: key row
    const int64_t b = sr / a.T;
    const int s = static_cast<int>(sr % a.T), nv = bidir_valid_keys(lens[b], a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t kr = sr * stride + h * a.D;
      std::fill(acc.begin(), acc.end(), 0.0);
      if (s < nv)
        for (int t = 0; t < a.T; ++t) {  // every query row of the sequence, padded ones included
          const int64_t r = b * a.T + t, o = r * stride + h * a.D;
          if (all_zero(dO + o, a.D)) continue;
          const double p = std::exp(score(q + o, k + kr, a.D, sc) - lse[r * a.H + h]);
          double dp = 0.0;
          for (int d = 0; d < a.D; ++d) dp += static_cast<double>(dO[o + d]) * v[kr + d];
          const double ds = p * (dp - rowdot[r * a.H + h]) * sc;
          for (int d = 0; d < a.D; ++d) acc[static_cast<size_t>(d)] += ds * q[o + d];
        }
      for (int d = 0; d < a.D; ++d) dk[kr + d] = static_cast<float>(acc[static_cast<size_t>(d)]);
    }
  }
}

void attn_bidir_gv(const float* q, const float* k, const float* lens, const float* lse, const float* dO, float* dv, const BidirDims& a) {
  const int64_t stride = static_cast<int64_t>(a.H) * a.D;
  const double sc = 1.0 / std::sqrt(static_cast<double>(a.D));
  std::vector<double> acc(static_cast<size_t>(a.D));
  for (int64_t sr = 0; sr < a.R; ++sr) {
    const int64_t b = sr / a.T;
    const int s = static_cast<int>(sr % a.T), nv = bidir_valid_keys(lens[b], a.T);
    for (int h = 0; h < a.H; ++h) {
      const int64_t kr = sr * stride + h * a.D;
      std::fill(acc.begin(), acc.end(), 0.0);
      if (s < nv)
        for (int t = 0; t < a.T; ++t) {
          const int64_t r = b * a.T + t, o = r * stride + h * a.D;
          if (all_zero(dO + o, a.D)) continue;
          const double p = std::exp(score(q + o, k + kr, a.D, sc) - lse[r * a.H + h]);
          for (int d = 0; d < a.D; ++d) acc[static_cast<size_t>(d)] += p * dO[o + d];
        }
      for (int d = 0; d < a.D; ++d) dv[kr + d] = static_cast<float>(acc[static_cast<size_t>(d)]);
    }
  }
}

}  // namespace aic::cpu::k
