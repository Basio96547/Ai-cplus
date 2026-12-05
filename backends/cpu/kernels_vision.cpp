#include "backends/cpu/kernels_vision.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "core/tensor.h"
#include "core/vision.h"

namespace aic::cpu::k {

namespace {

using vision::adaptive_end;
using vision::adaptive_start;

struct Dims { int64_t N, C, H, W; };
Dims dims_of(const std::vector<int64_t>& s) { return {s[0], s[1], s[2], s[3]}; }

// ---- pooling ----------------------------------------------------------------------------------------------

struct Window { int64_t kh, kw, sh, sw, ph, pw, dh, dw; };

// Index (within one H*W plane) of the first maximum of the window in scan order; a NaN takes over like in
// PyTorch (val > max || isnan(val)). -1 when the window lies entirely in the padding (output is then -inf).
int64_t window_argmax(const float* x, int64_t H, int64_t W, int64_t oy, int64_t ox, const Window& a) {
  // taps inside the input only: ky*dh >= ph - oy*sh and <= H-1 + ph - oy*sh (keeps the work bounded by the input size)
  const int64_t hs = oy * a.sh - a.ph, ws = ox * a.sw - a.pw;
  if (H - 1 - hs < 0 || W - 1 - ws < 0) return -1;
  const int64_t ky0 = hs >= 0 ? 0 : (-hs + a.dh - 1) / a.dh, ky1 = std::min(a.kh - 1, (H - 1 - hs) / a.dh);
  const int64_t kx0 = ws >= 0 ? 0 : (-ws + a.dw - 1) / a.dw, kx1 = std::min(a.kw - 1, (W - 1 - ws) / a.dw);
  int64_t best = -1;
  float bv = 0.0f;
  for (int64_t ky = ky0; ky <= ky1; ++ky) {
    const int64_t iy = hs + ky * a.dh;
    if (iy < 0 || iy >= H) continue;
    for (int64_t kx = kx0; kx <= kx1; ++kx) {
      const int64_t ix = ws + kx * a.dw;
      if (ix < 0 || ix >= W) continue;
      const float v = x[iy * W + ix];
      if (best < 0 || v > bv || std::isnan(v)) { best = iy * W + ix; bv = v; }
    }
  }
  return best;
}

Window window_of(const Node& n, bool dilated) {
  return {n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4], n.attr[5], dilated ? n.attr[6] : 1, dilated ? n.attr[7] : 1};
}

void maxpool2d(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW, const Window& a) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const float* p = x + nc * in.H * in.W;
        const int64_t i = window_argmax(p, in.H, in.W, oy, ox, a);
        y[(nc * OH + oy) * OW + ox] = i < 0 ? -INFINITY : p[i];
      }
}

// The gradient goes to the first maximum of each window (a window's winner; overlapping windows add up).
void maxpool2d_grad(const float* x, const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW, const Window& a) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t i = window_argmax(x + nc * in.H * in.W, in.H, in.W, oy, ox, a);
        if (i >= 0) dx[nc * in.H * in.W + i] += dy[(nc * OH + oy) * OW + ox];
      }
}

// PyTorch avg_pool2d window: the divisor is the window clipped to the padded input (count_include_pad) or to the
// real input; an empty window gives 0.
struct AvgWin { int64_t y0, y1, x0, x1; double div; };
AvgWin avg_window(int64_t oy, int64_t ox, const Dims& in, const Window& a, bool cip) {
  int64_t hs = oy * a.sh - a.ph, ws = ox * a.sw - a.pw;
  const int64_t he = std::min(hs + a.kh, in.H + a.ph), we = std::min(ws + a.kw, in.W + a.pw);
  const int64_t pool = (he - hs) * (we - ws);
  hs = std::max<int64_t>(hs, 0);
  ws = std::max<int64_t>(ws, 0);
  const int64_t he2 = std::min(he, in.H), we2 = std::min(we, in.W);
  if (hs >= he2 || ws >= we2) return {0, 0, 0, 0, 1.0};
  return {hs, he2, ws, we2, cip ? static_cast<double>(pool) : static_cast<double>((he2 - hs) * (we2 - ws))};
}

void avgpool2d(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW, const Window& a, bool cip) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const AvgWin w = avg_window(oy, ox, in, a, cip);
        double s = 0.0;
        for (int64_t iy = w.y0; iy < w.y1; ++iy)
          for (int64_t ix = w.x0; ix < w.x1; ++ix) s += x[(nc * in.H + iy) * in.W + ix];
        y[(nc * OH + oy) * OW + ox] = static_cast<float>(s / w.div);
      }
}

void avgpool2d_grad(const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW, const Window& a, bool cip) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const AvgWin w = avg_window(oy, ox, in, a, cip);
        const float g = static_cast<float>(dy[(nc * OH + oy) * OW + ox] / w.div);
        for (int64_t iy = w.y0; iy < w.y1; ++iy)
          for (int64_t ix = w.x0; ix < w.x1; ++ix) dx[(nc * in.H + iy) * in.W + ix] += g;
      }
}

void adaptive_avgpool2d(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t y0 = adaptive_start(oy, in.H, OH), y1 = adaptive_end(oy, in.H, OH);
        const int64_t x0 = adaptive_start(ox, in.W, OW), x1 = adaptive_end(ox, in.W, OW);
        double s = 0.0;
        for (int64_t iy = y0; iy < y1; ++iy)
          for (int64_t ix = x0; ix < x1; ++ix) s += x[(nc * in.H + iy) * in.W + ix];
        y[(nc * OH + oy) * OW + ox] = static_cast<float>(s / static_cast<double>((y1 - y0) * (x1 - x0)));
      }
}

void adaptive_avgpool2d_grad(const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy)
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t y0 = adaptive_start(oy, in.H, OH), y1 = adaptive_end(oy, in.H, OH);
        const int64_t x0 = adaptive_start(ox, in.W, OW), x1 = adaptive_end(ox, in.W, OW);
        const float g = static_cast<float>(dy[(nc * OH + oy) * OW + ox] / static_cast<double>((y1 - y0) * (x1 - x0)));
        for (int64_t iy = y0; iy < y1; ++iy)
          for (int64_t ix = x0; ix < x1; ++ix) dx[(nc * in.H + iy) * in.W + ix] += g;
      }
}

// ---- normalisation ----------------------------------------------------------------------------------------

// Per-channel statistics over N,H,W: two passes (mean, then centred squares) in double.
void channel_stats(const float* x, const Dims& d, std::vector<double>& mean, std::vector<double>& var) {
  const int64_t hw = d.H * d.W, m = d.N * hw;
  mean.assign(static_cast<size_t>(d.C), 0.0);
  var.assign(static_cast<size_t>(d.C), 0.0);
  for (int64_t c = 0; c < d.C; ++c) {
    double s = 0.0;
    for (int64_t n = 0; n < d.N; ++n)
      for (int64_t i = 0; i < hw; ++i) s += x[(n * d.C + c) * hw + i];
    const double mu = s / static_cast<double>(m);
    double q = 0.0;
    for (int64_t n = 0; n < d.N; ++n)
      for (int64_t i = 0; i < hw; ++i) { const double t = x[(n * d.C + c) * hw + i] - mu; q += t * t; }
    mean[static_cast<size_t>(c)] = mu;
    var[static_cast<size_t>(c)] = q / static_cast<double>(m);
  }
}

// y = (x - mean) * invstd * gamma + beta with per-channel mean / invstd given
void bn_apply(const float* x, const float* gamma, const float* beta, const double* mean, const double* invstd, float* y, const Dims& d) {
  const int64_t hw = d.H * d.W;
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t c = 0; c < d.C; ++c)
      for (int64_t i = 0; i < hw; ++i) {
        const int64_t o = (n * d.C + c) * hw + i;
        y[o] = static_cast<float>((x[o] - mean[c]) * invstd[c] * gamma[c] + beta[c]);
      }
}

void bn_train(const float* x, const float* gamma, const float* beta, float* y, const Dims& d, float eps) {
  std::vector<double> mean, var;
  channel_stats(x, d, mean, var);
  for (auto& v : var) v = 1.0 / std::sqrt(v + eps);
  bn_apply(x, gamma, beta, mean.data(), var.data(), y, d);
}

void bn_stats(const float* x, float* out, const Dims& d) {
  std::vector<double> mean, var;
  channel_stats(x, d, mean, var);
  const double m = static_cast<double>(d.N * d.H * d.W);
  for (int64_t c = 0; c < d.C; ++c) {
    out[c] = static_cast<float>(mean[static_cast<size_t>(c)]);
    out[d.C + c] = static_cast<float>(var[static_cast<size_t>(c)] * m / (m - 1.0));  // unbiased (the builder guarantees m > 1)
  }
}

// dx = gamma * invstd * (dy - mean(dy) - xhat * mean(dy * xhat)); also the per-channel sums for the gamma gradient.
void bn_train_grad(const float* x, const float* gamma, const float* dy, float* dx, float* dgamma, const Dims& d, float eps) {
  std::vector<double> mean, var;
  channel_stats(x, d, mean, var);
  const int64_t hw = d.H * d.W;
  const double m = static_cast<double>(d.N * hw);
  for (int64_t c = 0; c < d.C; ++c) {
    const double invstd = 1.0 / std::sqrt(var[static_cast<size_t>(c)] + eps), mu = mean[static_cast<size_t>(c)];
    double sdy = 0.0, sdyx = 0.0;
    for (int64_t n = 0; n < d.N; ++n)
      for (int64_t i = 0; i < hw; ++i) {
        const int64_t o = (n * d.C + c) * hw + i;
        sdy += dy[o];
        sdyx += dy[o] * ((x[o] - mu) * invstd);
      }
    if (dgamma) dgamma[c] = static_cast<float>(sdyx);
    if (dx)
      for (int64_t n = 0; n < d.N; ++n)
        for (int64_t i = 0; i < hw; ++i) {
          const int64_t o = (n * d.C + c) * hw + i;
          const double xhat = (x[o] - mu) * invstd;
          dx[o] = static_cast<float>(gamma[c] * invstd * (dy[o] - sdy / m - xhat * sdyx / m));
        }
  }
}

void bn_infer(const float* x, const float* gamma, const float* beta, const float* mean, const float* var, float* y, const Dims& d, float eps) {
  std::vector<double> mu(static_cast<size_t>(d.C)), inv(static_cast<size_t>(d.C));
  for (int64_t c = 0; c < d.C; ++c) { mu[static_cast<size_t>(c)] = mean[c]; inv[static_cast<size_t>(c)] = 1.0 / std::sqrt(static_cast<double>(var[c]) + eps); }
  bn_apply(x, gamma, beta, mu.data(), inv.data(), y, d);
}

void bn_infer_gx(const float* gamma, const float* var, const float* dy, float* dx, const Dims& d, float eps) {
  const int64_t hw = d.H * d.W;
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t c = 0; c < d.C; ++c) {
      const double s = gamma[c] / std::sqrt(static_cast<double>(var[c]) + eps);
      for (int64_t i = 0; i < hw; ++i) { const int64_t o = (n * d.C + c) * hw + i; dx[o] = static_cast<float>(dy[o] * s); }
    }
}

void bn_infer_ggamma(const float* x, const float* mean, const float* var, const float* dy, float* dgamma, const Dims& d, float eps) {
  const int64_t hw = d.H * d.W;
  for (int64_t c = 0; c < d.C; ++c) {
    const double inv = 1.0 / std::sqrt(static_cast<double>(var[c]) + eps);
    double s = 0.0;
    for (int64_t n = 0; n < d.N; ++n)
      for (int64_t i = 0; i < hw; ++i) { const int64_t o = (n * d.C + c) * hw + i; s += dy[o] * ((x[o] - static_cast<double>(mean[c])) * inv); }
    dgamma[c] = static_cast<float>(s);
  }
}

void channel_sum(const float* dy, float* out, const Dims& d) {
  const int64_t hw = d.H * d.W;
  for (int64_t c = 0; c < d.C; ++c) {
    double s = 0.0;
    for (int64_t n = 0; n < d.N; ++n)
      for (int64_t i = 0; i < hw; ++i) s += dy[(n * d.C + c) * hw + i];
    out[c] = static_cast<float>(s);
  }
}

// GroupNorm: statistics per (sample, group) over Cg*H*W contiguous elements.
struct GroupStat { double mean, invstd; };
GroupStat group_stat(const float* x, int64_t count, float eps) {
  double s = 0.0;
  for (int64_t i = 0; i < count; ++i) s += x[i];
  const double mu = s / static_cast<double>(count);
  double q = 0.0;
  for (int64_t i = 0; i < count; ++i) { const double t = x[i] - mu; q += t * t; }
  return {mu, 1.0 / std::sqrt(q / static_cast<double>(count) + eps)};
}

void groupnorm(const float* x, const float* gamma, const float* beta, float* y, const Dims& d, int64_t G, float eps) {
  const int64_t hw = d.H * d.W, cg = d.C / G;
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t g = 0; g < G; ++g) {
      const float* xg = x + (n * d.C + g * cg) * hw;
      const GroupStat st = group_stat(xg, cg * hw, eps);
      for (int64_t cc = 0; cc < cg; ++cc) {
        const int64_t c = g * cg + cc;
        for (int64_t i = 0; i < hw; ++i) {
          const int64_t o = (n * d.C + c) * hw + i;
          y[o] = static_cast<float>((x[o] - st.mean) * st.invstd * gamma[c] + beta[c]);
        }
      }
    }
}

// dx = invstd * (dy*gamma - mean(dy*gamma) - xhat * mean(dy*gamma*xhat)) per group; dgamma[c] = sum(dy * xhat)
void groupnorm_grad(const float* x, const float* gamma, const float* dy, float* dx, float* dgamma, const Dims& d, int64_t G, float eps) {
  const int64_t hw = d.H * d.W, cg = d.C / G;
  if (dgamma) std::memset(dgamma, 0, sizeof(float) * static_cast<size_t>(d.C));
  std::vector<double> dg(static_cast<size_t>(d.C), 0.0);
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t g = 0; g < G; ++g) {
      const float* xg = x + (n * d.C + g * cg) * hw;
      const GroupStat st = group_stat(xg, cg * hw, eps);
      double s1 = 0.0, s2 = 0.0;
      for (int64_t cc = 0; cc < cg; ++cc) {
        const int64_t c = g * cg + cc;
        double sg = 0.0;
        for (int64_t i = 0; i < hw; ++i) {
          const int64_t o = (n * d.C + c) * hw + i;
          const double xhat = (x[o] - st.mean) * st.invstd;
          sg += dy[o] * xhat;
          s1 += dy[o] * static_cast<double>(gamma ? gamma[c] : 1.0f);
          s2 += dy[o] * static_cast<double>(gamma ? gamma[c] : 1.0f) * xhat;
        }
        dg[static_cast<size_t>(c)] += sg;
      }
      if (dx) {
        const double M = static_cast<double>(cg * hw);
        for (int64_t cc = 0; cc < cg; ++cc) {
          const int64_t c = g * cg + cc;
          for (int64_t i = 0; i < hw; ++i) {
            const int64_t o = (n * d.C + c) * hw + i;
            const double xhat = (x[o] - st.mean) * st.invstd;
            dx[o] = static_cast<float>(st.invstd * (dy[o] * gamma[c] - s1 / M - xhat * s2 / M));
          }
        }
      }
    }
  if (dgamma) for (int64_t c = 0; c < d.C; ++c) dgamma[c] = static_cast<float>(dg[static_cast<size_t>(c)]);
}

// ---- resampling and layout ----------------------------------------------------------------------------------

void nearest_fwd(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW, float sh, float sw) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy) {
      const int64_t iy = vision::nearest_src(oy, sh, in.H);
      for (int64_t ox = 0; ox < OW; ++ox) y[(nc * OH + oy) * OW + ox] = x[(nc * in.H + iy) * in.W + vision::nearest_src(ox, sw, in.W)];
    }
}

void nearest_grad(const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW, float sh, float sw) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy) {
      const int64_t iy = vision::nearest_src(oy, sh, in.H);
      for (int64_t ox = 0; ox < OW; ++ox) dx[(nc * in.H + iy) * in.W + vision::nearest_src(ox, sw, in.W)] += dy[(nc * OH + oy) * OW + ox];
    }
}

void bilinear_fwd(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW, bool ac, float sh, float sw) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc) {
    const float* p = x + nc * in.H * in.W;
    for (int64_t oy = 0; oy < OH; ++oy) {
      const vision::Tap ty = vision::bilinear_tap(oy, in.H, OH, sh, ac);
      for (int64_t ox = 0; ox < OW; ++ox) {
        const vision::Tap tx = vision::bilinear_tap(ox, in.W, OW, sw, ac);
        const double top = static_cast<double>(tx.l0) * p[ty.i0 * in.W + tx.i0] + static_cast<double>(tx.l1) * p[ty.i0 * in.W + tx.i1];
        const double bot = static_cast<double>(tx.l0) * p[ty.i1 * in.W + tx.i0] + static_cast<double>(tx.l1) * p[ty.i1 * in.W + tx.i1];
        y[(nc * OH + oy) * OW + ox] = static_cast<float>(ty.l0 * top + ty.l1 * bot);
      }
    }
  }
}

void bilinear_grad(const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW, bool ac, float sh, float sw) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc) {
    float* p = dx + nc * in.H * in.W;
    for (int64_t oy = 0; oy < OH; ++oy) {
      const vision::Tap ty = vision::bilinear_tap(oy, in.H, OH, sh, ac);
      for (int64_t ox = 0; ox < OW; ++ox) {
        const vision::Tap tx = vision::bilinear_tap(ox, in.W, OW, sw, ac);
        const float g = dy[(nc * OH + oy) * OW + ox];
        p[ty.i0 * in.W + tx.i0] += ty.l0 * tx.l0 * g;
        p[ty.i0 * in.W + tx.i1] += ty.l0 * tx.l1 * g;
        p[ty.i1 * in.W + tx.i0] += ty.l1 * tx.l0 * g;
        p[ty.i1 * in.W + tx.i1] += ty.l1 * tx.l1 * g;
      }
    }
  }
}

// out[n, c, h*r+i, w*r+j] = in[n, c*r*r + i*r + j, h, w]
void pixel_shuffle(const float* x, float* y, int64_t N, int64_t Cout, int64_t H, int64_t W, int64_t r) {
  const int64_t OH = H * r, OW = W * r;
  for (int64_t n = 0; n < N; ++n)
    for (int64_t c = 0; c < Cout; ++c)
      for (int64_t oy = 0; oy < OH; ++oy)
        for (int64_t ox = 0; ox < OW; ++ox) {
          const int64_t ci = c * r * r + (oy % r) * r + (ox % r);
          y[((n * Cout + c) * OH + oy) * OW + ox] = x[((n * Cout * r * r + ci) * H + oy / r) * W + ox / r];
        }
}

void pixel_unshuffle(const float* x, float* y, int64_t N, int64_t Cin, int64_t OH, int64_t OW, int64_t r) {
  const int64_t H = OH * r, W = OW * r;  // input size
  for (int64_t n = 0; n < N; ++n)
    for (int64_t c = 0; c < Cin; ++c)
      for (int64_t iy = 0; iy < H; ++iy)
        for (int64_t ix = 0; ix < W; ++ix) {
          const int64_t co = c * r * r + (iy % r) * r + (ix % r);
          y[((n * Cin * r * r + co) * OH + iy / r) * OW + ix / r] = x[((n * Cin + c) * H + iy) * W + ix];
        }
}

struct PadArgs { int64_t l, r, t, b; PadMode mode; float value; };

void pad_fwd(const float* x, float* y, const Dims& in, int64_t OH, int64_t OW, const PadArgs& a) {
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy) {
      const int64_t iy = vision::pad_src(oy, in.H, a.t, a.mode);
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t ix = vision::pad_src(ox, in.W, a.l, a.mode);
        y[(nc * OH + oy) * OW + ox] = (iy < 0 || ix < 0) ? a.value : x[(nc * in.H + iy) * in.W + ix];
      }
    }
}

void pad_grad(const float* dy, float* dx, const Dims& in, int64_t OH, int64_t OW, const PadArgs& a) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(in.N * in.C * in.H * in.W));
  for (int64_t nc = 0; nc < in.N * in.C; ++nc)
    for (int64_t oy = 0; oy < OH; ++oy) {
      const int64_t iy = vision::pad_src(oy, in.H, a.t, a.mode);
      if (iy < 0) continue;
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t ix = vision::pad_src(ox, in.W, a.l, a.mode);
        if (ix >= 0) dx[(nc * in.H + iy) * in.W + ix] += dy[(nc * OH + oy) * OW + ox];
      }
    }
}

}  // namespace

void run_vision(const Graph& g, const Node& n, const float* const* in, float* out) {
  const auto shp = [&](size_t i) -> const std::vector<int64_t>& { return g.node(n.in[i]).shape; };
  const std::vector<int64_t>& os = n.shape;
  switch (n.op) {
    // pooling
    case Op::MaxPool2d: maxpool2d(in[0], out, dims_of(shp(0)), os[2], os[3], window_of(n, true)); break;
    case Op::MaxPool2dGrad: maxpool2d_grad(in[0], in[1], out, dims_of(os), shp(1)[2], shp(1)[3], window_of(n, true)); break;
    case Op::AvgPool2d: avgpool2d(in[0], out, dims_of(shp(0)), os[2], os[3], window_of(n, false), n.attr[6] != 0); break;
    case Op::AvgPool2dGrad: avgpool2d_grad(in[0], out, dims_of(os), shp(0)[2], shp(0)[3], window_of(n, false), n.attr[6] != 0); break;
    case Op::AdaptiveAvgPool2d: adaptive_avgpool2d(in[0], out, dims_of(shp(0)), os[2], os[3]); break;
    case Op::AdaptiveAvgPool2dGrad: adaptive_avgpool2d_grad(in[0], out, dims_of(os), shp(0)[2], shp(0)[3]); break;
    // normalisation
    case Op::BatchNormInfer: bn_infer(in[0], in[1], in[2], in[3], in[4], out, dims_of(os), n.fattr); break;
    case Op::BatchNormInferGradX: bn_infer_gx(in[0], in[1], in[2], out, dims_of(os), n.fattr); break;
    case Op::BatchNormInferGradGamma: bn_infer_ggamma(in[0], in[1], in[2], in[3], out, dims_of(shp(0)), n.fattr); break;
    case Op::BatchNormTrain: bn_train(in[0], in[1], in[2], out, dims_of(os), n.fattr); break;
    case Op::BatchNormStats: bn_stats(in[0], out, dims_of(shp(0))); break;
    case Op::BatchNormTrainGradX: bn_train_grad(in[0], in[1], in[2], out, nullptr, dims_of(os), n.fattr); break;
    case Op::BatchNormTrainGradGamma: bn_train_grad(in[0], nullptr, in[1], nullptr, out, dims_of(shp(0)), n.fattr); break;
    case Op::ChannelSum: channel_sum(in[0], out, dims_of(shp(0))); break;
    case Op::GroupNorm: groupnorm(in[0], in[1], in[2], out, dims_of(os), n.attr[0], n.fattr); break;
    case Op::GroupNormGradX: groupnorm_grad(in[0], in[1], in[2], out, nullptr, dims_of(os), n.attr[0], n.fattr); break;
    case Op::GroupNormGradGamma: groupnorm_grad(in[0], nullptr, in[1], nullptr, out, dims_of(shp(0)), n.attr[0], n.fattr); break;
    // resampling and layout
    case Op::UpsampleNearest2d: nearest_fwd(in[0], out, dims_of(shp(0)), os[2], os[3], vision::i2f(n.attr[0]), vision::i2f(n.attr[1])); break;
    case Op::UpsampleNearest2dGrad: nearest_grad(in[0], out, dims_of(os), shp(0)[2], shp(0)[3], vision::i2f(n.attr[0]), vision::i2f(n.attr[1])); break;
    case Op::UpsampleBilinear2d: bilinear_fwd(in[0], out, dims_of(shp(0)), os[2], os[3], n.attr[0] != 0, vision::i2f(n.attr[1]), vision::i2f(n.attr[2])); break;
    case Op::UpsampleBilinear2dGrad: bilinear_grad(in[0], out, dims_of(os), shp(0)[2], shp(0)[3], n.attr[0] != 0, vision::i2f(n.attr[1]), vision::i2f(n.attr[2])); break;
    case Op::PixelShuffle: pixel_shuffle(in[0], out, os[0], os[1], shp(0)[2], shp(0)[3], n.attr[0]); break;
    case Op::PixelUnshuffle: pixel_unshuffle(in[0], out, os[0], shp(0)[1], os[2], os[3], n.attr[0]); break;
    case Op::Pad2d: pad_fwd(in[0], out, dims_of(shp(0)), os[2], os[3], {n.attr[0], n.attr[1], n.attr[2], n.attr[3], static_cast<PadMode>(n.attr[4]), n.fattr}); break;
    case Op::Pad2dGrad: pad_grad(in[0], out, dims_of(os), shp(0)[2], shp(0)[3], {n.attr[0], n.attr[1], n.attr[2], n.attr[3], static_cast<PadMode>(n.attr[4]), n.fattr}); break;
    default: throw std::logic_error("run_vision: not a vision op");
  }
}

}  // namespace aic::cpu::k
