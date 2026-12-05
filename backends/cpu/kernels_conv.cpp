#include "backends/cpu/kernels_conv.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace aic::cpu::k {

namespace {

int64_t ceil_div_signed(int64_t a, int64_t b) {  // b > 0, a may be negative
  return a >= 0 ? (a + b - 1) / b : -((-a) / b);
}
int64_t floor_div_signed(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// The ox range [lo, hi) for which ix = ox*sw - pl + kx*dw lies in [0, W).
void ox_range(const ConvGeom& d, int64_t kx, int64_t& lo, int64_t& hi) {
  const int64_t off = static_cast<int64_t>(kx) * d.dw - d.pl;  // ix = ox*sw + off
  lo = std::max<int64_t>(0, ceil_div_signed(-off, d.sw));
  hi = std::min<int64_t>(d.OW, floor_div_signed(d.W - 1 - off, d.sw) + 1);
}

}  // namespace

void conv_fwd(const float* x, const float* w, const float* bias, float* y, const ConvGeom& d) {
  const int64_t Cg = d.Cg(), Fg = d.Fg(), P = d.P(), HW = d.H * d.W;
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f) {
      const int64_t g = f / Fg;
      float* yp = y + (n * d.F + f) * P;
      std::fill(yp, yp + P, bias ? bias[f] : 0.0f);
      for (int64_t c = 0; c < Cg; ++c) {
        const float* xp = x + (n * d.C + g * Cg + c) * HW;
        for (int64_t ky = 0; ky < d.KH; ++ky)
          for (int64_t kx = 0; kx < d.KW; ++kx) {
            const float wv = w[((f * Cg + c) * d.KH + ky) * d.KW + kx];
            int64_t lo, hi;
            ox_range(d, kx, lo, hi);
            for (int64_t oy = 0; oy < d.OH; ++oy) {
              const int64_t iy = oy * d.sh - d.pt + ky * d.dh;
              if (iy < 0 || iy >= d.H) continue;
              const int64_t xb = iy * d.W + (kx * d.dw - d.pl);  // index arithmetic: xb alone may be negative
              float* yr = yp + oy * d.OW;
              for (int64_t ox = lo; ox < hi; ++ox) yr[ox] += wv * xp[xb + ox * d.sw];
            }
          }
      }
    }
}

void conv_gx(const float* w, const float* dy, float* dx, const float* init, const ConvGeom& d) {
  const int64_t Cg = d.Cg(), Fg = d.Fg(), P = d.P(), HW = d.H * d.W;
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t c = 0; c < d.C; ++c) {
      float* p = dx + (n * d.C + c) * HW;
      std::fill(p, p + HW, init ? init[c] : 0.0f);
    }
  for (int64_t n = 0; n < d.N; ++n)
    for (int64_t f = 0; f < d.F; ++f) {
      const int64_t g = f / Fg;
      const float* dyp = dy + (n * d.F + f) * P;
      for (int64_t c = 0; c < Cg; ++c) {
        float* dxp = dx + (n * d.C + g * Cg + c) * HW;
        for (int64_t ky = 0; ky < d.KH; ++ky)
          for (int64_t kx = 0; kx < d.KW; ++kx) {
            const float wv = w[((f * Cg + c) * d.KH + ky) * d.KW + kx];
            int64_t lo, hi;
            ox_range(d, kx, lo, hi);
            for (int64_t oy = 0; oy < d.OH; ++oy) {
              const int64_t iy = oy * d.sh - d.pt + ky * d.dh;
              if (iy < 0 || iy >= d.H) continue;
              const int64_t xb = iy * d.W + (kx * d.dw - d.pl);
              const float* gr = dyp + oy * d.OW;
              for (int64_t ox = lo; ox < hi; ++ox) dxp[xb + ox * d.sw] += wv * gr[ox];
            }
          }
      }
    }
}

void conv_gw(const float* x, const float* dy, float* dw, const ConvGeom& d) {
  const int64_t Cg = d.Cg(), Fg = d.Fg(), P = d.P(), HW = d.H * d.W;
  for (int64_t f = 0; f < d.F; ++f) {
    const int64_t g = f / Fg;
    for (int64_t c = 0; c < Cg; ++c)
      for (int64_t ky = 0; ky < d.KH; ++ky)
        for (int64_t kx = 0; kx < d.KW; ++kx) {
          int64_t lo, hi;
          ox_range(d, kx, lo, hi);
          double acc = 0.0;
          for (int64_t n = 0; n < d.N; ++n) {
            const float* xp = x + (n * d.C + g * Cg + c) * HW;
            const float* dyp = dy + (n * d.F + f) * P;
            for (int64_t oy = 0; oy < d.OH; ++oy) {
              const int64_t iy = oy * d.sh - d.pt + ky * d.dh;
              if (iy < 0 || iy >= d.H) continue;
              const int64_t xb = iy * d.W + (kx * d.dw - d.pl);
              const float* gr = dyp + oy * d.OW;
              double row = 0.0;
              for (int64_t ox = lo; ox < hi; ++ox) row += static_cast<double>(gr[ox]) * xp[xb + ox * d.sw];
              acc += row;
            }
          }
          dw[((f * Cg + c) * d.KH + ky) * d.KW + kx] = static_cast<float>(acc);
        }
  }
}

void conv_gb(const float* dy, float* db, int64_t N, int64_t F, int64_t P) {
  for (int64_t f = 0; f < F; ++f) {
    double acc = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float* p = dy + (n * F + f) * P;
      for (int64_t i = 0; i < P; ++i) acc += p[i];
    }
    db[f] = static_cast<float>(acc);
  }
}

void conv_run_node(const Graph& g, int id, const float* const* in, float* out) {
  const Node& n = g.node(id);
  switch (n.op) {
    case Op::Conv2dEx: conv_fwd(in[0], in[1], n.in.size() > 2 ? in[2] : nullptr, out, conv_geom(g, id)); break;
    case Op::ConvTranspose2d: conv_gx(in[1], in[0], out, n.in.size() > 2 ? in[2] : nullptr, conv_geom(g, id)); break;
    case Op::Conv2dExGradX: conv_gx(in[0], in[1], out, nullptr, conv_geom(g, id)); break;
    case Op::Conv2dExGradW: conv_gw(in[0], in[1], out, conv_geom(g, id)); break;
    case Op::Conv2dExGradB: {
      const auto& s = g.node(n.in[0]).shape;
      conv_gb(in[0], out, s[0], s[1], s[2] * s[3]);
      break;
    }
    default: throw std::logic_error("conv_run_node: not a convolution op");
  }
}

}  // namespace aic::cpu::k
