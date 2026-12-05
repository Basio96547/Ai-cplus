#include "backends/cpu/kernels_rnn.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace aic::cpu::k {

namespace {
inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}  // namespace

void rnn_seq_forward(const RnnSeqDims& d, const float* xp, const float* w_hh, const float* b_hh, const float* h0, const float* c0, const float* mask, float* P) {
  const int64_t T = d.T, B = d.B, H = d.H, GH = d.GH(), cols = d.cols();
  const int64_t off_prev = H, off_g = 2 * H, off_x = 2 * H + GH;
  std::vector<float> hp(static_cast<size_t>(GH));
  for (int64_t step = 0; step < T; ++step) {
    const int64_t t = d.reverse ? T - 1 - step : step;
    const int64_t pt = d.reverse ? t + 1 : t - 1;
    for (int64_t b = 0; b < B; ++b) {
      const int64_t row = t * B + b;
      float* p = P + row * cols;
      const float* hprev = step == 0 ? (d.has_h0 ? h0 + b * H : nullptr) : P + (pt * B + b) * cols;
      const float* cprev = step == 0 ? (d.has_c0 ? c0 + b * H : nullptr) : P + (pt * B + b) * cols + off_x;
      for (int64_t j = 0; j < H; ++j) p[off_prev + j] = hprev ? hprev[j] : 0.0f;
      if (mask && mask[row] == 0.0f) {  // padded step: hold the state, nothing is computed
        for (int64_t j = 0; j < H; ++j) {
          p[j] = hprev ? hprev[j] : 0.0f;
          p[off_x + j] = (!d.gru && cprev) ? cprev[j] : 0.0f;
        }
        std::fill(p + off_g, p + off_g + GH, 0.0f);
        continue;
      }
      // recurrent part of every gate: W_hh h_prev (+ b_hh)
      for (int64_t g = 0; g < GH; ++g) {
        float acc = b_hh ? b_hh[g] : 0.0f;
        if (hprev) {
          const float* w = w_hh + g * H;
          float s = 0.0f;
          for (int64_t k = 0; k < H; ++k) s += w[k] * hprev[k];
          acc += s;
        }
        hp[static_cast<size_t>(g)] = acc;
      }
      const float* x = xp + row * GH;
      if (!d.gru) {
        for (int64_t j = 0; j < H; ++j) {
          const float i = sigm(x[j] + hp[static_cast<size_t>(j)]), f = sigm(x[H + j] + hp[static_cast<size_t>(H + j)]);
          const float gg = std::tanh(x[2 * H + j] + hp[static_cast<size_t>(2 * H + j)]), o = sigm(x[3 * H + j] + hp[static_cast<size_t>(3 * H + j)]);
          const float c = f * (cprev ? cprev[j] : 0.0f) + i * gg;
          p[j] = o * std::tanh(c);
          p[off_g + j] = i; p[off_g + H + j] = f; p[off_g + 2 * H + j] = gg; p[off_g + 3 * H + j] = o;
          p[off_x + j] = c;
        }
      } else {
        for (int64_t j = 0; j < H; ++j) {
          const float r = sigm(x[j] + hp[static_cast<size_t>(j)]), z = sigm(x[H + j] + hp[static_cast<size_t>(H + j)]);
          const float hn = hp[static_cast<size_t>(2 * H + j)];
          const float n = std::tanh(x[2 * H + j] + r * hn);
          p[j] = (1.0f - z) * n + z * (hprev ? hprev[j] : 0.0f);
          p[off_g + j] = r; p[off_g + H + j] = z; p[off_g + 2 * H + j] = n;
          p[off_x + j] = hn;
        }
      }
    }
  }
}

void rnn_seq_backward(const RnnSeqDims& d, const float* P, const float* w_hh, const float* c0, const float* mask, const float* dP, float* D) {
  const int64_t T = d.T, B = d.B, H = d.H, GH = d.GH(), cols = d.cols(), W2 = d.w2();
  const int64_t off_prev = H, off_g = 2 * H, off_x = 2 * H + GH;
  std::memset(D, 0, static_cast<size_t>((T + 1) * B * W2) * sizeof(float));
  std::vector<float> dpre(static_cast<size_t>(GH)), dhp(static_cast<size_t>(GH)), dh_total(static_cast<size_t>(H)), dc_total(static_cast<size_t>(H));
  for (int64_t step = T - 1; step >= 0; --step) {
    const int64_t t = d.reverse ? T - 1 - step : step;
    const int64_t pt = d.reverse ? t + 1 : t - 1;
    for (int64_t b = 0; b < B; ++b) {
      const int64_t row = t * B + b;
      const float* p = P + row * cols;
      const float* dp = dP + row * cols;
      float* dh_carry = D + (T * B + b) * W2;  // [d_h0 | d_c0] rows double as the carried gradients
      float* dc_carry = dh_carry + H;
      for (int64_t j = 0; j < H; ++j) {
        dh_total[static_cast<size_t>(j)] = dp[j] + dh_carry[j];
        dc_total[static_cast<size_t>(j)] = dc_carry[j] + (d.gru ? 0.0f : dp[off_x + j]);
      }
      if (mask && mask[row] == 0.0f) {  // held state: the gradient passes straight through
        for (int64_t j = 0; j < H; ++j) { dh_carry[j] = dh_total[static_cast<size_t>(j)]; dc_carry[j] = dc_total[static_cast<size_t>(j)]; }
        continue;
      }
      float* out = D + row * W2;
      if (!d.gru) {
        const float* cprev = step == 0 ? (d.has_c0 ? c0 + b * H : nullptr) : P + (pt * B + b) * cols + off_x;
        for (int64_t j = 0; j < H; ++j) {
          const float i = p[off_g + j], f = p[off_g + H + j], g = p[off_g + 2 * H + j], o = p[off_g + 3 * H + j], c = p[off_x + j];
          const float tc = std::tanh(c), dh = dh_total[static_cast<size_t>(j)];
          const float dc = dc_total[static_cast<size_t>(j)] + dh * o * (1.0f - tc * tc);
          out[j] = dc * g * i * (1.0f - i);
          out[H + j] = dc * (cprev ? cprev[j] : 0.0f) * f * (1.0f - f);
          out[2 * H + j] = dc * i * (1.0f - g * g);
          out[3 * H + j] = dh * tc * o * (1.0f - o);
          dc_carry[j] = dc * f;
        }
        std::fill(dh_carry, dh_carry + H, 0.0f);
        for (int64_t g = 0; g < GH; ++g) {
          const float dg = out[g];
          if (dg == 0.0f) continue;
          const float* w = w_hh + g * H;
          for (int64_t k = 0; k < H; ++k) dh_carry[k] += dg * w[k];
        }
      } else {
        const float* hprev = p + off_prev;
        for (int64_t j = 0; j < H; ++j) {
          const float r = p[off_g + j], z = p[off_g + H + j], n = p[off_g + 2 * H + j], hn = p[off_x + j], dh = dh_total[static_cast<size_t>(j)];
          const float dz = dh * (hprev[j] - n) * z * (1.0f - z);
          const float dn = dh * (1.0f - z) * (1.0f - n * n);
          const float dr = dn * hn * r * (1.0f - r);
          out[j] = dr; out[H + j] = dz; out[2 * H + j] = dn;
          out[GH + j] = dr; out[GH + H + j] = dz; out[GH + 2 * H + j] = dn * r;
          dh_carry[j] = dh * z;  // direct path through the update gate
        }
        for (int64_t g = 0; g < GH; ++g) {
          const float dg = out[GH + g];
          if (dg == 0.0f) continue;
          const float* w = w_hh + g * H;
          for (int64_t k = 0; k < H; ++k) dh_carry[k] += dg * w[k];
        }
      }
    }
  }
}

}  // namespace aic::cpu::k

namespace aic::cpu {

void run_rnn_node(const Graph& g, const Node& n, const float* const* in, float* out) {
  (void)g;
  const RnnSeqDims d = rnn_seq_dims(n);
  switch (n.op) {
    case Op::RnnSeq:
      k::rnn_seq_forward(d, in[0], in[1], d.has_bhh ? in[d.in_bhh()] : nullptr, d.has_h0 ? in[d.in_h0()] : nullptr, d.has_c0 ? in[d.in_c0()] : nullptr,
                         d.has_mask ? in[d.in_mask()] : nullptr, out);
      break;
    case Op::RnnSeqGrad:
      k::rnn_seq_backward(d, in[0], in[1], d.has_c0 ? in[d.g_c0()] : nullptr, d.has_mask ? in[d.g_mask()] : nullptr, in[d.g_dp()], out);
      break;
    default: throw std::logic_error("cpu: not a recurrent sequence op");
  }
}

}  // namespace aic::cpu
