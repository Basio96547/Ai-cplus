#pragma once
// CPU kernels of the encoder backward (LayerNorm, exact GELU, bidirectional masked attention). Forward kernels
// stay in kernels.cpp. Everything accumulates in double: BERT's eps is 1e-12, so a nearly constant row has
// rs = 1/sqrt(var + eps) ~ 1e6 and float sums would leave only rounding noise.
#include <cstdint>

#include "backends/cpu/kernels.h"  // BidirDims

namespace aic::cpu::k {

// Number of valid keys of sequence b: the float count rounded and clamped to 0..T (NaN counts as 0). Same rule as the
// forward kernels (kernels.cpp and the OpenCL attn_bidir), so forward and backward always mask the same keys.
inline int bidir_valid_keys(float len, int T) {
  if (!(len > 0.0f)) return 0;
  return len >= static_cast<float>(T) ? T : static_cast<int>(len + 0.5f);
}

// y = (x - mean) * rs * gamma + beta with rs = 1/sqrt(var + eps) (population variance):
//   dx = rs * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat)),  dxhat = dy * gamma
//   dgamma = sum over rows of dy * xhat;  dbeta = sum over rows of dy (SumRows)
void layernorm_gx(const float* x, const float* gamma, const float* dy, float* dx, int64_t R, int64_t H, float eps);
void layernorm_gw(const float* x, const float* dy, float* dgamma, int64_t R, int64_t H, float eps);

// d/dx of 0.5*x*(1+erf(x/sqrt 2)) = Phi(x) + x*phi(x), times dy. Phi through erfc (no cancellation in the negative tail).
void gelu_grad(const float* x, const float* dy, float* dx, int64_t n);

// Bidirectional attention backward. Forward: o = softmax_s(q.k_s / sqrt(D)) v over the valid keys s < lens[b] of each
// sequence (padded query rows attend to them too). With P the attention weights, rowdot = sum_d dO*O:
//   dS(r,s) = P(r,s) * (dO_r . v_s - rowdot_r)    dq_r = sc * sum_s dS k_s    dk_s = sc * sum_r dS q_r    dv_s = sum_r P dO_r
// dk / dv of a padded key row (s >= lens[b]) are exactly 0, and so is everything of a sequence with lens[b] == 0.
// lse = log sum_s exp(score) of each (row, head), from attn_bidir_lse.
void attn_bidir_lse(const float* q, const float* k, const float* lens, float* lse, const BidirDims& d);
void attn_bidir_gq(const float* q, const float* k, const float* v, const float* lens, const float* lse, const float* dO, const float* rowdot, float* dq, const BidirDims& d);
void attn_bidir_gk(const float* q, const float* k, const float* v, const float* lens, const float* lse, const float* dO, const float* rowdot, float* dk, const BidirDims& d);
void attn_bidir_gv(const float* q, const float* k, const float* lens, const float* lse, const float* dO, float* dv, const BidirDims& d);

}  // namespace aic::cpu::k
