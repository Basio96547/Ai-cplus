// OpenCL C kernels of the fused recurrent sequence ops (every name starts with rnn_). Oracle: backends/cpu/kernels_rnn.cpp (same
// math, float); definitions and buffer layouts: core/graph_rnn.h.
//
// One persistent work-group per RNN_RB = 4 batch rows runs the WHOLE time loop of one direction of one layer: a graph step costs
// ~25 forward + ~40 backward tiny kernels when unrolled, here a layer is one launch forward and one backward. Inside the group the
// lanes stride over the hidden units; every lane computes all gates of "its" units for the group's batch rows with k-outer loops, so
// each recurrent weight is loaded once per step and used for all 4 rows (weights of neighbouring lanes are H floats apart, so they
// come from the cache, not from coalesced loads: the price of keeping one kernel for any H). The state exchange between steps goes
// through the output buffer itself (the hs block of P) with a global-memory barrier per step, so H is limited by nothing but the
// device's work-group size, not by local memory. No atomics: the result is deterministic.
//
// Backward walks the steps in reverse. Phase A (per lane, per owned unit) turns the incoming gradients into the gate gradients and
// writes them to D; after the barrier phase B (per lane, per owned unit k) forms dh_prev[k] = sum_g d_gate[g] W_hh[g][k], reading
// W_hh coalesced across lanes. The gradients carried between steps live in the last B rows of D, which become d_h0 / d_c0 at the end.
namespace aic::cl {
extern const char* const kRnnKernelSource;
const char* const kRnnKernelSource = R"CLC(
#define RNN_RB 4

inline float rnn_sig(float x) { return 1.0f / (1.0f + exp(-x)); }

__kernel void rnn_fwd(const int gru, const int flags, const int T, const int B, const int H,
                      __global const float* xp, __global const float* whh, __global const float* bhh,
                      __global const float* h0, __global const float* c0, __global const float* mask, __global float* P) {
  const int G = gru ? 3 : 4, GH = G * H, cols = (G + 3) * H;
  const int off_prev = H, off_g = 2 * H, off_x = 2 * H + GH;
  const int reverse = flags & 1, has_b = (flags >> 1) & 1, has_h0 = (flags >> 2) & 1, has_c0 = (flags >> 3) & 1, has_m = (flags >> 4) & 1;
  const int b0 = (int)get_group_id(0) * RNN_RB;
  const int nb = min(RNN_RB, B - b0);
  const int lid = (int)get_local_id(0), LW = (int)get_local_size(0);
  for (int step = 0; step < T; ++step) {
    const int t = reverse ? T - 1 - step : step;
    const int pt = reverse ? t + 1 : t - 1;
    const int zero_state = (step == 0 && !has_h0);
    for (int j = lid; j < H; j += LW) {
      float acc[RNN_RB][4];
      for (int bi = 0; bi < RNN_RB; ++bi) for (int g = 0; g < 4; ++g) acc[bi][g] = 0.0f;
      if (has_b) for (int g = 0; g < G; ++g) { const float bv = bhh[g * H + j]; for (int bi = 0; bi < RNN_RB; ++bi) acc[bi][g] = bv; }
      if (!zero_state) {
        for (int k = 0; k < H; ++k) {
          const float w0 = whh[j * H + k], w1 = whh[(H + j) * H + k], w2 = whh[(2 * H + j) * H + k];
          const float w3 = gru ? 0.0f : whh[(3 * H + j) * H + k];
          for (int bi = 0; bi < RNN_RB; ++bi) {
            if (bi < nb) {
              const float hk = step == 0 ? h0[(b0 + bi) * H + k] : P[(pt * B + b0 + bi) * cols + k];
              acc[bi][0] += w0 * hk; acc[bi][1] += w1 * hk; acc[bi][2] += w2 * hk; acc[bi][3] += w3 * hk;
            }
          }
        }
      }
      for (int bi = 0; bi < RNN_RB; ++bi) {
        if (bi >= nb) continue;
        const int b = b0 + bi, row = t * B + b;
        __global float* p = P + row * cols;
        const float m = has_m ? mask[row] : 1.0f;
        const float hv = zero_state ? 0.0f : (step == 0 ? h0[b * H + j] : P[(pt * B + b) * cols + j]);
        float cp = 0.0f;
        if (!gru) cp = step == 0 ? (has_c0 ? c0[b * H + j] : 0.0f) : P[(pt * B + b) * cols + off_x + j];
        p[off_prev + j] = hv;
        if (m == 0.0f) {  // padded step: hold the state
          p[j] = hv;
          p[off_x + j] = cp;
          for (int g = 0; g < G; ++g) p[off_g + g * H + j] = 0.0f;
          continue;
        }
        __global const float* x = xp + row * GH;
        if (!gru) {
          const float i = rnn_sig(x[j] + acc[bi][0]), f = rnn_sig(x[H + j] + acc[bi][1]);
          const float gg = tanh(x[2 * H + j] + acc[bi][2]), o = rnn_sig(x[3 * H + j] + acc[bi][3]);
          const float c = f * cp + i * gg;
          p[j] = o * tanh(c);
          p[off_g + j] = i; p[off_g + H + j] = f; p[off_g + 2 * H + j] = gg; p[off_g + 3 * H + j] = o;
          p[off_x + j] = c;
        } else {
          const float r = rnn_sig(x[j] + acc[bi][0]), z = rnn_sig(x[H + j] + acc[bi][1]);
          const float hn = acc[bi][2];
          const float n = tanh(x[2 * H + j] + r * hn);
          p[j] = (1.0f - z) * n + z * hv;
          p[off_g + j] = r; p[off_g + H + j] = z; p[off_g + 2 * H + j] = n;
          p[off_x + j] = hn;
        }
      }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
}

__kernel void rnn_bwd(const int gru, const int flags, const int T, const int B, const int H,
                      __global const float* P, __global const float* whh, __global const float* c0, __global const float* mask,
                      __global const float* dP, __global float* D) {
  const int G = gru ? 3 : 4, GH = G * H, cols = (G + 3) * H, W2 = gru ? 6 * H : 4 * H;
  const int off_prev = H, off_g = 2 * H, off_x = 2 * H + GH;
  const int reverse = flags & 1, has_c0 = (flags >> 3) & 1, has_m = (flags >> 4) & 1;
  const int b0 = (int)get_group_id(0) * RNN_RB;
  const int nb = min(RNN_RB, B - b0);
  const int lid = (int)get_local_id(0), LW = (int)get_local_size(0);
  // the carry rows (also the d_h0 / d_c0 outputs): lane `lid` zeroes the columns it later owns, so no barrier is needed
  for (int bi = 0; bi < nb; ++bi)
    for (int c = lid; c < W2; c += LW) D[(T * B + b0 + bi) * W2 + c] = 0.0f;
  for (int step = T - 1; step >= 0; --step) {
    const int t = reverse ? T - 1 - step : step;
    const int pt = reverse ? t + 1 : t - 1;
    // phase A: gate gradients of the owned units
    for (int j = lid; j < H; j += LW) {
      for (int bi = 0; bi < nb; ++bi) {
        const int b = b0 + bi, row = t * B + b;
        __global const float* p = P + row * cols;
        __global const float* dp = dP + row * cols;
        __global float* carry = D + (T * B + b) * W2;
        __global float* out = D + row * W2;
        const float dh_tot = dp[j] + carry[j];
        const float dc_tot = carry[H + j] + (gru ? 0.0f : dp[off_x + j]);
        const float m = has_m ? mask[row] : 1.0f;
        if (m == 0.0f) {  // held state: the gradient passes straight through
          carry[j] = dh_tot; carry[H + j] = dc_tot;
          for (int g = 0; g < (gru ? 6 : 4); ++g) out[g * H + j] = 0.0f;
          continue;
        }
        if (!gru) {
          const float cp = step == 0 ? (has_c0 ? c0[b * H + j] : 0.0f) : P[(pt * B + b) * cols + off_x + j];
          const float i = p[off_g + j], f = p[off_g + H + j], g = p[off_g + 2 * H + j], o = p[off_g + 3 * H + j], c = p[off_x + j];
          const float tc = tanh(c);
          const float dc = dc_tot + dh_tot * o * (1.0f - tc * tc);
          out[j] = dc * g * i * (1.0f - i);
          out[H + j] = dc * cp * f * (1.0f - f);
          out[2 * H + j] = dc * i * (1.0f - g * g);
          out[3 * H + j] = dh_tot * tc * o * (1.0f - o);
          carry[H + j] = dc * f;
        } else {
          const float r = p[off_g + j], z = p[off_g + H + j], n = p[off_g + 2 * H + j], hn = p[off_x + j], hp = p[off_prev + j];
          const float dz = dh_tot * (hp - n) * z * (1.0f - z);
          const float dn = dh_tot * (1.0f - z) * (1.0f - n * n);
          const float dr = dn * hn * r * (1.0f - r);
          out[j] = dr; out[H + j] = dz; out[2 * H + j] = dn;
          out[GH + j] = dr; out[GH + H + j] = dz; out[GH + 2 * H + j] = dn * r;
          carry[j] = dh_tot * z;  // direct path through the update gate; phase B adds the recurrent matrix part
        }
      }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    // phase B: dh_prev[k] = sum over gate rows of d_gate * W_hh[row][k]
    for (int k = lid; k < H; k += LW) {
      float s[RNN_RB];
      for (int bi = 0; bi < RNN_RB; ++bi) s[bi] = 0.0f;
      const int goff = gru ? GH : 0;
      for (int g = 0; g < GH; ++g) {
        const float w = whh[g * H + k];
        for (int bi = 0; bi < RNN_RB; ++bi)
          if (bi < nb) s[bi] += D[(t * B + b0 + bi) * W2 + goff + g] * w;
      }
      for (int bi = 0; bi < nb; ++bi) {
        const int b = b0 + bi, row = t * B + b;
        if (has_m && mask[row] == 0.0f) continue;  // carry already holds the passed-through gradient
        D[(T * B + b) * W2 + k] = (gru ? D[(T * B + b) * W2 + k] : 0.0f) + s[bi];
      }
    }
  }
}
)CLC";
}  // namespace aic::cl
