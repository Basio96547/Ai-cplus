#pragma once
// Fused recurrent sequence ops: the whole time loop of one direction of one LSTM / GRU layer as ONE graph node (and one
// backward node), instead of ~15 nodes per time step. Same numbers as the unrolled layer of nn/recurrent.cpp (tests compare both
// with each other and with PyTorch); the point is graph size and kernel launches (measured in tests/test_recurrent.cpp).
//
//   RnnSeq      in:  xp[T*B, G*H]  the input projection x W_ih^T + b_ih of every step (time-major rows t*B + b), computed by
//                                  ordinary matmul / add_bias nodes (for LSTM b_hh is folded into it, so the node has no b_hh)
//                    w_hh[G*H, H]  recurrent weights (torch layout, gate blocks i,f,g,o or r,z,n)
//                    [b_hh[G*H]]   GRU only: the hidden bias, applied to the recurrent part (the n gate's sits inside r * (...))
//                    [h0[B,H]] [c0[B,H]]  initial states (absent = zeros)
//                    [mask[T*B,1]] 1 = real step, 0 = padded step: the state is held and the gates are not computed
//                out: P[T*B, (G+3)*H], one row per (t, b) with column blocks
//                    hs     [0, H)            state after the step (held through padded steps)
//                    hprev  [H, 2H)           state before the step (input of the W_hh gradient)
//                    gates  [2H, 2H + G*H)    activated gates: i,f,g,o (LSTM) or r,z,n (GRU); 0 on padded steps
//                    extra  [2H+G*H, 3H+G*H)  LSTM: cell state c after the step; GRU: W_hn h + b_hn
//                attrs: attr0 = kind (0 LSTM, 1 GRU), attr1 = flags (RnnFlag bits), attr2 = T, attr3 = B, attr4 = H
//                The direction runs t = 0..T-1, or T-1..0 with RnnFlag::Reverse; a padded step of the reverse direction holds the
//                initial state until the first real step (like pack_padded_sequence).
//   RnnSeqGrad  in:  P, w_hh, [c0 if flagged], [mask if flagged], dP  (dP: gradient of P; only the hs block and, for LSTM, the c
//                    block of `extra` are read: they are the only blocks the rest of the graph consumes)
//                out: D[(T+1)*B, W2] with W2 = 4H (LSTM) or 6H (GRU). Rows t*B + b: gradients of the gate pre-activations,
//                    LSTM [d_i, d_f, d_g, d_o]; GRU [d_r, d_z, d_n | d_r, d_z, d_hn] (first half = gradient of xp, second half of
//                    the recurrent pre-activation W_hh h + b_hh). Rows T*B + b: [d_h0 | d_c0] (columns [0,H) and [H,2H)).
//                    Weight / bias gradients are ordinary nodes built by compiler/autodiff_rnn.cpp:
//                    d_w_hh = d_hp^T hprev, d_b_hh = sum over rows of d_hp, d_xp = the first half.
//
// Masks must be exactly 0 or 1 (any non-zero value counts as 1). CPU executor: backends/cpu/kernels_rnn.cpp (float, the oracle);
// OpenCL: backends/adreno/kernels_rnn_src.cpp (one persistent work-group per 4 batch rows runs the whole sequence).
#include <cstdint>

#include "core/graph.h"

namespace aic {

enum RnnFlag : int { kRnnReverse = 1, kRnnHasBhh = 2, kRnnHasH0 = 4, kRnnHasC0 = 8, kRnnHasMask = 16 };

inline bool is_rnn_seq_op(Op op) { return op == Op::RnnSeq || op == Op::RnnSeqGrad; }

struct RnnSeqDims {
  bool gru = false, reverse = false, has_bhh = false, has_h0 = false, has_c0 = false, has_mask = false;
  int64_t T = 0, B = 0, H = 0;
  int64_t G() const { return gru ? 3 : 4; }
  int64_t GH() const { return G() * H; }
  int64_t cols() const { return (G() + 3) * H; }          // width of P
  int64_t w2() const { return gru ? 6 * H : 4 * H; }      // width of D
  // input positions of RnnSeq: xp 0, w_hh 1, then the flagged optional ones in the order b_hh, h0, c0, mask
  int in_bhh() const { return 2; }
  int in_h0() const { return 2 + has_bhh; }
  int in_c0() const { return 2 + has_bhh + has_h0; }
  int in_mask() const { return 2 + has_bhh + has_h0 + has_c0; }
  // input positions of RnnSeqGrad: P 0, w_hh 1, then c0, mask when flagged, dP last
  int g_c0() const { return 2; }
  int g_mask() const { return 2 + has_c0; }
  int g_dp() const { return 2 + has_c0 + has_mask; }
};
// Dimensions of an RnnSeq / RnnSeqGrad node (reads the attributes only).
RnnSeqDims rnn_seq_dims(const Node& n);

}  // namespace aic
