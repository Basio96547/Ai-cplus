#include "nn/recurrent_fused.h"

#include <stdexcept>

namespace aic::nn {

// One RnnSeq node per layer and direction (core/graph_rnn.h): the input projection of all steps is one GEMM (+ bias), the whole
// time loop is the node, the outputs and final states are slices of its packed result.
FusedDir run_fused_direction(Graph& g, const RnnConfig& cfg, int w_ih, int w_hh, int b_ih, int b_hh, int x_tm, int mask_tm, int h0, int c0, bool reverse) {
  const int T = cfg.seq, B = cfg.batch, H = cfg.hidden_size;
  const bool lstm = cfg.kind == RnnKind::Lstm;
  int xp = g.matmul(x_tm, w_ih, false, true);  // [T*B, G*H]
  if (cfg.bias) xp = g.add_bias(xp, lstm ? g.add(b_ih, b_hh) : b_ih);
  const int P = g.rnn_seq(lstm ? 0 : 1, reverse, xp, w_hh, (!lstm && cfg.bias) ? b_hh : -1, h0, c0, mask_tm, T, B, H);
  const int hs = g.slice(P, 1, 0, H);  // [T*B, H]: the state after every step, held through padded steps
  FusedDir r;
  r.y_tm = mask_tm >= 0 ? g.bmul(mask_tm, hs) : hs;  // padded steps output 0 (pad_packed_sequence)
  const int64_t last = reverse ? 0 : static_cast<int64_t>(T - 1) * B;  // the last step in loop order
  r.h = g.slice(hs, 0, last, B);
  if (lstm) r.c = g.slice(g.slice(P, 1, 2 * H + 4 * H, H), 0, last, B);
  return r;
}

}  // namespace aic::nn
