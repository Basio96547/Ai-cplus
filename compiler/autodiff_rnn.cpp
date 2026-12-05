#include "compiler/autodiff_rnn.h"

#include "core/graph_rnn.h"

namespace aic {

void rnn_seq_node_backward(Graph& g, int id, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  const RnnSeqDims d = rnn_seq_dims(n);
  const int64_t TB = d.T * d.B, H = d.H, GH = d.GH();
  const int xp = n.in[0], w_hh = n.in[1];
  const int c0 = d.has_c0 ? n.in[static_cast<size_t>(d.in_c0())] : -1, mask = d.has_mask ? n.in[static_cast<size_t>(d.in_mask())] : -1;
  const int b_hh = d.has_bhh ? n.in[static_cast<size_t>(d.in_bhh())] : -1, h0 = d.has_h0 ? n.in[static_cast<size_t>(d.in_h0())] : -1;
  // gradient nodes are only worth building for inputs that lead to a trainable parameter
  const bool need_x = needs[static_cast<size_t>(xp)], need_w = needs[static_cast<size_t>(w_hh)], need_b = b_hh >= 0 && needs[static_cast<size_t>(b_hh)];
  const bool need_h0 = h0 >= 0 && needs[static_cast<size_t>(h0)], need_c0 = c0 >= 0 && needs[static_cast<size_t>(c0)];
  std::vector<int> in{id, w_hh};
  if (c0 >= 0) in.push_back(c0);
  if (mask >= 0) in.push_back(mask);
  in.push_back(dy);
  const int D = g.add_node(Op::RnnSeqGrad, std::move(in), {(d.T + 1) * d.B, d.w2()}, {n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4]}, 0.0f);
  const int rows = g.slice(D, 0, 0, TB);  // [T*B, w2]
  if (need_x) accumulate(xp, d.gru ? g.slice(rows, 1, 0, GH) : rows);
  if (need_w || need_b) {
    const int d_hp = d.gru ? g.slice(rows, 1, GH, GH) : rows;
    if (need_w) accumulate(w_hh, g.matmul(d_hp, g.slice(id, 1, H, H), true, false));  // d_hp^T h_prev : [G*H, H]
    if (need_b) accumulate(b_hh, g.add_node(Op::SumRows, {d_hp}, {GH}));
  }
  if (need_h0 || need_c0) {
    const int carry = g.slice(D, 0, TB, d.B);  // [B, w2]: columns [0,H) d_h0, [H,2H) d_c0
    if (need_h0) accumulate(h0, g.slice(carry, 1, 0, H));
    if (need_c0) accumulate(c0, g.slice(carry, 1, H, H));
  }
}

}  // namespace aic
