// Backward of cross-attention, recomputing the softmax rows from (q, k, lse) like the Attention family does, so no
// [Tq, Tk] matrix is ever stored (Tk = 1500 for a Whisper encoder):
//   lse   = XAttnLse(q, k [, lens])               rd = XAttnRowDot(dO, O)
//   dq    = XAttnGradQ(q, k, v, lse, dO, rd)      dk = XAttnGradK(q, k, v, lse, dO, rd)      dv = XAttnGradV(q, k, lse, dO)
// `lens` is appended as the last input of every node whose forward had it. It is a count, it gets no gradient.
#include "compiler/autodiff_xattn.h"

#include "core/xattn.h"

namespace aic {

void xattn_backward(Graph& g, const Node& n, int id, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate) {
  const int q = n.in[0], k = n.in[1], v = n.in[2];
  const XAttnDims d = xattn_dims(n);
  const int lens = d.has_lens ? n.in[3] : -1;
  const std::initializer_list<int> attrs{n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4], n.attr[5], n.attr[6], n.attr[7]};
  const auto with_lens = [&](std::vector<int> in) { if (lens >= 0) in.push_back(lens); return in; };
  const std::vector<int64_t> rows{d.rows() * d.H};
  if (!needs[q] && !needs[k] && !needs[v]) return;
  const int lse = g.add_node(Op::XAttnLse, with_lens({q, k}), rows, attrs, n.fattr);
  if (needs[q] || needs[k]) {
    const int rd = g.add_node(Op::XAttnRowDot, {dy, id}, rows, attrs, n.fattr);
    if (needs[q]) accumulate(q, g.add_node(Op::XAttnGradQ, with_lens({q, k, v, lse, dy, rd}), g.node(q).shape, attrs, n.fattr));
    if (needs[k]) accumulate(k, g.add_node(Op::XAttnGradK, with_lens({q, k, v, lse, dy, rd}), g.node(k).shape, attrs, n.fattr));
  }
  if (needs[v]) accumulate(v, g.add_node(Op::XAttnGradV, with_lens({q, k, lse, dy}), g.node(v).shape, attrs, n.fattr));
}

}  // namespace aic
