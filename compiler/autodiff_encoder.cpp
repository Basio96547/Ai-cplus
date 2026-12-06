#include "compiler/autodiff_encoder.h"

#include <stdexcept>

namespace aic {

void encoder_backward(Graph& g, int i, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate) {
  const Node n = g.node(i);  // copy: add_node may reallocate
  switch (n.op) {
    case Op::LayerNorm: {
      const int x = n.in[0], gamma = n.in[1], beta = n.in[2];
      if (needs[x]) accumulate(x, g.add_node(Op::LayerNormGradX, {x, gamma, dy}, n.shape, {}, n.fattr));
      if (needs[gamma]) accumulate(gamma, g.add_node(Op::LayerNormGradGamma, {x, dy}, g.node(gamma).shape, {}, n.fattr));
      if (needs[beta]) accumulate(beta, g.add_node(Op::SumRows, {dy}, g.node(beta).shape));
      break;
    }
    case Op::Gelu:
      accumulate(n.in[0], g.add_node(Op::GeluGrad, {n.in[0], dy}, n.shape));
      break;
    case Op::AttnBidir: {
      const int q = n.in[0], k = n.in[1], v = n.in[2], lens = n.in[3];
      const int T = n.attr[0], H = n.attr[1], D = n.attr[2];
      const std::vector<int64_t> rows{n.shape[0] * H};
      const bool dqk = needs[q] || needs[k];
      if (!dqk && !needs[v]) break;
      const int lse = g.add_node(Op::AttnBidirLse, {q, k, lens}, rows, {T, H, D});
      if (dqk) {
        // rowdot = sum_d dO * O per (row, head): the existing attention op, with KV = H (it only reads T, H and D)
        const int rd = g.add_node(Op::AttnRowDot, {dy, i}, rows, {T, H, H, D});
        if (needs[q]) accumulate(q, g.add_node(Op::AttnBidirGradQ, {q, k, v, lens, lse, dy, rd}, g.node(q).shape, {T, H, D}));
        if (needs[k]) accumulate(k, g.add_node(Op::AttnBidirGradK, {q, k, v, lens, lse, dy, rd}, g.node(k).shape, {T, H, D}));
      }
      if (needs[v]) accumulate(v, g.add_node(Op::AttnBidirGradV, {q, k, lens, lse, dy}, g.node(v).shape, {T, H, D}));
      break;
    }
    default: throw std::logic_error("autodiff: not an encoder op");
  }
}

}  // namespace aic
