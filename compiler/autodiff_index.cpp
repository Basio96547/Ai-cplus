#include "compiler/autodiff_index.h"

#include <stdexcept>

namespace aic {

std::vector<std::pair<int, int>> index_backward(Graph& g, const Node& n, int id, int dy, const std::vector<char>& needs) {
  std::vector<std::pair<int, int>> out;
  switch (n.op) {
    case Op::GatherRows:  // y = x[idx]  ->  dx = scatter_add(dy, idx) (rows picked several times add up)
      if (needs[n.in[0]]) out.emplace_back(n.in[0], g.scatter_add(dy, n.in[1], static_cast<int>(g.node(n.in[0]).shape[0])));
      break;
    case Op::ScatterAdd:  // y[r] = sum_{idx[e]=r} src[e]  ->  dsrc[e] = dy[idx[e]]
      if (needs[n.in[0]]) out.emplace_back(n.in[0], g.gather_rows(dy, n.in[1]));
      break;
    case Op::SegmentSoftmax:
      if (needs[n.in[0]]) out.emplace_back(n.in[0], g.add_node(Op::SegmentSoftmaxGrad, {id, dy, n.in[1]}, n.shape, n.attr[0]));
      break;
    case Op::SegmentMax:
      if (needs[n.in[0]]) out.emplace_back(n.in[0], g.add_node(Op::SegmentMaxGrad, {n.in[0], n.in[1], dy}, g.node(n.in[0]).shape, n.attr[0]));
      break;
    case Op::MaskedFill:  // masked positions were overwritten by a constant: no gradient there
      if (needs[n.in[0]]) out.emplace_back(n.in[0], g.add_node(Op::MaskKeep, {n.in[1], dy}, n.shape, n.attr[0], 0));
      break;
    case Op::Where:
      if (needs[n.in[1]]) out.emplace_back(n.in[1], g.add_node(Op::MaskKeep, {n.in[0], dy}, n.shape, n.attr[0], 1));
      if (needs[n.in[2]]) out.emplace_back(n.in[2], g.add_node(Op::MaskKeep, {n.in[0], dy}, n.shape, n.attr[0], 0));
      break;
    default: throw std::logic_error("autodiff: not an index op");
  }
  return out;
}

}  // namespace aic
