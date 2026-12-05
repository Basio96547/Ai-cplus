#include "compiler/autodiff_tensor.h"

#include <stdexcept>

#include "core/tensor_ops.h"

namespace aic {
namespace {

// Gradient of a broadcast operand: sum `v` (shape of the op output) over the axes the operand was repeated along.
// The sum keeps the layout of the operand, so it is a plain Reduce node with the operand's shape.
int sum_to(Graph& g, int v, const std::vector<int64_t>& target) {
  if (g.node(v).shape == target) return v;
  return tn_emit(g, Op::Reduce, {v}, target, {tn_broadcast_mask(target, g.node(v).shape), static_cast<int>(TnRed::Sum)}, 1.0f);
}

}  // namespace

void tensor_backward(Graph& g, const Node& n, int i, int dy, const std::vector<char>& needs,
                     const std::function<void(int, int)>& accumulate) {
  const int x = n.in.empty() ? -1 : n.in[0];
  switch (n.op) {
    case Op::Act: {
      const TnAct k = act_kind(n);
      if (k == TnAct::Neg) { accumulate(x, g.scale(dy, -1.0f)); break; }
      const int src = act_grad_reads_output(k) ? i : x;
      accumulate(x, tn_emit(g, Op::ActGrad, {src, dy}, n.shape, {n.attr[0], n.attr[1]}, n.fattr));
      break;
    }
    case Op::BBin: {
      const int a = n.in[0], b = n.in[1];
      const std::vector<int64_t> sa = g.node(a).shape, sb = g.node(b).shape;
      auto times = [&](int p, int q) { return tn_emit(g, Op::BBin, {p, q}, n.shape, {static_cast<int>(TnBin::Mul)}); };
      auto over = [&](int p, int q) { return tn_emit(g, Op::BBin, {p, q}, n.shape, {static_cast<int>(TnBin::Div)}); };
      switch (static_cast<TnBin>(n.attr[0])) {
        case TnBin::Add:
          if (needs[a]) accumulate(a, sum_to(g, dy, sa));
          if (needs[b]) accumulate(b, sum_to(g, dy, sb));
          break;
        case TnBin::Sub:
          if (needs[a]) accumulate(a, sum_to(g, dy, sa));
          if (needs[b]) accumulate(b, g.scale(sum_to(g, dy, sb), -1.0f));
          break;
        case TnBin::Mul:
          if (needs[a]) accumulate(a, sum_to(g, times(dy, b), sa));
          if (needs[b]) accumulate(b, sum_to(g, times(dy, a), sb));
          break;
        case TnBin::Div:  // y = a / b: da = dy / b, db = -dy a / b^2 = -(dy y) / b
          if (needs[a]) accumulate(a, sum_to(g, over(dy, b), sa));
          if (needs[b]) accumulate(b, g.scale(sum_to(g, over(times(dy, i), b), sb), -1.0f));
          break;
      }
      break;
    }
    case Op::Reduce: {
      const std::vector<int64_t> sx = g.node(x).shape;
      const int mask = n.attr[0];
      switch (static_cast<TnRed>(n.attr[1])) {
        case TnRed::Sum: case TnRed::Mean: {  // every element of a group gets the group's gradient (times 1/R for the mean)
          const TnDims s = tn_collapsed_strides(sx, mask);
          accumulate(x, tn_emit(g, Op::Expand, {dy}, sx, {static_cast<int>(s[0]), static_cast<int>(s[1]), static_cast<int>(s[2]), static_cast<int>(s[3]), static_cast<int>(s[4])}, n.fattr));
          break;
        }
        case TnRed::Max: {  // the gradient goes to the first maximum of each group
          const int idx = tn_emit(g, Op::Reduce, {x}, n.shape, {mask, static_cast<int>(TnRed::ArgMax)}, 1.0f);
          accumulate(x, tn_emit(g, Op::ReduceMaxGrad, {idx, dy}, sx, {mask}));
          break;
        }
        case TnRed::ArgMax: break;  // an index: no gradient flows
      }
      break;
    }
    case Op::Expand: {
      int mask = 0;
      const size_t r = n.shape.size();
      for (size_t j = 0; j < r; ++j) if (n.attr[kTnRank - r + j] == 0 && n.shape[j] > 1) mask |= 1 << j;
      const std::vector<int64_t> sx = g.node(x).shape;
      if (mask == 0 && sx == n.shape && n.fattr == 1.0f) accumulate(x, dy);
      else accumulate(x, tn_emit(g, Op::Reduce, {dy}, sx, {mask, static_cast<int>(TnRed::Sum)}, n.fattr));
      break;
    }
    case Op::SoftmaxLast: accumulate(x, tn_emit(g, Op::SoftmaxLastGrad, {i, dy}, n.shape, {n.attr[0]})); break;
    case Op::Permute: {
      TnAttrs inv{};
      for (size_t k = 0; k < n.shape.size(); ++k) inv[static_cast<size_t>(n.attr[k])] = static_cast<int>(k);
      accumulate(x, tn_emit(g, Op::Permute, {dy}, g.node(x).shape, inv));
      break;
    }
    case Op::Concat: {
      const size_t ax = static_cast<size_t>(n.attr[0]);
      int64_t at = 0;
      for (int in : n.in) {
        const std::vector<int64_t> si = g.node(in).shape;
        if (needs[in]) {
          TnAttrs a{};
          a[ax] = static_cast<int>(at);
          accumulate(in, tn_emit(g, Op::Slice, {dy}, si, a));
        }
        at += si[ax];
      }
      break;
    }
    case Op::Slice: {  // zeros everywhere except the window
      TnAttrs a{};
      for (size_t j = 0; j < n.shape.size(); ++j) a[j] = n.attr[j];
      accumulate(x, tn_emit(g, Op::PadConst, {dy}, g.node(x).shape, a, 0.0f));
      break;
    }
    case Op::PadConst: {
      TnAttrs a{};
      for (size_t j = 0; j < n.shape.size(); ++j) a[j] = n.attr[j];
      accumulate(x, tn_emit(g, Op::Slice, {dy}, g.node(x).shape, a));
      break;
    }
    case Op::Flip: accumulate(x, tn_emit(g, Op::Flip, {dy}, n.shape, {n.attr[0]})); break;
    case Op::Roll: {
      const int len = static_cast<int>(n.shape[static_cast<size_t>(n.attr[0])]);
      accumulate(x, tn_emit(g, Op::Roll, {dy}, n.shape, {n.attr[0], (len - n.attr[1]) % len}));
      break;
    }
    case Op::CumSum: accumulate(x, tn_emit(g, Op::CumSum, {dy}, n.shape, {n.attr[0], n.attr[1] ? 0 : 1})); break;
    default: throw std::logic_error("autodiff: op has no backward rule");
  }
}

}  // namespace aic
