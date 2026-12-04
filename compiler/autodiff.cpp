#include "compiler/autodiff.h"

#include <stdexcept>

namespace aic {

GradResult build_backward(Graph& g, int loss) {
  const int n_fwd = static_cast<int>(g.size());
  if (loss < 0 || loss >= n_fwd) throw std::invalid_argument("autodiff: bad loss node");

  // 1. which forward values need a gradient: trainable params and anything computed from them.
  std::vector<char> needs(static_cast<size_t>(n_fwd), 0);
  for (int i = 0; i < n_fwd; ++i) {
    const Node& n = g.node(i);
    if (n.op == Op::Param) needs[i] = n.trainable;
    else for (int in : n.in) needs[i] = needs[i] || needs[in];
  }
  if (!needs[loss]) throw std::invalid_argument("autodiff: loss does not depend on any trainable param");

  // 2. reverse sweep; grad[i] = node holding d(loss)/d(value i), or -1.
  std::vector<int> grad(static_cast<size_t>(n_fwd), -1);
  auto accumulate = [&](int target, int contribution) {
    if (grad[target] < 0) grad[target] = contribution;
    else grad[target] = g.add_node(Op::Add, {grad[target], contribution}, g.node(target).shape);
  };

  for (int i = loss; i >= 0; --i) {
    const Node n = g.node(i);  // copy: add_node may reallocate
    if (!needs[i]) continue;
    if (i == loss) {
      // the loss ops emit d/d(input) directly (seed = 1)
      if (n.op == Op::SoftmaxCE) accumulate(n.in[0], g.add_node(Op::SoftmaxCEGrad, {n.in[0], n.in[1]}, g.node(n.in[0]).shape));
      else if (n.op == Op::Mse) {
        // d/dpred = 2(pred-target)/n; d/dtarget = 2(target-pred)/n = MseGrad with swapped operands
        if (needs[n.in[0]]) accumulate(n.in[0], g.add_node(Op::MseGrad, {n.in[0], n.in[1]}, g.node(n.in[0]).shape));
        if (needs[n.in[1]]) accumulate(n.in[1], g.add_node(Op::MseGrad, {n.in[1], n.in[0]}, g.node(n.in[1]).shape));
      } else throw std::invalid_argument("autodiff: loss must be SoftmaxCE or Mse");
      continue;
    }
    const int dy = grad[i];
    if (dy < 0) continue;  // does not influence the loss
    switch (n.op) {
      case Op::MatMul: {
        const int a = n.in[0], b = n.in[1];
        const bool ta = n.attr[0], tb = n.attr[1];
        // Y = op(A) op(B).  dop(A) = dY op(B)^T ; dop(B) = op(A)^T dY.  Fold the transposes into flags.
        if (needs[a]) {
          // dA = ta ? op(B) dY^T : dY op(B)^T
          int d = ta ? g.matmul(b, dy, tb, true) : g.matmul(dy, b, false, !tb);
          accumulate(a, d);
        }
        if (needs[b]) {
          // dB = tb ? dY^T op(A) : op(A)^T dY
          int d = tb ? g.matmul(dy, a, true, ta) : g.matmul(a, dy, !ta, false);
          accumulate(b, d);
        }
        break;
      }
      case Op::AddBias:
        if (needs[n.in[0]]) accumulate(n.in[0], dy);  // alias: same value, no copy node
        if (needs[n.in[1]]) accumulate(n.in[1], g.add_node(Op::SumRows, {dy}, g.node(n.in[1]).shape));
        break;
      case Op::Relu: accumulate(n.in[0], g.add_node(Op::ReluGrad, {n.in[0], dy}, n.shape)); break;
      case Op::Tanh: accumulate(n.in[0], g.add_node(Op::TanhGrad, {i, dy}, n.shape)); break;
      case Op::Reshape: accumulate(n.in[0], g.add_node(Op::Reshape, {dy}, g.node(n.in[0]).shape)); break;
      case Op::MaxPool2: accumulate(n.in[0], g.add_node(Op::MaxPool2Grad, {n.in[0], dy}, g.node(n.in[0]).shape)); break;
      case Op::Conv2d: {
        const int x = n.in[0], w = n.in[1], b = n.in[2], pad = n.attr[0];
        if (needs[x]) accumulate(x, g.add_node(Op::Conv2dGradX, {w, dy}, g.node(x).shape, pad));
        if (needs[w]) accumulate(w, g.add_node(Op::Conv2dGradW, {x, dy}, g.node(w).shape, pad));
        if (needs[b]) accumulate(b, g.add_node(Op::Conv2dGradB, {dy}, g.node(b).shape));
        break;
      }
      case Op::Param: case Op::Input: break;  // leaves: gradient already accumulated in grad[i]
      default: throw std::logic_error("autodiff: op has no backward rule");
    }
  }

  GradResult r;
  for (int i = 0; i < n_fwd; ++i)
    if (g.node(i).op == Op::Param && g.node(i).trainable && grad[i] >= 0) r.param_grads.emplace_back(i, grad[i]);
  return r;
}

}  // namespace aic
