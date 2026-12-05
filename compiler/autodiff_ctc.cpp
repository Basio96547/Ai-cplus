#include "compiler/autodiff_ctc.h"

#include <stdexcept>
#include <string>

#include "core/graph_ctc.h"

namespace aic {

namespace {

// The gradient node of the forward node `n` (attributes copied); `dy` < 0: root loss with seed 1.
int grad_node(Graph& g, const Node& n, int dy) {
  std::vector<int> in = n.in;
  if (dy >= 0) in.push_back(dy);
  return g.add_node(Op::CtcLossGrad, std::move(in), g.node(n.in[0]).shape, {n.attr[0], n.attr[1], n.attr[2], dy >= 0 ? 1 : 0}, 0.0f);
}

void check_targets_frozen(const std::vector<char>& needs, const Node& n) {
  // targets / lengths are Inputs (enforced by the builder), so they never need a gradient; kept as a guard for hand-built graphs
  for (size_t k = 1; k < 4; ++k)
    if (needs[static_cast<size_t>(n.in[k])]) throw std::invalid_argument("autodiff: CtcLoss has no gradient for targets or lengths");
}

}  // namespace

void ctc_leaf_backward(Graph& g, const Node& n, float gain, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  check_targets_frozen(needs, n);
  if (!needs[static_cast<size_t>(n.in[0])]) return;
  int grad = grad_node(g, n, -1);
  if (gain != 1.0f) grad = g.add_node(Op::Scale, {grad}, g.node(grad).shape, {}, gain);
  accumulate(n.in[0], grad);
}

void ctc_node_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  check_targets_frozen(needs, n);
  if (!needs[static_cast<size_t>(n.in[0])]) return;
  if (n.attr[1] == static_cast<int>(CtcReduction::None)) {  // per-sample loss: dy has one value per sample
    accumulate(n.in[0], grad_node(g, n, dy));
    return;
  }
  // mean / sum are [1]: the gradient of the unit-seed loss times the (scalar) upstream gradient
  accumulate(n.in[0], g.bmul(grad_node(g, n, -1), dy));
}

}  // namespace aic
