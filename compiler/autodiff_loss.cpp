#include "compiler/autodiff_loss.h"

#include <stdexcept>
#include <string>

#include "compiler/autodiff_ctc.h"
#include "core/graph_loss.h"
#include "core/tensor.h"

namespace aic {

namespace {

// A gradient node of the forward node `n` for its input `k`: the forward attributes are copied, attr[7] = which.
int grad_node(Graph& g, const Node& n, Op op, std::vector<int> in, int k, int which) {
  const std::vector<int64_t> shape = g.node(n.in[static_cast<size_t>(k)]).shape;
  return g.add_node(op, std::move(in), shape, {n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4], n.attr[5], n.attr[6], which}, n.fattr);
}

void deliver(Graph& g, int target, int grad, float gain, const GradAccumulate& accumulate) {
  if (gain != 1.0f) grad = g.add_node(Op::Scale, {grad}, g.node(grad).shape, {}, gain);
  accumulate(target, grad);
}

[[noreturn]] void bad_loss(const Node& n, const char* why) {
  throw std::invalid_argument(std::string("autodiff: the loss node ") + op_name(n.op) + " " + why);
}

// Gradients of one leaf loss, multiplied by `gain` (the seed of the leaf inside a weighted sum of losses).
void leaf_backward(Graph& g, const Node& n, float gain, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  const auto need = [&](int k) { return needs[static_cast<size_t>(n.in[static_cast<size_t>(k)])] != 0; };
  const auto in = [&](int k) { return n.in[static_cast<size_t>(k)]; };
  const auto emit = [&](Op gop, int k) { deliver(g, in(k), grad_node(g, n, gop, n.in, k, k), gain, accumulate); };
  switch (n.op) {
    case Op::SoftmaxCE:
      if (need(0)) deliver(g, in(0), g.add_node(Op::SoftmaxCEGrad, {in(0), in(1)}, g.node(in(0)).shape), gain, accumulate);
      break;
    case Op::Mse:  // d/dpred = 2(pred-target)/n; d/dtarget = MseGrad with swapped operands
      if (need(0)) deliver(g, in(0), g.add_node(Op::MseGrad, {in(0), in(1)}, g.node(in(0)).shape), gain, accumulate);
      if (need(1)) deliver(g, in(1), g.add_node(Op::MseGrad, {in(1), in(0)}, g.node(in(1)).shape), gain, accumulate);
      break;
    case Op::BceWithLogits:
      if (n.attr[0] && need(2)) bad_loss(n, "has no gradient for pos_weight (a fixed class weighting): freeze it");
      if (need(0)) emit(Op::BceWithLogitsGrad, 0);
      if (need(1)) emit(Op::BceWithLogitsGrad, 1);  // soft targets from a trainable teacher
      break;
    case Op::SoftmaxCELS:
      if (need(0)) emit(Op::SoftmaxCELSGrad, 0);
      break;
    case Op::KlDivLogits:  // stop-gradient on the teacher (and the mask): only the student is trained
      if (need(0)) emit(Op::KlDivLogitsGrad, 0);
      break;
    case Op::ContrastiveCE:
      if (need(0)) emit(Op::ContrastiveCEGrad, 0);
      if (n.attr[1] && need(1)) emit(Op::ContrastiveCEGrad, 1);
      break;
    case Op::TripletLoss:
      for (int k = 0; k < 3; ++k) if (need(k)) emit(Op::TripletLossGrad, k);
      break;
    case Op::HuberLoss:
      if (need(0)) emit(Op::HuberLossGrad, 0);
      if (need(1)) emit(Op::HuberLossGrad, 1);
      break;
    case Op::CosineEmbedLoss:
      if (need(0)) emit(Op::CosineEmbedLossGrad, 0);
      if (need(1)) emit(Op::CosineEmbedLossGrad, 1);
      break;
    case Op::DpoLoss:  // only the policy log-probs get a gradient; the reference ones are constants
      if (n.attr[0]) {
        if (need(0)) deliver(g, in(0), grad_node(g, n, Op::DpoLossGrad, n.in, 0, 2), gain, accumulate);  // [2B]: chosen half, then rejected half
      } else {
        if (need(0)) emit(Op::DpoLossGrad, 0);
        if (need(1)) emit(Op::DpoLossGrad, 1);
      }
      break;
    case Op::CtcLoss: ctc_leaf_backward(g, n, gain, needs, accumulate); break;  // ---- ctc ----
    default: bad_loss(n, "cannot be part of a loss expression");
  }
}

// root = leaf loss | add(root, root) | scale(root, s)
void walk(Graph& g, int id, float gain, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  const Node n = g.node(id);  // copy: add_node may reallocate
  if (!needs[static_cast<size_t>(id)]) return;  // a constant part of the loss (frozen teacher term, ...)
  if (n.op == Op::Add) { for (int c : n.in) walk(g, c, gain, needs, accumulate); return; }
  if (n.op == Op::Scale) { walk(g, n.in[0], gain * n.fattr, needs, accumulate); return; }
  if (n.shape != std::vector<int64_t>{1}) bad_loss(n, "is not a scalar");
  leaf_backward(g, n, gain, needs, accumulate);
}

}  // namespace

void loss_root_backward(Graph& g, int root, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  const Node n = g.node(root);
  if (n.shape != std::vector<int64_t>{1}) throw std::invalid_argument(std::string("autodiff: the loss must be a [1] node, ") + op_name(n.op) + " is not");
  if (n.op == Op::L2Normalize || n.op == Op::SeqLogprob)
    throw std::invalid_argument(std::string("autodiff: ") + op_name(n.op) + " is not a loss: feed it into one");
  if (!is_loss_family_forward(n.op) && n.op != Op::Add && n.op != Op::Scale && n.op != Op::SoftmaxCE && n.op != Op::Mse && n.op != Op::CtcLoss)
    throw std::invalid_argument(std::string("autodiff: loss must be SoftmaxCE, Mse, a loss-family op, or add / scale of those; got ") + op_name(n.op));
  walk(g, root, 1.0f, needs, accumulate);
}

void loss_node_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate) {
  switch (n.op) {
    case Op::L2Normalize:
      if (needs[static_cast<size_t>(n.in[0])])
        accumulate(n.in[0], g.add_node(Op::L2NormalizeGrad, {n.in[0], dy}, g.node(n.in[0]).shape, {0, 0, 0, 0, 0, 0, 0, 0}, n.fattr));
      break;
    case Op::SeqLogprob:
      if (needs[static_cast<size_t>(n.in[0])])
        accumulate(n.in[0], g.add_node(Op::SeqLogprobGrad, {n.in[0], n.in[1], dy}, g.node(n.in[0]).shape, {n.attr[0], 0, 0, 0, 0, 0, 0, 0}, 0.0f));
      break;
    default:
      throw std::invalid_argument(std::string("autodiff: ") + op_name(n.op) + " is a scalar loss and must be the root of the graph, or be "
                                  "combined with other losses only through add / scale (a weighted sum of losses)");
  }
}

}  // namespace aic
