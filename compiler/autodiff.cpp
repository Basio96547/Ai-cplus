#include "compiler/autodiff.h"
#include "compiler/autodiff_loss.h"

#include <functional>
#include <stdexcept>
#include <string>

#include "compiler/autodiff_tensor.h"
#include "core/tensor_ops.h"

#include "compiler/autodiff_index.h"

#include "compiler/autodiff_vision.h"
#include "compiler/autodiff_ctc.h"
#include "compiler/autodiff_rnn.h"
#include "compiler/autodiff_xattn.h"

namespace aic {

// compiler/autodiff_conv.cpp
void conv_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate);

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
      } else loss_root_backward(g, i, needs, accumulate);  // ---- loss ---- (loss-family ops, weighted sums of losses; throws for anything else)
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
      // ---- vision ----
      case Op::MaxPool2d: case Op::AvgPool2d: case Op::AdaptiveAvgPool2d: case Op::BatchNormInfer: case Op::BatchNormTrain:
      case Op::BatchNormStats: case Op::GroupNorm: case Op::UpsampleNearest2d: case Op::UpsampleBilinear2d:
      case Op::PixelShuffle: case Op::PixelUnshuffle: case Op::Pad2d:
        vision_backward(g, i, dy, needs, accumulate);
        break;
      case Op::Conv2d: {
        const int x = n.in[0], w = n.in[1], b = n.in[2], pad = n.attr[0];
        if (needs[x]) accumulate(x, g.add_node(Op::Conv2dGradX, {w, dy}, g.node(x).shape, pad));
        if (needs[w]) accumulate(w, g.add_node(Op::Conv2dGradW, {x, dy}, g.node(w).shape, pad));
        if (needs[b]) accumulate(b, g.add_node(Op::Conv2dGradB, {dy}, g.node(b).shape));
        break;
      }
      // ---- conv ----
      case Op::Conv2dEx: case Op::ConvTranspose2d: conv_backward(g, n, dy, needs, accumulate); break;
      case Op::Add:
        for (int in : n.in) if (needs[in]) accumulate(in, dy);  // alias: no copy node
        break;
      case Op::Mul:
        if (needs[n.in[0]]) accumulate(n.in[0], g.add_node(Op::Mul, {dy, n.in[1]}, n.shape));
        if (needs[n.in[1]]) accumulate(n.in[1], g.add_node(Op::Mul, {dy, n.in[0]}, n.shape));
        break;
      case Op::Scale: accumulate(n.in[0], g.add_node(Op::Scale, {dy}, n.shape, {}, n.fattr)); break;
      case Op::Silu: accumulate(n.in[0], g.add_node(Op::SiluGrad, {n.in[0], dy}, n.shape)); break;
      // ---- tensor ----
      AIC_TENSOR_OP_CASES tensor_backward(g, n, i, dy, needs, accumulate); break;
      case Op::RmsNorm:
        if (needs[n.in[0]]) accumulate(n.in[0], g.add_node(Op::RmsNormGradX, {n.in[0], n.in[1], dy}, n.shape, {}, n.fattr));
        if (needs[n.in[1]]) accumulate(n.in[1], g.add_node(Op::RmsNormGradW, {n.in[0], dy}, g.node(n.in[1]).shape, {}, n.fattr));
        break;
      case Op::Rope:  // the rotation's inverse is the transpose: same op (same theta and frequency scaling, attr[4..7]) with the angle negated
        accumulate(n.in[0], g.add_node(Op::Rope, {dy}, n.shape, {n.attr[0], n.attr[1], n.attr[2], n.attr[3] ? 0 : 1, n.attr[4], n.attr[5], n.attr[6], n.attr[7]}, n.fattr));
        break;
      case Op::Attention: {
        const int q = n.in[0], k = n.in[1], v = n.in[2];
        const int R = static_cast<int>(n.shape[0]), H = n.attr[1];
        const std::vector<int64_t> rows{static_cast<int64_t>(R) * H};
        const int lse = g.add_node(Op::AttnLse, {q, k}, rows, {n.attr[0], n.attr[1], n.attr[2], n.attr[3]});
        if (needs[q] || needs[k]) {
          const int rd = g.add_node(Op::AttnRowDot, {dy, i}, rows, {n.attr[0], n.attr[1], n.attr[2], n.attr[3]});
          if (needs[q]) accumulate(q, g.add_node(Op::AttnGradQ, {q, k, v, lse, dy, rd}, g.node(q).shape, {n.attr[0], n.attr[1], n.attr[2], n.attr[3]}));
          if (needs[k]) accumulate(k, g.add_node(Op::AttnGradK, {q, k, v, lse, dy, rd}, g.node(k).shape, {n.attr[0], n.attr[1], n.attr[2], n.attr[3]}));
        }
        if (needs[v]) accumulate(v, g.add_node(Op::AttnGradV, {q, k, lse, dy}, g.node(v).shape, {n.attr[0], n.attr[1], n.attr[2], n.attr[3]}));
        break;
      }
      case Op::Embedding:
        if (needs[n.in[0]]) throw std::invalid_argument("autodiff: embedding backward is not implemented; freeze the table");
        break;
      case Op::LayerNorm: case Op::Gelu: case Op::AttnBidir:  // encoder ops are forward-only: a silent wrong gradient is worse than a stop
        throw std::runtime_error(std::string("autodiff: ") + op_name(n.op) + " has no backward rule (inference-only op); "
                                 "keep everything upstream of it frozen or run the graph with compile(..., with_backward=false)");
      // ---- index ----
      case Op::GatherRows: case Op::ScatterAdd: case Op::SegmentSoftmax: case Op::SegmentMax: case Op::MaskedFill: case Op::Where:
        for (auto& [target, contribution] : index_backward(g, n, i, dy, needs)) accumulate(target, contribution);
        break;
      // ---- loss ----
      case Op::L2Normalize: case Op::SeqLogprob:
      case Op::BceWithLogits: case Op::SoftmaxCELS: case Op::KlDivLogits: case Op::ContrastiveCE: case Op::TripletLoss:
      case Op::HuberLoss: case Op::CosineEmbedLoss: case Op::DpoLoss:
        loss_node_backward(g, n, dy, needs, accumulate);
        break;
      case Op::CtcLoss: ctc_node_backward(g, n, dy, needs, accumulate); break;  // ---- ctc ----
      case Op::RnnSeq: rnn_seq_node_backward(g, i, n, dy, needs, accumulate); break;  // ---- rnn ----
      case Op::XAttn: xattn_backward(g, n, i, dy, needs, accumulate); break;  // ---- xattn ----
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
