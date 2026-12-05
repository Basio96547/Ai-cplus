#pragma once
// Loss family: shared definitions (ops are declared in core/graph.h, builders live in core/graph_loss.cpp).
//
// Conventions, identical on the CPU executor and the OpenCL backend:
//  * Every loss is a [1] node. Means are over "valid" rows, and a batch with no valid row has loss 0 and gradient 0
//    (PyTorch would give NaN; this is the convention of the existing softmax_ce).
//  * A class label is VALID when 0 <= label < C. Negative labels are the ignore marker (the SFT prompt mask). A label
//    >= C or NaN is also treated as ignored: both backends then agree and never read outside the logits row.
//  * Losses are the root of the backward pass (seed 1). They may be combined with add / scale at the root, e.g.
//    alpha * ce + (1 - alpha) * kl (see nn/loss_recipes.h); the autodiff scales each loss's gradient by its weight.
//  * seq_logprob is not a loss but a [R/T] value: it is differentiated through like any other node.
//
// Node attribute layout (attr[] ints, fattr float):
//   L2Normalize      in {x[R,D]}                      fattr=eps
//   BceWithLogits    in {logits, targets[, pos_weight[C]]}      attr0 = has pos_weight
//   SoftmaxCELS      in {logits[R,V], labels[R]}      fattr=smoothing
//   KlDivLogits      in {student[R,V], teacher[R,V][, mask[R]]}  fattr=T, attr0 = has mask
//   ContrastiveCE    in {S1[B,B][, S2[B,M]]}          attr0 = symmetric, attr1 = has bank
//   TripletLoss      in {anchor, positive, negative [B,D]}      fattr=margin, attr0 = cosine distance
//   HuberLoss        in {pred, target}                fattr=delta (huber) or beta (smooth L1), attr0 = smooth_l1
//   CosineEmbedLoss  in {x1[B,D], x2[B,D], y[B]}      fattr=margin
//   SeqLogprob       in {logits[R,V], labels[R]}      attr0 = T
//   DpoLoss          in {pi_c, pi_r, ref_c, ref_r [B]} or packed {pi[2B], ref[2B]}
//                                                     fattr=beta, attr0 = packed, attr1 = bit pattern of the label smoothing
//   *Grad ops: the forward node's attributes are copied; attr7 = index of the forward input the gradient is for
//   (inputs: the forward inputs; L2NormalizeGrad (x, dy); SeqLogprobGrad (logits, labels, dy)).
#include <bit>
#include <cmath>
#include <cstdint>

#include "core/graph.h"

namespace aic {

inline bool is_loss_family_forward(Op op) {
  switch (op) {
    case Op::L2Normalize: case Op::BceWithLogits: case Op::SoftmaxCELS: case Op::KlDivLogits: case Op::ContrastiveCE:
    case Op::TripletLoss: case Op::HuberLoss: case Op::CosineEmbedLoss: case Op::SeqLogprob: case Op::DpoLoss: return true;
    default: return false;
  }
}
inline bool is_loss_family_backward(Op op) {
  switch (op) {
    case Op::L2NormalizeGrad: case Op::BceWithLogitsGrad: case Op::SoftmaxCELSGrad: case Op::KlDivLogitsGrad:
    case Op::ContrastiveCEGrad: case Op::TripletLossGrad: case Op::HuberLossGrad: case Op::CosineEmbedLossGrad:
    case Op::SeqLogprobGrad: case Op::DpoLossGrad: return true;
    default: return false;
  }
}
inline bool is_loss_family(Op op) { return is_loss_family_forward(op) || is_loss_family_backward(op); }

// A second float attribute is stored as its bit pattern in an int attr slot.
inline int float_to_attr(float f) { return std::bit_cast<int32_t>(f); }
inline float attr_to_float(int a) { return std::bit_cast<float>(static_cast<int32_t>(a)); }

// A label is a valid class id when 0 <= lab < C (NaN is not).
inline bool loss_label_valid(float lab, int64_t C) { return lab >= 0.0f && lab < static_cast<float>(C); }

}  // namespace aic
