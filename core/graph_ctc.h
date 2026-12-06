#pragma once
// CTC loss family (Graves et al. 2006): the loss of an alignment-free sequence labelling, as in torch.nn.functional.ctc_loss.
//
// Ops (declared in core/graph.h, builder in core/graph_ctc.cpp, definitions of the numbers in backends/cpu/kernels_ctc.cpp):
//   CtcLoss      in {log_probs[B,T,C], targets[B,S], input_lengths[B], target_lengths[B]}
//                -> [B] per-sample loss (reduction none) or [1] (mean / sum)
//                attr0 = blank, attr1 = reduction (CtcReduction), attr2 = zero_infinity
//   CtcLossGrad  in {the four inputs [, dy[B]]} -> dL/dlog_probs [B,T,C]; attrs copied from the forward node,
//                attr3 = 1 when dy[B] (the gradient of a per-sample loss) is the fifth input; without dy the node is the
//                gradient of a root loss with seed 1 (a weighted sum of losses scales the result afterwards)
//
// Conventions (identical on the CPU executor and the OpenCL backend):
//  * log_probs hold natural log probabilities per frame (apply Graph::log_softmax first). The gradient is the exact
//    derivative of the loss w.r.t. each log-probability treated as a free variable, i.e. minus the posterior probability of
//    "class c at frame t". Chained through log_softmax it equals torch's gradient w.r.t. the logits. (torch's own gradient
//    w.r.t. log_probs adds the term exp(log_probs) because its backward assumes log_softmax follows; it is the same after
//    the log_softmax backward.)
//  * targets are float class ids, row b holds target_lengths[b] ids followed by anything (padding). input_lengths[b] frames
//    of row b are used. Both lengths are clamped to [0,T] / [0,S] and truncated to integers; NaN counts as 0.
//  * A target id that is not an integer in [0,C), or equals the blank, makes that sample impossible: loss +inf (torch is
//    undefined there). Targets that need more frames than input_lengths[b] (length + number of adjacent repeats), an empty
//    input with a non-empty target, and a probability of exactly zero give loss +inf as well. input_lengths[b] = 0 with an
//    empty target has loss 0.
//  * zero_infinity: an infinite loss becomes 0 and its gradient 0 (torch). WITHOUT zero_infinity an infinite loss stays
//    +inf in the value, but its gradient is 0 rather than NaN, so one impossible sample cannot poison a whole batch.
//  * reduction mean = mean over the batch of loss_b / max(target_len_b, 1) (torch 'mean'); sum = sum of loss_b.
//  * Frames at t >= input_lengths[b] get gradient exactly 0. log-probabilities below -1e30 (or NaN, or +inf) are treated as
//    "probability zero".
#include <cstdint>

#include "core/graph.h"

namespace aic {

enum class CtcReduction : int { None = 0, Mean = 1, Sum = 2 };

inline bool is_ctc_op(Op op) { return op == Op::CtcLoss || op == Op::CtcLossGrad; }

struct CtcDims {
  int64_t B = 0, T = 0, C = 0, S = 0;
  int blank = 0;
  CtcReduction reduction = CtcReduction::Mean;
  bool zero_infinity = false;
  int64_t Sp() const { return 2 * S + 1; }  // states of the extended label sequence (blank, l1, blank, l2, ..., blank), longest case
};
// Dimensions of a CtcLoss / CtcLossGrad node (reads the shapes of log_probs and targets).
CtcDims ctc_dims(const Graph& g, const Node& n);

// Floats of device scratch: `shared` for the forward node (two alpha rows per sample + the per-sample losses), `planned` for
// the gradient node (the whole alpha table, two beta rows, successor lists, the per-sample loss). The CPU executor allocates
// its own.
int64_t ctc_shared_scratch_floats(const Graph& g, const Node& n);
int64_t ctc_scratch_floats(const Graph& g, int node);  // planner scratch of node `node` (0 for any op but CtcLossGrad)

}  // namespace aic
