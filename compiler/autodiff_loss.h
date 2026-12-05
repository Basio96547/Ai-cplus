#pragma once
// Backward rules of the loss family (called from compiler/autodiff.cpp).
#include <functional>
#include <vector>

#include "core/graph.h"

namespace aic {

using GradAccumulate = std::function<void(int target, int contribution)>;

// The root loss is a loss-family op (or softmax_ce / mse), or add / scale of such losses (e.g. alpha * ce + beta * kl).
// Emits the gradient nodes of every leaf loss, weighted by the product of the scale factors on its path, and hands them to
// `accumulate`. Throws std::invalid_argument for any other root. Stop-gradient inputs (kl_div_logits' teacher, the
// reference log-probs of dpo_loss, labels, masks) never receive a gradient.
void loss_root_backward(Graph& g, int root, const std::vector<char>& needs, const GradAccumulate& accumulate);

// Backward of a loss-family node that is not the root: l2_normalize and seq_logprob (both consume / produce tensors, with
// `dy` the gradient of the node's output). The scalar losses cannot be differentiated here; they must sit at the root.
void loss_node_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate);

}  // namespace aic
