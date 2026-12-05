#pragma once
// Backward rule of the fused recurrent sequence op (called from compiler/autodiff.cpp). Definitions: core/graph_rnn.h.
#include <vector>

#include "compiler/autodiff_loss.h"
#include "core/graph.h"

namespace aic {

// `id` is the RnnSeq node `n`, `dy` the gradient node of its output P. Emits one RnnSeqGrad node plus ordinary slice / matmul /
// reduction nodes for the gradients of xp, w_hh, b_hh, h0 and c0 (whichever need one).
void rnn_seq_node_backward(Graph& g, int id, const Node& n, int dy, const std::vector<char>& needs, const GradAccumulate& accumulate);

}  // namespace aic
