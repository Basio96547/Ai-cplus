#pragma once
// CPU reference of the fused recurrent sequence ops (definitions: core/graph_rnn.h). It is the oracle of the OpenCL kernels in
// backends/adreno/kernels_rnn_src.cpp; the math is checked against PyTorch float64 through nn/recurrent (tests/test_recurrent.cpp).
#include "core/graph.h"
#include "core/graph_rnn.h"

namespace aic::cpu::k {

// P [T*B, cols]. xp, w_hh as in core/graph_rnn.h; b_hh / h0 / c0 / mask may be null.
void rnn_seq_forward(const RnnSeqDims& d, const float* xp, const float* w_hh, const float* b_hh, const float* h0, const float* c0, const float* mask, float* P);
// D [(T+1)*B, w2]: overwritten completely.
void rnn_seq_backward(const RnnSeqDims& d, const float* P, const float* w_hh, const float* c0, const float* mask, const float* dP, float* D);

}  // namespace aic::cpu::k

namespace aic::cpu {
// Runs an RnnSeq / RnnSeqGrad node (`in` in graph order).
void run_rnn_node(const Graph& g, const Node& n, const float* const* in, float* out);
}  // namespace aic::cpu
