#pragma once
// CPU reference of the CTC loss (log-space alpha / beta recursions in double). It is the oracle of the OpenCL kernels in
// backends/adreno/kernels_ctc_src.cpp and is checked against float64 torch.nn.functional.ctc_loss (tests/test_ctc.cpp).
// Definitions and conventions: core/graph_ctc.h.
#include "core/graph.h"
#include "core/graph_ctc.h"

namespace aic::cpu::k {

// Per-sample negative log-likelihoods before zero_infinity / reduction (+inf: impossible). `lp` [B,T,C], `tgt` [B,S].
void ctc_nll(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const CtcDims& d, double* nll);

// The loss as the graph defines it: [B] per-sample (reduction none) or [1].
void ctc_loss(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const CtcDims& d, float* out);

// Gradient w.r.t. log_probs [B,T,C]. `dy` [B] (may be null) is the upstream gradient of a per-sample loss; `gain` multiplies
// everything (the seed of a root loss).
void ctc_loss_grad(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const float* dy, float gain, const CtcDims& d,
                   float* dlp);

}  // namespace aic::cpu::k

namespace aic::cpu {
// Runs a CtcLoss / CtcLossGrad node (`in` in graph order).
void run_ctc_node(const Graph& g, const Node& n, const float* const* in, float* out);
}  // namespace aic::cpu
