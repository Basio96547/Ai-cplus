#pragma once
// CPU reference kernels of the loss family (raw float pointers, sums accumulated in double). They are the oracle of the
// OpenCL kernels in backends/adreno/kernels_loss_src.cpp and are checked against float64 PyTorch (tests/test_loss.cpp).
// Definitions and conventions (valid labels, empty batches, attribute layout): core/graph_loss.h.
#include <cstdint>

#include "core/graph.h"

namespace aic::cpu::k {

// y = x / max(||x||, eps) per row (F.normalize); the backward is (dy - y (y.dy)) / ||x||, or dy / eps for a clamped row.
void l2_normalize(const float* x, float* y, int64_t R, int64_t D, float eps);
void l2_normalize_grad(const float* x, const float* dy, float* dx, int64_t R, int64_t D, float eps);

// Mean over n elements of (1-t) x + (1 + (pw-1) t) softplus(-x); pw has C entries (indexed by i % C) or is null (= 1).
float bce_with_logits(const float* x, const float* t, const float* pw, int64_t n, int64_t C);
void bce_with_logits_grad(const float* x, const float* t, const float* pw, float* d, int64_t n, int64_t C, int which);  // which 0: logits, 1: targets

// (1-eps) nll + eps (logsumexp - mean logit), mean over valid rows.
float softmax_ce_ls(const float* lg, const float* lab, int64_t R, int64_t V, float eps);
void softmax_ce_ls_grad(const float* lg, const float* lab, float* d, int64_t R, int64_t V, float eps);

// T^2 * mean over valid rows (mask null: all; else mask > 0) of KL(softmax(t/T) || softmax(s/T)); gradient for s only.
float kl_div_logits(const float* s, const float* t, const float* mask, int64_t R, int64_t V, float T);
void kl_div_logits_grad(const float* s, const float* t, const float* mask, float* d, int64_t R, int64_t V, float T);

// InfoNCE on S1[B,B] (+ S2[B,M]): cross entropy of every row of [S1|S2] with the diagonal of S1 as target, and, when
// `symmetric`, also of every column of S1 (average of the two directions).
float contrastive_ce(const float* S1, const float* S2, int64_t B, int64_t M, bool symmetric);
void contrastive_ce_grad(const float* S1, const float* S2, float* d, int64_t B, int64_t M, bool symmetric, int which);  // which 0: S1 (B*B), 1: S2 (B*M)

// mean_b max(d(a,p) - d(a,n) + margin, 0); euclidean d = ||x - y + 1e-6|| (F.triplet_margin_loss) or cosine d = 1 - cos.
float triplet(const float* a, const float* p, const float* n, int64_t B, int64_t D, float margin, bool cosine);
void triplet_grad(const float* a, const float* p, const float* n, float* d, int64_t B, int64_t D, float margin, bool cosine, int which);  // 0 a, 1 p, 2 n

// Mean of the Huber (smooth_l1 = false, delta) or smooth-L1 (beta; 0 = L1) loss of pred - target; which 1 = d/dtarget.
float huber(const float* p, const float* t, int64_t n, float param, bool smooth_l1);
void huber_grad(const float* p, const float* t, float* d, int64_t n, float param, bool smooth_l1, int which);

// F.cosine_embedding_loss: y == 1 -> 1 - cos, y == -1 -> max(0, cos - margin), other y -> 0; mean over B.
float cosine_embed(const float* x1, const float* x2, const float* y, int64_t B, int64_t D, float margin);
void cosine_embed_grad(const float* x1, const float* x2, const float* y, float* d, int64_t B, int64_t D, float margin, int which);

// out[r / T] += log p(label_r) for valid labels; out has R/T entries.
void seq_logprob(const float* lg, const float* lab, float* out, int64_t R, int64_t V, int T);
void seq_logprob_grad(const float* lg, const float* lab, const float* dy, float* d, int64_t R, int64_t V, int T);

// mean_b (1-e) softplus(-z_b) + e softplus(z_b), z = beta ((pi_c - ref_c) - (pi_r - ref_r)). The packed layout passes
// pi_r = pi_c + B (and the same for ref). which 0: gradient for pi_c, 1: for pi_r (B values each).
float dpo(const float* pi_c, const float* pi_r, const float* ref_c, const float* ref_r, int64_t B, float beta, float ls);
void dpo_grad(const float* pi_c, const float* pi_r, const float* ref_c, const float* ref_r, float* d, int64_t B, float beta, float ls, int which);

}  // namespace aic::cpu::k

namespace aic::cpu {

// Runs one loss-family node: `in` are the node's input buffers (in graph order), `out` its output buffer.
void run_loss_node(const Graph& g, const Node& n, const float* const* in, float* out);

}  // namespace aic::cpu
