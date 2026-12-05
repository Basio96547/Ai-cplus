#pragma once
// Raw-pointer CPU kernels used by the executor (the arena holds raw floats, not Tensors).
// Simple and unoptimised on purpose: correctness first. backends/cpu/ops.* stays as an
// independent oracle so tests can cross-check these.
#include <cstdint>

#include "core/rope.h"

namespace aic::cpu::k {

// C[M,N] (+)= op(A) op(B), op(A) is [M,K], op(B) is [K,N]; A is stored [K,M] when ta, B as [N,K] when tb.
void gemm(const float* a, const float* b, float* c, int64_t M, int64_t K, int64_t N, bool ta, bool tb);
void add_bias(const float* x, const float* b, float* y, int64_t M, int64_t N);
void sum_rows(const float* dy, float* out, int64_t M, int64_t N);
void add(const float* a, const float* b, float* y, int64_t n);
void relu(const float* x, float* y, int64_t n);
void relu_grad(const float* x, const float* dy, float* dx, int64_t n);
void tanh_fwd(const float* x, float* y, int64_t n);
void tanh_grad(const float* y, const float* dy, float* dx, int64_t n);
void copy(const float* x, float* y, int64_t n);
float softmax_ce(const float* logits, const float* labels, int64_t B, int64_t C);
void softmax_ce_grad(const float* logits, const float* labels, float* d, int64_t B, int64_t C);
float mse(const float* p, const float* t, int64_t n);
void mse_grad(const float* p, const float* t, float* d, int64_t n);

struct ConvDims { int64_t N, C, H, W, F, KH, KW, pad, OH, OW; };
void conv2d(const float* x, const float* w, const float* b, float* y, const ConvDims& d);
void conv2d_gx(const float* w, const float* dy, float* dx, const ConvDims& d);
void conv2d_gw(const float* x, const float* dy, float* dw, const ConvDims& d);
void conv2d_gb(const float* dy, float* db, const ConvDims& d);
void maxpool2(const float* x, float* y, int64_t N, int64_t C, int64_t H, int64_t W);
void maxpool2_grad(const float* x, const float* dy, float* dx, int64_t N, int64_t C, int64_t H, int64_t W);

// ---- transformer ops (activations are [rows, features]; rows = batch * seq) ----
void mul(const float* a, const float* b, float* y, int64_t n);
void scale(const float* x, float s, float* y, int64_t n);
void silu(const float* x, float* y, int64_t n);
void silu_grad(const float* x, const float* dy, float* dx, int64_t n);
void rmsnorm(const float* x, const float* w, float* y, int64_t R, int64_t H, float eps);
void rmsnorm_gx(const float* x, const float* w, const float* dy, float* dx, int64_t R, int64_t H, float eps);
void rmsnorm_gw(const float* x, const float* dy, float* dw, int64_t R, int64_t H, float eps);
void rope(const float* x, float* y, int64_t R, int T, int nh, int D, float theta, bool inverse, const RopeScaling& sc = {});
void embedding(const float* table, const float* ids, float* y, int64_t R, int64_t H);
void rope_pos(const float* x, const float* pos, float* y, int64_t R, int nh, int D, float theta, const RopeScaling& sc = {});
void kv_write(const float* k, const float* v, const float* pos, float* kc, float* vc, int64_t kvd);
void attn_decode(const float* q, const float* kc, const float* vc, const float* pos, float* o, int H, int KV, int D);
// ---- encoder ops (BERT / XLM-R), forward only ----
void layernorm(const float* x, const float* gamma, const float* beta, float* y, int64_t R, int64_t H, float eps);
void gelu(const float* x, float* y, int64_t n);
// R = B*T rows; lens[b] = valid tokens of sequence b (rounded, clamped to 0..T); keys j >= lens[b] are masked out.
struct BidirDims { int64_t R; int T, H, D; };
void attn_bidir(const float* q, const float* k, const float* v, const float* lens, float* o, const BidirDims& d);
struct AttnDims { int64_t R; int T, H, KV, D; };
void attn_fwd(const float* q, const float* k, const float* v, float* o, const AttnDims& d);
void attn_lse(const float* q, const float* k, float* lse, const AttnDims& d);
void attn_rowdot(const float* dO, const float* O, float* out, const AttnDims& d);
void attn_gq(const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd, float* dq, const AttnDims& d);
void attn_gk(const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd, float* dk, const AttnDims& d);
void attn_gv(const float* q, const float* k, const float* lse, const float* dO, float* dv, const AttnDims& d);

}  // namespace aic::cpu::k
