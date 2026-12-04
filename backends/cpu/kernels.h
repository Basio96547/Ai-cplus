#pragma once
// Raw-pointer CPU kernels used by the executor (the arena holds raw floats, not Tensors).
// Simple and unoptimised on purpose: correctness first. backends/cpu/ops.* stays as an
// independent oracle so tests can cross-check these.
#include <cstdint>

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

}  // namespace aic::cpu::k
