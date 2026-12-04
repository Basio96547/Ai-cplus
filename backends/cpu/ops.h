#pragma once
// CPU reference ops. Each op has an explicit forward and backward so the
// backward formulas can be verified by numerical gradient checks (phase 0).
// These are deliberately simple and unoptimised: they are the correctness
// oracle for the Adreno/Hexagon kernels, not a training backend.
#include "core/tensor.h"

namespace aic::cpu {

// y[M,N] = a[M,K] @ b[K,N]
Tensor matmul(const Tensor& a, const Tensor& b);
void matmul_backward(const Tensor& a, const Tensor& b, const Tensor& dy, Tensor& da, Tensor& db);

// y[M,N] = x[M,N] + bias[N]
Tensor add_bias(const Tensor& x, const Tensor& bias);
void add_bias_backward(const Tensor& dy, Tensor& dx, Tensor& dbias);

Tensor relu(const Tensor& x);
Tensor relu_backward(const Tensor& x, const Tensor& dy);

Tensor tanh_(const Tensor& x);
Tensor tanh_backward(const Tensor& y, const Tensor& dy);  // takes forward output

// Mean squared error over all elements -> scalar (returned as float).
float mse_loss(const Tensor& pred, const Tensor& target);
Tensor mse_loss_backward(const Tensor& pred, const Tensor& target);

// Softmax cross-entropy, mean over batch. logits[B,C], labels[B] in [0,C).
float softmax_ce_loss(const Tensor& logits, const std::vector<int32_t>& labels);
Tensor softmax_ce_backward(const Tensor& logits, const std::vector<int32_t>& labels);

}  // namespace aic::cpu
