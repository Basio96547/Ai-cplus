#include "backends/cpu/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aic::cpu {

static void require(bool ok, const char* msg) {
  if (!ok) throw std::invalid_argument(msg);
}

Tensor matmul(const Tensor& a, const Tensor& b) {
  require(a.rank() == 2 && b.rank() == 2 && a.dim(1) == b.dim(0), "matmul: shape mismatch");
  const int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
  Tensor y({M, N});
  for (int64_t i = 0; i < M; ++i)
    for (int64_t k = 0; k < K; ++k) {
      const float av = a[i * K + k];
      for (int64_t j = 0; j < N; ++j) y[i * N + j] += av * b[k * N + j];
    }
  return y;
}

void matmul_backward(const Tensor& a, const Tensor& b, const Tensor& dy, Tensor& da, Tensor& db) {
  const int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
  require(dy.rank() == 2 && dy.dim(0) == M && dy.dim(1) == N, "matmul_backward: dy shape");
  da = Tensor({M, K});
  db = Tensor({K, N});
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) {
      const float g = dy[i * N + j];
      for (int64_t k = 0; k < K; ++k) {
        da[i * K + k] += g * b[k * N + j];  // dA = dY @ B^T
        db[k * N + j] += g * a[i * K + k];  // dB = A^T @ dY
      }
    }
}

Tensor add_bias(const Tensor& x, const Tensor& bias) {
  require(x.rank() == 2 && bias.rank() == 1 && x.dim(1) == bias.dim(0), "add_bias: shape mismatch");
  Tensor y = x;
  const int64_t M = x.dim(0), N = x.dim(1);
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) y[i * N + j] += bias[j];
  return y;
}

void add_bias_backward(const Tensor& dy, Tensor& dx, Tensor& dbias) {
  require(dy.rank() == 2, "add_bias_backward: rank");
  const int64_t M = dy.dim(0), N = dy.dim(1);
  dx = dy;
  dbias = Tensor({N});
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < N; ++j) dbias[j] += dy[i * N + j];
}

Tensor relu(const Tensor& x) {
  Tensor y = x;
  for (size_t i = 0; i < y.numel(); ++i) y[i] = std::max(0.0f, y[i]);
  return y;
}

Tensor relu_backward(const Tensor& x, const Tensor& dy) {
  require(x.same_shape(dy), "relu_backward: shape mismatch");
  Tensor dx = dy;
  for (size_t i = 0; i < dx.numel(); ++i) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
  return dx;
}

Tensor tanh_(const Tensor& x) {
  Tensor y = x;
  for (size_t i = 0; i < y.numel(); ++i) y[i] = std::tanh(y[i]);
  return y;
}

Tensor tanh_backward(const Tensor& y, const Tensor& dy) {
  require(y.same_shape(dy), "tanh_backward: shape mismatch");
  Tensor dx = dy;
  for (size_t i = 0; i < dx.numel(); ++i) dx[i] = dy[i] * (1.0f - y[i] * y[i]);
  return dx;
}

float mse_loss(const Tensor& pred, const Tensor& target) {
  require(pred.same_shape(target), "mse_loss: shape mismatch");
  double s = 0.0;
  for (size_t i = 0; i < pred.numel(); ++i) {
    const double d = static_cast<double>(pred[i]) - target[i];
    s += d * d;
  }
  return static_cast<float>(s / static_cast<double>(pred.numel()));
}

Tensor mse_loss_backward(const Tensor& pred, const Tensor& target) {
  require(pred.same_shape(target), "mse_loss_backward: shape mismatch");
  Tensor d = pred;
  const float c = 2.0f / static_cast<float>(pred.numel());
  for (size_t i = 0; i < d.numel(); ++i) d[i] = c * (pred[i] - target[i]);
  return d;
}

float softmax_ce_loss(const Tensor& logits, const std::vector<int32_t>& labels) {
  require(logits.rank() == 2 && static_cast<int64_t>(labels.size()) == logits.dim(0), "softmax_ce: shape");
  const int64_t B = logits.dim(0), C = logits.dim(1);
  double total = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    require(labels[b] >= 0 && labels[b] < C, "softmax_ce: label out of range");
    const float* row = logits.data() + b * C;
    const float mx = *std::max_element(row, row + C);  // log-sum-exp for stability
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(row[c]) - mx);
    total += std::log(se) + mx - row[labels[b]];
  }
  return static_cast<float>(total / static_cast<double>(B));
}

Tensor softmax_ce_backward(const Tensor& logits, const std::vector<int32_t>& labels) {
  const int64_t B = logits.dim(0), C = logits.dim(1);
  Tensor d({B, C});
  for (int64_t b = 0; b < B; ++b) {
    const float* row = logits.data() + b * C;
    const float mx = *std::max_element(row, row + C);
    double se = 0.0;
    for (int64_t c = 0; c < C; ++c) se += std::exp(static_cast<double>(row[c]) - mx);
    for (int64_t c = 0; c < C; ++c) {
      const double p = std::exp(static_cast<double>(row[c]) - mx) / se;
      d[b * C + c] = static_cast<float>((p - (c == labels[b] ? 1.0 : 0.0)) / static_cast<double>(B));
    }
  }
  return d;
}

}  // namespace aic::cpu
