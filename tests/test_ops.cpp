#include <cstdio>
#include <stdexcept>

#include "backends/cpu/ops.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;

static void test_matmul_values() {
  Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
  Tensor y = cpu::matmul(a, b);
  const float expect[] = {58, 64, 139, 154};
  bool ok = y.dim(0) == 2 && y.dim(1) == 2;
  for (int i = 0; i < 4 && ok; ++i) ok = y[i] == expect[i];
  std::printf("%s %-28s\n", ok ? "ok  " : "FAIL", "matmul known values");
  if (!ok) ++g_failures;
}

static void test_shape_errors() {
  bool threw = false;
  try { cpu::matmul(Tensor({2, 3}), Tensor({2, 3})); } catch (const std::invalid_argument&) { threw = true; }
  std::printf("%s %-28s\n", threw ? "ok  " : "FAIL", "matmul rejects bad shapes");
  if (!threw) ++g_failures;
}

static void test_matmul_grad() {
  Tensor a = Tensor::randn({3, 4}, 1), b = Tensor::randn({4, 5}, 2), w = Tensor::randn({3, 5}, 3);
  Tensor da, db;
  cpu::matmul_backward(a, b, w, da, db);
  gradcheck("matmul dA", a, [&](const Tensor& x) { return weighted_sum(cpu::matmul(x, b), w); }, da);
  gradcheck("matmul dB", b, [&](const Tensor& x) { return weighted_sum(cpu::matmul(a, x), w); }, db);
}

static void test_bias_grad() {
  Tensor x = Tensor::randn({4, 3}, 4), bias = Tensor::randn({3}, 5), w = Tensor::randn({4, 3}, 6);
  Tensor dx, db;
  cpu::add_bias_backward(w, dx, db);
  gradcheck("add_bias dX", x, [&](const Tensor& t) { return weighted_sum(cpu::add_bias(t, bias), w); }, dx);
  gradcheck("add_bias dBias", bias, [&](const Tensor& t) { return weighted_sum(cpu::add_bias(x, t), w); }, db);
}

static void test_activations_grad() {
  Tensor x = Tensor::randn({4, 5}, 7), w = Tensor::randn({4, 5}, 8);
  for (size_t i = 0; i < x.numel(); ++i)  // keep away from the ReLU kink at 0
    if (std::fabs(x[i]) < 0.1f) x[i] += 0.3f;
  gradcheck("relu", x, [&](const Tensor& t) { return weighted_sum(cpu::relu(t), w); }, cpu::relu_backward(x, w));
  Tensor y = cpu::tanh_(x);
  gradcheck("tanh", x, [&](const Tensor& t) { return weighted_sum(cpu::tanh_(t), w); }, cpu::tanh_backward(y, w));
}

static void test_losses_grad() {
  Tensor p = Tensor::randn({4, 3}, 9), t = Tensor::randn({4, 3}, 10);
  gradcheck("mse", p, [&](const Tensor& x) { return cpu::mse_loss(x, t); }, cpu::mse_loss_backward(p, t));
  std::vector<int32_t> labels = {0, 2, 1, 2};
  Tensor lg = Tensor::randn({4, 3}, 11);
  gradcheck("softmax_ce", lg, [&](const Tensor& x) { return cpu::softmax_ce_loss(x, labels); },
            cpu::softmax_ce_backward(lg, labels));
  Tensor big({1, 3}, {1000.0f, 0.0f, -1000.0f});  // stability: must not be inf/nan
  const float l = cpu::softmax_ce_loss(big, {0});
  const bool ok = std::isfinite(l) && l < 1e-3f;
  std::printf("%s %-28s\n", ok ? "ok  " : "FAIL", "softmax_ce large logits");
  if (!ok) ++g_failures;
}

int main() {
  test_matmul_values();
  test_shape_errors();
  test_matmul_grad();
  test_bias_grad();
  test_activations_grad();
  test_losses_grad();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
