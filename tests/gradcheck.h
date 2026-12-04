#pragma once
// Numerical gradient check: central differences vs. the analytic backward.
// The op under test is wrapped as a scalar function f(x) = sum(w * op(x)) with a
// fixed random weighting w, so a single backward call with dy = w checks every output.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>

#include "core/tensor.h"

namespace aic::test {

inline int g_failures = 0;

// f: evaluates the scalar loss at the (possibly perturbed) tensor.
// analytic: gradient produced by the op's backward for the same loss.
inline bool gradcheck(const char* name, Tensor x, const std::function<double(const Tensor&)>& f,
                      const Tensor& analytic, double eps = 1e-2, double tol = 2e-2) {
  if (!x.same_shape(analytic)) {
    std::printf("FAIL %-28s gradient shape mismatch\n", name);
    ++g_failures;
    return false;
  }
  double worst = 0.0;
  for (size_t i = 0; i < x.numel(); ++i) {
    const float orig = x[i];
    x[i] = orig + static_cast<float>(eps);
    const double fp = f(x);
    x[i] = orig - static_cast<float>(eps);
    const double fm = f(x);
    x[i] = orig;
    const double num = (fp - fm) / (2.0 * eps);
    const double err = std::fabs(num - analytic[i]) / std::max(1.0, std::fabs(num) + std::fabs(analytic[i]));
    worst = std::max(worst, err);
  }
  const bool ok = worst < tol;
  std::printf("%s %-28s max rel err %.2e\n", ok ? "ok  " : "FAIL", name, worst);
  if (!ok) ++g_failures;
  return ok;
}

// sum(w * y)
inline double weighted_sum(const Tensor& y, const Tensor& w) {
  double s = 0.0;
  for (size_t i = 0; i < y.numel(); ++i) s += static_cast<double>(y[i]) * w[i];
  return s;
}

}  // namespace aic::test
