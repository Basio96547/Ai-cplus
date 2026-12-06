#pragma once
// A SAGEConv(aggr = "max") layer on a graph whose neighbours TIE for the maximum, run through any executor (CPU: tests/test_gnn_robust.cpp,
// OpenCL: tests/test_gnn_robust_gpu.cpp). The reference numbers come from PyTorch (scripts/make_gnn_tie_ref.py): torch's scatter_reduce
// "amax" -- and with it PyG's max aggregation -- splits the gradient of a tie EVENLY among the tied neighbours.
//
//   N = 6, x[1] = x[2] = x[3], edges 1->0 2->0 3->0 4->0 1->5 2->5 5->4, F_in = 3, F_out = 2, root weight and bias, mse loss.
//   Node 0 sees a three-way tie in column 0 (x1 x2 x3), a four-way tie in column 2 (x1 x2 x3 x4); node 5 a two-way tie in every column.
//
// The gradient w.r.t. x rows 1..3 is where the old "first maximal entry wins" rule differed (by 0.213 at most): the parameter
// gradients cannot tell, because the tied rows are identical.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "nn/gnn.h"
#include "tests/gnn_golden.h"

namespace aic::test {

struct TieCaseResult {
  double out = 0, gx = 0, gwl = 0, gbl = 0, gwr = 0;  // worst error against the PyTorch reference, relative to the tensor's largest value
};

template <class MakeRunner>
TieCaseResult run_tie_case(MakeRunner make_runner) {
  using namespace aic::nn::gnn;
  const int64_t N = 6, FIN = 3, FOUT = 2;
  const float X[] = {0.30f, -0.20f, 0.50f, 0.70f, 0.10f, -0.40f, 0.70f, 0.10f, -0.40f, 0.70f, 0.10f, -0.40f, -0.50f, 0.60f, -0.40f, 0.20f, 0.20f, 0.90f};
  const float WL[] = {0.50f, -0.30f, 0.20f, 0.10f, 0.40f, -0.60f}, BL[] = {0.05f, -0.10f}, WR[] = {-0.20f, 0.30f, 0.40f, 0.25f, -0.15f, 0.35f};
  const float T[] = {0.1f, -0.2f, 0.3f, 0.0f, -0.4f, 0.2f, 0.5f, 0.1f, 0.0f, -0.3f, 0.2f, 0.4f};
  const std::vector<int32_t> src = {1, 2, 3, 4, 1, 2, 5}, dst = {0, 0, 0, 0, 5, 5, 4};
  // PyTorch float64 (scripts/make_gnn_tie_ref.py)
  const double kOut[] = {0.22, 0.73, -0.22, -0.08, -0.22, -0.08, -0.22, -0.08, 0.39, -0.895, 0.67, 0.585};
  const double kGradX[] = {0.03475, -0.01725, 0.06225, 0.043625, -0.0295833333, -0.063, 0.0119583333, 0.0104166667, -0.028, 0.025, -0.0315, -0.08075, -0.0377916667, 0.090375, -0.0309583333, 0.014625, -0.0402916667, 0.114625};
  const double kGradWl[] = {0.0818333333, 0.0328333333, 0.0191666667, 0.11025, 0.07625, -0.163583333};
  const double kGradBl[] = {-0.0133333333, -0.00333333333};
  const double kGradWr[] = {-0.1345, 0.033, 0.125166667, 0.03925, -0.0933333333, 0.180916667};

  Graph g;
  const int x = g.param({N, FIN}, "x");
  const SageLayer p = sage_params(g, "conv", FIN, FOUT, /*max_aggr=*/true, /*root_weight=*/true, /*normalize=*/false, /*bias=*/true);
  const EdgeInputs ei = edge_inputs(g, N, static_cast<int64_t>(src.size()), false);
  const int y = sage_conv(g, x, p, ei);
  const int t = g.input({N, FOUT}, "t");
  const int loss = g.mse(y, t);
  auto runner = make_runner(g, loss, std::vector<int>{y});
  const auto tensor = [](std::vector<int64_t> shape, const float* v, size_t n) { return Tensor(std::move(shape), std::vector<float>(v, v + n)); };
  runner.param(x, tensor({N, FIN}, X, 18));
  runner.param(p.lin_l, tensor({FOUT, FIN}, WL, 6));
  runner.param(p.lin_l_bias, tensor({FOUT}, BL, 2));
  runner.param(p.lin_r, tensor({FOUT, FIN}, WR, 6));
  for (auto& [n, v] : edge_bindings(ei, sage_edges(N, src, dst, false))) runner.input(n, v);
  runner.input(t, tensor({N, FOUT}, T, 12));
  runner.run();

  std::map<int, int> grad_of;
  for (auto& [pn, gn] : runner.program().param_grads) grad_of[pn] = gn;
  const auto err = [&](const Tensor& got, const double* ref, size_t n) {
    double scale = 0;
    for (size_t i = 0; i < n; ++i) scale = std::max(scale, std::fabs(ref[i]));
    double worst = 0;
    for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(got.data()[i] - ref[i]) / std::max(scale, 1e-12));  // error relative to the tensor's largest value
    return worst;
  };
  TieCaseResult r;
  r.out = err(runner.read(y), kOut, 12);
  r.gx = err(runner.read(grad_of.at(x)), kGradX, 18);
  r.gwl = err(runner.read(grad_of.at(p.lin_l)), kGradWl, 6);
  r.gbl = err(runner.read(grad_of.at(p.lin_l_bias)), kGradBl, 2);
  r.gwr = err(runner.read(grad_of.at(p.lin_r)), kGradWr, 6);
  return r;
}

}  // namespace aic::test
