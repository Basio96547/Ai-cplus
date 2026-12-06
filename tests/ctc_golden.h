#pragma once
// Shared by tests/test_ctc.cpp (CPU executor vs float64 PyTorch) and tests/test_ctc_gpu.cpp (OpenCL vs CPU executor): builds
// the graph of one golden case of tests/data/ctc (scripts/make_ctc_golden.py).
//   Mode::Logits    logits param [B,T,C] -> log_softmax -> ctc_loss : the way a model uses it; gradient w.r.t. the logits
//   Mode::FreeLogp  log-probabilities as a free param (no log_softmax)            : gradient w.r.t. each log-probability
// For reduction mean / sum the CtcLoss node is the root of the graph; for `none` the per-sample losses are weighted by the
// golden w_b and summed, s = sum(w * per), and loss = mse(s, t) with t chosen (t = s - 0.5) so that the gradient seed is 1.
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "tests/golden_io.h"

namespace aic::test {

enum class CtcMode { Logits, FreeLogp };

struct CtcBuilt {
  Graph g;
  int x = -1;          // the differentiated leaf (logits or log-probs)
  int per = -1;        // the CtcLoss node
  int loss = -1;       // graph root
  int s = -1, target = -1;  // reduction none: the weighted sum and the mse target input (else -1)
  bool root_is_ctc = true;
  std::vector<std::pair<int, Tensor>> params, inputs;
};

inline int ctc_reduction_code(const std::string& r) { return r == "none" ? 0 : r == "mean" ? 1 : 2; }

inline CtcBuilt build_ctc_case(const GoldenSet& G, const GCase& c, CtcMode mode) {
  CtcBuilt b;
  Graph& g = b.g;
  const int B = c.inum("B"), T = c.inum("T"), C = c.inum("C"), S = c.inum("S");
  const std::string red = c.str("reduction");
  Tensor logits = G.get(c, "logits");
  b.x = g.param({B, T, C}, "x", true);
  Tensor xv = logits;
  if (mode == CtcMode::FreeLogp) {  // float64 log_softmax of the stored (float32) logits, rounded to float32
    for (int64_t r = 0; r < static_cast<int64_t>(B) * T; ++r) {
      double mx = -1e300, z = 0;
      for (int k = 0; k < C; ++k) mx = std::max(mx, static_cast<double>(logits[static_cast<size_t>(r * C + k)]));
      for (int k = 0; k < C; ++k) z += std::exp(static_cast<double>(logits[static_cast<size_t>(r * C + k)]) - mx);
      for (int k = 0; k < C; ++k) xv[static_cast<size_t>(r * C + k)] = static_cast<float>(static_cast<double>(logits[static_cast<size_t>(r * C + k)]) - mx - std::log(z));
    }
  }
  b.params.emplace_back(b.x, xv);
  const int tg = g.input({B, S}, "targets"), il = g.input({B}, "in_len"), tl = g.input({B}, "tg_len");
  b.inputs.emplace_back(tg, G.get(c, "targets"));
  b.inputs.emplace_back(il, G.get(c, "in_len"));
  b.inputs.emplace_back(tl, G.get(c, "tg_len"));
  const int lp = mode == CtcMode::Logits ? g.log_softmax(b.x) : b.x;
  b.per = g.ctc_loss(lp, tg, il, tl, c.inum("blank"), ctc_reduction_code(red), c.flag("zero_infinity"));
  if (red == "none") {
    const int w = g.input({B}, "w");
    b.inputs.emplace_back(w, G.get(c, "w"));
    b.s = g.reduce_sum(g.mul(b.per, w));
    b.target = g.input({1}, "target");
    b.loss = g.mse(b.s, b.target);
    b.root_is_ctc = false;
  } else {
    b.loss = b.per;
  }
  return b;
}

}  // namespace aic::test
