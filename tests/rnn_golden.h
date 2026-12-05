#pragma once
// Shared by tests/test_recurrent.cpp (CPU executor vs PyTorch) and tests/test_recurrent_gpu.cpp (OpenCL vs CPU executor):
// builds, for a golden case of tests/data/recurrent, the graph of nn::build_rnn together with the scalar loss
//   s = sum(y * wy) + sum(h_n * wh) + sum(c_n * wc),   loss = mse(s, t)
// whose gradient into s is 2 (s - t): a plain number that is chosen (t = s - 0.5) so that it is 1, which makes every
// parameter gradient equal to J^T w, the torch gradient of the same weighted sum.
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "nn/recurrent.h"
#include "tests/golden_io.h"

namespace aic::test {

struct RnnBuilt {
  Graph g;
  nn::RnnConfig cfg;
  nn::RnnOutput out;
  int x = -1, mask = -1, h0 = -1, c0 = -1;  // x, h0 and c0 are trainable params so the engine differentiates them
  int s = -1, target = -1, loss = -1;
  std::vector<std::pair<int, Tensor>> params;  // param node -> value (weights and x, h0, c0)
  std::vector<std::pair<int, Tensor>> inputs;  // input node -> value (mask, weights of the loss)
  std::map<std::string, int> grad_names;       // golden gradient key ("g.<param>", "dx", "dh0", "dc0") -> param node
};

inline RnnBuilt build_rnn_case(const GoldenSet& G, const GCase& c, bool fused) {
  RnnBuilt b;
  nn::RnnConfig& cfg = b.cfg;
  cfg.kind = c.str("kind") == "lstm" ? nn::RnnKind::Lstm : nn::RnnKind::Gru;
  cfg.input_size = c.inum("I"); cfg.hidden_size = c.inum("H"); cfg.num_layers = c.inum("L");
  cfg.bidirectional = c.flag("bi"); cfg.bias = c.flag("bias");
  cfg.batch = c.inum("B"); cfg.seq = c.inum("T");
  cfg.fused = fused;
  Graph& g = b.g;
  const int B = cfg.batch, T = cfg.seq, H = cfg.hidden_size, LD = cfg.num_layers * cfg.directions();
  nn::RnnInput in;
  in.x = b.x = g.param({B, T, cfg.input_size}, "x", true);
  b.params.emplace_back(b.x, G.get(c, "x"));
  b.grad_names["dx"] = b.x;
  if (c.flag("has_lens")) {
    in.mask = b.mask = g.input({B, T}, "mask");
    b.inputs.emplace_back(b.mask, G.get(c, "mask"));
  }
  if (c.flag("has_h0")) {
    in.h0 = b.h0 = g.param({LD, B, H}, "h0", true);
    b.params.emplace_back(b.h0, G.get(c, "h0"));
    b.grad_names["dh0"] = b.h0;
  }
  if (c.flag("has_c0")) {
    in.c0 = b.c0 = g.param({LD, B, H}, "c0", true);
    b.params.emplace_back(b.c0, G.get(c, "c0"));
    b.grad_names["dc0"] = b.c0;
  }
  b.out = nn::build_rnn(g, cfg, in);
  for (const auto& [name, node] : b.out.params) {
    b.params.emplace_back(node, G.get(c, "p." + name));
    b.grad_names["g." + name] = node;
  }
  const auto term = [&](int value, const char* wname) {
    const int w = g.input(g.node(value).shape, wname);
    b.inputs.emplace_back(w, G.get(c, wname));
    return g.reduce_sum(g.mul(value, w));
  };
  b.s = g.add(term(b.out.y, "wy"), term(b.out.h_n, "wh"));
  if (b.out.c_n >= 0) b.s = g.add(b.s, term(b.out.c_n, "wc"));
  b.target = g.input({1}, "target");
  b.loss = g.mse(b.s, b.target);
  return b;
}

}  // namespace aic::test
