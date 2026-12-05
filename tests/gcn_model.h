#pragma once
// A two-layer GCN written with the index ops, shared by tests/test_graph_data.cpp (CPU) and tests/test_index_gpu.cpp (GPU):
//   layer(h) = relu( scatter_add( gather_rows(h W, src) * edge_weight, dst ) + b )
// The per-edge weight is multiplied with the existing elementwise Mul, which needs the same shape on both sides, so the
// weight enters as an [E, width] Input holding each edge's weight repeated across the row (expand_weights). Padding edges
// (id -1 in src / dst, weight 0) are skipped by gather_rows / scatter_add.
#include <cmath>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "nn/graph_data.h"

namespace aic::test {

struct Gcn {
  Graph g;
  int x = -1, src = -1, dst = -1, w1e = -1, w2e = -1, labels = -1;
  int W1 = -1, b1 = -1, W2 = -1, b2 = -1, hidden = -1, logits = -1, loss = -1;
  int64_t N = 0, E = 0, F = 0, H = 0, C = 0;
};

inline Gcn build_gcn(int64_t N, int64_t E, int64_t F, int64_t H, int64_t C) {
  Gcn m;
  Graph& g = m.g;
  m.N = N; m.E = E; m.F = F; m.H = H; m.C = C;
  m.x = g.input({N, F}, "x");
  m.src = g.input({E}, "src");
  m.dst = g.input({E}, "dst");
  m.w1e = g.input({E, H}, "w1e");
  m.w2e = g.input({E, C}, "w2e");
  m.labels = g.input({N}, "labels");
  m.W1 = g.param({F, H}, "W1");
  m.b1 = g.param({H}, "b1");
  m.W2 = g.param({H, C}, "W2");
  m.b2 = g.param({C}, "b2");
  const int n = static_cast<int>(N);
  const int a1 = g.scatter_add(g.mul(g.gather_rows(g.matmul(m.x, m.W1), m.src), m.w1e), m.dst, n);
  m.hidden = g.relu(g.add_bias(a1, m.b1));
  const int a2 = g.scatter_add(g.mul(g.gather_rows(g.matmul(m.hidden, m.W2), m.src), m.w2e), m.dst, n);
  m.logits = g.add_bias(a2, m.b2);
  m.loss = g.softmax_ce(m.logits, m.labels);
  return m;
}

// [E, width]: row e holds w[e] in every column; rows beyond w.size() (padding edges) are 0.
inline Tensor expand_weights(const std::vector<float>& w, int64_t E, int64_t width) {
  Tensor t({E, width});
  for (size_t e = 0; e < w.size() && static_cast<int64_t>(e) < E; ++e)
    for (int64_t c = 0; c < width; ++c) t[static_cast<size_t>(static_cast<int64_t>(e) * width + c)] = w[e];
  return t;
}

inline Tensor glorot(std::vector<int64_t> shape, uint64_t seed) {
  const double fan = static_cast<double>(shape.size() == 2 ? shape[0] + shape[1] : shape[0]);
  return Tensor::randn(std::move(shape), seed, static_cast<float>(std::sqrt(2.0 / fan)));
}

// accuracy of argmax(logits[N,C]) over the nodes selected by `mask` (0/1 per node), against the true labels
inline double accuracy(const float* logits, int64_t C, const std::vector<int32_t>& y, const std::vector<uint8_t>& mask) {
  int64_t hit = 0, total = 0;
  for (size_t i = 0; i < y.size(); ++i) {
    if (!mask[i] || y[i] < 0) continue;
    int64_t best = 0;
    for (int64_t c = 1; c < C; ++c) if (logits[static_cast<int64_t>(i) * C + c] > logits[static_cast<int64_t>(i) * C + best]) best = c;
    hit += best == y[i];
    ++total;
  }
  return total ? static_cast<double>(hit) / static_cast<double>(total) : 0.0;
}

}  // namespace aic::test
