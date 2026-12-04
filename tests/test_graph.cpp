// Phase 1 tests: autodiff, memory planner, executor, optimizers, end-to-end training.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

#include "backends/cpu/ops.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "train/optimizer.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const char* name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
  if (!ok) ++g_failures;
}

struct Mlp {
  Graph g;
  int x, y, w1, b1, w2, b2, logits, loss;
};

static Mlp build_mlp(int64_t B, int64_t in, int64_t hid, int64_t out, bool freeze_first, bool relu) {
  Mlp m;
  m.x = m.g.input({B, in}, "x");
  m.y = m.g.input({B}, "labels");
  m.w1 = m.g.param({in, hid}, "w1", !freeze_first);
  m.b1 = m.g.param({hid}, "b1", !freeze_first);
  m.w2 = m.g.param({hid, out}, "w2");
  m.b2 = m.g.param({out}, "b2");
  int h = m.g.add_bias(m.g.matmul(m.x, m.w1), m.b1);
  h = relu ? m.g.relu(h) : m.g.tanh(h);
  m.logits = m.g.add_bias(m.g.matmul(h, m.w2), m.b2);
  m.loss = m.g.softmax_ce(m.logits, m.y);
  return m;
}

static void init_params(Executor& ex, const Graph& g, uint64_t seed) {
  for (size_t i = 0; i < g.size(); ++i)
    if (g.node(static_cast<int>(i)).op == Op::Param) {
      Tensor& p = ex.param(static_cast<int>(i));
      p = g.node(static_cast<int>(i)).shape.size() == 1 ? Tensor(p.shape(), 0.0f)
          : Tensor::randn(p.shape(), seed + i, 0.5f);
    }
}

// Compare every analytic parameter gradient with central differences taken through the executor.
static void gradcheck_program(const char* label, Executor& ex, double eps) {
  ex.run();
  std::vector<std::pair<int, Tensor>> analytic;
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor g(ex.param(pn).shape());
    std::copy(ex.value(gn), ex.value(gn) + g.numel(), g.data());
    analytic.emplace_back(pn, std::move(g));
  }
  for (auto& [pn, g] : analytic) {
    char name[96];
    std::snprintf(name, sizeof name, "%s d%s", label, ex.program().graph.node(pn).name.c_str());
    Tensor orig = ex.param(pn);
    gradcheck(name, orig, [&](const Tensor& t) { ex.param(pn) = t; ex.run(); return static_cast<double>(ex.loss()); }, g, eps);
    ex.param(pn) = orig;
  }
}

static Tensor labels_from(const std::vector<int>& v) {
  Tensor t({static_cast<int64_t>(v.size())});
  for (size_t i = 0; i < v.size(); ++i) t[i] = static_cast<float>(v[i]);
  return t;
}

static void test_mlp_gradients() {
  for (bool relu : {false, true}) {
    Mlp m = build_mlp(6, 4, 5, 3, false, relu);
    Executor ex(compile(m.g, m.loss));
    init_params(ex, m.g, 100);
    ex.set_input(m.x, Tensor::randn({6, 4}, 7));
    ex.set_input(m.y, labels_from({0, 1, 2, 1, 0, 2}));
    gradcheck_program(relu ? "mlp(relu)" : "mlp(tanh)", ex, 1e-3);
  }
}

static void test_matches_oracle() {
  Mlp m = build_mlp(6, 4, 5, 3, false, true);
  Executor ex(compile(m.g, m.loss));
  init_params(ex, m.g, 5);
  Tensor x = Tensor::randn({6, 4}, 9);
  std::vector<int> lab = {2, 0, 1, 1, 2, 0};
  ex.set_input(m.x, x);
  ex.set_input(m.y, labels_from(lab));
  ex.run();
  Tensor h = cpu::relu(cpu::add_bias(cpu::matmul(x, ex.param(m.w1)), ex.param(m.b1)));
  Tensor lg = cpu::add_bias(cpu::matmul(h, ex.param(m.w2)), ex.param(m.b2));
  std::vector<int32_t> l32(lab.begin(), lab.end());
  check(std::fabs(cpu::softmax_ce_loss(lg, l32) - ex.loss()) < 1e-6, "executor loss == oracle ops loss");
}

static void test_matmul_transposes() {
  // all four transpose combinations through autodiff
  for (int combo = 0; combo < 4; ++combo) {
    const bool ta = combo & 1, tb = combo & 2;
    Graph g;
    int a = g.param(ta ? std::vector<int64_t>{4, 3} : std::vector<int64_t>{3, 4}, "a");
    int b = g.param(tb ? std::vector<int64_t>{5, 4} : std::vector<int64_t>{4, 5}, "b");
    int t = g.input({3, 5}, "t");
    int loss = g.mse(g.matmul(a, b, ta, tb), t);
    Executor ex(compile(g, loss));
    ex.param(a) = Tensor::randn(ex.param(a).shape(), 31 + combo);
    ex.param(b) = Tensor::randn(ex.param(b).shape(), 41 + combo);
    ex.set_input(t, Tensor::randn({3, 5}, 51));
    char name[32];
    std::snprintf(name, sizeof name, "matmul ta=%d tb=%d", ta, tb);
    gradcheck_program(name, ex, 1e-3);
  }
}

static void test_shared_value_accumulates() {
  // w is used twice: loss = mse(x@w + x@w, t) -> gradient contributions must add
  Graph g;
  int x = g.input({3, 4}, "x"), t = g.input({3, 2}, "t"), w = g.param({4, 2}, "w");
  int y = g.matmul(x, w);
  int b = g.param({2}, "b");
  int z = g.add_bias(g.matmul(x, w), b);
  int loss = g.mse(g.tanh(y), g.tanh(z));
  (void)t;
  Executor ex(compile(g, loss));
  init_params(ex, g, 3);
  ex.set_input(x, Tensor::randn({3, 4}, 12));
  ex.set_input(t, Tensor({3, 2}));
  ex.param(w) = Tensor::randn({4, 2}, 77);
  ex.param(b) = Tensor::randn({2}, 78);
  gradcheck_program("shared-w", ex, 1e-3);
}

struct Cnn { Graph g; int x, y, cw, cb, fw, fb, logits, loss; };

static Cnn build_cnn(int64_t B) {
  Cnn c;
  c.x = c.g.input({B, 1, 8, 8}, "x");
  c.y = c.g.input({B}, "labels");
  c.cw = c.g.param({3, 1, 3, 3}, "conv_w");
  c.cb = c.g.param({3}, "conv_b");
  c.fw = c.g.param({3 * 4 * 4, 2}, "fc_w");
  c.fb = c.g.param({2}, "fc_b");
  int h = c.g.tanh(c.g.conv2d(c.x, c.cw, c.cb, 1));
  h = c.g.maxpool2(h);
  h = c.g.reshape(h, {B, 48});
  c.logits = c.g.add_bias(c.g.matmul(h, c.fw), c.fb);
  c.loss = c.g.softmax_ce(c.logits, c.y);
  return c;
}

static void test_cnn_gradients() {
  Cnn c = build_cnn(2);
  Executor ex(compile(c.g, c.loss));
  init_params(ex, c.g, 200);
  ex.param(c.cb) = Tensor::randn({3}, 5, 0.2f);
  ex.set_input(c.x, Tensor::randn({2, 1, 8, 8}, 21));
  ex.set_input(c.y, labels_from({0, 1}));
  gradcheck_program("cnn", ex, 1e-3);
}

static void test_conv_known_values() {
  Graph g;
  int x = g.input({1, 1, 3, 3}), w = g.param({1, 1, 2, 2}), b = g.param({1});
  int y = g.conv2d(x, w, b, 0);
  int tgt = g.input({1, 1, 2, 2});
  int loss = g.mse(y, tgt);
  Executor ex(compile(g, loss, {y}));
  ex.set_input(x, Tensor({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}));
  ex.param(w) = Tensor({1, 1, 2, 2}, {1, 0, 0, 1});  // picks x[i][j] + x[i+1][j+1]
  ex.param(b) = Tensor({1}, std::vector<float>{10});
  ex.set_input(tgt, Tensor({1, 1, 2, 2}));
  ex.run();
  const float* o = ex.value(y);
  check(o[0] == 16 && o[1] == 18 && o[2] == 22 && o[3] == 24, "conv2d known values");
}

static void test_frozen_params_pruned() {
  Mlp full = build_mlp(6, 4, 5, 3, false, true);
  Mlp head = build_mlp(6, 4, 5, 3, true, true);
  Program pf = compile(full.g, full.loss), ph = compile(head.g, head.loss);
  check(pf.param_grads.size() == 4 && ph.param_grads.size() == 2, "frozen params get no gradient");
  check(ph.graph.size() < pf.graph.size(), "head-only graph is smaller than full graph");
  int dw1_like = 0;  // no backward op may produce a [in,hid] gradient when w1 is frozen
  for (size_t i = 0; i < ph.graph.size(); ++i) {
    const Node& n = ph.graph.node(static_cast<int>(i));
    if (n.op == Op::MatMul && n.shape == std::vector<int64_t>{4, 5}) ++dw1_like;
  }
  check(dw1_like == 0, "no dW1 matmul emitted for frozen layer");
  std::printf("     nodes: full=%zu head-only=%zu\n", pf.graph.size(), ph.graph.size());
}

static void test_memory_planner() {
  // deep MLP so lifetimes give the planner something to reuse
  Graph g;
  int x = g.input({16, 32}, "x"), y = g.input({16}, "y");
  int h = x;
  for (int i = 0; i < 6; ++i) {
    int w = g.param({32, 32}, "w"), b = g.param({32}, "b");
    h = g.tanh(g.add_bias(g.matmul(h, w), b));
  }
  int w = g.param({32, 4}, "wo");
  int loss = g.softmax_ce(g.matmul(h, w), y);
  Program p = compile(g, loss);
  const Graph& G = p.graph;
  const int n = static_cast<int>(G.size());
  std::vector<int> last(n);
  for (int i = 0; i < n; ++i) last[i] = i;
  for (int i = 0; i < n; ++i) for (int in : G.node(i).in) last[in] = std::max(last[in], i);
  last[p.loss] = n;
  for (auto& pg : p.param_grads) last[pg.second] = n;
  bool overlap = false;
  for (int a = 0; a < n; ++a) for (int b = a + 1; b < n; ++b) {
    if (p.plan.offset[a] < 0 || p.plan.offset[b] < 0 || last[a] < b) continue;  // disjoint lifetimes
    const int64_t as = p.plan.offset[a], ae = as + numel_of(G.node(a).shape);
    const int64_t bs = p.plan.offset[b], be = bs + numel_of(G.node(b).shape);
    if (as < be && bs < ae) overlap = true;
  }
  check(!overlap, "planner: live values never share memory");
  check(p.plan.arena_floats < p.plan.naive_floats, "planner: arena smaller than naive allocation");
  std::printf("     arena=%.1f KiB naive=%.1f KiB (%.0f%% saved)\n", p.plan.arena_floats * 4 / 1024.0,
              p.plan.naive_floats * 4 / 1024.0, 100.0 * (1.0 - double(p.plan.arena_floats) / double(p.plan.naive_floats)));
}

static void test_shape_validation() {
  auto throws = [](const std::function<void()>& f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; };
  Graph g;
  int a = g.input({2, 3}), b = g.input({4, 5});
  check(throws([&] { g.matmul(a, b); }), "graph rejects mismatched matmul");
  check(throws([&] { g.reshape(a, {7}); }), "graph rejects bad reshape");
  Graph g2;
  int p = g2.param({3}, "p", false);
  int l = g2.mse(p, g2.input({3}));
  check(throws([&] { compile(g2, l); }), "compile rejects loss without trainable params");
}

struct Data { Tensor x, y; };

static Data blobs(int per_class, uint64_t seed) {
  const int C = 3, D = 4, B = per_class * C;
  Tensor noise = Tensor::randn({B, D}, seed, 0.3f);
  const float centers[3][4] = {{2, 0, -2, 0}, {-2, 2, 0, 0}, {0, -2, 2, 2}};
  Data d{Tensor({B, D}), Tensor({B})};
  for (int i = 0; i < B; ++i) {
    d.y[i] = static_cast<float>(i % C);
    for (int j = 0; j < D; ++j) d.x[i * D + j] = centers[i % C][j] + noise[i * D + j];
  }
  return d;
}

static float accuracy(const Executor& ex, int logits, const Tensor& y) {
  const int64_t B = y.dim(0), C = ex.program().graph.node(logits).shape[1];
  const float* l = ex.value(logits);
  int ok = 0;
  for (int64_t i = 0; i < B; ++i) ok += (std::max_element(l + i * C, l + (i + 1) * C) - (l + i * C)) == static_cast<int64_t>(y[i]);
  return static_cast<float>(ok) / static_cast<float>(B);
}

static void test_training_mlp() {
  Data d = blobs(16, 3);
  for (int which = 0; which < 2; ++which) {
    Mlp m = build_mlp(48, 4, 16, 3, false, true);
    Executor ex(compile(m.g, m.loss, {m.logits}));
    init_params(ex, m.g, 11);
    ex.set_input(m.x, d.x);
    ex.set_input(m.y, d.y);
    auto opt = which == 0 ? make_sgd(ex.program(), {0.1f, 0.9f, 0.0f}) : make_adamw(ex.program(), {0.01f, 0.9f, 0.999f, 1e-8f, 0.0f});
    const float first = train_step(ex, *opt);
    float last = first;
    for (int i = 0; i < 150; ++i) last = train_step(ex, *opt);
    ex.run();
    char name[64];
    std::snprintf(name, sizeof name, "train MLP (%s): loss %.3f -> %.4f, acc %.0f%%", which ? "AdamW" : "SGD+momentum", first, last, 100 * accuracy(ex, m.logits, d.y));
    check(last < 0.05f && accuracy(ex, m.logits, d.y) == 1.0f, name);
  }
}

static void test_training_head_only() {
  Data d = blobs(16, 4);
  Mlp m = build_mlp(48, 4, 16, 3, true, true);
  Executor ex(compile(m.g, m.loss));
  init_params(ex, m.g, 13);
  Tensor w1_before = ex.param(m.w1);
  ex.set_input(m.x, d.x);
  ex.set_input(m.y, d.y);
  auto opt = make_adamw(ex.program(), {0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = train_step(ex, *opt);
  float last = first;
  for (int i = 0; i < 200; ++i) last = train_step(ex, *opt);
  bool same = true;
  for (size_t i = 0; i < w1_before.numel(); ++i) same = same && w1_before[i] == ex.param(m.w1)[i];
  check(same, "head-only training leaves frozen w1 bit-identical");
  check(last < first * 0.5f, "head-only training reduces loss");
}

static void test_training_cnn() {
  // vertical vs horizontal stripes with noise
  const int B = 16;
  Tensor x({B, 1, 8, 8}), y({B});
  Tensor noise = Tensor::randn({B, 1, 8, 8}, 99, 0.1f);
  for (int i = 0; i < B; ++i) {
    y[i] = static_cast<float>(i % 2);
    for (int r = 0; r < 8; ++r) for (int c = 0; c < 8; ++c)
      x[(i * 8 + r) * 8 + c] = ((i % 2 ? r : c) % 2 ? 1.0f : -1.0f) + noise[(i * 8 + r) * 8 + c];
  }
  Cnn c = build_cnn(B);
  Executor ex(compile(c.g, c.loss, {c.logits}));
  init_params(ex, c.g, 300);
  ex.set_input(c.x, x);
  ex.set_input(c.y, y);
  auto opt = make_adamw(ex.program(), {0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = train_step(ex, *opt);
  float last = first;
  for (int i = 0; i < 80; ++i) last = train_step(ex, *opt);
  ex.run();
  char name[80];
  std::snprintf(name, sizeof name, "train CNN: loss %.3f -> %.4f, acc %.0f%%", first, last, 100 * accuracy(ex, c.logits, y));
  check(last < 0.05f && accuracy(ex, c.logits, y) == 1.0f, name);
}

static void test_determinism() {
  Data d = blobs(8, 5);
  float res[2];
  for (int r = 0; r < 2; ++r) {
    Mlp m = build_mlp(24, 4, 8, 3, false, true);
    Executor ex(compile(m.g, m.loss));
    init_params(ex, m.g, 17);
    ex.set_input(m.x, d.x);
    ex.set_input(m.y, d.y);
    auto opt = make_adamw(ex.program(), {0.01f, 0.9f, 0.999f, 1e-8f, 0.01f});
    for (int i = 0; i < 20; ++i) train_step(ex, *opt);
    res[r] = ex.loss();
  }
  check(res[0] == res[1], "training is bit-for-bit deterministic");
}

int main() {
  test_shape_validation();
  test_conv_known_values();
  test_matches_oracle();
  test_matmul_transposes();
  test_mlp_gradients();
  test_shared_value_accumulates();
  test_cnn_gradients();
  test_frozen_params_pruned();
  test_memory_planner();
  test_training_mlp();
  test_training_head_only();
  test_training_cnn();
  test_determinism();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
