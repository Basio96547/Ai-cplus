// Vision family (pooling, normalisation, resampling, padding) on the CPU reference executor:
//  1. forward, loss and every gradient against PyTorch float64 + autograd (tests/data/vision, scripts/make_vision_golden.py)
//  2. the host-side running-statistics update of batchnorm2d_train against torch
//  3. builder errors (PyTorch rejects the same calls), frozen parameters get no gradient nodes
//  4. finite-difference gradchecks of every op on configurations the goldens do not cover, and of a small CNN
//  5. random-configuration fuzzing: the builders reject or the CPU kernels run without touching memory out of range
//     (also run under -fsanitize=address,undefined)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

#include "nn/batchnorm_stats.h"
#include "tests/gradcheck.h"
#include "tests/vision_cases.h"

using namespace aic;
using vt::Built;
using vt::Case;
using vt::Golden;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static bool throws_invalid(const std::function<void()>& f) {
  try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
  return false;
}

// ---- 1. goldens ------------------------------------------------------------------------------------------------
static double g_worst_y = 0, g_worst_grad = 0, g_worst_loss = 0, g_worst_stats = 0;

static void test_goldens(const Golden& gold) {
  constexpr double kTol = 1e-4;
  std::map<std::string, std::pair<double, int>> per_op;  // op -> (worst error, cases)
  for (const Case& c : gold.cases) {
    Built b = vt::build(c);
    const vt::Result r = vt::run_cpu(b, gold, c);
    double ey = vt::norm_err(r.y, gold.get(c, "y")), eg = 0, es = 0;
    const double el = std::fabs(r.loss - c.loss) / std::max(std::fabs(c.loss), 1e-6);
    bool grads_ok = true;
    std::set<std::string> want;
    for (const auto& kv : c.t) if (kv.first.rfind("g_", 0) == 0) want.insert(kv.first.substr(2));
    for (const auto& kv : r.grads) grads_ok = grads_ok && want.count(kv.first);  // no gradient for frozen params
    grads_ok = grads_ok && r.grads.size() == want.size();
    for (const std::string& name : want) {
      const auto it = r.grads.find(name);
      eg = it == r.grads.end() ? 1e9 : std::max(eg, vt::norm_err(it->second, gold.get(c, "g_" + name)));
    }
    if (c.has("stats")) es = vt::norm_err(r.stats, gold.get(c, "stats"));
    const double worst = std::max({ey, eg, el, es});
    g_worst_y = std::max(g_worst_y, ey); g_worst_grad = std::max(g_worst_grad, eg);
    g_worst_loss = std::max(g_worst_loss, el); g_worst_stats = std::max(g_worst_stats, es);
    auto& po = per_op[c.op];
    po.first = std::max(po.first, worst); ++po.second;
    char msg[240];
    std::snprintf(msg, sizeof msg, "%-34s y %.1e  grads %.1e  loss %.1e%s", c.name.c_str(), ey, eg, el, c.has("stats") ? "  stats ok" : "");
    check(worst < kTol && grads_ok, msg);
  }
  std::printf("     worst over %zu golden cases (normalised max error): y %.2e, grads %.2e, loss %.2e, batch stats %.2e\n",
              gold.cases.size(), g_worst_y, g_worst_grad, g_worst_loss, g_worst_stats);
  for (const auto& [op, v] : per_op) std::printf("     %-26s %3d cases, worst %.2e\n", op.c_str(), v.second, v.first);
}

// ---- 2. running statistics -----------------------------------------------------------------------------------
static void test_running_stats(const Golden& gold) {
  int n = 0;
  double worst = 0;
  for (const Case& c : gold.cases) {
    if (c.op != "batchnorm2d_train") continue;
    Tensor rm = gold.get(c, "running_mean0"), rv = gold.get(c, "running_var0");
    Built b = vt::build(c);
    const vt::Result r = vt::run_cpu(b, gold, c);
    nn::update_running_stats(rm, rv, r.stats.data(), static_cast<float>(c.f("momentum")));
    worst = std::max({worst, vt::norm_err(rm, gold.get(c, "running_mean1")), vt::norm_err(rv, gold.get(c, "running_var1"))});
    ++n;
  }
  char msg[120];
  std::snprintf(msg, sizeof msg, "running mean/var update == torch.batch_norm (momentum 0.1) on %d cases, max err %.1e", n, worst);
  check(n > 0 && worst < 1e-5, msg);
  Tensor a({3}), b2({3}), b3({4});
  check(throws_invalid([&] { nn::update_running_stats(a, b3, a.data(), 0.1f); }), "update_running_stats rejects mismatched shapes");
  check(throws_invalid([&] { nn::update_running_stats(a, b2, a.data(), 1.5f); }), "update_running_stats rejects momentum > 1");
}

// ---- 3. errors and pruning -----------------------------------------------------------------------------------
static void test_errors(const Golden& gold) {
  for (const vt::ErrCase& e : gold.errors) {
    Case c;
    c.name = e.name; c.op = e.op; c.attrs = e.attrs;
    const bool ok = throws_invalid([&] {
      Graph g;
      std::map<std::string, int> nodes;
      nodes["x"] = g.param(e.x_shape, "x");
      const int64_t C = e.x_shape[1];
      nodes["gamma"] = g.param({C}, "gamma"); nodes["beta"] = g.param({C}, "beta");
      int stats = -1;
      vt::call_builder(g, c.op, &c, nodes, &stats);
    });
    check(ok, "PyTorch rejects, builder throws invalid_argument: " + e.name);
  }
  // readable messages
  {
    Graph g;
    const int x = g.param({1, 4, 1, 1}, "x"), ga = g.param({4}, "g"), be = g.param({4}, "b");
    try { g.batchnorm2d_train(x, ga, be); check(false, "train-mode batch norm with one value per channel"); }
    catch (const std::invalid_argument& e) {
      check(std::string(e.what()).find("more than one value per channel") != std::string::npos, std::string("message: ") + e.what());
    }
  }
}

static void test_validation() {
  Graph g;
  const int x = g.param({2, 4, 6, 6}, "x"), v = g.param({4}, "v"), w = g.param({5}, "w"), flat = g.param({2, 4}, "flat");
  const double inf = std::numeric_limits<double>::infinity();
  struct Bad { const char* what; std::function<void()> f; };
  const std::vector<Bad> bad = {
      {"maxpool2d on a rank-2 tensor", [&] { g.maxpool2d(flat, 2, 2); }},
      {"maxpool2d zero kernel", [&] { g.maxpool2d(x, 0, 1); }},
      {"maxpool2d zero stride", [&] { g.maxpool2d(x, 2, 0); }},
      {"maxpool2d zero dilation", [&] { g.maxpool2d(x, 2, 1, 0, 0); }},
      {"maxpool2d negative padding", [&] { g.maxpool2d(x, 2, 1, -1); }},
      {"maxpool2d padding > kernel/2", [&] { g.maxpool2d(x, 3, 1, 2); }},
      {"maxpool2d kernel larger than input", [&] { g.maxpool2d(x, 7, 1); }},
      {"maxpool2d huge kernel", [&] { g.maxpool2d(x, 1 << 30, 1); }},
      {"maxpool2d huge stride", [&] { g.maxpool2d(x, 2, 1 << 30); }},
      {"maxpool2d window entirely in the padding (dilation 7 on 6 px)", [&] { g.maxpool2d(x, 2, 2, 1, 1, 1, 1, 7, 7, false); }},
      {"maxpool2d window entirely in the padding (width only)", [&] { g.maxpool2d(x, 2, 2, 1, 1, 1, 1, 1, 7, false); }},
      {"avgpool2d padding > kernel/2", [&] { g.avgpool2d(x, 2, 1, 2); }},
      {"avgpool2d kernel larger than input", [&] { g.avgpool2d(x, 9, 1); }},
      {"adaptive output 0", [&] { g.adaptive_avg_pool2d(x, 0, 2); }},
      {"adaptive negative output", [&] { g.adaptive_avg_pool2d(x, 2, -1); }},
      {"batchnorm2d wrong gamma shape", [&] { g.batchnorm2d(x, w, v, v, v); }},
      {"batchnorm2d wrong variance shape", [&] { g.batchnorm2d(x, v, v, v, w); }},
      {"batchnorm2d negative eps", [&] { g.batchnorm2d(x, v, v, v, v, -1e-5f); }},
      {"batchnorm2d NaN eps", [&] { g.batchnorm2d(x, v, v, v, v, std::nanf("")); }},
      {"batchnorm2d_train rank 2", [&] { g.batchnorm2d_train(flat, v, v); }},
      {"groupnorm 3 groups of 4 channels", [&] { g.groupnorm(x, v, v, 3); }},
      {"groupnorm 0 groups", [&] { g.groupnorm(x, v, v, 0); }},
      {"groupnorm wrong beta", [&] { g.groupnorm(x, v, w, 2); }},
      {"upsample_nearest2d size 0", [&] { g.upsample_nearest2d(x, 0, 4); }},
      {"upsample_nearest2d_scale 0", [&] { g.upsample_nearest2d_scale(x, 0.0, 1.0); }},
      {"upsample_nearest2d_scale NaN", [&] { g.upsample_nearest2d_scale(x, std::nan(""), 1.0); }},
      {"upsample_nearest2d_scale inf", [&] { g.upsample_nearest2d_scale(x, inf, 1.0); }},
      {"upsample_nearest2d_scale shrinks to 0", [&] { g.upsample_nearest2d_scale(x, 0.1, 0.1); }},
      {"upsample_bilinear2d negative size", [&] { g.upsample_bilinear2d(x, -3, 4, false); }},
      {"upsample_bilinear2d huge size", [&] { g.upsample_bilinear2d(x, 1 << 30, 1 << 30, true); }},
      {"pixel_shuffle r*r not dividing C", [&] { g.pixel_shuffle(x, 3); }},
      {"pixel_shuffle r 0", [&] { g.pixel_shuffle(x, 0); }},
      {"pixel_shuffle huge r", [&] { g.pixel_shuffle(x, 1 << 30); }},
      {"pixel_unshuffle size not divisible", [&] { g.pixel_unshuffle(x, 4); }},
      {"pixel_unshuffle huge r", [&] { g.pixel_unshuffle(x, 1 << 30); }},
      {"pad2d reflect >= size", [&] { g.pad2d(x, 6, 0, 0, 0, PadMode::Reflect); }},
      {"pad2d reflect negative", [&] { g.pad2d(x, -1, 0, 0, 0, PadMode::Reflect); }},
      {"pad2d replicate negative", [&] { g.pad2d(x, 0, -1, 0, 0, PadMode::Replicate); }},
      {"pad2d crops everything", [&] { g.pad2d(x, -3, -3, 0, 0, PadMode::Constant); }},
      {"pad2d huge", [&] { g.pad2d(x, 1 << 30, 1 << 30, 0, 0, PadMode::Replicate); }},
      {"pad2d unknown mode", [&] { g.pad2d(x, 1, 1, 1, 1, static_cast<PadMode>(7)); }},
      {"maxpool1d on rank 4", [&] { g.maxpool1d(x, 2, 2); }},
      {"adaptive_avg_pool1d on rank 4", [&] { g.adaptive_avg_pool1d(x, 2); }},
  };
  for (const Bad& b : bad) check(throws_invalid(b.f), std::string("invalid_argument: ") + b.what);
  // valid edge cases still build
  check(!throws_invalid([&] { g.maxpool2d(x, 6, 6); g.avgpool2d(x, 6, 1, 3); g.pad2d(x, -2, 3, 0, -1); g.pixel_shuffle(g.reshape(x, {2, 4, 6, 6}), 2); }),
        "valid edge configurations build");
  // a dilated window with at least one tap on the input is fine (taps at -1 and 4 on 6 pixels); one with none is rejected
  check(!throws_invalid([&] { g.maxpool2d(x, 2, 2, 1, 1, 1, 1, 5, 5, false); }), "maxpool2d with a dilated window that still touches the input builds");
  try { g.maxpool2d(x, 2, 2, 1, 1, 1, 1, 7, 7, false); check(false, "all-padding max pool window"); }
  catch (const std::invalid_argument& e) { check(std::string(e.what()).find("entirely in the padding") != std::string::npos, std::string("message: ") + e.what()); }
}

static void test_pruning() {
  // gamma/beta trainable, x an Input: only the parameter gradients exist, no gradient w.r.t. x is computed
  for (int mode = 0; mode < 3; ++mode) {
    Graph g;
    const int x = g.input({2, 4, 3, 3}, "x"), ga = g.param({4}, "gamma"), be = g.param({4}, "beta");
    int y;
    if (mode == 0) {
      const int rm = g.param({4}, "rm", false), rv = g.param({4}, "rv", false);
      y = g.batchnorm2d(x, ga, be, rm, rv);
    } else if (mode == 1) y = g.batchnorm2d_train(x, ga, be);
    else y = g.groupnorm(x, ga, be, 2);
    const int t = g.input({2, 4, 3, 3}, "t");
    const int loss = g.mse(y, t);
    Program p = compile(g, loss);
    int grad_x_ops = 0;
    for (const Node& n : p.graph.nodes()) grad_x_ops += (n.op == Op::BatchNormInferGradX || n.op == Op::BatchNormTrainGradX || n.op == Op::GroupNormGradX);
    const char* names[] = {"frozen batchnorm2d", "batchnorm2d_train", "groupnorm"};
    check(p.param_grads.size() == 2 && grad_x_ops == 0, std::string(names[mode]) + ": gradients only for gamma and beta, no input-gradient node");
  }
  // frozen running statistics must not be trainable
  Graph g;
  const int x = g.param({2, 3, 2, 2}, "x"), ga = g.param({3}, "g"), be = g.param({3}, "b"), rm = g.param({3}, "rm", true), rv = g.param({3}, "rv", false);
  const int y = g.batchnorm2d(x, ga, be, rm, rv);
  const int t = g.input({2, 3, 2, 2}, "t");
  const int loss = g.mse(y, t);
  check(throws_invalid([&] { compile(g, loss); }), "trainable running statistics: autodiff throws a readable error");
  // the stats node is for the host, it cannot feed the loss
  Graph g2;
  const int x2 = g2.param({2, 3, 2, 2}, "x"), g2a = g2.param({3}, "g"), g2b = g2.param({3}, "b");
  int stats = -1;
  g2.batchnorm2d_train(x2, g2a, g2b, 1e-5f, &stats);
  const int loss2 = g2.mse(g2.reshape(stats, {6}), g2.input({6}, "t"));
  check(throws_invalid([&] { compile(g2, loss2); }), "BatchNormStats cannot feed the loss (autodiff throws)");
}

// ---- 4. finite-difference gradchecks ---------------------------------------------------------------------------
// Distinct, well separated values (a shuffled ramp) so that max pooling's argmax never flips under the perturbation.
static Tensor separated(const std::vector<int64_t>& shape, uint64_t seed) {
  Tensor t(shape);
  std::vector<float> v(t.numel());
  for (size_t i = 0; i < v.size(); ++i) v[i] = 0.07f * static_cast<float>(i) - 0.035f * static_cast<float>(v.size());
  vt::Rng r(seed);
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[r.next() % i]);
  for (size_t i = 0; i < v.size(); ++i) t[i] = v[i];
  return t;
}

struct FdParam { std::string name; Tensor init; bool train; };
static void fd(const char* name, std::vector<FdParam> ps, const std::function<int(Graph&, std::map<std::string, int>&)>& op, double tol = 6e-3) {
  Graph g;
  std::map<std::string, int> nodes;
  for (const auto& p : ps) nodes[p.name] = g.param(p.init.shape(), p.name, p.train);
  const int y = op(g, nodes);
  const int tgt = g.input(g.node(y).shape, "t");
  const int loss = g.mse(y, tgt);
  Executor ex(compile(g, loss));
  const Tensor target = vt::fill_tensor("target", g.node(y).shape, 99);
  for (const auto& p : ps) ex.param(nodes[p.name]) = p.init;
  ex.set_input(tgt, target);
  ex.run();
  std::map<int, Tensor> analytic;
  for (const auto& [pn, gn] : ex.program().param_grads) {
    Tensor a(g.node(pn).shape);
    std::copy(ex.value(gn), ex.value(gn) + a.numel(), a.data());
    analytic[pn] = a;
  }
  for (const auto& p : ps) {
    if (!p.train) continue;
    const int node = nodes[p.name];
    const std::string label = std::string(name) + " d" + p.name;
    if (!analytic.count(node)) { check(false, label + ": no gradient produced"); continue; }
    test::gradcheck(label.c_str(), p.init, [&](const Tensor& v) {
      ex.param(node) = v;
      ex.run();
      const double l = ex.loss();
      ex.param(node) = p.init;
      return l;
    }, analytic[node], 1e-2, tol);
  }
}

static void test_gradchecks() {
  const auto X = [](std::vector<int64_t> s, uint64_t seed) { return FdParam{"x", separated(s, seed), true}; };
  const auto R = [](const char* n, std::vector<int64_t> s, uint64_t seed, bool train = true) { return FdParam{n, vt::fill_tensor(n, s, seed), train}; };
  fd("maxpool2d k3x2 s2x1 p1x1 d1x2 ceil", {X({2, 2, 9, 7}, 1)}, [](Graph& g, auto& n) { return g.maxpool2d(n["x"], 3, 2, 2, 1, 1, 1, 1, 2, true); });
  fd("maxpool2d resnet 3x3 s2 p1", {X({1, 2, 10, 9}, 2)}, [](Graph& g, auto& n) { return g.maxpool2d(n["x"], 3, 2, 1); });
  fd("avgpool2d k3 s2 p1 nocip ceil", {R("x", {2, 2, 7, 6}, 3)}, [](Graph& g, auto& n) { return g.avgpool2d(n["x"], 3, 2, 1, false, true); });
  fd("avgpool2d k2x3 s1x2 p1 cip", {R("x", {1, 2, 6, 7}, 4)}, [](Graph& g, auto& n) { return g.avgpool2d(n["x"], 2, 3, 1, 2, 1, 1, true, false); });
  fd("adaptive_avg_pool2d 3x2 from 7x5", {R("x", {2, 2, 7, 5}, 5)}, [](Graph& g, auto& n) { return g.adaptive_avg_pool2d(n["x"], 3, 2); });
  fd("global_avg_pool", {R("x", {2, 3, 5, 4}, 6)}, [](Graph& g, auto& n) { return g.global_avg_pool(n["x"]); });
  fd("maxpool1d", {X({2, 2, 13}, 7)}, [](Graph& g, auto& n) { return g.maxpool1d(n["x"], 3, 2, 1, 1, true); });
  fd("batchnorm2d frozen", {R("x", {3, 3, 4, 2}, 8), R("gamma", {3}, 9), R("beta", {3}, 10), R("mean", {3}, 11, false), R("var", {3}, 12, false)},
     [](Graph& g, auto& n) { return g.batchnorm2d(n["x"], n["gamma"], n["beta"], n["mean"], n["var"], 1e-3f); });
  fd("batchnorm2d_train", {R("x", {3, 3, 4, 2}, 13), R("gamma", {3}, 14), R("beta", {3}, 15)},
     [](Graph& g, auto& n) { return g.batchnorm2d_train(n["x"], n["gamma"], n["beta"], 1e-5f); });
  fd("batchnorm2d_train batch 1", {R("x", {1, 4, 3, 3}, 16), R("gamma", {4}, 17), R("beta", {4}, 18)},
     [](Graph& g, auto& n) { return g.batchnorm2d_train(n["x"], n["gamma"], n["beta"], 1e-3f); });
  fd("groupnorm g2", {R("x", {2, 6, 3, 3}, 19), R("gamma", {6}, 20), R("beta", {6}, 21)},
     [](Graph& g, auto& n) { return g.groupnorm(n["x"], n["gamma"], n["beta"], 2); });
  fd("groupnorm instance (g=C)", {R("x", {2, 4, 3, 3}, 22), R("gamma", {4}, 23), R("beta", {4}, 24)},
     [](Graph& g, auto& n) { return g.groupnorm(n["x"], n["gamma"], n["beta"], 4); });
  fd("groupnorm g1", {R("x", {2, 4, 2, 3}, 25), R("gamma", {4}, 26), R("beta", {4}, 27)},
     [](Graph& g, auto& n) { return g.groupnorm(n["x"], n["gamma"], n["beta"], 1); });
  fd("upsample_nearest2d scale 1.7", {R("x", {1, 2, 4, 5}, 28)}, [](Graph& g, auto& n) { return g.upsample_nearest2d_scale(n["x"], 1.7, 2.3); });
  fd("upsample_nearest2d down", {R("x", {1, 2, 9, 8}, 29)}, [](Graph& g, auto& n) { return g.upsample_nearest2d(n["x"], 4, 3); });
  fd("upsample_bilinear2d align", {R("x", {1, 2, 4, 5}, 30)}, [](Graph& g, auto& n) { return g.upsample_bilinear2d(n["x"], 9, 7, true); });
  fd("upsample_bilinear2d noalign", {R("x", {1, 2, 4, 5}, 31)}, [](Graph& g, auto& n) { return g.upsample_bilinear2d(n["x"], 7, 11, false); });
  fd("upsample_bilinear2d down", {R("x", {1, 2, 9, 8}, 32)}, [](Graph& g, auto& n) { return g.upsample_bilinear2d(n["x"], 4, 3, false); });
  fd("pixel_shuffle r2", {R("x", {1, 8, 3, 2}, 33)}, [](Graph& g, auto& n) { return g.pixel_shuffle(n["x"], 2); });
  fd("pixel_unshuffle r3", {R("x", {1, 2, 6, 3}, 34)}, [](Graph& g, auto& n) { return g.pixel_unshuffle(n["x"], 3); });
  fd("pad2d reflect", {R("x", {1, 2, 5, 4}, 35)}, [](Graph& g, auto& n) { return g.pad2d(n["x"], 3, 2, 1, 3, PadMode::Reflect); });
  fd("pad2d replicate", {R("x", {1, 2, 3, 4}, 36)}, [](Graph& g, auto& n) { return g.pad2d(n["x"], 2, 3, 4, 1, PadMode::Replicate); });
  fd("pad2d constant (negative)", {R("x", {1, 2, 5, 6}, 37)}, [](Graph& g, auto& n) { return g.pad2d(n["x"], -1, 2, 1, -2, PadMode::Constant, 0.5f); });
}

// A small CNN: conv -> batchnorm (batch stats) -> relu -> maxpool -> conv -> groupnorm -> avgpool -> global pool -> linear.
// Gradients flow through the statistics of two normalisation layers into the convolution weights.
static void test_cnn_gradcheck() {
  const auto build = [](Graph& g, std::vector<int>& params) {
    const int x = g.input({3, 2, 8, 8}, "x"), lab = g.input({3}, "labels");
    const int w1 = g.param({4, 2, 3, 3}, "w1"), b1 = g.param({4}, "b1"), ga = g.param({4}, "bn.g"), be = g.param({4}, "bn.b");
    const int w2 = g.param({4, 4, 3, 3}, "w2"), b2 = g.param({4}, "b2"), gb = g.param({4}, "gn.g"), bb = g.param({4}, "gn.b");
    const int fw = g.param({4, 3}, "fw"), fb = g.param({3}, "fb");
    int h = g.conv2d(x, w1, b1, 1);
    h = g.relu(g.batchnorm2d_train(h, ga, be, 1e-5f));
    h = g.maxpool2d(h, 2, 2);                       // 4x4
    h = g.conv2d(h, w2, b2, 1);
    h = g.groupnorm(h, gb, bb, 2);
    h = g.avgpool2d(h, 2, 2);                       // 2x2
    h = g.reshape(g.global_avg_pool(h), {3, 4});
    params = {w1, b1, ga, be, w2, b2, gb, bb, fw, fb};
    return g.softmax_ce(g.add_bias(g.matmul(h, fw), fb), lab);
  };
  Graph g;
  std::vector<int> params;
  const int loss = build(g, params);
  Executor ex(compile(g, loss));
  std::vector<Tensor> init;
  for (size_t i = 0; i < params.size(); ++i) {
    Tensor t = Tensor::randn(g.node(params[i]).shape, 50 + i, 0.4f);
    if (g.node(params[i]).name == "bn.g" || g.node(params[i]).name == "gn.g") for (size_t k = 0; k < t.numel(); ++k) t[k] += 1.0f;
    init.push_back(t);
    ex.param(params[i]) = t;
  }
  Tensor lab({3}, {0, 2, 1});
  ex.set_input(0, Tensor::randn({3, 2, 8, 8}, 7, 1.0f));
  ex.set_input(1, lab);
  ex.run();
  std::map<int, Tensor> an;
  for (const auto& [pn, gn] : ex.program().param_grads) { Tensor a(g.node(pn).shape); std::copy(ex.value(gn), ex.value(gn) + a.numel(), a.data()); an[pn] = a; }
  bool all = an.size() == params.size();
  check(all, "CNN with batch/group norm: every parameter receives a gradient");
  for (size_t i = 0; i < params.size(); ++i)
    test::gradcheck(("cnn d" + g.node(params[i]).name).c_str(), init[i], [&](const Tensor& v) {
      ex.param(params[i]) = v; ex.run(); const double l = ex.loss(); ex.param(params[i]) = init[i]; return l;
    }, an[params[i]], 1e-2, 2e-2);
}

// Train a tiny classifier with batch-statistics normalisation, keep the running statistics on the host (the
// documented update path) and check they converge to the batch statistics: then the frozen-statistics graph
// computes what the train graph computed.
static void test_running_stats_flow() {
  Graph g;
  const int x = g.input({6, 3, 4, 4}, "x");
  const int ga = g.param({3}, "g"), be = g.param({3}, "b");
  int stats = -1;
  const int y = g.batchnorm2d_train(x, ga, be, 1e-5f, &stats);
  const int tg = g.input({6, 3, 4, 4}, "t");
  const int loss = g.mse(y, tg);
  Executor train(compile(g, loss, {y, stats}));
  Tensor xs = Tensor::randn({6, 3, 4, 4}, 5, 2.0f);
  for (size_t i = 0; i < xs.numel(); ++i) xs[i] += static_cast<float>(1 + (i / 16) % 3);  // channel offsets 1..3
  train.param(ga) = Tensor({3}, 1.0f);
  train.param(be) = Tensor({3}, 0.0f);
  train.set_input(x, xs);
  train.set_input(tg, Tensor({6, 3, 4, 4}));
  Tensor rm({3}, 0.0f), rv({3}, 1.0f);
  for (int step = 0; step < 80; ++step) {
    train.run();
    nn::update_running_stats(rm, rv, train.value(stats), 0.1f);
  }
  const float* st = train.value(stats);
  double e = 0;
  for (int c = 0; c < 3; ++c) e = std::max({e, static_cast<double>(std::fabs(rm[c] - st[c])), static_cast<double>(std::fabs(rv[c] - st[3 + c]))});
  char msg[120];
  std::snprintf(msg, sizeof msg, "running stats after 80 updates == batch stats (max abs diff %.1e)", e);
  check(e < 1e-3, msg);
  // the frozen graph with those statistics reproduces the train-mode output up to the biased/unbiased variance factor
  Graph h;
  const int hx = h.input({6, 3, 4, 4}, "x"), hg = h.param({3}, "g"), hb = h.param({3}, "b"), hm = h.param({3}, "m", false), hv = h.param({3}, "v", false);
  const int hy = h.batchnorm2d(hx, hg, hb, hm, hv, 1e-5f);
  Executor ev(compile(h, hy, {}, 16, false));
  ev.param(hg) = Tensor({3}, 1.0f); ev.param(hb) = Tensor({3}, 0.0f); ev.param(hm) = rm; ev.param(hv) = rv;
  ev.set_input(hx, xs);
  ev.run();
  double worst = 0;
  const float* yt = train.value(y);
  const double m = 6 * 16;
  for (size_t i = 0; i < xs.numel(); ++i) {
    const int c = static_cast<int>((i / 16) % 3);
    // train: (x-mean)/sqrt(var_b+eps); eval: (x-mean)/sqrt(var_u+eps) with var_u = var_b*m/(m-1)
    const double want = yt[i] * std::sqrt((static_cast<double>(st[3 + c]) * (m - 1) / m + 1e-5) / (static_cast<double>(st[3 + c]) + 1e-5));
    worst = std::max(worst, std::fabs(want - ev.value(hy)[i]));
  }
  std::snprintf(msg, sizeof msg, "frozen-statistics graph == train graph with converged running stats (max abs diff %.1e)", worst);
  check(worst < 1e-3, msg);
}

// ---- 5. fuzzing -------------------------------------------------------------------------------------------------
static void test_fuzz(int iterations) {
  int built = 0, rejected = 0, ran = 0;
  std::map<std::string, int> ok_by_op, bad_by_op;
  for (int it = 0; it < iterations; ++it) {
    vt::Rng rng(1000 + it);
    vt::Spec sp = vt::random_spec(rng);
    Built b;
    bool ok = false;
    try { b = vt::build_from(sp.c, sp.in); ok = true; } catch (const std::invalid_argument&) { ++rejected; ++bad_by_op[sp.c.op]; }
    catch (const std::exception& e) { check(false, std::string("fuzz: builder threw a non-invalid_argument exception: ") + e.what()); return; }
    if (!ok) continue;
    ++built; ++ok_by_op[sp.c.op];
    // pooling shape rule, derived directly from the definition (independent of vision::pool_out_size)
    if (sp.c.op == "maxpool2d") {
      const auto& xs = sp.in["x"].first;
      const auto& ys = b.g.node(b.y).shape;
      // the documented rule in floating point: floor/ceil((in + 2p - d(k-1) - 1) / s) + 1, and with ceil_mode the last
      // window is dropped when it would start beyond input + left padding (PyTorch's pooling_output_shape)
      auto windows = [&](int64_t in, int k, int s, int p, int d, bool ceil_mode) {
        const double span = static_cast<double>(in + 2 * p - static_cast<int64_t>(d) * (k - 1) - 1) / s;
        int64_t o = static_cast<int64_t>(ceil_mode ? std::ceil(span) : std::floor(span)) + 1;
        if (ceil_mode && (o - 1) * s >= in + p) --o;
        return o;
      };
      const bool ce = sp.c.i("ceil") != 0;
      const int64_t eh = windows(xs[2], sp.c.i("kh"), sp.c.i("sh"), sp.c.i("ph"), sp.c.i("dh"), ce);
      const int64_t ew = windows(xs[3], sp.c.i("kw"), sp.c.i("sw"), sp.c.i("pw"), sp.c.i("dw"), ce);
      if (ys[2] != eh || ys[3] != ew) {
        char d[300];
        std::snprintf(d, sizeof d, "fuzz: maxpool2d output [%lld,%lld] != window count [%lld,%lld] for in %lldx%lld k %dx%d s %dx%d p %dx%d d %dx%d ceil %d",
                      (long long)ys[2], (long long)ys[3], (long long)eh, (long long)ew, (long long)xs[2], (long long)xs[3], sp.c.i("kh"), sp.c.i("kw"),
                      sp.c.i("sh"), sp.c.i("sw"), sp.c.i("ph"), sp.c.i("pw"), sp.c.i("dh"), sp.c.i("dw"), (int)ce);
        check(false, d);
        return;
      }
    }
    try {
      const vt::Result r = vt::run_cpu_random(b, 7 + it);
      ++ran;
      bool finite = std::isfinite(r.loss) && std::isfinite(r.y[0]);
      for (size_t i = 0; i < r.y.numel(); ++i) finite = finite && std::isfinite(r.y[i]);
      for (const auto& kv : r.grads) for (size_t i = 0; i < kv.second.numel(); ++i) finite = finite && std::isfinite(kv.second[i]);
      if (!finite) { check(false, "fuzz: non-finite value from " + sp.c.op); return; }
    } catch (const std::exception& e) {
      check(false, std::string("fuzz: executor threw for a built graph (") + sp.c.op + "): " + e.what());
      return;
    }
  }
  char msg[200];
  std::snprintf(msg, sizeof msg, "fuzz: %d random configurations over %zu ops: %d built and ran fwd+bwd, %d rejected cleanly", iterations, ok_by_op.size(), ran, rejected);
  check(built == ran && ok_by_op.size() >= 17, msg);
}

// Extreme attribute values must be rejected (or accepted) without overflow or an unbounded allocation.
static void test_extreme_values() {
  const int ext[] = {std::numeric_limits<int>::min(), -1, 0, 1, 2, 46340, 46341, 1 << 20, 1 << 24, (1 << 24) + 1, std::numeric_limits<int>::max()};
  Graph g;
  const int x = g.param({1, 2, 4, 4}, "x"), v = g.param({2}, "v");
  int accepted = 0, rejected = 0;
  const auto attempt = [&](const std::function<void()>& f) {
    try { f(); ++accepted; } catch (const std::invalid_argument&) { ++rejected; }
  };
  for (int a : ext)
    for (int b : ext) {
      attempt([&] { g.maxpool2d(x, a, b, a, b, a, b, a, b, a & 1); });
      attempt([&] { g.maxpool2d(x, a, b, 1, 1, 0, 0, 1, 1, false); });
      attempt([&] { g.maxpool2d(x, 2, 2, a, b, 0, 0, 1, 1, true); });
      attempt([&] { g.avgpool2d(x, a, b, a, b, a, b, true, false); });
      attempt([&] { g.adaptive_avg_pool2d(x, a, b); });
      attempt([&] { g.upsample_nearest2d(x, a, b); });
      attempt([&] { g.upsample_bilinear2d(x, a, b, true); });
      attempt([&] { g.pad2d(x, a, b, a, b, PadMode::Replicate); });
      attempt([&] { g.pad2d(x, a, b, a, b, PadMode::Constant); });
      attempt([&] { g.pad2d(x, a, b, 0, 0, PadMode::Reflect); });
      attempt([&] { g.pixel_shuffle(x, a); });
      attempt([&] { g.pixel_unshuffle(x, a); });
      attempt([&] { g.groupnorm(x, v, v, a); });
      attempt([&] { g.maxpool1d(g.reshape(x, {1, 2, 16}), a, b, 0, 1, false); });
    }
  for (double s : {0.0, -1.0, 1e-300, 1e300, 1e9, 3.5, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::max()}) {
    attempt([&] { g.upsample_nearest2d_scale(x, s, s); });
    attempt([&] { g.upsample_bilinear2d_scale(x, s, 2.0, false); });
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "extreme attribute values: %d accepted, %d rejected, no overflow or crash", accepted, rejected);
  check(accepted > 0 && rejected > 0, msg);
}

int main() {
  Golden gold;
  try { gold = vt::load_golden(); }
  catch (const std::exception& e) { std::printf("FAIL cannot load the golden data: %s\n", e.what()); return 1; }
  std::printf("loaded %zu golden cases and %zu error cases\n", gold.cases.size(), gold.errors.size());
  test_goldens(gold);
  test_running_stats(gold);
  test_errors(gold);
  test_validation();
  test_pruning();
  test_gradchecks();
  test_cnn_gradcheck();
  test_running_stats_flow();
  test_extreme_values();
  test_fuzz(std::getenv("AIC_FUZZ_ITERS") ? std::atoi(std::getenv("AIC_FUZZ_ITERS")) : 4000);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
