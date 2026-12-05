// CPU tests of the loss family (l2_normalize, bce_with_logits, softmax_ce_ls, kl_div_logits, info_nce, triplet, huber /
// smooth_l1, cosine_embedding, seq_logprob, dpo): forward and backward against float64 PyTorch + autograd goldens
// (tests/data/loss, scripts/make_loss_golden.py), finite-difference gradient checks, the conventions (ignored labels,
// stop-gradients, weighted sums of losses), builder validation, the memory plan, robustness against hostile values, and
// the end-to-end recipes (label-smoothed classifier, distillation, a DPO step on a tiny decoder).
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "nn/llama.h"
#include "nn/loss_recipes.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/loss_ref.h"
#include "train/optimizer.h"

using namespace aic;
namespace L = aic::test::loss;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
template <class F> static bool throws_with(F f, const std::string& needle) {
  try { f(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
  return false;
}
static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}

// ---- 1. goldens: forward value and every gradient against PyTorch -----------------------------------------------------
static std::map<std::string, double> g_worst;  // per op: worst error vs PyTorch (relative; see rel_err for the floor)
static constexpr double kGoldenTol = 1e-4;

static const float* grad_ptr(const Executor& ex, int param_node) {
  for (const auto& pg : ex.program().param_grads) if (pg.first == param_node) return ex.value(pg.second);
  return nullptr;
}

static void run_golden_case(const L::Golden& G, const L::Case& c, bool packed) {
  L::Built b = L::build_case(G, c, packed);
  std::vector<int> keep;
  for (auto& o : b.outs) keep.push_back(o.second);
  Executor ex(compile(b.g, b.loss, keep));
  for (auto& [n, t] : b.params) ex.param(n) = t;
  for (auto& [n, t] : b.inputs) ex.set_input(n, t);
  ex.run();
  double worst = 0.0;
  bool ok = true;
  const std::string label = c.name + (packed ? " (packed)" : "");
  const auto cmp = [&](const char* what, const float* got, const Tensor& ref) {
    const double e = L::rel_err(got, ref.data(), ref.numel());
    worst = std::max(worst, e);
    if (!(e < kGoldenTol)) { ok = false; std::printf("      %s: %s error %.3e\n", label.c_str(), what, e); }
  };
  if (b.loss_is_golden) cmp("loss", ex.value(b.loss), G.get(c, "loss"));
  for (auto& [name, node] : b.outs) cmp(name.c_str(), ex.value(node), G.get(c, name));
  for (auto& [name, pn] : b.grads) {
    const float* got = grad_ptr(ex, pn);
    if (!got) { ok = false; std::printf("      %s: no gradient for %s\n", label.c_str(), name.c_str()); continue; }
    if (packed) {  // dpo packed: dpi = dpi_c ++ dpi_r
      const Tensor a = G.get(c, "dpi_c"), r = G.get(c, "dpi_r");
      cmp("dpi_c", got, a);
      cmp("dpi_r", got + a.numel(), r);
    } else cmp(name.c_str(), got, G.get(c, name));
  }
  g_worst[c.op] = std::max(g_worst[c.op], worst);
  char msg[160];
  std::snprintf(msg, sizeof msg, "golden %-34s max err %.2e", label.c_str(), worst);
  check(ok, msg);
}

static void test_goldens(const L::Golden& G) {
  size_t n = 0;
  for (const L::Case& c : G.cases) {
    run_golden_case(G, c, false);
    if (c.op == "dpo") run_golden_case(G, c, true);
    ++n;
  }
  std::printf("     %zu golden cases; worst error vs float64 PyTorch (limit %.0e):\n", n, kGoldenTol);
  for (auto& [op, e] : g_worst) std::printf("       %-18s %.2e\n", op.c_str(), e);
}

// ---- 2. finite-difference gradient checks through the whole stack (builder -> autodiff -> executor) ----------------------
using Leaves = std::vector<std::pair<int, Tensor>>;
static void fd_check(const char* name, const std::function<int(Graph&, Leaves& params, Leaves& inputs)>& build, double eps = 2e-3, double tol = 3e-3) {
  Graph g;
  Leaves params, inputs;
  const int loss = build(g, params, inputs);
  Executor ex(compile(g, loss));
  for (auto& [n, t] : params) ex.param(n) = t;
  for (auto& [n, t] : inputs) ex.set_input(n, t);
  ex.run();
  const bool all = ex.program().param_grads.size() == params.size();
  check(all, std::string(name) + ": every differentiated leaf got a gradient");
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor an(ex.param(pn).shape());
    std::copy(ex.value(gn), ex.value(gn) + an.numel(), an.data());
    const Tensor orig = ex.param(pn);
    test::gradcheck((std::string(name) + " d" + g.node(pn).name).c_str(), orig,
              [&](const Tensor& t) { ex.param(pn) = t; ex.run(); return static_cast<double>(ex.loss()); }, an, eps, tol);
    ex.param(pn) = orig;
  }
}
static int P(Graph& g, Leaves& l, std::vector<int64_t> shape, const char* name, uint64_t seed, float scale = 1.0f) {
  const int id = g.param(shape, name);
  l.emplace_back(id, Tensor::randn(shape, seed, scale));
  return id;
}
static int In(Graph& g, Leaves& l, std::vector<int64_t> shape, const char* name, Tensor v) {
  const int id = g.input(shape, name);
  l.emplace_back(id, std::move(v));
  return id;
}
static Tensor labels_of(std::initializer_list<float> v) { return Tensor({static_cast<int64_t>(v.size())}, std::vector<float>(v)); }

static void test_gradchecks() {
  fd_check("l2_normalize", [](Graph& g, Leaves& p, Leaves& in) {
    const int x = P(g, p, {5, 6}, "x", 1), t = In(g, in, {5, 6}, "t", Tensor::randn({5, 6}, 2));
    return g.mse(g.l2_normalize(x), t);
  });
  fd_check("bce(+pos_weight, soft targets)", [](Graph& g, Leaves& p, Leaves& in) {
    const int x = P(g, p, {4, 5}, "logits", 3, 2.0f), t = P(g, p, {4, 5}, "targets", 4, 0.3f);
    Tensor pw({5}); for (int i = 0; i < 5; ++i) pw[i] = 0.5f + 0.7f * static_cast<float>(i);
    return g.bce_with_logits(x, t, In(g, in, {5}, "pw", pw));
  });
  fd_check("softmax_ce_ls", [](Graph& g, Leaves& p, Leaves& in) {
    const int x = P(g, p, {6, 5}, "logits", 5, 2.0f);
    return g.softmax_ce_ls(x, In(g, in, {6}, "labels", labels_of({0, 4, -1, 2, 2, 3})), 0.15f);
  });
  fd_check("kl_div_logits (T=0.7, masked)", [](Graph& g, Leaves& p, Leaves& in) {
    const int s = P(g, p, {5, 6}, "student", 6, 1.5f);
    const int t = In(g, in, {5, 6}, "teacher", Tensor::randn({5, 6}, 7, 1.5f));
    return g.kl_div_logits(s, t, 0.7f, In(g, in, {5}, "mask", labels_of({1, 1, 0, 1, 1})));
  });
  fd_check("info_nce symmetric", [](Graph& g, Leaves& p, Leaves& in) {
    (void)in;
    return g.info_nce(P(g, p, {5, 6}, "a", 8), P(g, p, {5, 6}, "b", 9), 0.3f);
  });
  fd_check("info_nce one-sided + bank", [](Graph& g, Leaves& p, Leaves& in) {
    const int a = P(g, p, {4, 6}, "a", 10), b = P(g, p, {4, 6}, "b", 11);
    return g.info_nce_bank(a, b, In(g, in, {7, 6}, "bank", Tensor::randn({7, 6}, 12)), 0.4f);
  });
  fd_check("triplet euclidean", [](Graph& g, Leaves& p, Leaves&) {
    return g.triplet_loss(P(g, p, {5, 4}, "a", 13), P(g, p, {5, 4}, "p", 14), P(g, p, {5, 4}, "n", 15), 1.5f);
  });
  fd_check("triplet cosine", [](Graph& g, Leaves& p, Leaves&) {
    return g.triplet_loss(P(g, p, {5, 4}, "a", 16), P(g, p, {5, 4}, "p", 17), P(g, p, {5, 4}, "n", 18), 0.9f, true);
  });
  fd_check("huber", [](Graph& g, Leaves& p, Leaves&) { return g.huber_loss(P(g, p, {4, 5}, "pred", 19, 2.0f), P(g, p, {4, 5}, "target", 20), 0.8f); });
  fd_check("smooth_l1", [](Graph& g, Leaves& p, Leaves&) { return g.smooth_l1(P(g, p, {4, 5}, "pred", 21, 2.0f), P(g, p, {4, 5}, "target", 22), 0.6f); });
  fd_check("cosine_embedding", [](Graph& g, Leaves& p, Leaves& in) {
    const int a = P(g, p, {6, 4}, "x1", 23), b = P(g, p, {6, 4}, "x2", 24);
    return g.cosine_embedding_loss(a, b, In(g, in, {6}, "y", labels_of({1, -1, 1, -1, 1, -1})), -0.4f);
  });
  fd_check("seq_logprob -> mse", [](Graph& g, Leaves& p, Leaves& in) {
    const int x = P(g, p, {8, 5}, "logits", 25, 2.0f);
    const int s = g.seq_logprob(x, In(g, in, {8}, "labels", labels_of({1, 2, -1, 0, 4, 4, 3, -1})), 4);
    return g.mse(s, In(g, in, {2}, "t", labels_of({-3.0f, -1.0f})));
  });
  fd_check("dpo (two sequence batches)", [](Graph& g, Leaves& p, Leaves& in) {
    const int c = P(g, p, {6, 5}, "chosen", 26), r = P(g, p, {6, 5}, "rejected", 27);
    const Tensor lab = labels_of({1, 2, 3, 0, 4, 1});
    const int li = In(g, in, {6}, "labels", lab);
    const int pc = g.seq_logprob(c, li, 3), pr = g.seq_logprob(r, li, 3);
    const int rc = In(g, in, {2}, "rc", labels_of({-6.0f, -7.5f})), rr = In(g, in, {2}, "rr", labels_of({-6.5f, -7.0f}));
    return g.dpo_loss(pc, pr, rc, rr, 0.8f, 0.1f);
  });
  fd_check("dpo packed (one batched pass)", [](Graph& g, Leaves& p, Leaves& in) {
    const int x = P(g, p, {12, 5}, "logits", 28);
    const int s = g.seq_logprob(x, In(g, in, {12}, "labels", labels_of({1, 2, 3, 0, 4, 1, 2, 2, 3, 4, 0, -1})), 3);  // 4 sequences = 2 pairs
    return g.dpo_loss_packed(s, In(g, in, {4}, "ref", labels_of({-6.0f, -7.0f, -6.5f, -7.5f})), 0.5f);
  });
  fd_check("l2_normalize inside info_nce with a frozen side", [](Graph& g, Leaves& p, Leaves& in) {
    const int a = P(g, p, {4, 5}, "a", 29);
    const int b = g.input({4, 5}, "b");
    in.emplace_back(b, Tensor::randn({4, 5}, 30));
    return g.info_nce(a, b, 0.5f);
  });
}

// ---- 3. conventions ----------------------------------------------------------------------------------------------------
// Runs a graph built by `build` (leaves bound from `l`), returns loss and the gradient of its first parameter.
struct Out { float loss; Tensor grad; };
static Out run_once(const std::function<int(Graph&, Leaves&, Leaves&)>& build) {
  Graph g;
  Leaves p, in;
  const int loss = build(g, p, in);
  Executor ex(compile(g, loss));
  for (auto& [n, t] : p) ex.param(n) = t;
  for (auto& [n, t] : in) ex.set_input(n, t);
  ex.run();
  Tensor gr(p[0].second.shape());
  std::copy(ex.value(ex.program().param_grads[0].second), ex.value(ex.program().param_grads[0].second) + gr.numel(), gr.data());
  return {ex.loss(), gr};
}
static double max_diff(const Tensor& a, const Tensor& b) {
  double m = 0;
  for (size_t i = 0; i < a.numel(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

static void test_conventions() {
  const Tensor logits = Tensor::randn({7, 6}, 40, 2.0f);
  const Tensor lab = labels_of({0, 5, -1, 3, 2, -1, 1});
  // eps = 0 is the existing softmax_ce: same loss, same gradient, same handling of -1
  Out a = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({7, 6}, "x"); p.emplace_back(x, logits);
    const int l = g.input({7}, "labels"); in.emplace_back(l, lab);
    return g.softmax_ce_ls(x, l, 0.0f);
  });
  Out b = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({7, 6}, "x"); p.emplace_back(x, logits);
    const int l = g.input({7}, "labels"); in.emplace_back(l, lab);
    return g.softmax_ce(x, l);
  });
  check(std::fabs(a.loss - b.loss) < 1e-6 && max_diff(a.grad, b.grad) < 1e-7, "softmax_ce_ls(eps=0) == softmax_ce (loss and gradient, with ignored rows)");

  // labels >= V and NaN labels are ignored exactly like -1 (memory safe, same on every backend)
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const Tensor odd = labels_of({0, 5, 6, 3, 2, nan, 1});     // 6 = V is out of range, NaN
  const Tensor ref = labels_of({0, 5, -1, 3, 2, -1, 1});
  const auto ce_ls = [&](const Tensor& labels) {
    return run_once([&](Graph& g, Leaves& p, Leaves& in) {
      const int x = g.param({7, 6}, "x"); p.emplace_back(x, logits);
      const int l = g.input({7}, "labels"); in.emplace_back(l, labels);
      return g.softmax_ce_ls(x, l, 0.1f);
    });
  };
  Out o1 = ce_ls(odd), o2 = ce_ls(ref);
  check(o1.loss == o2.loss && max_diff(o1.grad, o2.grad) == 0.0, "softmax_ce_ls: label >= V and NaN are ignored like -1");
  const auto slp = [&](const Tensor& labels) {  // seq_logprob through mse so that a gradient exists
    return run_once([&](Graph& g, Leaves& p, Leaves& in) {
      const int x = g.param({7, 6}, "x"); p.emplace_back(x, logits);
      const int l = g.input({7}, "labels"); in.emplace_back(l, labels);
      const int t = g.input({7}, "t"); in.emplace_back(t, Tensor({7}, -1.0f));
      return g.mse(g.seq_logprob(x, l, 1), t);
    });
  };
  Out s1 = slp(odd), s2 = slp(ref);
  check(s1.loss == s2.loss && max_diff(s1.grad, s2.grad) == 0.0, "seq_logprob: label >= V and NaN are ignored like -1");

  // all labels ignored: loss 0 and an all-zero, finite gradient (PyTorch would return NaN)
  Out z = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({3, 6}, "x"); p.emplace_back(x, Tensor::randn({3, 6}, 41));
    const int l = g.input({3}, "labels"); in.emplace_back(l, labels_of({-1, -1, -1}));
    return g.softmax_ce_ls(x, l, 0.1f);
  });
  check(z.loss == 0.0f && max_diff(z.grad, Tensor({3, 6})) == 0.0, "softmax_ce_ls: batch without valid rows gives loss 0, gradient 0");
  Out zk = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int s = g.param({3, 6}, "s"); p.emplace_back(s, Tensor::randn({3, 6}, 42));
    const int t = g.input({3, 6}, "t"); in.emplace_back(t, Tensor::randn({3, 6}, 43));
    const int m = g.input({3}, "m"); in.emplace_back(m, Tensor({3}));
    return g.kl_div_logits(s, t, 2.0f, m);
  });
  check(zk.loss == 0.0f && max_diff(zk.grad, Tensor({3, 6})) == 0.0, "kl_div_logits: all rows masked gives loss 0, gradient 0");

  // a single class: the smoothed loss is 0 and so is its gradient
  Out v1 = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({3, 1}, "x"); p.emplace_back(x, Tensor::randn({3, 1}, 44));
    const int l = g.input({3}, "labels"); in.emplace_back(l, labels_of({0, 0, 0}));
    return g.softmax_ce_ls(x, l, 0.3f);
  });
  check(std::fabs(v1.loss) < 1e-6 && max_diff(v1.grad, Tensor({3, 1})) < 1e-6, "softmax_ce_ls with V = 1");

  // KL: mask rows are dropped (same loss as a batch holding only the valid rows); T^2 scaling; identical logits give 0
  const Tensor st = Tensor::randn({5, 6}, 45), te = Tensor::randn({5, 6}, 46);
  Out km = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int s = g.param({5, 6}, "s"); p.emplace_back(s, st);
    const int t = g.input({5, 6}, "t"); in.emplace_back(t, te);
    const int m = g.input({5}, "m"); in.emplace_back(m, labels_of({1, 0, 1, 0, 1}));
    return g.kl_div_logits(s, t, 1.5f, m);
  });
  Tensor s3({3, 6}), t3({3, 6});
  for (int r = 0, k = 0; r < 5; r += 2, ++k) { std::copy(st.data() + r * 6, st.data() + r * 6 + 6, s3.data() + k * 6); std::copy(te.data() + r * 6, te.data() + r * 6 + 6, t3.data() + k * 6); }
  Out kv = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int s = g.param({3, 6}, "s"); p.emplace_back(s, s3);
    const int t = g.input({3, 6}, "t"); in.emplace_back(t, t3);
    return g.kl_div_logits(s, t, 1.5f);
  });
  check(std::fabs(km.loss - kv.loss) < 1e-6 * std::max(1.0f, kv.loss), "kl_div_logits: masked rows == batch of the valid rows only");
  Out ki = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int s = g.param({5, 6}, "s"); p.emplace_back(s, st);
    const int t = g.input({5, 6}, "t"); in.emplace_back(t, st);
    return g.kl_div_logits(s, t, 3.0f);
  });
  check(std::fabs(ki.loss) < 1e-7 && max_diff(ki.grad, Tensor({5, 6})) < 1e-7, "kl_div_logits: student == teacher gives 0 loss and 0 gradient");
}

// ---- 4. weighted sums of losses, stop-gradients, frozen parameters -------------------------------------------------------
static void test_composites() {
  const Tensor w1 = Tensor::randn({5, 4}, 50), w2 = Tensor::randn({5, 4}, 51), tl = Tensor::randn({5, 4}, 52);
  const Tensor lab = labels_of({0, 3, 1, -1, 2});
  const auto make = [&](float alpha, int which) {  // which: 0 = ce_ls only, 1 = kl only, 2 = mix, 3 = mix through add(scale, scale)
    return run_once([&](Graph& g, Leaves& p, Leaves& in) {
      const int x = g.param({5, 3}, "x"); p.emplace_back(x, Tensor::randn({5, 3}, 53));
      const int w = g.param({3, 4}, "w"); p.emplace_back(w, w1);
      const int logits = g.matmul(x, w);
      const int l = g.input({5}, "labels"); in.emplace_back(l, lab);
      const int t = g.input({5, 4}, "teacher"); in.emplace_back(t, tl);
      const int ce = g.softmax_ce_ls(logits, l, 0.1f), kl = g.kl_div_logits(logits, t, 2.0f);
      if (which == 0) return ce;
      if (which == 1) return kl;
      if (which == 2) return g.add(g.scale(ce, alpha), g.scale(kl, 1.0f - alpha));
      return g.scale(g.add(g.scale(ce, 2.0f * alpha), g.scale(kl, 2.0f * (1.0f - alpha))), 0.5f);
    });
  };
  const float alpha = 0.3f;
  const Out ce = make(alpha, 0), kl = make(alpha, 1), mix = make(alpha, 2), mix2 = make(alpha, 3);
  Tensor expect = ce.grad;
  for (size_t i = 0; i < expect.numel(); ++i) expect[i] = alpha * ce.grad[i] + (1.0f - alpha) * kl.grad[i];
  const double want = alpha * ce.loss + (1.0f - alpha) * kl.loss;
  check(std::fabs(mix.loss - want) < 1e-6 && max_diff(mix.grad, expect) < 1e-6, "alpha*ce_ls + (1-alpha)*kl: loss and gradient are the weighted sums");
  check(std::fabs(mix2.loss - want) < 1e-6 && max_diff(mix2.grad, expect) < 1e-6, "scale(add(scale(ce), scale(kl))): nested weights compose");

  // the existing softmax_ce and mse also work as leaves of a weighted sum
  Out old = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({5, 4}, "x"); p.emplace_back(x, w2);
    const int l = g.input({5}, "labels"); in.emplace_back(l, lab);
    const int t = g.input({5, 4}, "t"); in.emplace_back(t, tl);
    return g.add(g.scale(g.softmax_ce(x, l), 0.25f), g.scale(g.mse(x, t), 3.0f));
  });
  Out o1 = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({5, 4}, "x"); p.emplace_back(x, w2);
    const int l = g.input({5}, "labels"); in.emplace_back(l, lab);
    return g.softmax_ce(x, l);
  });
  Out o2 = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int x = g.param({5, 4}, "x"); p.emplace_back(x, w2);
    const int t = g.input({5, 4}, "t"); in.emplace_back(t, tl);
    return g.mse(x, t);
  });
  Tensor e2 = o1.grad;
  for (size_t i = 0; i < e2.numel(); ++i) e2[i] = 0.25f * o1.grad[i] + 3.0f * o2.grad[i];
  check(std::fabs(old.loss - (0.25 * o1.loss + 3.0 * o2.loss)) < 1e-5 && max_diff(old.grad, e2) < 1e-5, "softmax_ce and mse as leaves of a weighted sum");

  // errors: a scalar loss anywhere but at the root / under add and scale
  check(throws_with([&] {
    Graph g; const int x = g.param({3, 4}), l = g.input({3}), t = g.input({3, 4});
    const int ce = g.softmax_ce_ls(x, l, 0.1f), kl = g.kl_div_logits(x, t, 1.0f);
    const int both = g.mul(ce, kl);
    compile(g, both);
  }, "loss must be"), "product of two losses at the root is rejected with a readable message");
  check(throws_with([&] {
    Graph g; const int x = g.param({3, 4}), l = g.input({3}), t = g.input({1});
    const int ce = g.softmax_ce_ls(x, l, 0.1f), both = g.mse(ce, t);  // a loss feeding a node that is not add / scale
    compile(g, both);
  }, "must be the root"), "a scalar loss used below a non-sum node is rejected with a readable message");
  check(throws_with([&] {
    Graph g; const int x = g.param({6, 4}), l = g.input({6});
    const int sq = g.seq_logprob(x, l, 2);
    compile(g, sq);
  }, "loss"), "seq_logprob as the root is rejected (it is not a scalar loss)");
  check(throws_with([&] {
    Graph g; const int x = g.param({3, 4}), w = g.param({4, 4});
    const int mm = g.matmul(x, w);
    compile(g, mm);
  }, "loss must be"), "a non-loss root still gets the original diagnostic");
  check(throws_with([&] {
    Graph g; const int x = g.param({3, 4}), t = g.input({3, 4}), pw = g.param({4});
    const int bce = g.bce_with_logits(x, t, pw);
    compile(g, bce);
  }, "pos_weight"), "trainable pos_weight is rejected");

  // stop-gradients: the teacher of kl_div_logits and the reference log-probs of dpo_loss never get a gradient, even
  // when they are computed from trainable parameters
  const Tensor wp = Tensor::randn({3, 4}, 54), xin = Tensor::randn({5, 3}, 55);
  Out via_param = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int w = g.param({3, 4}, "w"); p.emplace_back(w, wp);
    const int x = g.input({5, 3}, "x"); in.emplace_back(x, xin);
    const int lg = g.matmul(x, w);
    return g.kl_div_logits(lg, lg, 1.0f) ;  // student == teacher node: gradient must still vanish on the teacher path
  });
  check(std::fabs(via_param.loss) < 1e-7 && max_diff(via_param.grad, Tensor({3, 4})) < 1e-7, "kl(student, teacher = same node): zero loss, zero gradient");
  Out teacher_trainable = run_once([&](Graph& g, Leaves& p, Leaves& in) {
    const int w = g.param({3, 4}, "w"); p.emplace_back(w, wp);
    const int x = g.input({5, 3}, "x"); in.emplace_back(x, xin);
    const int tw = g.param({3, 4}, "tw"); p.emplace_back(tw, Tensor::randn({3, 4}, 56));  // trainable, but only feeds the teacher
    return g.kl_div_logits(g.matmul(x, w), g.matmul(x, tw), 1.0f);
  });
  {
    Graph g; Leaves p, in;
    const int w = g.param({3, 4}, "w"), tw = g.param({3, 4}, "tw"), x = g.input({5, 3}, "x");
    const int kl = g.kl_div_logits(g.matmul(x, w), g.matmul(x, tw), 1.0f);
    const Program prog = compile(g, kl);
    bool only_student = prog.param_grads.size() == 1 && prog.param_grads[0].first == w;
    check(only_student && teacher_trainable.grad.numel() == 12, "kl_div_logits: a trainable parameter that only feeds the teacher gets no gradient");
  }
  {
    Graph g;
    const int w = g.param({6, 5}, "w"), rw = g.param({6, 5}, "ref_w"), lab6 = g.input({6}, "labels");
    const int pol = g.seq_logprob(w, lab6, 3), ref = g.seq_logprob(rw, lab6, 3);
    const int dpo = g.dpo_loss_packed(pol, ref, 0.1f);
    const Program prog = compile(g, dpo);
    check(prog.param_grads.size() == 1 && prog.param_grads[0].first == w, "dpo_loss: reference log-probs from trainable params get no gradient");
  }
  {
    Graph g;  // frozen parameters get no gradient nodes at all
    const int x = g.input({4, 3}, "x"), w1p = g.param({3, 5}, "w1", false), w2p = g.param({5, 4}, "w2", true), l = g.input({4}, "l");
    const int h = g.matmul(x, w1p), lg = g.matmul(h, w2p);
    const size_t before = g.size();
    const int ce = g.softmax_ce_ls(lg, l, 0.1f);
    const Program prog = compile(g, ce);
    bool no_frozen = prog.param_grads.size() == 1 && prog.param_grads[0].first == w2p;
    size_t mm = 0;
    for (size_t i = before; i < prog.graph.size(); ++i) mm += prog.graph.node(static_cast<int>(i)).op == Op::MatMul;
    check(no_frozen && mm == 1, "softmax_ce_ls with a frozen layer below: one gradient matmul only");
  }
}

// ---- 5. builder validation -----------------------------------------------------------------------------------------------
static void test_validation() {
  Graph g;
  const int m = g.input({4, 6}, "m"), m2 = g.input({4, 5}, "m2"), v4 = g.input({4}, "v4"), v5 = g.input({5}, "v5"), v6 = g.input({6}, "v6"), s1 = g.input({1}, "s");
  const auto bad = [&](const char* name, const std::function<void()>& f, const std::string& needle) {
    check(throws_with(f, needle), std::string("rejects ") + name + " (message mentions \"" + needle + "\")");
  };
  bad("l2_normalize of a vector", [&] { g.l2_normalize(v4); }, "l2_normalize: x must be");
  bad("l2_normalize eps <= 0", [&] { g.l2_normalize(m, 0.0f); }, "eps must be finite and > 0");
  bad("l2_normalize node id", [&] { g.l2_normalize(999); }, "not a node");
  bad("bce targets shape", [&] { g.bce_with_logits(m, m2); }, "targets must have the shape of logits [4,6]");
  bad("bce pos_weight shape", [&] { g.bce_with_logits(m, m, v5); }, "pos_weight must be [6]");
  bad("softmax_ce_ls labels", [&] { g.softmax_ce_ls(m, v5, 0.1f); }, "labels must be [4]");
  bad("softmax_ce_ls smoothing", [&] { g.softmax_ce_ls(m, v4, 1.5f); }, "smoothing must be in [0,1]");
  bad("softmax_ce_ls NaN smoothing", [&] { g.softmax_ce_ls(m, v4, std::nanf("")); }, "smoothing must be in [0,1]");
  bad("kl teacher shape", [&] { g.kl_div_logits(m, m2, 1.0f); }, "teacher must have the shape of student [4,6]");
  bad("kl temperature", [&] { g.kl_div_logits(m, m, 0.0f); }, "temperature must be finite and > 0");
  bad("kl mask shape", [&] { g.kl_div_logits(m, m, 1.0f, v5); }, "mask must be [4]");
  bad("info_nce shapes", [&] { g.info_nce(m, m2, 0.1f); }, "b must have the shape of a [4,6]");
  bad("info_nce temperature", [&] { g.info_nce(m, m, -1.0f); }, "temperature");
  bad("info_nce_bank dim", [&] { g.info_nce_bank(m, m, m2, 0.1f); }, "bank must be [M,6]");
  bad("triplet shapes", [&] { g.triplet_loss(m, m, m2, 1.0f); }, "positive and negative must have the shape of anchor");
  bad("huber delta", [&] { g.huber_loss(m, m, 0.0f); }, "delta must be finite and > 0");
  bad("smooth_l1 beta", [&] { g.smooth_l1(m, m, -0.5f); }, "beta must be finite and >= 0");
  bad("cosine_embedding y", [&] { g.cosine_embedding_loss(m, m, v5); }, "y must be [4]");
  bad("seq_logprob T", [&] { g.seq_logprob(m, v4, 3); }, "not a positive multiple of the sequence length T=3");
  bad("seq_logprob labels", [&] { g.seq_logprob(m, v6, 2); }, "labels must be [4]");
  bad("dpo shapes", [&] { g.dpo_loss(v4, v4, v4, v5, 0.1f); }, "ref_rejected must be [4]");
  bad("dpo beta", [&] { g.dpo_loss(v4, v4, v4, v4, 0.0f); }, "beta must be finite and > 0");
  bad("dpo label smoothing", [&] { g.dpo_loss(v4, v4, v4, v4, 0.1f, 0.7f); }, "label_smoothing must be in [0,0.5]");
  bad("dpo_loss_packed odd length", [&] { g.dpo_loss_packed(v5, v5, 0.1f); }, "[2B]");
  bad("dpo on a matrix", [&] { g.dpo_loss(m, m, m, m, 0.1f); }, "pi_chosen must be a non-empty [B] vector");
  (void)s1;
  check(g.node(g.softmax_ce_ls(m, v4, 0.1f)).shape == std::vector<int64_t>{1} && g.node(g.seq_logprob(m, v4, 2)).shape == std::vector<int64_t>{2},
        "output shapes: losses are [1], seq_logprob is [R/T]");
  check(std::string(op_name(Op::SoftmaxCELS)) == "SoftmaxCELS" && std::string(op_name(Op::DpoLossGrad)) == "DpoLossGrad" &&
        std::string(op_name(Op::SeqLogprob)) == "SeqLogprob", "op_name knows the loss ops");
}

// ---- 6. memory plan ----------------------------------------------------------------------------------------------------
static void check_plan(const char* name, const Program& p) {
  const Graph& g = p.graph;
  const int n = static_cast<int>(g.size());
  std::vector<int> last(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) last[static_cast<size_t>(i)] = i;
  for (int i = 0; i < n; ++i) for (int in : g.node(i).in) last[static_cast<size_t>(in)] = std::max(last[static_cast<size_t>(in)], i);
  last[static_cast<size_t>(p.loss)] = n;
  for (auto& pg : p.param_grads) last[static_cast<size_t>(pg.second)] = n;
  bool ok = true;
  size_t pairs = 0;
  for (int a = 0; a < n; ++a) {
    if (p.plan.offset[static_cast<size_t>(a)] < 0) continue;
    for (int b = a + 1; b < n; ++b) {
      if (p.plan.offset[static_cast<size_t>(b)] < 0 || last[static_cast<size_t>(a)] < b) continue;  // b starts after a's last use
      const int64_t a0 = p.plan.offset[static_cast<size_t>(a)], a1 = a0 + numel_of(g.node(a).shape);
      const int64_t b0 = p.plan.offset[static_cast<size_t>(b)], b1 = b0 + numel_of(g.node(b).shape);
      ++pairs;
      if (a0 < b1 && b0 < a1) ok = false;  // overlapping lifetimes must not overlap in memory
    }
  }
  check(ok && p.plan.arena_floats < p.plan.naive_floats, std::string("planner keeps ") + name + " live values apart (" + std::to_string(pairs) + " live pairs, arena " +
        std::to_string(p.plan.arena_floats * 100 / p.plan.naive_floats) + "% of naive)");
}

static void test_planner() {
  Graph g;
  const int x = g.param({6, 8}, "x"), w = g.param({8, 12}, "w"), lab = g.input({6}, "labels"), teacher = g.input({6, 12}, "teacher");
  const int lg = g.matmul(x, w);
  const int lg2 = g.matmul(g.l2_normalize(x), w);
  const int sp = g.seq_logprob(lg, lab, 3);
  const int ref = g.input({2}, "ref");
  const int loss = g.add(g.add(g.scale(g.softmax_ce_ls(lg, lab, 0.1f), 0.5f), g.scale(g.kl_div_logits(lg2, teacher, 2.0f), 0.25f)), g.dpo_loss_packed(sp, ref, 0.2f));
  check_plan("CE-LS + KL + seq_logprob + DPO", compile(g, loss));
  Graph h;
  const int a = h.param({8, 6}, "a"), b = h.param({8, 6}, "b"), bank = h.input({16, 6}, "bank");
  const int both = h.add(h.info_nce(a, b, 0.1f), h.info_nce_bank(b, a, bank, 0.2f));
  check_plan("info_nce + bank", compile(h, both));
}

// ---- 7. hostile values must not crash or read out of bounds (the ASan build is the real check) -------------------------
static void test_robustness() {
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  const auto make_tensor = [&](std::vector<int64_t> shape, uint64_t seed, float special) {
    Tensor t = Tensor::randn(shape, seed, 3.0f);
    for (size_t i = 0; i < t.numel(); i += 5) t[i] = special;
    return t;
  };
  size_t runs = 0;
  for (float special : {inf, -inf, nan, 1e30f, -1e30f, 0.0f, 3e38f}) {
    for (int64_t R : {1, 3, 8}) for (int64_t V : {1, 2, 7, 33}) {
      Graph g;
      const int x = g.param({R, V}, "x"), t = g.input({R, V}, "t"), l = g.input({R}, "l"), m = g.input({R}, "m"), sv = g.input({R}, "s");
      const int ce = g.softmax_ce_ls(x, l, 0.2f), kl = g.kl_div_logits(x, t, 0.05f, m);
      const int bce = g.bce_with_logits(x, t), hub = g.huber_loss(x, t, 1.0f), sl = g.smooth_l1(x, t, 0.0f);
      const int seq = g.seq_logprob(x, l, 1);
      const int mixed = g.add(g.add(ce, kl), g.add(g.add(bce, hub), g.add(sl, g.mse(seq, sv))));
      Executor ex(compile(g, mixed));
      ex.param(x) = make_tensor({R, V}, 60 + static_cast<uint64_t>(R * 31 + V), special);
      ex.set_input(t, make_tensor({R, V}, 61, special));
      Tensor lab({R});
      for (int64_t i = 0; i < R; ++i) {
        const int64_t k = i % 4;
        lab[i] = k == 0 ? -1.0f : k == 1 ? static_cast<float>(V + 2) : k == 2 ? 1e9f : static_cast<float>(i % V);
      }
      if (R > 2) lab[2] = nan;
      ex.set_input(l, lab);
      ex.set_input(m, make_tensor({R}, 62, nan));
      ex.set_input(sv, Tensor({R}));
      ex.run();  // no crash / no sanitizer report is the check; the value may be NaN
      ++runs;
    }
  }
  check(true, "hostile inputs (inf, NaN, +-1e30, labels outside [0,V)): " + std::to_string(runs) + " graphs ran without a fault");
  // the other ops with degenerate sizes
  {
    Graph g;
    const int a = g.param({1, 1}, "a"), b = g.param({1, 1}, "b"), bank = g.input({1, 1}, "bank"), y = g.input({1}, "y");
    const int loss = g.add(g.add(g.info_nce(a, b, 0.01f), g.info_nce_bank(a, b, bank, 0.01f)),
                           g.add(g.triplet_loss(a, b, a, 0.5f, true), g.cosine_embedding_loss(a, b, y, 0.0f)));
    Executor ex(compile(g, loss));
    ex.param(a) = Tensor({1, 1}, 0.0f);
    ex.param(b) = Tensor({1, 1}, nan);
    ex.set_input(bank, Tensor({1, 1}, inf));
    ex.set_input(y, Tensor({1}, 1.0f));
    ex.run();
    check(true, "degenerate B = D = 1 with zero / NaN / inf values: no fault");
  }
}

// ---- 7b. builder fuzz: random node ids, shapes and attributes must give a readable exception or a runnable graph ---------
// (nothing here is read from a file, but a serialized graph or a script front end would reach the builders the same way)
// The order in which a compiler evaluates call arguments differs, so the exact graphs differ per compiler; for one compiler the
// run is deterministic (fixed seed).
static void test_builder_fuzz() {
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  uint64_t s = 0x9E3779B97F4A7C15ull;
  const auto rnd = [&](uint64_t n) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s % n; };
  const auto rfloat = [&]() -> float {
    switch (rnd(12)) {
      case 0: return nan;
      case 1: return inf;
      case 2: return -inf;
      case 3: return 0.0f;
      case 4: return -1.0f;
      case 5: return 1e30f;
      case 6: return 0.5f;
      default: return static_cast<float>(rnd(4000)) / 1000.0f;
    }
  };
  size_t built = 0, rejected = 0, ran = 0, with_backward = 0;
  for (int it = 0; it < 20000; ++it) {
    Graph g;
    std::vector<int> pool;
    static const std::vector<std::vector<int64_t>> kShapes = {{4}, {2}, {4, 3}, {2, 3}, {2, 2}, {4, 4}, {1}, {1, 1}, {2, 4}, {3, 2, 2}};
    for (int k = 0; k < 8; ++k) {
      const std::vector<int64_t>& sh = kShapes[rnd(kShapes.size())];
      pool.push_back(rnd(2) ? g.param(sh, "p") : g.input(sh, "i"));
    }
    const auto pick = [&]() -> int {
      switch (rnd(24)) {
        case 0: return -1;
        case 1: return static_cast<int>(g.size()) + 3;
        case 2: return std::numeric_limits<int>::min();
        case 3: return std::numeric_limits<int>::max();
        default: return pool[rnd(pool.size())];
      }
    };
    int out = -1;
    try {
      switch (rnd(13)) {
        case 0: out = g.l2_normalize(pick(), rfloat()); break;
        case 1: { const int x = pick(), t = pick(); out = g.bce_with_logits(x, t, rnd(3) ? -1 : pick()); break; }
        case 2: out = g.softmax_ce_ls(pick(), pick(), rfloat()); break;
        case 3: { const int a = pick(), b = pick(); out = g.kl_div_logits(a, b, rfloat(), rnd(2) ? -1 : pick()); break; }
        case 4: { const int a = pick(), b = pick(); out = g.info_nce(a, b, rfloat(), rnd(2) == 0); break; }
        case 5: { const int a = pick(), b = pick(), c = pick(); out = g.info_nce_bank(a, b, c, rfloat()); break; }
        case 6: { const int a = pick(), b = pick(), c = pick(); out = g.triplet_loss(a, b, c, rfloat(), rnd(2) == 0); break; }
        case 7: { const int a = pick(), b = pick(); out = g.huber_loss(a, b, rfloat()); break; }
        case 8: { const int a = pick(), b = pick(); out = g.smooth_l1(a, b, rfloat()); break; }
        case 9: { const int a = pick(), b = pick(), c = pick(); out = g.cosine_embedding_loss(a, b, c, rfloat()); break; }
        case 10: { const int a = pick(), b = pick(); out = g.seq_logprob(a, b, static_cast<int>(rnd(7)) - 1); break; }
        case 11: { const int a = pick(), b = pick(), c = pick(), d = pick(); out = g.dpo_loss(a, b, c, d, rfloat(), rfloat()); break; }
        default: { const int a = pick(), b = pick(); out = g.dpo_loss_packed(a, b, rfloat(), rfloat()); break; }
      }
    } catch (const std::exception&) { ++rejected; continue; }
    ++built;
    if (g.node(out).shape != std::vector<int64_t>{1}) continue;  // l2_normalize / seq_logprob outputs are not losses
    try {
      for (int pass = 0; pass < 2; ++pass) {
        Executor ex(compile(g, out, {}, 16, pass == 0));
        for (size_t i = 0; i < g.size(); ++i) {
          const Node& n = g.node(static_cast<int>(i));
          if (n.op != Op::Param && n.op != Op::Input) continue;
          Tensor t = Tensor::randn(n.shape, 500 + i, 2.0f);
          if (rnd(4) == 0) for (size_t k = 0; k < t.numel(); k += 3) t[k] = rfloat();
          if (n.op == Op::Param) ex.param(static_cast<int>(i)) = t;
          else ex.set_input(static_cast<int>(i), t);
        }
        ex.run();
        ++ran;
        if (pass == 0) ++with_backward;
      }
    } catch (const std::exception&) {}  // e.g. a loss without a trainable parameter: a readable error is fine
  }
  check(built > 200 && rejected > 200 && ran > 100,
        "builder fuzz: " + std::to_string(built) + " graphs built, " + std::to_string(rejected) + " rejected with an exception, " + std::to_string(ran) +
            " compiled and run (" + std::to_string(with_backward) + " with backward), no fault");
}

// ---- 8. end-to-end recipes ---------------------------------------------------------------------------------------------
struct Mlp { int x, labels, teacher, logits, w1, b1, w2, b2; };
static Mlp make_mlp(Graph& g, int64_t B, int64_t in, int64_t hid, int64_t out, bool with_teacher) {
  Mlp m{};
  m.x = g.input({B, in}, "x");
  m.labels = g.input({B}, "labels");
  m.teacher = with_teacher ? g.input({B, out}, "teacher") : -1;
  m.w1 = g.param({in, hid}, "w1"); m.b1 = g.param({hid}, "b1"); m.w2 = g.param({hid, out}, "w2"); m.b2 = g.param({out}, "b2");
  m.logits = g.add_bias(g.matmul(g.tanh(g.add_bias(g.matmul(m.x, m.w1), m.b1)), m.w2), m.b2);
  return m;
}
static void init_mlp(Executor& ex, const Mlp& m, uint64_t seed) {
  ex.param(m.w1) = Tensor::randn({ex.program().graph.node(m.w1).shape}, seed, 0.5f);
  ex.param(m.b1) = Tensor({ex.program().graph.node(m.b1).shape});
  ex.param(m.w2) = Tensor::randn({ex.program().graph.node(m.w2).shape}, seed + 1, 0.5f);
  ex.param(m.b2) = Tensor({ex.program().graph.node(m.b2).shape});
}

static void test_classifier_recipes() {
  const int64_t B = 48, IN = 8, HID = 16, OUT = 4;
  const Tensor x = Tensor::randn({B, IN}, 70);
  // a fixed random teacher network defines the labels and the distillation targets
  Graph tg;
  const Mlp tm = make_mlp(tg, B, IN, HID, OUT, false);
  Executor tex(compile(tg, tm.logits, {}, 16, false));
  init_mlp(tex, tm, 900);
  tex.set_input(tm.x, x); tex.set_input(tm.labels, Tensor({B}));
  tex.run();
  Tensor teacher({B, OUT}), labels({B});
  for (int64_t r = 0; r < B; ++r) {
    int best = 0;
    for (int c = 0; c < OUT; ++c) { teacher[r * OUT + c] = 3.0f * tex.value(tm.logits)[r * OUT + c]; if (teacher[r * OUT + c] > teacher[r * OUT + best]) best = c; }
    labels[r] = static_cast<float>(best);
  }
  const auto accuracy = [&](Executor& ex, const Mlp& m) {
    int ok = 0;
    for (int64_t r = 0; r < B; ++r) {
      int best = 0;
      for (int c = 0; c < OUT; ++c) if (ex.value(m.logits)[r * OUT + c] > ex.value(m.logits)[r * OUT + best]) best = c;
      ok += best == static_cast<int>(labels[r]);
    }
    return static_cast<double>(ok) / static_cast<double>(B);
  };
  const auto train = [&](const char* name, const std::function<int(Graph&, const Mlp&)>& loss_of, bool with_teacher, double max_final_ratio) {
    Graph g;
    const Mlp m = make_mlp(g, B, IN, HID, OUT, with_teacher);
    const int loss = loss_of(g, m);
    Executor ex(compile(g, loss, {m.logits}));
    init_mlp(ex, m, 700);
    ex.set_input(m.x, x); ex.set_input(m.labels, labels);
    if (with_teacher) ex.set_input(m.teacher, teacher);
    auto opt = make_sgd(ex.program(), SGDConfig{0.2f, 0.9f, 0.0f});
    float first = 0.0f, last = 0.0f;
    bool finite = true, monotone_trend = true;
    float prev_avg = 1e30f, avg = 0.0f;
    for (int s = 0; s < 150; ++s) {
      last = train_step(ex, *opt);
      if (s == 0) first = last;
      finite = finite && std::isfinite(last);
      avg += last;
      if (s % 30 == 29) { monotone_trend = monotone_trend && avg / 30.0f < prev_avg; prev_avg = avg / 30.0f; avg = 0.0f; }
    }
    ex.run();
    const double acc = accuracy(ex, m);
    check(finite && monotone_trend && last < max_final_ratio * first,
          std::string(name) + fmt(": loss %.3f -> %.3f", first, last) + fmt(", accuracy %.2f", acc) + " (decreasing)");
    return acc;
  };
  const double acc_ls = train("classifier trained with softmax_ce_ls(0.1)", [&](Graph& g, const Mlp& m) { return g.softmax_ce_ls(m.logits, m.labels, 0.1f); }, false, 0.5);
  check(acc_ls > 0.9, "label-smoothed classifier reaches > 90% accuracy on its (teacher-labelled) data");
  const double acc_kd = train("student distilled with kl_div_logits(T=2) from a fixed teacher", [&](Graph& g, const Mlp& m) { return g.kl_div_logits(m.logits, m.teacher, 2.0f); }, true, 0.3);
  check(acc_kd > 0.9, "distilled student agrees with the teacher on > 90% of the inputs (no labels used)");
  const double acc_mix = train("student trained with 0.5*ce_ls + 0.5*kl", [&](Graph& g, const Mlp& m) {
    return g.add(g.scale(g.softmax_ce_ls(m.logits, m.labels, 0.1f), 0.5f), g.scale(g.kl_div_logits(m.logits, m.teacher, 2.0f), 0.5f));
  }, true, 0.5);
  check(acc_mix > 0.9, "weighted CE + distillation loss reaches > 90% accuracy");

  // contrastive: two noisy views of the same embedding are pulled together (retrieval accuracy of view b for view a)
  {
    const int64_t N = 32, D = 12;
    Graph g;
    const int xa = g.input({N, D}, "xa"), xb = g.input({N, D}, "xb");
    const int w = g.param({D, D}, "w");
    const int loss = g.info_nce(g.matmul(xa, w), g.matmul(xb, w), 0.1f);
    Executor ex(compile(g, loss));
    Tensor base = Tensor::randn({N, D}, 80), va = base, vb = base;
    const Tensor na = Tensor::randn({N, D}, 81, 0.6f), nb = Tensor::randn({N, D}, 82, 0.6f);
    for (size_t i = 0; i < base.numel(); ++i) { va[i] += na[i]; vb[i] += nb[i]; }
    ex.param(w) = Tensor::randn({D, D}, 83, 0.3f);
    ex.set_input(xa, va); ex.set_input(xb, vb);
    auto opt = make_sgd(ex.program(), SGDConfig{0.3f, 0.9f, 0.0f});
    float first = 0, last = 0;
    for (int s = 0; s < 120; ++s) { last = train_step(ex, *opt); if (s == 0) first = last; }
    check(std::isfinite(last) && last < 0.6f * first, "info_nce (SimCSE / CLIP style, two views)" + fmt(": loss %.3f -> %.3f", first, last));
  }
}

// DPO on a tiny decoder: one batched pass over [chosen; rejected] sequences, reference log-probs from the frozen initial
// policy. Training must raise the implicit-reward margin (chosen minus rejected) and lower the loss.
static void test_dpo_step() {
  nn::LlamaConfig c;
  c.vocab = 24; c.hidden = 16; c.layers = 1; c.heads = 4; c.kv_heads = 2; c.inter = 32;
  const int pairs = 3, T = 6, prompt = 2;
  c.batch = 2 * pairs; c.seq = T;
  nn::LlamaModel m = nn::build_llama(c);
  const int seq = m.g.seq_logprob(m.logits, m.labels, T);
  const int ref = m.g.input({2 * pairs}, "ref");
  const float beta = 0.5f;
  const int loss = m.g.dpo_loss_packed(seq, ref, beta);
  Executor ex(compile(m.g, loss, {seq}));
  check(!ex.program().param_grads.empty(), "dpo graph over a tiny Llama: parameters receive gradients");
  for (auto& [name, id] : m.params) {
    Tensor t = Tensor::randn(m.g.node(id).shape, 300 + static_cast<uint64_t>(id) * 13, 0.3f);
    if (name.find("layernorm") != std::string::npos || name.find("model.norm") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f + 0.2f * t[i];
    ex.param(id) = t;
  }
  // sequences: shared prompt, then a "chosen" completion (rows 0..pairs-1) or a different "rejected" one (rows pairs..2*pairs-1)
  Tensor ids({2 * pairs * T}), labels({2 * pairs * T});
  for (int s = 0; s < 2 * pairs; ++s) {
    const bool chosen = s < pairs;
    for (int t = 0; t < T; ++t) {
      const int tok = t < prompt ? (s % pairs * 3 + t * 5 + 1) % c.vocab : (chosen ? (s * 7 + t * 3 + 2) : (s * 5 + t * 11 + 9)) % c.vocab;
      ids[s * T + t] = static_cast<float>(tok);
    }
    for (int t = 0; t < T; ++t) labels[s * T + t] = (t + 1 < T && t + 1 >= prompt) ? ids[s * T + t + 1] : -1.0f;  // next token, completion only
  }
  ex.set_input(m.ids, ids);
  ex.set_input(m.labels, labels);
  Tensor refv({2 * pairs});
  ex.set_input(ref, refv);
  ex.run();
  for (int i = 0; i < 2 * pairs; ++i) refv[i] = ex.value(seq)[i];  // the frozen reference = the initial policy
  ex.set_input(ref, refv);
  const auto margin = [&] {  // mean over pairs of beta ((pi_c - ref_c) - (pi_r - ref_r))
    double mg = 0.0;
    for (int i = 0; i < pairs; ++i) mg += beta * ((ex.value(seq)[i] - refv[i]) - (ex.value(seq)[pairs + i] - refv[pairs + i]));
    return mg / pairs;
  };
  ex.run();
  const double m0 = margin();
  const float l0 = ex.loss();
  check(std::fabs(m0) < 1e-6 && std::fabs(l0 - std::log(2.0f)) < 1e-5, fmt("DPO at policy == reference: margin %.2e, loss %.5f = ln 2", m0, l0));
  auto opt = make_sgd(ex.program(), SGDConfig{0.5f, 0.0f, 0.0f});
  float last = l0;
  bool finite = true;
  for (int s = 0; s < 25; ++s) { last = train_step(ex, *opt); finite = finite && std::isfinite(last); }
  ex.run();
  const double m1 = margin();
  check(finite && m1 > 0.5 && last < 0.8f * l0, fmt("DPO: after 25 SGD steps margin chosen-rejected %.2e -> %.3f", m0, m1) + fmt(", loss %.3f -> %.3f", l0, ex.loss()));
  // the chosen sequences became more likely relative to the reference than the rejected ones
  double dc = 0.0, dr = 0.0;
  for (int i = 0; i < pairs; ++i) { dc += ex.value(seq)[i] - refv[i]; dr += ex.value(seq)[pairs + i] - refv[pairs + i]; }
  check(dc > dr, fmt("log-ratio vs reference: chosen %+.3f, rejected %+.3f (chosen rises relative to rejected)", dc / pairs, dr / pairs));
}


// ---- 9. nn/loss_recipes.h: the host helpers and graph wiring of the documented recipes --------------------------------------
static bool throws_invalid(const std::function<void()>& f, const std::string& needle) {
  try { f(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}
static void test_recipe_helpers() {
  // sft_labels: next token on the completion, -1 on the prompt, the padding and the last position
  {
    Tensor ids({2 * 6});
    for (int i = 0; i < 12; ++i) ids[i] = static_cast<float>(10 + i);
    const Tensor lab = nn::sft_labels(ids, 2, 6, {2, 3}, {6, 5});
    // row 0 (prompt 2, length 6): positions 1..4 predict ids 12..15; row 1 (prompt 3, length 5): positions 2..3 predict ids 19, 20
    const float want[12] = {-1, 12, 13, 14, 15, -1, -1, -1, 19, 20, -1, -1};
    bool ok = lab.numel() == 12;
    for (int i = 0; ok && i < 12; ++i) ok = lab[i] == want[i];
    check(ok, "sft_labels: next token on the completion only, -1 on prompt / padding / last position");
    const Tensor full = nn::sft_labels(ids, 2, 6, {1, 6});
    check(full[0] == 11 && full[4] == 15 && full[5] == -1 && full[6] == -1 && full[11] == -1, "sft_labels: default length = seq; prompt_len = seq gives no label");
    check(throws_invalid([&] { nn::sft_labels(ids, 2, 6, {2}); }, "one entry per sequence"), "sft_labels: wrong prompt_len size -> readable error");
    check(throws_invalid([&] { nn::sft_labels(ids, 2, 6, {2, 7}); }, "prompt_len <= length <= seq"), "sft_labels: prompt longer than the sequence -> readable error");
    check(throws_invalid([&] { nn::sft_labels(ids, 3, 6, {1, 1, 1}); }, "expected batch * seq"), "sft_labels: ids size mismatch -> readable error");
  }
  // valid_mask follows the labels' ignore convention
  {
    Tensor lab({5});
    lab[0] = 3; lab[1] = -1; lab[2] = 7; lab[3] = std::numeric_limits<float>::quiet_NaN(); lab[4] = 6;
    const Tensor m = nn::valid_mask(lab, 7);
    check(m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 0 && m[4] == 1, "valid_mask: 1 for 0 <= label < V, 0 for -1, >= V and NaN");
  }
  // distill_loss == the hand-written composition (same value, same gradient), and its argument checks
  {
    const int64_t R = 6, V = 5;
    const auto build = [&](bool helper, float w, Graph& g, int& w_node, int& loss) {
      const int x = g.input({R, 3}, "x"), t = g.input({R, V}, "t"), l = g.input({R}, "l"), mk = g.input({R}, "mask");
      w_node = g.param({3, V}, "w");
      const int logits = g.matmul(x, w_node);
      if (helper) loss = nn::distill_loss(g, logits, t, l, 2.0f, w, 0.1f, mk);
      else loss = g.add(g.scale(g.softmax_ce_ls(logits, l, 0.1f), 1.0f - w), g.scale(g.kl_div_logits(logits, t, 2.0f, mk), w));
      return std::array<int, 4>{x, t, l, mk};
    };
    Tensor labels({R}); for (int i = 0; i < R; ++i) labels[i] = i == 2 ? -1.0f : static_cast<float>((i * 3) % V);
    const Tensor xs = Tensor::randn({R, 3}, 91), ts = Tensor::randn({R, V}, 92, 2.0f), w0 = Tensor::randn({3, V}, 93), mask = nn::valid_mask(labels, V);
    double worst = 0.0;
    float loss_value[2] = {0, 0};
    std::vector<float> grad[2];
    for (int h = 0; h < 2; ++h) {
      Graph g; int wn = 0, loss = 0;
      const auto in = build(h == 1, 0.3f, g, wn, loss);
      Executor ex(compile(g, loss));
      ex.param(wn) = w0;
      ex.set_input(in[0], xs); ex.set_input(in[1], ts); ex.set_input(in[2], labels); ex.set_input(in[3], mask);
      ex.run();
      loss_value[h] = ex.loss();
      const float* gp = grad_ptr(ex, wn);
      grad[h].assign(gp, gp + 3 * V);
    }
    for (size_t i = 0; i < grad[0].size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(grad[0][i]) - grad[1][i]));
    check(loss_value[0] == loss_value[1] && worst == 0.0, fmt("distill_loss == (1-w) ce_ls + w kl by hand: loss %.6f, gradient difference %.1e", loss_value[1], worst));
    Graph g;
    const int lg = g.input({R, V}, "lg"), tg = g.input({R, V}, "tg"), lb = g.input({R}, "lb");
    check(throws_with([&] { nn::distill_loss(g, lg, tg, -1, 2.0f, 0.5f); }, "labels input is required"), "distill_loss: kd_weight < 1 without labels -> readable error");
    check(throws_with([&] { nn::distill_loss(g, lg, tg, lb, 2.0f, 0.0f); }, "kd_weight must be in (0, 1]"), "distill_loss: kd_weight 0 -> readable error");
    check(throws_with([&] { nn::distill_loss(g, lg, tg, lb, 2.0f, 1.5f); }, "kd_weight must be in (0, 1]"), "distill_loss: kd_weight > 1 -> readable error");
    const int pure = nn::distill_loss(g, lg, tg, -1, 2.0f, 1.0f);
    check(g.node(pure).op == Op::KlDivLogits, "distill_loss: kd_weight 1 is the plain kl_div_logits root (no labels needed)");
  }
  // pack_dpo_batch layout and errors
  {
    std::vector<nn::PreferenceExample> ex(2);
    ex[0].prompt = {1, 2}; ex[0].chosen = {3, 4}; ex[0].rejected = {5};
    ex[1].prompt = {6};    ex[1].chosen = {7};    ex[1].rejected = {8, 9, 10};
    const nn::DpoBatch b = nn::pack_dpo_batch(ex, 6, 0);
    // rows: chosen0, chosen1, rejected0, rejected1
    const float ids[4][6] = {{1, 2, 3, 4, 0, 0}, {6, 7, 0, 0, 0, 0}, {1, 2, 5, 0, 0, 0}, {6, 8, 9, 10, 0, 0}};
    const float lab[4][6] = {{-1, 3, 4, -1, -1, -1}, {7, -1, -1, -1, -1, -1}, {-1, 5, -1, -1, -1, -1}, {8, 9, 10, -1, -1, -1}};
    bool ok = b.pairs == 2 && b.seq == 6 && b.ids.numel() == 24 && b.labels.numel() == 24;
    for (int r = 0; ok && r < 4; ++r) for (int t = 0; t < 6; ++t) ok = ok && b.ids[r * 6 + t] == ids[r][t] && b.labels[r * 6 + t] == lab[r][t];
    check(ok, "pack_dpo_batch: [chosen rows; rejected rows], padded ids, labels = completion tokens only");
    check(throws_invalid([&] { nn::pack_dpo_batch(ex, 3); }, "more than seq = 3"), "pack_dpo_batch: too-long sequence -> readable error");
    check(throws_invalid([&] { nn::pack_dpo_batch({}, 6); }, "no preference pairs"), "pack_dpo_batch: empty list -> readable error");
    auto e2 = ex; e2[1].prompt.clear();
    check(throws_invalid([&] { nn::pack_dpo_batch(e2, 6); }, "empty prompt"), "pack_dpo_batch: empty prompt -> readable error");
    e2 = ex; e2[0].rejected.clear();
    check(throws_invalid([&] { nn::pack_dpo_batch(e2, 6); }, "empty rejected completion"), "pack_dpo_batch: empty completion -> readable error");
    e2 = ex; e2[0].chosen = {3, -4};
    check(throws_invalid([&] { nn::pack_dpo_batch(e2, 6); }, "negative token id"), "pack_dpo_batch: negative token id -> readable error");
  }
  // packed and two-pass DPO on a toy language model (logits = onehot(ids) W) agree, and dpo_stats reproduces the graph's loss
  {
    const int pairs = 3, T = 5, V = 7;
    std::vector<nn::PreferenceExample> exs(pairs);
    for (int i = 0; i < pairs; ++i) {
      exs[i].prompt = {1 + i, 2 + i};
      exs[i].chosen = {(3 + 2 * i) % V, (4 + i) % V};
      exs[i].rejected = {(5 + i) % V, (1 + 3 * i) % V, (2 + i) % V};
    }
    const nn::DpoBatch b = nn::pack_dpo_batch(exs, T);
    const int rows = 2 * pairs * T;
    Tensor onehot({rows, V});
    for (int r = 0; r < rows; ++r) onehot[static_cast<size_t>(r) * V + static_cast<size_t>(b.ids[r])] = 1.0f;
    const Tensor w0 = Tensor::randn({V, V}, 95, 0.8f);
    Tensor ref({2 * pairs});
    for (int i = 0; i < 2 * pairs; ++i) ref[i] = -3.0f - 0.4f * static_cast<float>(i);
    const float beta = 0.3f, ls = 0.1f;

    Graph gp;
    const int xp = gp.input({rows, V}, "x"), wp = gp.param({V, V}, "w");
    const int logits_p = gp.matmul(xp, wp);
    const int labels_p = gp.input({rows}, "labels");
    const nn::DpoGraph dp = nn::wire_dpo_packed(gp, logits_p, labels_p, pairs, T, beta, ls);
    Executor ep(compile(gp, dp.loss, {dp.seq_logprob}));
    ep.param(wp) = w0; ep.set_input(xp, onehot); ep.set_input(labels_p, b.labels); ep.set_input(dp.ref, ref);
    ep.run();

    // two passes: rows 0..pairs*T-1 are the chosen sequences, the rest the rejected ones, each batch its own graph input
    Graph g2;
    const int half = pairs * T;
    const int xc = g2.input({half, V}, "xc"), xr = g2.input({half, V}, "xr"), w2 = g2.param({V, V}, "w");
    const int lc = g2.input({half}, "lc"), lr = g2.input({half}, "lr");
    const int logits_c = g2.matmul(xc, w2), logits_r = g2.matmul(xr, w2);
    const nn::DpoTwoPass d2 = nn::wire_dpo_two_pass(g2, logits_c, lc, logits_r, lr, T, beta, ls);
    Executor e2(compile(g2, d2.loss, {d2.seq_chosen, d2.seq_rejected}));
    Tensor xcv({half, V}), xrv({half, V}), lcv({half}), lrv({half}), rc({pairs}), rr({pairs});
    for (int r = 0; r < half; ++r) {
      for (int c = 0; c < V; ++c) { xcv[static_cast<size_t>(r) * V + c] = onehot[static_cast<size_t>(r) * V + c]; xrv[static_cast<size_t>(r) * V + c] = onehot[static_cast<size_t>(half + r) * V + c]; }
      lcv[r] = b.labels[r]; lrv[r] = b.labels[half + r];
    }
    for (int i = 0; i < pairs; ++i) { rc[i] = ref[i]; rr[i] = ref[pairs + i]; }
    e2.param(w2) = w0; e2.set_input(xc, xcv); e2.set_input(xr, xrv); e2.set_input(lc, lcv); e2.set_input(lr, lrv);
    e2.set_input(d2.ref_chosen, rc); e2.set_input(d2.ref_rejected, rr);
    e2.run();
    const float* g_packed = grad_ptr(ep, wp);
    const float* g_two = grad_ptr(e2, w2);
    const double err = L::rel_err(g_two, g_packed, static_cast<size_t>(V) * V);
    check(std::fabs(ep.loss() - e2.loss()) < 1e-6 && err < 1e-5, fmt("DPO packed (one batched pass) == two passes: loss %.6f vs %.6f", ep.loss(), e2.loss()) + fmt(", gradient error %.1e", err));
    const nn::DpoStats st = nn::dpo_stats(ep.value(dp.seq_logprob), ref.data(), pairs, beta, ls);
    check(std::fabs(st.loss - ep.loss()) < 1e-5, fmt("dpo_stats.loss %.6f == graph loss %.6f", st.loss, ep.loss()));
    check(st.accuracy >= 0.0 && st.accuracy <= 1.0 && std::isfinite(st.margin), fmt("dpo_stats: margin %.4f, preference accuracy %.2f", st.margin, st.accuracy));
    const nn::DpoStats same = nn::dpo_stats(ref.data(), ref.data(), pairs, beta);
    check(std::fabs(same.loss - std::log(2.0)) < 1e-12 && same.margin == 0.0 && same.accuracy == 0.0, "dpo_stats at policy == reference: loss ln 2, margin 0, accuracy 0");
    check(throws_invalid([&] { nn::dpo_stats(ref.data(), ref.data(), 0, beta); }, "pairs must be positive"), "dpo_stats: no pairs -> readable error");
    check(throws_invalid([&] { nn::dpo_stats(ref.data(), ref.data(), pairs, 0.0f); }, "beta must be positive"), "dpo_stats: beta 0 -> readable error");
    Graph gw;
    const int bad_logits = gw.input({rows - 1, V}, "bad"), bad_labels = gw.input({rows - 1}, "badl");
    check(throws_with([&] { nn::wire_dpo_packed(gw, bad_logits, bad_labels, pairs, T, beta); }, "2 * pairs * seq"), "wire_dpo_packed: wrong row count -> readable error");
    const int a = gw.input({half, V}, "a"), a2 = gw.input({half + T, V}, "a2"), al = gw.input({half}, "al"), al2 = gw.input({half + T}, "al2");
    check(throws_with([&] { nn::wire_dpo_two_pass(gw, a, al, a2, al2, T, beta); }, "same number of rows"), "wire_dpo_two_pass: different batch sizes -> readable error");
  }
}

int main() {
  try {
    std::printf("[loss goldens]\n");
    const L::Golden G = L::load_golden();
    test_goldens(G);
    std::printf("[loss gradchecks]\n");
    test_gradchecks();
    std::printf("[loss conventions]\n");
    test_conventions();
    test_composites();
    std::printf("[loss validation]\n");
    test_validation();
    std::printf("[loss planner]\n");
    test_planner();
    std::printf("[loss robustness]\n");
    test_robustness();
    test_builder_fuzz();
    std::printf("[loss recipes]\n");
    test_classifier_recipes();
    test_dpo_step();
    std::printf("[loss recipe helpers: nn/loss_recipes.h]\n");
    test_recipe_helpers();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    return 1;
  }
  const int total = g_fail + test::g_failures;
  std::printf("\n%s (%d failures)\n", total ? "SOME TESTS FAILED" : "all passed", total);
  return total ? 1 : 0;
}
