// CTC loss on the CPU executor: loss and gradients against float64 torch.nn.functional.ctc_loss on 291 random and hand-made
// batches (960 samples: repeated labels, targets longer than the input, empty targets, T = 1, every reduction, zero_infinity
// on and off, random blank index; tests/data/ctc, scripts/make_ctc_golden.py), finite-difference gradient checks through the
// whole stack, weighted sums of losses, the conventions of core/graph_ctc.h on hostile input, builder validation and the
// memory plan. The OpenCL kernels are checked against this executor in tests/test_ctc_gpu.cpp.
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>

#include "compiler/memory_planner.h"
#include "core/graph_ctc.h"
#include "runtime/executor.h"
#include "tests/ctc_golden.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
template <class F> static bool throws_with(F f, const std::string& needle) {
  try { f(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
  return false;
}
static constexpr double kInf = std::numeric_limits<double>::infinity();
static constexpr double kTol = 1e-4;  // float32 engine vs float64 torch, relative to the largest reference value

// |a - b| / max(1e-6, |b|), with inf == inf and NaN never equal
static double scalar_err(double a, double b) {
  if (std::isinf(a) || std::isinf(b)) return a == b ? 0.0 : kInf;
  if (!(a == a) || !(b == b)) return kInf;
  return std::fabs(a - b) / std::max(1e-6, std::fabs(b));
}

struct Worst { double loss = 0, grad_logits = 0, grad_free = 0; size_t cases = 0, grad_cases = 0, inf_cases = 0, samples = 0; };

static const float* grad_ptr(const Executor& ex, int node) {
  for (const auto& pg : ex.program().param_grads) if (pg.first == node) return ex.value(pg.second);
  return nullptr;
}

// Runs one golden case; returns false when a comparison failed.
static bool run_golden(const GoldenSet& G, const GCase& c, CtcMode mode, Worst& w) {
  CtcBuilt b = build_ctc_case(G, c, mode);
  const bool want_grad = G.has(c, mode == CtcMode::Logits ? "dlogits" : "dfree");
  std::vector<int> keep{b.per};
  if (b.s >= 0) keep.push_back(b.s);
  Executor ex(compile(b.g, b.loss, keep, 16, want_grad));
  for (auto& [n, t] : b.params) ex.param(n) = t;
  for (auto& [n, t] : b.inputs) ex.set_input(n, t);
  double fac = 1.0;
  if (b.target >= 0) {
    ex.set_input(b.target, Tensor({1}, 0.0f));
    ex.run();
    const float s = *ex.value(b.s);
    const float tgt = std::isfinite(s) ? s - 0.5f : 0.0f;
    ex.set_input(b.target, Tensor({1}, tgt));
    ex.run();
    fac = std::isfinite(s) ? 2.0 * (static_cast<double>(*ex.value(b.s)) - static_cast<double>(tgt)) : 1.0;
  } else {
    ex.run();
  }
  bool ok = true;
  // forward values
  const int B = c.inum("B");
  const Tensor per_ref = G.get(c, "per"), loss_ref = G.get(c, "loss");
  double lerr = 0.0;
  if (c.str("reduction") == "none") for (int i = 0; i < B; ++i) lerr = std::max(lerr, scalar_err(ex.value(b.per)[i], per_ref[static_cast<size_t>(i)]));
  else lerr = scalar_err(*ex.value(b.per), loss_ref[0]);
  w.loss = std::max(w.loss, lerr);
  if (!(lerr < kTol)) { ok = false; std::printf("      %s: loss error %.3e (got %.9g, torch %.9g)\n", c.name.c_str(), lerr, static_cast<double>(*ex.value(b.per)), static_cast<double>(loss_ref[0])); }
  if (want_grad) {
    const float* gp = grad_ptr(ex, b.x);
    if (!gp) { ok = false; std::printf("      %s: no gradient\n", c.name.c_str()); }
    else {
      Tensor gr(b.g.node(b.x).shape);
      for (size_t i = 0; i < gr.numel(); ++i) gr[i] = static_cast<float>(gp[i] / fac);
      const Tensor ref = G.get(c, mode == CtcMode::Logits ? "dlogits" : "dfree");
      const double e = rel_err(gr.data(), ref.data(), ref.numel());
      (mode == CtcMode::Logits ? w.grad_logits : w.grad_free) = std::max(mode == CtcMode::Logits ? w.grad_logits : w.grad_free, e);
      if (!(e < kTol)) { ok = false; std::printf("      %s: gradient error %.3e\n", c.name.c_str(), e); }
      if (mode == CtcMode::Logits) ++w.grad_cases;
    }
  }
  if (mode == CtcMode::Logits) { ++w.cases; w.samples += static_cast<size_t>(B); if (c.flag("infinite")) ++w.inf_cases; }
  return ok;
}

static void test_goldens(const GoldenSet& G) {
  Worst w;
  size_t bad = 0;
  for (const GCase& c : G.cases) {
    bool ok = run_golden(G, c, CtcMode::Logits, w);
    ok = run_golden(G, c, CtcMode::FreeLogp, w) && ok;
    if (!ok) ++bad;
  }
  std::printf("     %zu cases / %zu samples (%zu with an impossible sample), gradients compared in %zu of them\n", w.cases, w.samples, w.inf_cases, w.grad_cases);
  std::printf("     worst error vs float64 PyTorch: loss %.2e, d/dlogits %.2e, d/dlog_probs (free variables) %.2e (limit %.0e)\n", w.loss, w.grad_logits, w.grad_free, kTol);
  check(bad == 0 && w.cases >= 200, "goldens: loss and gradients of all " + std::to_string(w.cases) + " cases agree with torch.nn.functional.ctc_loss (" + std::to_string(bad) + " failed)");
}

// ---- hand-made graphs ------------------------------------------------------------------------------------------------
struct Mini {
  Graph g;
  int lp = -1, tg = -1, il = -1, tl = -1, loss = -1;
};
static Mini mini(int B, int T, int C, int S, int blank, int red, bool zi, bool param_lp = true) {
  Mini m;
  m.lp = param_lp ? m.g.param({B, T, C}, "lp", true) : m.g.input({B, T, C}, "lp");
  m.tg = m.g.input({B, S}, "tg"); m.il = m.g.input({B}, "il"); m.tl = m.g.input({B}, "tl");
  m.loss = m.g.ctc_loss(m.lp, m.tg, m.il, m.tl, blank, red, zi);
  return m;
}
static Tensor logp(int B, int T, int C, uint64_t seed, float scale = 1.0f) {  // normalised log-probabilities
  Tensor t = Tensor::randn({B, T, C}, seed, scale);
  for (int64_t r = 0; r < static_cast<int64_t>(B) * T; ++r) {
    double mx = -1e30, z = 0;
    for (int k = 0; k < C; ++k) mx = std::max(mx, static_cast<double>(t[static_cast<size_t>(r * C + k)]));
    for (int k = 0; k < C; ++k) z += std::exp(static_cast<double>(t[static_cast<size_t>(r * C + k)]) - mx);
    for (int k = 0; k < C; ++k) t[static_cast<size_t>(r * C + k)] = static_cast<float>(t[static_cast<size_t>(r * C + k)] - mx - std::log(z));
  }
  return t;
}

// The probability of the one possible alignment is the product of its frame probabilities: a case checkable by hand.
static void test_closed_forms() {
  // T = 2, target [a] = [1], blank 0 -> alignments: a a, a _, _ a  => p = y0(1)y1(1) + y0(1)y1(0) + y0(0)y1(1)
  Mini m = mini(1, 2, 3, 1, 0, 0, false, false);
  Tensor lp({1, 2, 3});
  const float y0[3] = {0.2f, 0.5f, 0.3f}, y1[3] = {0.1f, 0.6f, 0.3f};
  for (int k = 0; k < 3; ++k) { lp[static_cast<size_t>(k)] = std::log(y0[k]); lp[static_cast<size_t>(3 + k)] = std::log(y1[k]); }
  Executor ex(compile(m.g, m.loss, {}, 16, false));
  ex.set_input(m.lp, lp); ex.set_input(m.tg, Tensor({1, 1}, 1.0f)); ex.set_input(m.il, Tensor({1}, 2.0f)); ex.set_input(m.tl, Tensor({1}, 1.0f));
  ex.run();
  const double p = 0.5 * 0.6 + 0.5 * 0.1 + 0.2 * 0.6;
  check(std::fabs(*ex.value(m.loss) + std::log(p)) < 1e-6, "closed form: T=2, target [a] -> -log(y0(a)y1(a) + y0(a)y1(_) + y0(_)y1(a))");
  // repeated label "aa" needs T >= 3: with T = 2 impossible (inf), with T = 3 the only alignment is a _ a
  Mini r = mini(1, 3, 3, 2, 0, 0, false, false);
  Tensor l3 = logp(1, 3, 3, 9);
  Executor e3(compile(r.g, r.loss, {}, 16, false));
  e3.set_input(r.lp, l3); e3.set_input(r.tg, Tensor({1, 2}, 1.0f)); e3.set_input(r.il, Tensor({1}, 3.0f)); e3.set_input(r.tl, Tensor({1}, 2.0f));
  e3.run();
  const double want = -(l3[1] + l3[3 + 0] + l3[6 + 1]);
  check(std::fabs(*e3.value(r.loss) - want) < 1e-5, "closed form: target [a,a] in 3 frames has the single alignment a _ a");
  e3.set_input(r.il, Tensor({1}, 2.0f));
  e3.run();
  check(std::isinf(*e3.value(r.loss)) && *e3.value(r.loss) > 0, "[a,a] in 2 frames is impossible: loss +inf");
}

// d loss / d log_prob by central differences through the real executor (the loss is evaluated in double on the CPU).
static void test_finite_differences() {
  struct Cfg { int B, T, C, S, blank, red; bool zi; const char* name; };
  const Cfg cfgs[] = {{2, 5, 4, 2, 0, 1, false, "mean"}, {3, 6, 5, 3, 4, 2, false, "sum"}, {2, 4, 3, 2, 1, 1, true, "zero_inf"}};
  for (const Cfg& c : cfgs) {
    Mini m = mini(c.B, c.T, c.C, c.S, c.blank, c.red, c.zi);
    Tensor lp = Tensor::randn({c.B, c.T, c.C}, 31, 0.8f);
    Tensor tg({c.B, c.S}), il({c.B}), tl({c.B});
    for (int b = 0; b < c.B; ++b) {
      for (int k = 0; k < c.S; ++k) tg[static_cast<size_t>(b * c.S + k)] = static_cast<float>((c.blank + 1 + (b + k) % (c.C - 1)) % c.C);
      il[static_cast<size_t>(b)] = static_cast<float>(c.T - b);
      tl[static_cast<size_t>(b)] = static_cast<float>(c.S - (b == 1 ? 1 : 0));
    }
    Executor ex(compile(m.g, m.loss));
    ex.param(m.lp) = lp; ex.set_input(m.tg, tg); ex.set_input(m.il, il); ex.set_input(m.tl, tl);
    ex.run();
    Tensor an(lp.shape());
    std::copy(ex.value(ex.program().param_grads[0].second), ex.value(ex.program().param_grads[0].second) + an.numel(), an.data());
    gradcheck((std::string("ctc d/dlog_probs, ") + c.name).c_str(), lp, [&](const Tensor& t) { ex.param(m.lp) = t; ex.run(); return static_cast<double>(ex.loss()); }, an, 2e-3, 3e-3);
  }
  check(test::g_failures == 0, "finite differences agree with the analytic gradient");
}

// 0.7 * ctc_mean + 0.3 * ctc_sum on the same log-probs: the gradient is the weighted sum of the two.
static void test_weighted_sum_and_chain() {
  const int B = 3, T = 7, C = 5, S = 3;
  Tensor lpv = Tensor::randn({B, T, C}, 12, 1.0f);
  Tensor tg({B, S}, std::vector<float>{1, 2, 3, 4, 4, 1, 2, 3, 2}), il({B}, std::vector<float>{7, 5, 6}), tl({B}, std::vector<float>{3, 2, 3});
  const auto grad_of = [&](int mode) {
    Graph g;
    const int x = g.param({B, T, C}, "x", true), t = g.input({B, S}), i = g.input({B}), l = g.input({B});
    const int lp = g.log_softmax(x);
    const int a = g.ctc_loss(lp, t, i, l, 0, 1, false), b2 = g.ctc_loss(lp, t, i, l, 0, 2, false);
    const int root = mode == 0 ? g.add(g.scale(a, 0.7f), g.scale(b2, 0.3f)) : mode == 1 ? a : b2;
    Executor ex(compile(g, root));
    ex.param(x) = lpv; ex.set_input(t, tg); ex.set_input(i, il); ex.set_input(l, tl);
    ex.run();
    Tensor r(lpv.shape());
    const float* gp = ex.value(ex.program().param_grads[0].second);
    std::copy(gp, gp + r.numel(), r.data());
    return std::make_pair(r, ex.loss());
  };
  const auto [gm, lm] = grad_of(1);
  const auto [gs, ls] = grad_of(2);
  const auto [gw, lw] = grad_of(0);
  double worst = 0.0;
  for (size_t i = 0; i < gw.numel(); ++i) worst = std::max(worst, static_cast<double>(std::fabs(gw[i] - (0.7f * gm[i] + 0.3f * gs[i]))));
  check(worst < 1e-6 && std::fabs(lw - (0.7f * lm + 0.3f * ls)) < 1e-4, "0.7 * ctc(mean) + 0.3 * ctc(sum): gradient = weighted sum of the two (max diff " + std::to_string(worst) + ")");
}

// Hostile values must never crash, read out of range or produce NaN; impossible samples have loss +inf and gradient 0.
static void test_hostile_inputs() {
  const int B = 6, T = 5, C = 4, S = 3;
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  struct H { const char* what; std::vector<float> tg, il, tl; };
  const std::vector<H> cases = {
    {"target ids out of range, the blank, fractional, NaN, negative",
     {9, 1, 1, 0, 1, 1, 1.5f, 2, 1, nan, 1, 1, -1, 2, 1, 1e9f, 1, 1}, {5, 5, 5, 5, 5, 5}, {3, 3, 3, 3, 3, 3}},
    {"lengths NaN, negative, infinite, longer than the buffers, fractional",
     {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}, {nan, -4, inf, 99, 2.9f, 5}, {1, 2, 3, 99, nan, -inf}}};
  for (const H& h : cases) {
    for (const int red : {1, 2}) {  // (per-sample losses cannot be a root; their mse-wrapped path is covered by the goldens)
      for (const bool zi : {false, true}) {
        Mini m = mini(B, T, C, S, 0, red, zi);
        Tensor lp = logp(B, T, C, 5);
        lp[3] = nan; lp[7] = -inf; lp[11] = inf; lp[40] = -1e38f;  // garbage log-probabilities too
        Graph& g = m.g;
        Executor ex(compile(g, m.loss));
        ex.param(m.lp) = lp; ex.set_input(m.tg, Tensor({B, S}, h.tg)); ex.set_input(m.il, Tensor({B}, h.il)); ex.set_input(m.tl, Tensor({B}, h.tl));
        bool fine = true;
        try { ex.run(); } catch (...) { fine = false; }
        const float* gp = ex.value(ex.program().param_grads[0].second);
        bool finite = fine;
        for (size_t i = 0; finite && i < lp.numel(); ++i) finite = std::isfinite(gp[i]);
        const float lv = ex.loss();
        // a graph with reduction none takes the mse-free sum above only when no loss is infinite; here +inf is legal
        const bool nan_free = lv == lv;
        const bool zero_ok = !zi || std::isfinite(lv);
        if (!(finite && nan_free && zero_ok)) check(false, std::string("hostile input: ") + h.what + ": loss " + std::to_string(lv));
      }
    }
  }
  check(true, "hostile inputs (ids outside [0,C) or equal to blank, NaN / inf / negative / huge lengths, NaN / inf log-probs): no crash, no NaN, finite gradients");
}

static void test_conventions() {
  // zero_infinity turns an impossible sample into loss 0 and gradient 0; without it the loss is +inf and the gradient 0
  const int B = 2, T = 3, C = 4, S = 3;
  Tensor lp = logp(B, T, C, 21);
  Tensor tg({B, S}, std::vector<float>{1, 2, 3, 1, 2, 0 + 3}), il({B}, std::vector<float>{3, 3}), tl({B}, std::vector<float>{3, 3});
  il[1] = 2;  // sample 1: three labels in two frames
  for (const bool zi : {false, true}) {
    Mini m = mini(B, T, C, S, 0, 0, zi);
    const int tgt_in = m.g.input({1}, "t");
    const int root = m.g.mse(m.g.reduce_sum(m.g.slice(m.loss, 0, 0, 1)), tgt_in);  // only sample 0 reaches the root: sample 1's gradient must still be exactly 0
    Executor ex(compile(m.g, root, {m.loss}));
    ex.param(m.lp) = lp; ex.set_input(m.tg, tg); ex.set_input(m.il, il); ex.set_input(m.tl, tl); ex.set_input(tgt_in, Tensor({1}, 0.0f));
    ex.run();
    const float l1 = ex.value(m.loss)[1];
    bool g1zero = true;
    const float* gp = ex.value(ex.program().param_grads[0].second);
    for (int i = T * C; i < 2 * T * C; ++i) g1zero = g1zero && gp[i] == 0.0f;
    check((zi ? l1 == 0.0f : std::isinf(l1)) && g1zero, std::string("impossible sample: loss ") + (zi ? "0 (zero_infinity)" : "+inf") + ", gradient exactly 0");
  }
  // frames beyond input_lengths get gradient exactly 0 and cannot change the loss
  Mini m = mini(1, 6, 4, 2, 0, 1, false);
  Tensor lp6 = logp(1, 6, 4, 77);
  Tensor lp6b = lp6;
  for (size_t i = 3 * 4; i < 6 * 4; ++i) lp6b[i] = -0.5f * static_cast<float>(i);
  float val[2];
  bool tail_zero = true;
  for (int k = 0; k < 2; ++k) {
    Executor ex(compile(m.g, m.loss));
    ex.param(m.lp) = k ? lp6b : lp6; ex.set_input(m.tg, Tensor({1, 2}, std::vector<float>{1, 2})); ex.set_input(m.il, Tensor({1}, 3.0f)); ex.set_input(m.tl, Tensor({1}, 2.0f));
    ex.run();
    val[k] = ex.loss();
    const float* gp = ex.value(ex.program().param_grads[0].second);
    for (size_t i = 3 * 4; i < 6 * 4; ++i) tail_zero = tail_zero && gp[i] == 0.0f;
  }
  check(val[0] == val[1] && tail_zero, "frames past input_length: no influence on the loss, gradient exactly 0");
  // mean divides each sample by max(target_length, 1): a sample with an empty target is divided by 1
  Mini e = mini(2, 3, 3, 1, 0, 1, false, false);
  Executor ee(compile(e.g, e.loss, {}, 16, false));
  Tensor lq = logp(2, 3, 3, 3);
  ee.set_input(e.lp, lq); ee.set_input(e.tg, Tensor({2, 1}, std::vector<float>{1, 1})); ee.set_input(e.il, Tensor({2}, std::vector<float>{3, 3})); ee.set_input(e.tl, Tensor({2}, std::vector<float>{0, 1}));
  ee.run();
  double l0 = 0;
  for (int t = 0; t < 3; ++t) l0 -= lq[static_cast<size_t>(t * 3)];  // empty target: all blanks
  Mini e1 = mini(2, 3, 3, 1, 0, 0, false, false);
  Executor e2(compile(e1.g, e1.loss, {}, 16, false));
  e2.set_input(e1.lp, lq); e2.set_input(e1.tg, Tensor({2, 1}, std::vector<float>{1, 1})); e2.set_input(e1.il, Tensor({2}, std::vector<float>{3, 3})); e2.set_input(e1.tl, Tensor({2}, std::vector<float>{0, 1}));
  e2.run();
  check(std::fabs(e2.value(e1.loss)[0] - l0) < 1e-5 && std::fabs(*ee.value(e.loss) - (e2.value(e1.loss)[0] / 1.0 + e2.value(e1.loss)[1] / 1.0) / 2) < 1e-5,
        "reduction mean: per-sample loss / max(target_len, 1), then the mean over the batch");
}

static void test_builder_validation() {
  const auto build = [](std::vector<int64_t> lp, std::vector<int64_t> tg, std::vector<int64_t> il, std::vector<int64_t> tl, int blank, int red, bool tg_param = false) {
    Graph g;
    const int a = g.param(lp, "lp"), b = tg_param ? g.param(tg, "tg") : g.input(tg), c = g.input(il), d = g.input(tl);
    g.ctc_loss(a, b, c, d, blank, red, false);
  };
  check(throws_with([&] { build({2, 3}, {2, 2}, {2}, {2}, 0, 1); }, "[B,T,C]"), "validation: log_probs must be 3-D");
  check(throws_with([&] { build({2, 3, 4}, {3, 2}, {2}, {2}, 0, 1); }, "targets must be"), "validation: targets batch");
  check(throws_with([&] { build({2, 3, 4}, {2, 2}, {3}, {2}, 0, 1); }, "input_lengths must be"), "validation: input_lengths shape");
  check(throws_with([&] { build({2, 3, 4}, {2, 2}, {2}, {3}, 0, 1); }, "target_lengths must be"), "validation: target_lengths shape");
  check(throws_with([&] { build({2, 3, 4}, {2, 2}, {2}, {2}, 4, 1); }, "blank must be"), "validation: blank out of range");
  check(throws_with([&] { build({2, 3, 4}, {2, 2}, {2}, {2}, 0, 3); }, "reduction must be"), "validation: reduction");
  check(throws_with([&] { build({2, 3, 4}, {2, 2}, {2}, {2}, 0, 1, true); }, "must be Inputs"), "validation: targets must be an Input");
  check(throws_with([&] { build({2, 3, 4}, {2, 0}, {2}, {2}, 0, 1); }, "targets must be"), "validation: empty target width");
  // a per-sample [B] loss cannot be the root of the graph
  Mini m = mini(2, 3, 4, 2, 0, 0, false);
  check(throws_with([&] { compile(m.g, m.loss); }, "[1] node"), "validation: a per-sample loss as the graph root is refused with a readable message");
}

static void test_memory_plan() {
  Mini m = mini(16, 100, 30, 24, 0, 1, false);
  const Program p = compile(m.g, m.loss);
  const int64_t sc = ctc_scratch_floats(p.graph, static_cast<int>(p.graph.size()) - 1);
  bool planned = false;
  for (size_t i = 0; i < p.graph.size(); ++i) planned = planned || (p.graph.node(static_cast<int>(i)).op == Op::CtcLossGrad && p.plan.scratch_offset[i] >= 0);
  check(planned && sc > 16 * 100 * 49, "memory plan: the gradient node gets its alpha-table scratch (" + std::to_string(sc * 4 / 1000000.0) + " MB for B=16 T=100 S=24)");
}

int main() {
  try {
    const GoldenSet G = load_golden_set("ctc");
    test_goldens(G);
    test_closed_forms();
    test_finite_differences();
    test_weighted_sum_and_chain();
    test_conventions();
    test_hostile_inputs();
    test_builder_validation();
    test_memory_plan();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_fail || test::g_failures) { std::printf("%d FAILED\n", g_fail + test::g_failures); return 1; }
  std::printf("all passed\n");
  return 0;
}
