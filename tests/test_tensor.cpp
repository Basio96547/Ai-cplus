// Tests of the "tensor" op family (activations, elementwise math, NumPy broadcasting, shape ops, reductions,
// softmax) on the CPU executor: forward and backward against PyTorch goldens (scripts/make_tensor_golden.py,
// float64 PyTorch + autograd), finite-difference gradchecks, tie rules, frozen-parameter pruning, error messages,
// random-shape cases against a naive reference, and a small training run.
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>

#include "backends/cpu/kernels_tensor.h"
#include "core/tensor_ops.h"
#include "tests/gradcheck.h"
#include "tests/tensor_harness.h"
#include "tests/tensor_random.h"
#include "train/optimizer.h"

using namespace aic;
using namespace aic::test;

static constexpr double kTolGolden = 1e-4;  // CPU fp32 vs float64 PyTorch (relative, see max_rel_err)

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

// ---- 1. PyTorch goldens ------------------------------------------------------------------------------------------
static void test_goldens(const Golden& gd) {
  struct Agg { int cases = 0, grads = 0; double fwd = 0, bwd = 0; };
  std::map<std::string, Agg> by_op;
  double worst_fwd = 0, worst_bwd = 0;
  int n_cases = 0, n_grads = 0;
  for (const Json& c : gd.cases()) {
    const std::string name = c.get("name")->s, op = c.get("op")->s;
    BuiltCase b = build_case(gd, c);
    CaseResult r = run_case_cpu(gd, c, b);
    Agg& a = by_op[op];
    size_t at = 0;
    const double fe = max_rel_err(r.y, gd.get(c.get("out")->s), &at);
    a.fwd = std::max(a.fwd, fe);
    ++a.cases; ++n_cases;
    if (!(fe <= kTolGolden)) {
      const Tensor want = gd.get(c.get("out")->s);
      check(false, "golden " + name + ": forward rel err " + std::to_string(fe) + " at element " + std::to_string(at) +
                       (at < want.numel() && at < r.y.numel() ? " (got " + std::to_string(r.y[at]) + ", want " + std::to_string(want[at]) + ")" : ""));
    }
    const auto& grads = c.get("grad")->a;
    for (size_t i = 0; i < grads.size(); ++i) {
      if (grads[i].type != Json::Type::Str) continue;
      const Tensor want = gd.get(grads[i].s);
      const double be = max_rel_err(r.grads[i], want, &at);
      a.bwd = std::max(a.bwd, be);
      ++a.grads; ++n_grads;
      if (!(be <= kTolGolden))
        check(false, "golden " + name + ": gradient of input " + std::to_string(i) + " rel err " + std::to_string(be) + " at element " + std::to_string(at) +
                         (at < want.numel() && at < r.grads[i].numel() ? " (got " + std::to_string(r.grads[i][at]) + ", want " + std::to_string(want[at]) + ")" : ""));
    }
    worst_fwd = std::max(worst_fwd, a.fwd);
    worst_bwd = std::max(worst_bwd, a.bwd);
  }
  for (auto& [op, a] : by_op) {
    char msg[200];
    std::snprintf(msg, sizeof msg, "golden %-16s %3d cases %3d grads  fwd max rel err %.1e  bwd %.1e", op.c_str(), a.cases, a.grads, a.fwd, a.bwd);
    check(a.fwd <= kTolGolden && a.bwd <= kTolGolden, msg);
  }
  char msg[200];
  std::snprintf(msg, sizeof msg, "goldens: %d cases, %d gradients, worst fwd %.2e worst bwd %.2e (limit %.0e)", n_cases, n_grads, worst_fwd, worst_bwd, kTolGolden);
  check(worst_fwd <= kTolGolden && worst_bwd <= kTolGolden && n_cases > 250, msg);
}

// ---- 2. finite-difference gradchecks through the real autodiff ---------------------------------------------------------
enum Gen { N, P, S, K };  // randn, positive, spaced (distinct), randn nudged away from the kinks of the piecewise activations

static Tensor make_input(Gen k, const std::vector<int64_t>& shape, uint64_t seed) {
  Rng r(seed);
  switch (k) {
    case N: return rand_tensor(r, shape);
    case P: { Tensor t = rand_tensor(r, shape); for (size_t i = 0; i < t.numel(); ++i) t[i] = 0.5f + std::fabs(t[i]); return t; }
    case S: return spaced_tensor(r, shape);
    case K: {
      Tensor t = rand_tensor(r, shape, 2.5f);
      for (size_t i = 0; i < t.numel(); ++i)
        for (float kink : {-3.0f, 0.0f, 3.0f, 6.0f, -0.5f, 0.75f})
          if (std::fabs(t[i] - kink) < 0.08f) t[i] = kink + (t[i] >= kink ? 0.15f : -0.15f);
      return t;
    }
  }
  return {};
}

static int fd_cases = 0;
static void fd_check(const std::string& name, const std::vector<std::pair<std::vector<int64_t>, Gen>>& ins, const Builder& build,
                     const std::vector<char>& trainable = {}) {
  Graph g;
  std::vector<int> ids;
  for (size_t i = 0; i < ins.size(); ++i) ids.push_back(g.param(ins[i].first, "in" + std::to_string(i), trainable.empty() || trainable[i]));
  const int y = build(g, ids);
  const int t = g.input(g.node(y).shape, "t");
  const int loss = g.mse(y, t);
  Executor ex(compile(g, loss));
  for (size_t i = 0; i < ins.size(); ++i) ex.param(ids[i]) = make_input(ins[i].second, ins[i].first, 100 + i * 7 + name.size());
  ex.set_input(t, Tensor::randn(g.node(y).shape, 5, 0.7f));
  ex.run();
  double worst = 0.0;
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor analytic = copy_value(ex, gn, g.node(pn).shape);
    const Tensor orig = ex.param(pn);
    Tensor x = orig;
    const double eps = 1e-2;
    for (size_t i = 0; i < x.numel(); ++i) {
      x[i] = orig[i] + static_cast<float>(eps);
      ex.param(pn) = x; ex.run();
      const double fp = ex.loss();
      x[i] = orig[i] - static_cast<float>(eps);
      ex.param(pn) = x; ex.run();
      const double fm = ex.loss();
      x[i] = orig[i];
      const double num = (fp - fm) / (2 * eps);
      worst = std::max(worst, std::fabs(num - analytic[i]) / std::max(1.0, std::fabs(num) + std::fabs(analytic[i])));
    }
    ex.param(pn) = orig;
  }
  ++fd_cases;
  if (!(worst < 2e-2)) { char m[200]; std::snprintf(m, sizeof m, "gradcheck %s: max rel err %.2e", name.c_str(), worst); check(false, m); }
  else if (worst > 5e-3) std::printf("note %s: max rel err %.2e\n", name.c_str(), worst);
}

static void test_gradchecks() {
  using Sh = std::vector<int64_t>;
  auto unary = [&](const char* name, Gen k, const std::function<int(Graph&, int)>& f, Sh shape = {3, 7}) {
    fd_check(name, {{shape, k}}, [f](Graph& g, const std::vector<int>& in) { return f(g, in[0]); });
  };
  unary("sigmoid", K, [](Graph& g, int x) { return g.sigmoid(x); });
  unary("hardsigmoid", K, [](Graph& g, int x) { return g.hardsigmoid(x); });
  unary("hardswish", K, [](Graph& g, int x) { return g.hardswish(x); });
  unary("relu6", K, [](Graph& g, int x) { return g.relu6(x); });
  unary("leaky_relu", K, [](Graph& g, int x) { return g.leaky_relu(x, 0.2f); });
  unary("gelu_tanh", K, [](Graph& g, int x) { return g.gelu_tanh(x); });
  unary("quick_gelu", K, [](Graph& g, int x) { return g.quick_gelu(x); });
  unary("softplus", K, [](Graph& g, int x) { return g.softplus(x); });
  unary("softplus beta=2 thr=5", K, [](Graph& g, int x) { return g.softplus(x, 2.0f, 5.0f); });
  unary("elu", K, [](Graph& g, int x) { return g.elu(x, 1.3f); });
  unary("mish", K, [](Graph& g, int x) { return g.mish(x); });
  unary("exp", N, [](Graph& g, int x) { return g.exp(x); });
  unary("log", P, [](Graph& g, int x) { return g.log(x); });
  unary("sqrt", P, [](Graph& g, int x) { return g.sqrt(x); });
  unary("rsqrt", P, [](Graph& g, int x) { return g.rsqrt(x); });
  unary("neg", N, [](Graph& g, int x) { return g.neg(x); });
  unary("abs", K, [](Graph& g, int x) { return g.abs(x); });
  unary("square", N, [](Graph& g, int x) { return g.square(x); });
  unary("pow_scalar 3", N, [](Graph& g, int x) { return g.pow_scalar(x, 3.0f); });
  unary("pow_scalar 0.5", P, [](Graph& g, int x) { return g.pow_scalar(x, 0.5f); });
  unary("pow_scalar -1.5", P, [](Graph& g, int x) { return g.pow_scalar(x, -1.5f); });
  unary("clamp", K, [](Graph& g, int x) { return g.clamp(x, -0.5f, 0.75f); });
  // sub/div and the broadcasting ops
  fd_check("sub", {{{4, 5}, N}, {{4, 5}, N}}, [](Graph& g, const std::vector<int>& in) { return g.sub(in[0], in[1]); });
  fd_check("div", {{{4, 5}, N}, {{4, 5}, P}}, [](Graph& g, const std::vector<int>& in) { return g.div(in[0], in[1]); });
  const std::vector<std::pair<Sh, Sh>> pairs = {{{2, 3, 4, 4}, {2, 3, 1, 1}}, {{1, 3, 1, 1}, {2, 3, 4, 4}}, {{5}, {3, 5}}, {{1}, {2, 3, 4}}, {{3, 1, 5}, {1, 4, 1}},
                                                {{2, 1, 3, 1, 2}, {1, 2, 1, 2, 1}}, {{4, 1}, {1, 3}}};
  for (const auto& [sa, sb] : pairs) {
    const std::string tag = tn_shape_str(sa) + "x" + tn_shape_str(sb);
    fd_check("badd " + tag, {{sa, N}, {sb, N}}, [](Graph& g, const std::vector<int>& in) { return g.badd(in[0], in[1]); });
    fd_check("bsub " + tag, {{sa, N}, {sb, N}}, [](Graph& g, const std::vector<int>& in) { return g.bsub(in[0], in[1]); });
    fd_check("bmul " + tag, {{sa, N}, {sb, N}}, [](Graph& g, const std::vector<int>& in) { return g.bmul(in[0], in[1]); });
    fd_check("bdiv " + tag, {{sa, N}, {sb, P}}, [](Graph& g, const std::vector<int>& in) { return g.bdiv(in[0], in[1]); });
  }
  fd_check("bdiv same operand", {{{3, 4}, P}}, [](Graph& g, const std::vector<int>& in) { return g.bdiv(in[0], in[0]); });  // x/x: both gradients meet in one node
  // shape ops
  fd_check("expand", {{{3, 1, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.expand(in[0], {2, 3, 5, 4}); });
  fd_check("permute 0231", {{{2, 3, 4, 5}, N}}, [](Graph& g, const std::vector<int>& in) { return g.permute(in[0], {0, 2, 3, 1}); });
  fd_check("permute 5d", {{{2, 3, 2, 3, 2}, N}}, [](Graph& g, const std::vector<int>& in) { return g.permute(in[0], {4, 2, 0, 3, 1}); });
  fd_check("concat 3 inputs", {{{2, 3, 4}, N}, {{2, 3, 1}, N}, {{2, 3, 6}, N}}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, -1); });
  fd_check("concat axis 1", {{{2, 3, 4}, N}, {{2, 2, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, 1); });
  fd_check("slice", {{{3, 6, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.slice(in[0], 1, 2, 3); });
  fd_check("split", {{{3, 7}, N}}, [](Graph& g, const std::vector<int>& in) {
    const auto parts = g.split(in[0], 1, {2, 4, 1});
    return g.add(g.reshape(parts[0], {6}), g.reshape(g.slice(parts[1], 1, 0, 2), {6}));  // uses two of the three pieces
  });
  fd_check("pad_const", {{{2, 3, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], {{1, 0}, {0, 2}, {2, 1}}, 0.5f); });
  fd_check("flip", {{{2, 3, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.flip(in[0], 1); });
  fd_check("roll", {{{2, 5, 3}, N}}, [](Graph& g, const std::vector<int>& in) { return g.roll(in[0], 2, 1); });
  fd_check("cumsum", {{{2, 5, 3}, N}}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1); });
  fd_check("cumsum reverse", {{{2, 5, 3}, N}}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 2, true); });
  // reductions
  for (bool keep : {false, true}) {
    const std::string k = keep ? " keepdim" : "";
    fd_check("reduce_sum" + k, {{{2, 3, 4}, N}}, [keep](Graph& g, const std::vector<int>& in) { return g.reduce_sum(in[0], {0, 2}, keep); });
    fd_check("reduce_mean" + k, {{{2, 3, 4}, N}}, [keep](Graph& g, const std::vector<int>& in) { return g.reduce_mean(in[0], {1}, keep); });
    fd_check("reduce_max" + k, {{{2, 3, 4}, S}}, [keep](Graph& g, const std::vector<int>& in) { return g.reduce_max(in[0], {1, 2}, keep); });
    fd_check("reduce_min" + k, {{{2, 3, 4}, S}}, [keep](Graph& g, const std::vector<int>& in) { return g.reduce_min(in[0], {0}, keep); });
    fd_check("var" + k, {{{3, 5}, N}}, [keep](Graph& g, const std::vector<int>& in) { return g.var(in[0], {1}, keep); });
  }
  fd_check("reduce_sum all", {{{3, 4}, N}}, [](Graph& g, const std::vector<int>& in) { return g.reduce_sum(in[0]); });
  fd_check("reduce_max all", {{{3, 4}, S}}, [](Graph& g, const std::vector<int>& in) { return g.reduce_max(in[0]); });
  fd_check("var unbiased", {{{4, 5}, N}}, [](Graph& g, const std::vector<int>& in) { return g.var(in[0], {0}, false, true); });
  fd_check("softmax", {{{3, 7}, N}}, [](Graph& g, const std::vector<int>& in) { return g.softmax(in[0]); });
  fd_check("log_softmax", {{{3, 7}, N}}, [](Graph& g, const std::vector<int>& in) { return g.log_softmax(in[0]); });
  fd_check("softmax 4d", {{{2, 3, 2, 5}, N}}, [](Graph& g, const std::vector<int>& in) { return g.softmax(in[0]); });
  // chains: the gradient of one op feeds the next (memory planner liveness, accumulation of shared nodes)
  fd_check("chain", {{{2, 3, 4}, N}, {{3, 1}, N}}, [](Graph& g, const std::vector<int>& in) {
    int h = g.hardswish(g.bmul(in[0], in[1]));
    h = g.permute(h, {1, 0, 2});
    const int m = g.reduce_mean(h, {2}, true);
    return g.softmax(g.concat({g.bsub(h, m), g.exp(g.neg(h))}, 2));
  });
  fd_check("shared node", {{{3, 4}, N}}, [](Graph& g, const std::vector<int>& in) {
    const int s = g.sigmoid(in[0]);
    return g.bmul(s, g.reduce_sum(g.square(s), {1}, true));  // s used by three consumers
  });
  std::printf("     %d finite-difference gradchecks done\n", fd_cases);
}

// ---- 3. rules the goldens do not pin down ------------------------------------------------------------------------------
// y and dL/dx for loss = mse(y, t) with t chosen so that the gradient into y is dy: t = y - dy n / 2 (the outputs here are small, so float32 is exact enough)
static Tensor target_for(const Tensor& y, const Tensor& dy) {
  Tensor t = y;
  for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>(static_cast<double>(y[i]) - static_cast<double>(dy[i]) * 0.5 * static_cast<double>(y.numel()));
  return t;
}

static Tensor run_values(const std::function<int(Graph&, int)>& build, const Tensor& x, const Tensor& dy, Tensor* dx) {
  Graph g;
  const int p = g.param(x.shape(), "x");
  const int y = build(g, p);
  const int t = g.input(g.node(y).shape, "t");
  const int loss = g.mse(y, t);  // (a separate statement: compile() copies the graph, so the loss node must exist before)
  Executor ex(compile(g, loss, {y}));
  ex.param(p) = x;
  ex.set_input(t, Tensor(g.node(y).shape));
  ex.run();
  Tensor out = copy_value(ex, y, g.node(y).shape);
  ex.set_input(t, target_for(out, dy));
  ex.run();
  for (auto& [pn, gn] : ex.program().param_grads) if (pn == p) *dx = copy_value(ex, gn, x.shape());
  return out;
}

static bool same(const Tensor& a, std::initializer_list<float> v) {
  if (a.numel() != v.size()) return false;
  size_t i = 0;
  for (float e : v) if (std::fabs(a[i++] - e) > 1e-6f) return false;
  return true;
}

static void test_ties_and_values() {
  Tensor dx;
  Tensor x({2, 3}, {1, 3, 3, 2, 2, 2});
  Tensor y = run_values([](Graph& g, int p) { return g.reduce_max(p, {1}); }, x, Tensor({2}, {1, 10}), &dx);
  check(same(y, {3, 2}) && same(dx, {0, 1, 0, 10, 0, 0}), "reduce_max: the gradient of tied maxima goes to the first one");
  y = run_values([](Graph& g, int p) { return g.reduce_min(p, {1}); }, Tensor({2, 3}, {1, 0, 0, 2, 2, 2}), Tensor({2}, {1, 10}), &dx);
  check(same(y, {0, 2}) && same(dx, {0, 1, 0, 10, 0, 0}), "reduce_min: the gradient of tied minima goes to the first one");
  y = run_values([](Graph& g, int p) { return g.reduce_max(p); }, Tensor({2, 2}, {5, 5, 5, 5}), Tensor({1}, 2.0f), &dx);
  check(same(y, {5}) && same(dx, {2, 0, 0, 0}), "reduce_max over all axes: first element in row-major order gets the gradient");
  y = run_values([](Graph& g, int p) { return g.reduce_max(p, {0, 1}, true); }, Tensor({2, 3, 2}, {1, 1, 9, 2, 3, 3, 9, 1, 1, 1, 1, 1}), Tensor({1, 1, 2}, {1, 5}), &dx);
  check(same(y, {9, 3}) && same(dx, {0, 0, 1, 0, 0, 5, 0, 0, 0, 0, 0, 0}), "reduce_max over two axes: per-group first maximum in row-major order");
  y = run_values([](Graph& g, int p) { return g.reduce_argmax(p, {1}); }, x, Tensor({2}, {0, 0}), &dx);
  check(same(y, {1, 0}), "reduce_argmax picks the first of equal maxima");
  // exact special values
  y = run_values([](Graph& g, int p) { return g.hardswish(p); }, Tensor({5}, {-4, -3, 0, 3, 4}), Tensor({5}, {1, 1, 1, 1, 1}), &dx);
  check(same(y, {0, 0, 0, 3, 4}) && same(dx, {0, 0, 0.5f, 1, 1}), "hardswish gradient at its kinks follows the reference build (x <= -3: 0, -3 < x < 3: x/3 + 0.5, x >= 3: 1)");
  y = run_values([](Graph& g, int p) { return g.hardsigmoid(p); }, Tensor({4}, {-3, 0, 3, 4}), Tensor({4}, {6, 6, 6, 6}), &dx);
  check(same(y, {0, 0.5f, 1, 1}) && same(dx, {0, 1, 0, 0}), "hardsigmoid: gradient 1/6 strictly inside (-3, 3)");
  y = run_values([](Graph& g, int p) { return g.relu6(p); }, Tensor({4}, {0, 3, 6, 7}), Tensor({4}, {1, 1, 1, 1}), &dx);
  check(same(y, {0, 3, 6, 6}) && same(dx, {0, 1, 0, 0}), "relu6: no gradient at 0 and 6");
  y = run_values([](Graph& g, int p) { return g.clamp(p, -1, 2); }, Tensor({5}, {-2, -1, 0, 2, 3}), Tensor({5}, {1, 1, 1, 1, 1}), &dx);
  check(same(y, {-1, -1, 0, 2, 2}) && same(dx, {0, 0, 1, 0, 0}), "clamp: the bounds themselves get a zero gradient (reference build)");
  y = run_values([](Graph& g, int p) { return g.softplus(p, 1.0f, 20.0f); }, Tensor({3}, {19, 21, 100}), Tensor({3}, {1, 1, 1}), &dx);
  check(std::fabs(y[1] - 21) < 1e-6f && y[2] == 100.0f && dx[1] == 1.0f && dx[2] == 1.0f, "softplus is the identity above the threshold");
  y = run_values([](Graph& g, int p) { return g.pow_scalar(p, 3.0f); }, Tensor({3}, {-2, 0, 2}), Tensor({3}, {1, 1, 1}), &dx);
  check(same(y, {-8, 0, 8}) && same(dx, {12, 0, 12}), "pow_scalar with an integer exponent accepts negative bases");
  y = run_values([](Graph& g, int p) { return g.softmax(p); }, Tensor({2, 3}, {10000, 0, -10000, 1e4f, 1e4f, 0}), Tensor({2, 3}, {1, 2, 3, 4, 5, 6}), &dx);
  bool finite = true;
  for (size_t i = 0; i < y.numel(); ++i) finite = finite && std::isfinite(y[i]) && std::isfinite(dx[i]);
  check(finite && same(y, {1, 0, 0, 0.5f, 0.5f, 0}), "softmax with logits of 1e4 stays finite and exact");
  y = run_values([](Graph& g, int p) { return g.softmax(p); }, Tensor({3, 1}, {5, -1e4f, 3}), Tensor({3, 1}, {1, 2, 3}), &dx);
  check(same(y, {1, 1, 1}) && same(dx, {0, 0, 0}), "softmax over rows of length 1 is 1 with zero gradient");
  y = run_values([](Graph& g, int p) { return g.log_softmax(p); }, Tensor({1, 3}, {1e4f, 0, -1e4f}), Tensor({1, 3}, {1, 1, 1}), &dx);
  check(std::fabs(y[0]) < 1e-6f && std::fabs(y[1] + 1e4f) < 1.0f && std::isfinite(dx[0]) && std::isfinite(dx[2]), "log_softmax with huge logits stays finite");
  // roll / flip / cumsum exact values
  y = run_values([](Graph& g, int p) { return g.roll(p, -1, 0); }, Tensor({4}, {1, 2, 3, 4}), Tensor({4}, {1, 0, 0, 0}), &dx);
  check(same(y, {2, 3, 4, 1}) && same(dx, {0, 1, 0, 0}), "roll by -1");
  y = run_values([](Graph& g, int p) { return g.cumsum(p, 0, true); }, Tensor({4}, {1, 2, 3, 4}), Tensor({4}, {1, 0, 0, 0}), &dx);
  check(same(y, {10, 9, 7, 4}) && same(dx, {1, 1, 1, 1}), "reverse cumsum");
  // var: unbiased vs biased
  y = run_values([](Graph& g, int p) { return g.var(p, {0}, false, true); }, Tensor({4}, {1, 2, 3, 4}), Tensor({1}, 1.0f), &dx);
  check(std::fabs(y[0] - 5.0f / 3.0f) < 1e-6f, "var (unbiased) of 1..4 is 5/3");
  y = run_values([](Graph& g, int p) { return g.var(p, {0}, false, false); }, Tensor({4}, {1, 2, 3, 4}), Tensor({1}, 1.0f), &dx);
  check(std::fabs(y[0] - 1.25f) < 1e-6f, "var (biased) of 1..4 is 1.25");
}

// A frozen operand gets no gradient and no backward nodes are built for it.
static void test_frozen_pruning() {
  auto build = [](bool b_trainable, size_t* nodes, size_t* grads) {
    Graph g;
    const int a = g.param({2, 3, 4}, "a"), b = g.param({3, 1}, "b", b_trainable), c = g.param({1}, "c", b_trainable);
    const int y = g.bdiv(g.bmul(g.badd(a, b), b), g.badd(c, g.input({1}, "one")));
    const int loss = g.mse(y, g.input({2, 3, 4}, "t"));
    Program p = compile(g, loss);
    *nodes = p.graph.size();
    *grads = p.param_grads.size();
  };
  size_t n_all, g_all, n_frozen, g_frozen;
  build(true, &n_all, &g_all);
  build(false, &n_frozen, &g_frozen);
  char msg[160];
  std::snprintf(msg, sizeof msg, "frozen operands: %zu gradients / %zu graph nodes instead of %zu / %zu", g_frozen, n_frozen, g_all, n_all);
  check(g_all == 3 && g_frozen == 1 && n_frozen < n_all, msg);
  Graph g;
  const int a = g.input({3}, "a"), w = g.param({3}, "w", false);
  bool threw = false;
  const int loss = g.mse(g.bmul(a, w), g.input({3}, "t"));
  try { compile(g, loss); } catch (const std::exception&) { threw = true; }
  check(threw, "a loss that reaches only frozen parameters is rejected as before");
}

// ---- 4. readable errors -----------------------------------------------------------------------------------------------------
static void expect_error(const char* what, const std::function<void(Graph&)>& f, const char* needle) {
  Graph g;
  bool ok = false;
  std::string msg = "no exception";
  try { f(g); }
  catch (const std::runtime_error& e) { msg = e.what(); ok = msg.find(needle) != std::string::npos; }
  catch (const std::exception& e) { msg = std::string("wrong exception type: ") + e.what(); }
  char line[400];
  std::snprintf(line, sizeof line, "error: %s -> \"%s\"", what, msg.c_str());
  check(ok, line);
}

static void test_errors() {
  expect_error("badd [2,3] + [4]", [](Graph& g) { g.badd(g.input({2, 3}), g.input({4})); }, "cannot be broadcast");
  expect_error("6-d operand", [](Graph& g) { g.bmul(g.input({1, 1, 1, 1, 1, 2}), g.input({2})); }, "1 to 5 dimensions");
  expect_error("sub of different shapes", [](Graph& g) { g.sub(g.input({2, 3}), g.input({3})); }, "bsub");
  expect_error("div of different shapes", [](Graph& g) { g.div(g.input({2, 3}), g.input({3})); }, "bdiv");
  expect_error("unknown node id", [](Graph& g) { g.sigmoid(7); }, "does not exist");
  expect_error("zero-sized input", [](Graph& g) { g.exp(g.input({0, 3})); }, "zero-sized");
  expect_error("permute with the wrong length", [](Graph& g) { g.permute(g.input({2, 3, 4}), {0, 1}); }, "perm has 2 entries");
  expect_error("permute with a repeated axis", [](Graph& g) { g.permute(g.input({2, 3, 4}), {0, 1, 1}); }, "appears twice");
  expect_error("permute with an axis out of range", [](Graph& g) { g.permute(g.input({2, 3}), {0, 2}); }, "out of range");
  expect_error("concat without inputs", [](Graph& g) { g.concat({}, 0); }, "at least one");
  expect_error("concat with mismatching shapes", [](Graph& g) { g.concat({g.input({2, 3}), g.input({3, 3})}, 1); }, "differ outside the concatenation axis");
  expect_error("slice out of range", [](Graph& g) { g.slice(g.input({2, 3}), 1, 2, 2); }, "does not fit axis 1");
  expect_error("slice of length 0", [](Graph& g) { g.slice(g.input({2, 3}), 0, 0, 0); }, "does not fit");
  expect_error("slice on a bad axis", [](Graph& g) { g.slice(g.input({2, 3}), 2, 0, 1); }, "axis 2 is out of range");
  expect_error("split that does not add up", [](Graph& g) { g.split(g.input({2, 5}), 1, {2, 2}); }, "must add up to 5");
  expect_error("pad with negative amounts", [](Graph& g) { g.pad_const(g.input({3}), {{-1, 0}}); }, "negative padding");
  expect_error("pad with the wrong number of axes", [](Graph& g) { g.pad_const(g.input({3, 3}), {{1, 1}}); }, "one (low, high) pair per axis");
  expect_error("reduce over a missing axis", [](Graph& g) { g.reduce_sum(g.input({2, 3}), {2}); }, "axis 2 is out of range");
  expect_error("reduce with a repeated axis", [](Graph& g) { g.reduce_mean(g.input({2, 3}), {1, -1}); }, "listed twice");
  expect_error("expand to a smaller shape", [](Graph& g) { g.expand(g.input({2, 3}), {3}); }, "cannot expand");
  expect_error("expand [2] to [3]", [](Graph& g) { g.expand(g.input({2}), {3}); }, "cannot expand");
  expect_error("clamp with lo > hi", [](Graph& g) { g.clamp(g.input({2}), 1.0f, 0.0f); }, "must not exceed");
  expect_error("softplus with beta <= 0", [](Graph& g) { g.softplus(g.input({2}), 0.0f); }, "beta must be positive");
  expect_error("roll on a bad axis", [](Graph& g) { g.roll(g.input({4}), 1, 1); }, "axis 1 is out of range");
  expect_error("unbiased var of one element", [](Graph& g) { g.var(g.input({1, 3}), {0}, false, true); }, "at least 2 elements");
  expect_error("softmax of a 6-d tensor", [](Graph& g) { g.softmax(g.input({1, 1, 1, 1, 1, 2})); }, "1 to 5 dimensions");
}

// ---- 5. random shapes against the naive reference --------------------------------------------------------------------------------
static Tensor forward_only(const RandCase& c) {
  Graph g;
  std::vector<int> ids;
  for (const Tensor& t : c.inputs) ids.push_back(g.input(t.shape()));
  const int y = c.build(g, ids);
  Executor ex(compile(g, y, {y}, 16, false));
  for (size_t i = 0; i < ids.size(); ++i) ex.set_input(ids[i], c.inputs[i]);
  ex.run();
  return copy_value(ex, y, g.node(y).shape);
}

static void test_random_shapes() {
  const auto cases = random_cases(2024, 400);
  int bad = 0, fd = 0;
  double worst = 0.0;
  for (const RandCase& c : cases) {
    const Tensor got = forward_only(c), want = c.oracle();
    const double e = max_rel_err(got, want);
    worst = std::max(worst, e);
    if (!(e <= 1e-5)) { ++bad; check(false, "random " + c.name + ": forward differs from the naive reference by " + std::to_string(e)); }
  }
  char msg[200];
  std::snprintf(msg, sizeof msg, "%zu random-shape cases (rank 1-5, broadcast/reduce/permute/slice/pad/concat/flip/roll/cumsum/expand/softmax) match the naive reference, worst %.1e", cases.size(), worst);
  check(bad == 0, msg);
  // gradients of the same cases by finite differences (only the ones that are smooth at the sample point)
  const int before = g_failures;
  for (size_t i = 0; i < cases.size(); ++i) {
    const RandCase& c = cases[i];
    if (!c.fd_ok || i % 4 != 0) continue;
    std::vector<std::pair<std::vector<int64_t>, Gen>> ins;
    std::vector<Tensor> fixed = c.inputs;
    Graph g;
    std::vector<int> ids;
    for (size_t k = 0; k < fixed.size(); ++k) ids.push_back(g.param(fixed[k].shape(), "in" + std::to_string(k), c.trainable[k] != 0));
    bool any = false;
    size_t biggest = 0;
    for (char t : c.trainable) any = any || t;
    for (const Tensor& t : fixed) biggest = std::max(biggest, t.numel());
    if (!any || biggest > 150) continue;  // finite differences cost two runs per element
    const int y = c.build(g, ids);
    const int t = g.input(g.node(y).shape, "t");
    const int loss = g.mse(y, t);
    Executor ex(compile(g, loss));
    for (size_t k = 0; k < fixed.size(); ++k) ex.param(ids[k]) = fixed[k];
    ex.set_input(t, Tensor::randn(g.node(y).shape, 9, 0.7f));
    ex.run();
    double w = 0.0;
    for (auto& [pn, gn] : ex.program().param_grads) {
      const Tensor analytic = copy_value(ex, gn, g.node(pn).shape), orig = ex.param(pn);
      Tensor x = orig;
      for (size_t k = 0; k < x.numel(); ++k) {
        x[k] = orig[k] + 1e-2f; ex.param(pn) = x; ex.run(); const double fp = ex.loss();
        x[k] = orig[k] - 1e-2f; ex.param(pn) = x; ex.run(); const double fm = ex.loss();
        x[k] = orig[k];
        const double num = (fp - fm) / 2e-2;
        w = std::max(w, std::fabs(num - analytic[k]) / std::max(1.0, std::fabs(num) + std::fabs(analytic[k])));
      }
      ex.param(pn) = orig;
    }
    ++fd;
    if (!(w < 2e-2)) check(false, "random " + c.name + ": gradient by finite differences, err " + std::to_string(w));
  }
  std::snprintf(msg, sizeof msg, "%d random-shape gradchecks (autodiff vs finite differences)", fd);
  check(g_failures == before && fd > 40, msg);
}

// ---- 6. builder fuzz: random calls with random arguments must give std::runtime_error or a valid, runnable graph ---------------------------------
static void test_builder_fuzz() {
  Rng r(77);
  int built = 0, rejected = 0, wrong_type = 0;
  for (int round = 0; round < 60; ++round) {
    Graph g;
    std::vector<int> pool;
    for (int i = 0; i < 3; ++i) pool.push_back(g.input(rand_shape(r, r.range(1, 5), 5, 120)));
    for (int step = 0; step < 40; ++step) {
      auto pick = [&]() { return r.coin(5) ? r.range(-2, static_cast<int>(g.size()) + 2) : pool[static_cast<size_t>(r.range(0, static_cast<int>(pool.size()) - 1))]; };
      auto axis = [&]() { return r.range(-6, 6); };
      auto axes = [&]() { std::vector<int> v; for (int k = r.range(0, 3); k > 0; --k) v.push_back(axis()); return v; };
      int id = -1;
      try {
        switch (r.range(0, 17)) {
          case 0: id = g.badd(pick(), pick()); break;
          case 1: id = g.bmul(pick(), pick()); break;
          case 2: id = g.bdiv(pick(), pick()); break;
          case 3: { std::vector<int> p; for (int k = r.range(0, 5); k > 0; --k) p.push_back(axis()); id = g.permute(pick(), p); break; }
          case 4: { std::vector<int> in; for (int k = r.range(0, 3); k > 0; --k) in.push_back(pick()); id = g.concat(in, axis()); break; }
          case 5: id = g.slice(pick(), axis(), r.range(-3, 6), r.range(-1, 6)); break;
          case 6: { std::vector<std::pair<int64_t, int64_t>> p; for (int k = r.range(0, 5); k > 0; --k) p.emplace_back(r.range(-1, 2), r.range(-1, 2)); id = g.pad_const(pick(), p, 1.5f); break; }
          case 7: id = g.reduce_sum(pick(), axes(), r.coin()); break;
          case 8: id = g.reduce_max(pick(), axes(), r.coin()); break;
          case 9: id = g.reduce_mean(pick(), axes(), r.coin()); break;
          case 10: id = g.softmax(pick()); break;
          case 11: id = g.cumsum(pick(), axis(), r.coin()); break;
          case 12: id = g.flip(pick(), axis()); break;
          case 13: id = g.roll(pick(), r.range(-20, 20), axis()); break;
          case 14: id = g.expand(pick(), rand_shape(r, r.range(1, 6), 4, 200)); break;
          case 15: id = g.sub(pick(), pick()); break;
          case 16: id = g.var(pick(), axes(), r.coin(), r.coin()); break;
          default: id = g.mish(pick()); break;
        }
      } catch (const std::runtime_error&) { ++rejected; continue; }
      catch (const std::exception&) { ++wrong_type; continue; }
      if (numel_of(g.node(id).shape) <= 4000) { pool.push_back(id); ++built; }
    }
    Executor ex(compile(g, static_cast<int>(g.size()) - 1, {}, 16, false));
    for (int i = 0; i < 3; ++i) ex.set_input(i, Tensor::randn(g.node(i).shape, 5 + i));
    ex.run();  // under -fsanitize=address,undefined this also proves the kernels stay in bounds
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "builder fuzz: %d valid nodes built and run, %d bad calls rejected with std::runtime_error, %d with another exception type", built, rejected, wrong_type);
  check(wrong_type == 0 && built > 500 && rejected > 100, msg);
}

// ---- 7. a small network built from the new pieces learns ------------------------------------------------------------------------
static void test_training() {
  SeNet net;
  Executor ex(compile(net.g, net.loss));
  for (size_t i = 0; i < net.g.size(); ++i)
    if (net.g.node(static_cast<int>(i)).op == Op::Param) ex.param(static_cast<int>(i)) = net.init(static_cast<int>(i));
  ex.set_input(net.x, net.xs);
  ex.set_input(net.y, net.ys);
  auto opt = make_sgd(ex.program(), {0.05f, 0.9f, 0.0f});
  const float first = train_step(ex, *opt);
  float last = first;
  for (int i = 0; i < 250; ++i) last = train_step(ex, *opt);
  char msg[160];
  std::snprintf(msg, sizeof msg, "training a conv + hardswish + squeeze-excitation + max-pool net: loss %.3f -> %.4f", first, last);
  check(last < 0.3f * first && std::isfinite(last), msg);
}

int main() {
  try {
    const Golden gd = load_golden();
    test_goldens(gd);
  } catch (const std::exception& e) {
    check(false, std::string("goldens: ") + e.what());
  }
  test_gradchecks();
  test_ties_and_values();
  test_frozen_pruning();
  test_errors();
  test_random_shapes();
  test_builder_fuzz();
  test_training();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
