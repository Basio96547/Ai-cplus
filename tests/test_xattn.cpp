// Cross-attention op (xattn family, core/xattn.h) on the CPU reference executor: forward and backward.
//   * PyTorch goldens (scaled_dot_product_attention, float64 + autograd, tests/data/xattn): output and dq / dk / dv for
//     cross-attention (Tq != Tk), bidirectional and causal self-attention, key padding, odd head sizes, custom scale
//   * finite-difference gradchecks through the whole stack (graph -> autodiff -> executor)
//   * frozen operands get no gradient node, rows without a key give zeros (never NaN), hostile lens values, error messages
//   * real-size timing: a Whisper decode step (Tq = 1) against 1500 encoder frames and the 1500 x 1500 encoder attention
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>

#include "compiler/memory_planner.h"
#include "core/xattn.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/xattn_fixture.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}
static int count_op(const Graph& g, Op op) {
  int n = 0;
  for (const Node& nd : g.nodes()) n += nd.op == op;
  return n;
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void load_case(Executor& ex, const xfx::Built& b, const xfx::Case& c, const xfx::Golden& gold) {
  ex.param(b.q) = gold.tensor(c, "q");
  ex.param(b.k) = gold.tensor(c, "k");
  ex.param(b.v) = gold.tensor(c, "v");
  if (b.lens >= 0) ex.set_input(b.lens, gold.tensor(c, "lens"));
  ex.set_input(b.t, gold.tensor(c, "t"));
}

// ---- 1. PyTorch goldens ---------------------------------------------------------------------------------------------
static void test_goldens(const xfx::Golden& gold) {
  double worst_y = 0, worst_g = 0;
  std::string name_y, name_g;
  for (const xfx::Case& c : gold.cases) {
    xfx::Built b = xfx::build(c);
    Executor ex(compile(b.g, b.loss, {b.y}));
    load_case(ex, b, c, gold);
    ex.run();
    const Tensor ry = gold.tensor(c, "y");
    const double ey = xfx::scaled_err(ex.value(b.y), ry.data(), ry.numel());
    double eg = 0;
    for (auto& [pn, gn] : ex.program().param_grads) {
      const std::string key = std::string("d") + b.g.node(pn).name;
      const Tensor ref = gold.tensor(c, key);
      eg = std::max(eg, xfx::scaled_err(ex.value(gn), ref.data(), ref.numel()));
    }
    if (ey > worst_y) { worst_y = ey; name_y = c.name; }
    if (eg > worst_g) { worst_g = eg; name_g = c.name; }
    char buf[200];
    std::snprintf(buf, sizeof buf, "golden %-36s y %.1e  dq/dk/dv %.1e", c.name.c_str(), ey, eg);
    check(ey < 2e-5 && eg < 2e-5 && ex.program().param_grads.size() == 3, buf);
  }
  std::printf("     %zu cases vs PyTorch float64: worst forward %.2e (%s), worst gradient %.2e (%s)\n", gold.cases.size(), worst_y, name_y.c_str(), worst_g, name_g.c_str());
}

// ---- 2. frozen operands ---------------------------------------------------------------------------------------------
static void test_frozen(const xfx::Golden& gold) {
  const xfx::Case* c = nullptr;
  for (const auto& k : gold.cases) if (k.name == "self_causal_lens_B2_T9") c = &k;
  if (!c) { check(false, "frozen: golden missing"); return; }
  for (int mask = 0; mask < 8; ++mask) {  // bit 0: q trainable, bit 1: k, bit 2: v
    const bool qt = mask & 1, kt = mask & 2, vt = mask & 4;
    xfx::Built b = xfx::build(*c, qt, kt, vt);
    if (mask == 0) {  // nothing trainable: the compiler must refuse instead of emitting an empty backward
      bool threw = false;
      try { compile(b.g, b.loss, {b.y}); } catch (const std::exception&) { threw = true; }
      check(threw, "no trainable operand: compile() throws");
      continue;
    }
    Program p = compile(b.g, b.loss, {b.y});
    const int gq = count_op(p.graph, Op::XAttnGradQ), gk = count_op(p.graph, Op::XAttnGradK), gv = count_op(p.graph, Op::XAttnGradV);
    const int lse = count_op(p.graph, Op::XAttnLse), rd = count_op(p.graph, Op::XAttnRowDot);
    const size_t ngrad = p.param_grads.size();
    Executor ex(std::move(p));
    load_case(ex, b, *c, gold);
    ex.run();
    double e = 0;
    for (auto& [pn, gn] : ex.program().param_grads) {
      const Tensor ref = gold.tensor(*c, std::string("d") + b.g.node(pn).name);
      e = std::max(e, xfx::scaled_err(ex.value(gn), ref.data(), ref.numel()));
    }
    const bool need_lse = qt || kt || vt, need_rd = qt || kt;
    char buf[200];
    std::snprintf(buf, sizeof buf, "trainable q%d k%d v%d: GradQ %d GradK %d GradV %d, Lse %d RowDot %d, err %.1e", qt, kt, vt, gq, gk, gv, lse, rd, e);
    check(gq == qt && gk == kt && gv == vt && lse == need_lse && rd == need_rd && ngrad == static_cast<size_t>(qt + kt + vt) && e < 2e-5, buf);
  }
}

// ---- 3. finite differences ------------------------------------------------------------------------------------------
static void test_gradcheck() {
  struct Cfg { int B, Tq, Tk, H, D; bool causal, lens; float scale; };
  const Cfg cfgs[] = {{1, 3, 5, 2, 4, false, false, 0}, {2, 4, 6, 2, 3, false, true, 0}, {2, 5, 5, 2, 4, true, false, 0}, {2, 6, 6, 1, 4, true, true, 0.4f}, {1, 1, 9, 3, 4, false, false, 0}};
  std::mt19937 rng(7);
  int n = 0;
  for (const Cfg& c : cfgs) {
    xfx::Built b = xfx::build(c.B, c.Tq, c.Tk, c.H, c.D, c.causal, c.lens, c.scale);
    Executor ex(compile(b.g, b.loss, {b.y}));
    std::map<int, Tensor> init;
    for (int pn : {b.q, b.k, b.v}) init[pn] = xfx::random_tensor(b.g.node(pn).shape, rng, 0.8f);
    if (b.lens >= 0) { Tensor l({c.B}); for (int i = 0; i < c.B; ++i) l[static_cast<size_t>(i)] = static_cast<float>(c.Tk - i * 2); ex.set_input(b.lens, l); }
    ex.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, rng, 0.5f));
    for (auto& [pn, t] : init) ex.param(pn) = t;
    ex.run();
    for (auto& [pn, gn] : ex.program().param_grads) {
      Tensor an(b.g.node(pn).shape);
      std::copy(ex.value(gn), ex.value(gn) + an.numel(), an.data());
      const Tensor orig = init.at(pn);
      char name[96];
      std::snprintf(name, sizeof name, "B%d Tq%d Tk%d H%d D%d%s%s d%s", c.B, c.Tq, c.Tk, c.H, c.D, c.causal ? " causal" : "", c.lens ? " lens" : "", b.g.node(pn).name.c_str());
      gradcheck(name, orig, [&](const Tensor& t) { ex.param(pn) = t; ex.run(); return static_cast<double>(ex.loss()); }, an, 1e-2, 2e-2);
      ex.param(pn) = orig;
      ++n;
    }
  }
  std::printf("     %d gradient tensors checked by central differences\n", n);
}

// ---- 4. rows without a key, hostile lens, determinism ---------------------------------------------------------------------
static void test_edge_cases() {
  std::mt19937 rng(11);
  {  // lens = NaN / negative / +inf / 1e30 / 0 / tiny: every row of a sequence without keys is exactly zero, nothing is NaN
    const float lens_v[] = {NAN, -5.0f, INFINITY, 1e30f, 0.0f, 0.4f};
    xfx::Built b = xfx::build(6, 3, 4, 2, 4, false, true, 0);
    Executor ex(compile(b.g, b.loss, {b.y}));
    for (int pn : {b.q, b.k, b.v}) ex.param(pn) = xfx::random_tensor(b.g.node(pn).shape, rng);
    ex.set_input(b.lens, Tensor({6}, std::vector<float>(lens_v, lens_v + 6)));
    ex.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, rng));
    ex.run();
    const float* y = ex.value(b.y);
    bool finite = true;
    for (int64_t i = 0; i < numel_of(b.g.node(b.y).shape); ++i) finite = finite && std::isfinite(y[i]);
    auto zero_seq = [&](int bi) { bool z = true; for (int i = 0; i < 3 * 8; ++i) z = z && y[bi * 24 + i] == 0.0f; return z; };
    check(finite && zero_seq(0) && zero_seq(1) && zero_seq(4) && zero_seq(5) && !zero_seq(2) && !zero_seq(3), "lens NaN / negative / 0 / 0.4 give zeros, +inf and 1e30 see every key, nothing is NaN");
    bool grads_finite = true;
    for (auto& [pn, gn] : ex.program().param_grads)
      for (int64_t i = 0; i < numel_of(b.g.node(pn).shape); ++i) grads_finite = grads_finite && std::isfinite(ex.value(gn)[i]);
    // keys of a sequence without keys receive exactly zero gradient
    const float* dk = nullptr;
    for (auto& [pn, gn] : ex.program().param_grads) if (pn == b.k) dk = ex.value(gn);
    bool dk_zero = dk != nullptr;
    for (int bi : {0, 1, 4, 5}) for (int i = 0; dk && i < 4 * 8; ++i) dk_zero = dk_zero && dk[bi * 32 + i] == 0.0f;
    check(grads_finite && dk_zero, "gradients are finite and keys beyond the padding get exact zeros");
  }
  {  // bit-for-bit determinism (the CPU kernels may use threads: each output has one fixed summation order)
    xfx::Built b = xfx::build(2, 40, 300, 4, 16, false, true, 0);
    Executor ex(compile(b.g, b.loss, {b.y}));
    for (int pn : {b.q, b.k, b.v}) ex.param(pn) = xfx::random_tensor(b.g.node(pn).shape, rng);
    ex.set_input(b.lens, Tensor({2}, std::vector<float>{300.0f, 123.0f}));
    ex.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, rng));
    ex.run();
    std::vector<std::vector<float>> first;
    for (int id : {b.y}) first.emplace_back(ex.value(id), ex.value(id) + numel_of(b.g.node(id).shape));
    for (auto& pg : ex.program().param_grads) first.emplace_back(ex.value(pg.second), ex.value(pg.second) + numel_of(b.g.node(pg.first).shape));
    ex.run();
    bool same = ex.program().param_grads.size() + 1 == first.size();
    same = same && std::equal(first[0].begin(), first[0].end(), ex.value(b.y));
    for (size_t i = 0; i < ex.program().param_grads.size(); ++i) same = same && std::equal(first[i + 1].begin(), first[i + 1].end(), ex.value(ex.program().param_grads[i].second));
    check(same, "two runs are bit-identical (y, dq, dk, dv)");
  }
}

// ---- 5. builder errors ----------------------------------------------------------------------------------------------
static void test_errors() {
  auto throws = [&](const char* what, const std::function<void()>& fn, const char* needle) {
    try { fn(); check(false, std::string(what) + ": no exception"); }
    catch (const std::exception& e) { check(std::string(e.what()).find(needle) != std::string::npos, std::string(what) + ": \"" + e.what() + "\""); }
  };
  throws("causal with Tq != Tk", [] { Graph g; const int q = g.input({4, 8}), k = g.input({6, 8}); g.xattn(q, k, k, -1, 1, 4, 6, 2, 4, true); }, "causal");
  throws("q has the wrong shape", [] { Graph g; const int q = g.input({5, 8}), k = g.input({6, 8}); g.xattn(q, k, k, -1, 1, 4, 6, 2, 4); }, "q must be");
  throws("v has the wrong shape", [] { Graph g; const int q = g.input({4, 8}), k = g.input({6, 8}), v = g.input({5, 8}); g.xattn(q, k, v, -1, 1, 4, 6, 2, 4); }, "v must be");
  throws("lens has the wrong shape", [] { Graph g; const int q = g.input({8, 8}), k = g.input({12, 8}), l = g.input({3}); g.xattn(q, k, k, l, 2, 4, 6, 2, 4); }, "lens must be");
  throws("zero head size", [] { Graph g; const int q = g.input({4, 8}); g.xattn(q, q, q, -1, 1, 4, 4, 2, 0); }, "positive");
  throws("bad node id", [] { Graph g; const int q = g.input({4, 8}); g.xattn(q, 77, q, -1, 1, 4, 4, 2, 4); }, "not a node");
  throws("non-finite scale", [] { Graph g; const int q = g.input({4, 8}); g.xattn(q, q, q, -1, 1, 4, 4, 2, 4, false, INFINITY); }, "scale");
}

// ---- 6. real sizes --------------------------------------------------------------------------------------------------
static void test_real_size() {
  std::mt19937 rng(3);
  struct Row { const char* what; int B, Tq, Tk, H, D; bool causal; };
  const Row rows[] = {{"whisper-tiny decode step: 1 query over 1500 frames, 6 heads x 64", 1, 1, 1500, 6, 64, false},
                      {"whisper-small decode step: 1 query over 1500 frames, 12 heads x 64", 1, 1, 1500, 12, 64, false},
                      {"whisper decoder prompt: 4 queries over 1500 frames", 1, 4, 1500, 6, 64, false},
                      {"whisper-tiny encoder layer: 1500 x 1500, 6 heads x 64", 1, 1500, 1500, 6, 64, false},
                      {"whisper decoder self-attention, 448 tokens, causal", 1, 448, 448, 6, 64, true}};
  for (const Row& r : rows) {
    xfx::Built b = xfx::build(r.B, r.Tq, r.Tk, r.H, r.D, r.causal, false, 0);
    Executor ex(compile(b.g, b.loss, {b.y}, 16, false));
    for (int pn : {b.q, b.k, b.v}) ex.param(pn) = xfx::random_tensor(b.g.node(pn).shape, rng);
    ex.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, rng));
    const int reps = r.Tq < 16 ? 20 : 1;
    ex.run();  // warm-up
    const double t0 = now_ms();
    for (int i = 0; i < reps; ++i) ex.run();
    const double ms = (now_ms() - t0) / reps;
    const float* y = ex.value(b.y);
    bool finite = true;
    for (int64_t i = 0; i < numel_of(b.g.node(b.y).shape); ++i) finite = finite && std::isfinite(y[i]);
    char buf[220];
    std::snprintf(buf, sizeof buf, "real size (CPU, includes the Mse of the harness) %-70s %.2f ms", r.what, ms);
    check(finite, buf);
  }
}

int main() {
  try {
    const xfx::Golden gold = xfx::load();
    test_goldens(gold);
    test_frozen(gold);
  } catch (const std::exception& e) {
    check(false, std::string("golden fixtures: ") + e.what());
  }
  test_gradcheck();
  test_edge_cases();
  test_errors();
  test_real_size();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
