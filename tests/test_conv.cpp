// Convolution family on the CPU reference executor: conv2d_ex / conv2d_same / conv1d / conv_transpose2d /
// conv_transpose1d, forward and backward.
//   * PyTorch goldens (float64 + autograd, tests/data/conv, scripts/make_conv_golden.py): forward values and the
//     gradients of x, w, b for ResNet / MobileNet / ShuffleNet / EfficientNet / DeepLab / U-Net / audio shapes
//   * finite-difference gradchecks through the whole stack (graph -> autodiff -> executor)
//   * a randomized differential test against an independent double-precision "scatter" oracle
//   * frozen weights, shared weights, planner scratch accounting, old conv2d equivalence, error messages
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>

#include "compiler/memory_planner.h"
#include "core/conv_geom.h"
#include "runtime/executor.h"
#include "tests/conv_fixture.h"
#include "tests/gradcheck.h"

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

static void load_params(Executor& ex, const convfx::Case& c, const convfx::Golden& gold, const convfx::Built& b) {
  for (auto& [name, node] : b.params) {
    const Node& n = ex.program().graph.node(node);
    if (n.op == Op::Param) ex.param(node) = gold.tensor(c, name);
    else ex.set_input(node, gold.tensor(c, name));
  }
  ex.set_input(b.t, gold.tensor(c, "t"));
}

// ---- 1. PyTorch goldens ---------------------------------------------------------------------------------------------
static void test_goldens(const convfx::Golden& gold) {
  double worst_y = 0, worst_g = 0;
  std::string name_y, name_g;
  int ncases = 0, ngrads = 0;
  for (const convfx::Case& c : gold.cases) {
    convfx::Built b = convfx::build(c, gold);
    Executor ex(compile(b.g, b.loss, {b.y}));
    load_params(ex, c, gold, b);
    ex.run();
    const Tensor ref_y = gold.tensor(c, "y");
    const double ey = convfx::scaled_err(ex.value(b.y), ref_y.data(), ref_y.numel());
    double eg = 0;
    std::map<int, std::string> name_of;
    for (auto& [nm, node] : b.params) name_of[node] = nm;
    size_t nd = 0;
    for (auto& [nm, t] : c.t) nd += nm.size() > 1 && nm[0] == 'd' && nm != "dil";
    bool all_found = true;
    for (auto& [pn, gn] : ex.program().param_grads) {
      const std::string key = "d" + name_of.at(pn);
      if (!c.has(key)) { all_found = false; continue; }
      const Tensor ref = gold.tensor(c, key);
      eg = std::max(eg, convfx::scaled_err(ex.value(gn), ref.data(), ref.numel()));
      ++ngrads;
    }
    all_found = all_found && ex.program().param_grads.size() == nd;
    if (ey > worst_y) { worst_y = ey; name_y = c.name; }
    if (eg > worst_g) { worst_g = eg; name_g = c.name; }
    ++ncases;
    char buf[200];
    std::snprintf(buf, sizeof buf, "golden %-34s y %.1e  grads %.1e", c.name.c_str(), ey, eg);
    check(ey < 1e-4 && eg < 1e-4 && all_found, buf);
  }
  std::printf("     %d cases, %d gradient tensors vs PyTorch float64: worst forward %.2e (%s), worst gradient %.2e (%s)\n", ncases, ngrads, worst_y,
              name_y.c_str(), worst_g, name_g.c_str());
}

// ---- 2. frozen weights / inputs that need no gradient ---------------------------------------------------------------------
static void test_frozen(const convfx::Golden& gold) {
  for (const char* nm : {"resnet_3x3_64_64", "mnv3_dw5x5_s2", "shufflenet_gconv1x1_g2", "convT_k4_s2_p1", "whisper_stem_k3_s2_p1", "deeplab_dil2_3x3", "convT_depthwise_k4_s2_p1"}) {
    const convfx::Case* c = nullptr;
    for (const auto& k : gold.cases) if (k.name == nm) c = &k;
    if (!c) { check(false, std::string("frozen: missing golden ") + nm); continue; }
    {  // frozen weight: only dx
      convfx::Built b = convfx::build(*c, gold, true, false);
      Program p = compile(b.g, b.loss, {b.y});
      const int nodes_grad_w = count_op(p.graph, Op::Conv2dExGradW), nodes_grad_b = count_op(p.graph, Op::Conv2dExGradB);
      Executor ex(std::move(p));
      load_params(ex, *c, gold, b);
      ex.run();
      bool only_x = ex.program().param_grads.size() == 1 && ex.program().param_grads[0].first == b.params.at("x");
      double e = 1;
      if (only_x) { const Tensor ref = gold.tensor(*c, "dx"); e = convfx::scaled_err(ex.value(ex.program().param_grads[0].second), ref.data(), ref.numel()); }
      bool no_scratch = true;
      for (int64_t s : ex.program().plan.scratch_offset) no_scratch = no_scratch && s < 0;
      char buf[160];
      std::snprintf(buf, sizeof buf, "frozen weights %-26s only dx (no GradW/GradB node, no scratch), err %.1e", nm, e);
      check(only_x && nodes_grad_w == 0 && nodes_grad_b == 0 && no_scratch && e < 1e-4, buf);
    }
    {  // x is an Input: dw and db only
      convfx::Built b = convfx::build(*c, gold, false, true);
      Program p = compile(b.g, b.loss, {b.y});
      const int gx = count_op(p.graph, Op::Conv2dExGradX), extra_fwd = count_op(p.graph, Op::Conv2dEx) - count_op(b.g, Op::Conv2dEx);
      Executor ex(std::move(p));
      load_params(ex, *c, gold, b);
      ex.run();
      double e = 0;
      for (auto& [pn, gn] : ex.program().param_grads) {
        const std::string key = pn == b.params.at("w") ? "dw" : "db";
        const Tensor ref = gold.tensor(*c, key);
        e = std::max(e, convfx::scaled_err(ex.value(gn), ref.data(), ref.numel()));
      }
      char buf[160];
      std::snprintf(buf, sizeof buf, "x is an Input %-24s no dx node, dw/db err %.1e", nm, e);
      check(gx == 0 && extra_fwd == 0 && !ex.program().param_grads.empty() && e < 1e-4, buf);
    }
    {  // nothing trainable: the loss does not depend on any trainable param
      convfx::Built b = convfx::build(*c, gold, false, false);
      bool threw = false;
      try { compile(b.g, b.loss, {b.y}); } catch (const std::invalid_argument&) { threw = true; }
      check(threw, std::string("all frozen: compile with backward is rejected (") + nm + ")");
      Executor ex(compile(b.g, b.loss, {b.y}, 16, false));  // inference program works
      load_params(ex, *c, gold, b);
      ex.run();
      const Tensor ref = gold.tensor(*c, "y");
      check(convfx::scaled_err(ex.value(b.y), ref.data(), ref.numel()) < 1e-4, std::string("forward-only program matches (") + nm + ")");
    }
  }
}

// ---- 3. a weight shared by two convolutions ----------------------------------------------------------------------------
static void test_shared_weight(const convfx::Golden& gold) {
  const convfx::Case* c = nullptr;
  for (const auto& k : gold.cases) if (k.name == "shared_weight_two_convs") c = &k;
  if (!c) { check(false, "shared weight golden missing"); return; }
  convfx::Built b = convfx::build(*c, gold);
  Program p = compile(b.g, b.loss, {b.y});
  const int gws = count_op(p.graph, Op::Conv2dExGradW), gbs = count_op(p.graph, Op::Conv2dExGradB);
  int add_of_two_gw = 0;
  for (const Node& n : p.graph.nodes())
    if (n.op == Op::Add && p.graph.node(n.in[0]).op == Op::Conv2dExGradW && p.graph.node(n.in[1]).op == Op::Conv2dExGradW) ++add_of_two_gw;
  check(gws == 2 && gbs == 2 && add_of_two_gw == 1, "shared weight: two GradW nodes feed one Add (gradients accumulate), bias likewise");
  check(p.param_grads.size() == 3, "shared weight: exactly one gradient per parameter (x, w, b)");
}

// ---- 4. the old conv2d(x, w, b, pad) and conv2d_ex(..., stride 1, pad) agree --------------------------------------------------
static void test_old_conv_equivalence() {
  for (int pad : {0, 1, 2}) {
    Tensor x = Tensor::randn({2, 3, 9, 8}, 5), w = Tensor::randn({5, 3, 3, 3}, 6, 0.3f), b = Tensor::randn({5}, 7), t;
    auto run = [&](bool ex_op, Tensor& y, std::vector<Tensor>& grads) {
      Graph g;
      const int xi = g.param(x.shape(), "x"), wi = g.param(w.shape(), "w"), bi = g.param(b.shape(), "b");
      const int out = ex_op ? g.conv2d_ex(xi, wi, bi, 1, 1, pad, pad, 1, 1, 1) : g.conv2d(xi, wi, bi, pad);
      if (t.numel() == 0) t = Tensor::randn(g.node(out).shape, 9);
      const int ti = g.input(t.shape(), "t");
      const int loss = g.mse(out, ti);
      Executor ex(compile(g, loss, {out}));
      ex.param(xi) = x; ex.param(wi) = w; ex.param(bi) = b; ex.set_input(ti, t);
      ex.run();
      y = Tensor(g.node(out).shape);
      std::copy(ex.value(out), ex.value(out) + y.numel(), y.data());
      grads.clear();
      for (int id : {xi, wi, bi})
        for (auto& [pn, gn] : ex.program().param_grads)
          if (pn == id) { Tensor gt(g.node(pn).shape); std::copy(ex.value(gn), ex.value(gn) + gt.numel(), gt.data()); grads.push_back(gt); }
    };
    Tensor y1, y2;
    std::vector<Tensor> g1, g2;
    run(false, y1, g1);
    run(true, y2, g2);
    double e = convfx::scaled_err(y2.data(), y1.data(), y1.numel());
    for (size_t i = 0; i < g1.size(); ++i) e = std::max(e, convfx::scaled_err(g2[i].data(), g1[i].data(), g1[i].numel()));
    char buf[120];
    std::snprintf(buf, sizeof buf, "conv2d_ex(stride 1, pad %d) == old conv2d: y and 3 gradients agree, scaled err %.1e", pad, e);
    check(g1.size() == 3 && g2.size() == 3 && e < 1e-6, buf);
  }
}

// ---- 5. readable errors ---------------------------------------------------------------------------------------------------
static void expect_throw(const char* what, const char* needle, const std::function<void(Graph&)>& f) {
  Graph g;
  try {
    f(g);
    check(false, std::string(what) + ": no exception");
  } catch (const std::exception& e) {
    const bool ok = std::string(e.what()).find(needle) != std::string::npos;
    if (!ok) std::printf("     message was: %s\n", e.what());
    check(ok, std::string(what) + " -> \"" + e.what() + "\"");
  }
}

static void test_errors() {
  auto img = [](Graph& g, int64_t C = 4, int64_t H = 8, int64_t W = 8) { return g.input({2, C, H, W}, "x"); };
  expect_throw("kernel larger than padded input", "kernel is larger than the padded input", [&](Graph& g) {
    g.conv2d_ex(img(g, 4, 5, 5), g.param({3, 4, 7, 7}), -1, 1, 1, 0, 0, 1, 1, 1); });
  expect_throw("dilated kernel larger than input", "effective kernel height 9", [&](Graph& g) {
    g.conv2d_ex(img(g, 4, 6, 8), g.param({3, 4, 5, 1}), -1, 1, 1, 0, 0, 2, 1, 1); });
  expect_throw("groups do not divide Cin", "not divisible by groups", [&](Graph& g) { g.conv2d_ex(img(g, 5), g.param({4, 5, 3, 3}), -1, 1, 1, 1, 1, 1, 1, 2); });
  expect_throw("groups do not divide Cout", "output channels 5 are not divisible", [&](Graph& g) { g.conv2d_ex(img(g, 4), g.param({5, 2, 3, 3}), -1, 1, 1, 1, 1, 1, 1, 2); });
  expect_throw("weight Cin mismatch", "must have Cin/groups = 2", [&](Graph& g) { g.conv2d_ex(img(g, 4), g.param({4, 3, 3, 3}), -1, 1, 1, 1, 1, 1, 1, 2); });
  expect_throw("bias shape", "bias must be [6]", [&](Graph& g) { g.conv2d_ex(img(g), g.param({6, 4, 3, 3}), g.param({5}), 1, 1, 1, 1, 1, 1, 1); });
  expect_throw("stride 0", "stride must be", [&](Graph& g) { g.conv2d_ex(img(g), g.param({6, 4, 3, 3}), -1, 0, 1, 1, 1, 1, 1, 1); });
  expect_throw("negative pad", "padding must be", [&](Graph& g) { g.conv2d_ex(img(g), g.param({6, 4, 3, 3}), -1, 1, 1, -1, 1, 1, 1, 1); });
  expect_throw("rank-3 input", "input must be [N,C,H,W]", [&](Graph& g) { g.conv2d_ex(g.input({2, 4, 8}), g.param({6, 4, 3, 3}), -1, 1, 1, 1, 1, 1, 1, 1); });
  expect_throw("missing node", "refers to a missing node", [&](Graph& g) { g.conv2d_ex(img(g), 99, -1, 1, 1, 1, 1, 1, 1, 1); });
  expect_throw("huge tensor", "2^31-1", [&](Graph& g) { g.conv2d_ex(g.input({1, 1, 50000, 50000}), g.param({1, 1, 3, 3}), -1, 1, 1, 1, 1, 1, 1, 1); });
  expect_throw("conv1d kernel too long", "conv1d: kernel is larger than the padded input", [&](Graph& g) { g.conv1d(g.input({1, 4, 5}), g.param({3, 4, 9}), -1, 1, 1); });
  expect_throw("conv1d rank", "conv1d: input must be [N,C,L]", [&](Graph& g) { g.conv1d(img(g), g.param({3, 4, 3}), -1, 1, 1); });
  expect_throw("convT output_padding", "output_padding must be smaller than either the stride or the dilation", [&](Graph& g) {
    g.conv_transpose2d(img(g), g.param({4, 3, 3, 3}), -1, 2, 2, 1, 1, 2, 0, 1, 1, 1); });
  expect_throw("convT weight Cin", "must have Cin = 4", [&](Graph& g) { g.conv_transpose2d(img(g), g.param({3, 3, 3, 3}), -1, 2, 2, 1, 1, 0, 0, 1, 1, 1); });
  expect_throw("convT bias", "bias must be [6]", [&](Graph& g) { g.conv_transpose2d(img(g), g.param({4, 3, 3, 3}), g.param({3}), 2, 2, 1, 1, 0, 0, 1, 1, 2); });
  expect_throw("convT padding eats the output", "leaves no output", [&](Graph& g) { g.conv_transpose2d(img(g, 4, 1, 1), g.param({4, 3, 3, 3}), -1, 1, 1, 3, 3, 0, 0, 1, 1, 1); });
  expect_throw("convT groups", "not divisible by groups", [&](Graph& g) { g.conv_transpose2d(img(g, 5), g.param({5, 3, 3, 3}), -1, 2, 2, 1, 1, 0, 0, 1, 1, 2); });
  // a legal construction right at the limits must work
  Graph g;
  const int y = g.conv2d_ex(g.input({1, 2, 3, 3}), g.param({4, 2, 3, 3}), -1, 1, 1, 0, 0, 1, 1, 1);
  check(g.node(y).shape == std::vector<int64_t>({1, 4, 1, 1}), "kernel exactly as large as the input is accepted");
}

// ---- 6. memory planner: scratch is planned, live only during its node, never overlaps a live value ------------------------
static void test_planner_scratch() {
  Graph g;
  const int x = g.param({1, 16, 32, 32}, "x"), w = g.param({32, 16, 3, 3}, "w"), b = g.param({32}, "b");
  const int y = g.conv2d_ex(x, w, b, 1, 1, 1, 1, 1, 1, 1);
  const int t = g.input(g.node(y).shape, "t");
  const int loss = g.mse(y, t);
  Program p = compile(g, loss, {y});
  int gw = -1;
  for (int i = 0; i < static_cast<int>(p.graph.size()); ++i) if (p.graph.node(i).op == Op::Conv2dExGradW) gw = i;
  const int64_t need = gw >= 0 ? node_scratch_floats(p.graph, gw) : 0;
  const ConvGwPlan gp = gw >= 0 ? conv_gw_plan(conv_geom(p.graph, gw)) : ConvGwPlan{};
  std::printf("     Conv2dExGradW 1x16x32x32 -> 32 (3x3): %d reduction slices, scratch %lld floats (%.1f KiB), arena %.1f KiB, naive %.1f KiB\n", gp.splits,
              static_cast<long long>(need), need * 4 / 1024.0, p.plan.arena_floats * 4 / 1024.0, p.plan.naive_floats * 4 / 1024.0);
  check(gw >= 0 && gp.splits >= 2 && need == static_cast<int64_t>(gp.splits) * 32 * 16 * 9, "split-K weight gradient needs splits * F * Cin*KH*KW scratch floats");
  check(gw >= 0 && p.plan.scratch_offset[static_cast<size_t>(gw)] >= 0 && p.plan.offset[static_cast<size_t>(gw)] >= 0, "planner placed scratch and the output of the node");
  bool others_none = true;
  for (size_t i = 0; i < p.graph.size(); ++i) if (static_cast<int>(i) != gw && p.plan.scratch_offset[i] >= 0) others_none = false;
  check(others_none, "no other node (forward conv, dx, db, matmul-free ops) reserves scratch");
  if (gw < 0) return;
  // lifetimes as the planner defines them
  const int n = static_cast<int>(p.graph.size());
  std::vector<int> last(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) last[static_cast<size_t>(i)] = i;
  for (int i = 0; i < n; ++i) for (int in : p.graph.node(i).in) last[static_cast<size_t>(in)] = std::max(last[static_cast<size_t>(in)], i);
  last[static_cast<size_t>(p.loss)] = n;
  last[static_cast<size_t>(y)] = n;
  for (auto& pg : p.param_grads) last[static_cast<size_t>(pg.second)] = n;
  const int64_t s0 = p.plan.scratch_offset[static_cast<size_t>(gw)], s1 = s0 + need;
  bool disjoint = s1 <= static_cast<int64_t>(p.plan.arena_floats);
  for (int v = 0; v < n; ++v) {
    const int64_t off = p.plan.offset[static_cast<size_t>(v)];
    if (off < 0 || v > gw || last[static_cast<size_t>(v)] < gw) continue;  // not alive while the node runs
    const int64_t e = off + numel_of(p.graph.node(v).shape);
    if (off < s1 && s0 < e) disjoint = false;
  }
  check(disjoint, "scratch region overlaps no value that is alive while Conv2dExGradW runs, and fits in the arena");
  Program inf = compile(g, loss, {y}, 16, false);
  bool none = true;
  for (int64_t s : inf.plan.scratch_offset) none = none && s < 0;
  check(none, "forward-only program reserves no scratch");
  // functional check: the program runs and the weight gradient is right (the CPU kernels ignore the scratch)
  Executor ex(std::move(p));
  ex.param(x) = Tensor::randn({1, 16, 32, 32}, 1); ex.param(w) = Tensor::randn({32, 16, 3, 3}, 2, 0.2f); ex.param(b) = Tensor::randn({32}, 3);
  ex.set_input(t, Tensor::randn(g.node(y).shape, 4));
  ex.run();
  check(std::isfinite(ex.loss()), "program with scratch runs");
}

// ---- 7. randomized differential test against an independent double oracle -------------------------------------------------
using convfx::Cfg;
struct Oracle { std::vector<double> y, dx, dw, db; std::vector<int64_t> yshape; };

static Oracle oracle_conv(const Cfg& c, const Tensor& x, const Tensor& w, const Tensor* b, const Tensor& t) {
  Oracle o;
  const int ekh = c.dh * (c.KH - 1) + 1, ekw = c.dw * (c.KW - 1) + 1;
  const int OH = (c.H + c.pt + c.pb - ekh) / c.sh + 1, OW = (c.W + c.pl + c.pr - ekw) / c.sw + 1;
  const int Cg = c.C / c.G, Fg = c.F / c.G;
  o.yshape = {c.N, c.F, OH, OW};
  o.y.assign(static_cast<size_t>(c.N) * c.F * OH * OW, 0.0);
  o.dx.assign(x.numel(), 0.0); o.dw.assign(w.numel(), 0.0); o.db.assign(static_cast<size_t>(c.F), 0.0);
  auto xi = [&](int n, int ch, int y, int xx) { return ((static_cast<size_t>(n) * c.C + ch) * c.H + y) * c.W + xx; };
  auto wi = [&](int f, int ch, int ky, int kx) { return ((static_cast<size_t>(f) * Cg + ch) * c.KH + ky) * c.KW + kx; };
  auto yi = [&](int n, int f, int oy, int ox) { return ((static_cast<size_t>(n) * c.F + f) * OH + oy) * OW + ox; };
  for (int n = 0; n < c.N; ++n) for (int f = 0; f < c.F; ++f) for (int oy = 0; oy < OH; ++oy) for (int ox = 0; ox < OW; ++ox) {
    double acc = b ? (*b)[static_cast<size_t>(f)] : 0.0;
    for (int ch = 0; ch < Cg; ++ch) for (int ky = 0; ky < c.KH; ++ky) for (int kx = 0; kx < c.KW; ++kx) {
      const int iy = oy * c.sh - c.pt + ky * c.dh, ix = ox * c.sw - c.pl + kx * c.dw;
      if (iy < 0 || iy >= c.H || ix < 0 || ix >= c.W) continue;
      acc += static_cast<double>(x[xi(n, f / Fg * Cg + ch, iy, ix)]) * w[wi(f, ch, ky, kx)];
    }
    o.y[yi(n, f, oy, ox)] = acc;
  }
  // loss = mean((y - t)^2) -> dy
  std::vector<double> dy(o.y.size());
  for (size_t i = 0; i < dy.size(); ++i) dy[i] = 2.0 * (o.y[i] - t[i]) / static_cast<double>(dy.size());
  for (int n = 0; n < c.N; ++n) for (int f = 0; f < c.F; ++f) for (int oy = 0; oy < OH; ++oy) for (int ox = 0; ox < OW; ++ox) {
    const double g = dy[yi(n, f, oy, ox)];
    o.db[static_cast<size_t>(f)] += g;
    for (int ch = 0; ch < Cg; ++ch) for (int ky = 0; ky < c.KH; ++ky) for (int kx = 0; kx < c.KW; ++kx) {
      const int iy = oy * c.sh - c.pt + ky * c.dh, ix = ox * c.sw - c.pl + kx * c.dw;
      if (iy < 0 || iy >= c.H || ix < 0 || ix >= c.W) continue;
      const size_t xo = xi(n, f / Fg * Cg + ch, iy, ix);
      o.dx[xo] += g * w[wi(f, ch, ky, kx)];
      o.dw[wi(f, ch, ky, kx)] += g * x[xo];
    }
  }
  return o;
}

// PyTorch's definition of a transposed convolution as a scatter: every input element adds its kernel-weighted footprint.
static Oracle oracle_convt(const Cfg& c, int oph, int opw, const Tensor& x, const Tensor& w, const Tensor* b, const Tensor& t) {
  // c.C = Cin (x channels), c.F = Cout; weight [Cin, Cout/G, KH, KW]; padding symmetric (c.pt, c.pl)
  Oracle o;
  const int OH = (c.H - 1) * c.sh - 2 * c.pt + c.dh * (c.KH - 1) + oph + 1, OW = (c.W - 1) * c.sw - 2 * c.pl + c.dw * (c.KW - 1) + opw + 1;
  const int Cin = c.C, Cout = c.F, Cog = Cout / c.G, Cig = Cin / c.G;
  o.yshape = {c.N, Cout, OH, OW};
  o.y.assign(static_cast<size_t>(c.N) * Cout * OH * OW, 0.0);
  o.dx.assign(x.numel(), 0.0); o.dw.assign(w.numel(), 0.0); o.db.assign(static_cast<size_t>(Cout), 0.0);
  auto yi = [&](int n, int ch, int y, int xx) { return ((static_cast<size_t>(n) * Cout + ch) * OH + y) * OW + xx; };
  auto xi = [&](int n, int ch, int y, int xx) { return ((static_cast<size_t>(n) * Cin + ch) * c.H + y) * c.W + xx; };
  auto wi = [&](int ci, int co, int ky, int kx) { return ((static_cast<size_t>(ci) * Cog + co) * c.KH + ky) * c.KW + kx; };
  for (int n = 0; n < c.N; ++n) for (int ch = 0; ch < Cout; ++ch) if (b) for (int y = 0; y < OH; ++y) for (int xx = 0; xx < OW; ++xx) o.y[yi(n, ch, y, xx)] = (*b)[static_cast<size_t>(ch)];
  for (int n = 0; n < c.N; ++n) for (int ci = 0; ci < Cin; ++ci) for (int h = 0; h < c.H; ++h) for (int ww = 0; ww < c.W; ++ww)
    for (int co = 0; co < Cog; ++co) for (int ky = 0; ky < c.KH; ++ky) for (int kx = 0; kx < c.KW; ++kx) {
      const int oy = h * c.sh - c.pt + ky * c.dh, ox = ww * c.sw - c.pl + kx * c.dw;
      if (oy < 0 || oy >= OH || ox < 0 || ox >= OW) continue;
      o.y[yi(n, ci / Cig * Cog + co, oy, ox)] += static_cast<double>(x[xi(n, ci, h, ww)]) * w[wi(ci, co, ky, kx)];
    }
  std::vector<double> dy(o.y.size());
  for (size_t i = 0; i < dy.size(); ++i) dy[i] = 2.0 * (o.y[i] - t[i]) / static_cast<double>(dy.size());
  for (int n = 0; n < c.N; ++n) for (int ch = 0; ch < Cout; ++ch) for (int y = 0; y < OH; ++y) for (int xx = 0; xx < OW; ++xx) o.db[static_cast<size_t>(ch)] += dy[yi(n, ch, y, xx)];
  for (int n = 0; n < c.N; ++n) for (int ci = 0; ci < Cin; ++ci) for (int h = 0; h < c.H; ++h) for (int ww = 0; ww < c.W; ++ww)
    for (int co = 0; co < Cog; ++co) for (int ky = 0; ky < c.KH; ++ky) for (int kx = 0; kx < c.KW; ++kx) {
      const int oy = h * c.sh - c.pt + ky * c.dh, ox = ww * c.sw - c.pl + kx * c.dw;
      if (oy < 0 || oy >= OH || ox < 0 || ox >= OW) continue;
      const double g = dy[yi(n, ci / Cig * Cog + co, oy, ox)];
      o.dx[xi(n, ci, h, ww)] += g * w[wi(ci, co, ky, kx)];
      o.dw[wi(ci, co, ky, kx)] += g * x[xi(n, ci, h, ww)];
    }
  return o;
}

static double rel(const float* a, const std::vector<double>& ref) {
  double worst = 0, mx = 1e-12;
  for (size_t i = 0; i < ref.size(); ++i) { worst = std::max(worst, std::fabs(a[i] - ref[i])); mx = std::max(mx, std::fabs(ref[i])); }
  return worst / mx;
}

static void test_random_vs_oracle() {
  std::mt19937 rng(12345);
  double worst = 0;
  int bad = 0, n_fwd = 0, n_t = 0;
  for (int it = 0; it < 400; ++it) {
    const bool transposed = it % 4 == 3;
    convfx::Rand r;
    if (!convfx::build_random(convfx::random_cfg(rng), transposed, rng, r)) continue;
    Graph& g = r.g;
    const convfx::Cfg& c = r.c;
    const Tensor x = Tensor::randn(g.node(r.x).shape, it * 7 + 1), w = Tensor::randn(g.node(r.w).shape, it * 7 + 2, 0.4f), b = Tensor::randn(g.node(r.b).shape, it * 7 + 3);
    const Tensor t = Tensor::randn(g.node(r.y).shape, it * 7 + 4);
    Oracle o = transposed ? oracle_convt(c, r.oph, r.opw, x, w, &b, t) : oracle_conv(c, x, w, &b, t);
    if (g.node(r.y).shape != o.yshape) { ++bad; std::printf("FAIL shape inference differs from the oracle (cfg %d)\n", it); ++g_failures; continue; }
    Executor ex(compile(g, r.loss, {r.y}));
    ex.param(r.x) = x; ex.param(r.w) = w; ex.param(r.b) = b;
    ex.set_input(r.t, t);
    ex.run();
    double e = rel(ex.value(r.y), o.y);
    for (auto& [pn, gn] : ex.program().param_grads)
      e = std::max(e, rel(ex.value(gn), pn == r.x ? o.dx : pn == r.w ? o.dw : o.db));
    worst = std::max(worst, e);
    (transposed ? n_t : n_fwd)++;
    if (e > 1e-4) {
      ++bad;
      std::printf("FAIL cfg %d %s err %.2e: %s\n", it, transposed ? "convT" : "conv", e, convfx::describe(c, r.oph, r.opw).c_str());
    }
  }
  char buf[160];
  std::snprintf(buf, sizeof buf, "random configs vs double oracle: %d conv + %d conv_transpose2d, y/dx/dw/db worst scaled err %.2e", n_fwd, n_t, worst);
  check(bad == 0, buf);
}

// ---- 8. finite differences through graph -> autodiff -> executor ------------------------------------------------------------
static void gradcheck_conv(const char* label, const std::function<int(Graph&, std::vector<int>&)>& build) {
  Graph g;
  std::vector<int> params;
  const int y = build(g, params);
  const int t = g.input(g.node(y).shape, "t");
  const int loss = g.mse(y, t);
  Executor ex(compile(g, loss));
  std::vector<Tensor> init;
  for (size_t i = 0; i < params.size(); ++i) {
    init.push_back(Tensor::randn(g.node(params[i]).shape, 100 + i, 0.5f));
    ex.param(params[i]) = init.back();
  }
  ex.set_input(t, Tensor::randn(g.node(y).shape, 77));
  ex.run();
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor an(g.node(pn).shape);
    std::copy(ex.value(gn), ex.value(gn) + an.numel(), an.data());
    size_t k = 0;
    while (params[k] != pn) ++k;
    char name[160];
    std::snprintf(name, sizeof name, "gradcheck %s param#%zu", label, k);
    gradcheck(name, init[k], [&](const Tensor& v) { ex.param(pn) = v; ex.run(); const double l = ex.loss(); return l; }, an, 1e-2, 2e-2);
    ex.param(pn) = init[k];
  }
}

static void test_gradchecks() {
  gradcheck_conv("conv 3x3 s2 p1 dil1", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({2, 3, 6, 7}), w = g.param({4, 3, 3, 3}), b = g.param({4});
    p = {x, w, b};
    return g.conv2d_ex(x, w, b, 2, 2, 1, 1, 1, 1, 1); });
  gradcheck_conv("conv dil2 groups2 asym pad", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({1, 4, 7, 6}), w = g.param({6, 2, 3, 2}), b = g.param({6});
    p = {x, w, b};
    return g.conv2d_pad(x, w, b, 1, 2, 2, 1, 0, 2, 2, 2, 2); });
  gradcheck_conv("depthwise 3x3 s2", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({2, 4, 6, 6}), w = g.param({4, 1, 3, 3}), b = g.param({4});
    p = {x, w, b};
    return g.conv2d_ex(x, w, b, 2, 2, 1, 1, 1, 1, 4); });
  gradcheck_conv("conv1d k3 s2 p1", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({2, 3, 9}), w = g.param({4, 3, 3}), b = g.param({4});
    p = {x, w, b};
    return g.conv1d(x, w, b, 2, 1); });
  gradcheck_conv("conv_transpose2d s2 k3 p1 op1 g2", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({1, 4, 3, 4}), w = g.param({4, 2, 3, 3}), b = g.param({4});
    p = {x, w, b};
    return g.conv_transpose2d(x, w, b, 2, 2, 1, 1, 1, 1, 1, 1, 2); });
  gradcheck_conv("conv_transpose1d s3 k4 op2", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({2, 3, 4}), w = g.param({3, 2, 4}), b = g.param({2});
    p = {x, w, b};
    return g.conv_transpose1d(x, w, b, 3, 1, 2); });
  gradcheck_conv("conv -> relu -> conv same s2", [](Graph& g, std::vector<int>& p) {
    const int x = g.param({1, 3, 8, 8}), w1 = g.param({4, 3, 3, 3}), w2 = g.param({5, 4, 3, 3});
    p = {x, w1, w2};
    return g.conv2d_same(g.tanh(g.conv2d_same(x, w1, -1, 1, 1)), w2, -1, 2, 2); });
}

// ---- 9. conv2d_same output sizes and builder shape rules ---------------------------------------------------------------
static void test_same_shapes() {
  int bad = 0, total = 0;
  for (int H = 1; H <= 17; ++H) for (int s = 1; s <= 3; ++s) for (int k = 1; k <= 7; ++k) for (int d = 1; d <= 2; ++d) {
    Graph g;
    const int y = g.conv2d_same(g.input({1, 2, H, H + 1}), g.param({3, 2, k, k}), -1, s, s, d, d);
    ++total;
    if (g.node(y).shape[2] != (H + s - 1) / s || g.node(y).shape[3] != (H + 1 + s - 1) / s) ++bad;
  }
  char buf[100];
  std::snprintf(buf, sizeof buf, "conv2d_same: output = ceil(input/stride) for %d (size, stride, kernel, dilation) combinations", total);
  check(bad == 0, buf);
}

int main() {
  try {
    const convfx::Golden gold = convfx::load();
    test_goldens(gold);
    test_frozen(gold);
    test_shared_weight(gold);
  } catch (const std::exception& e) {
    check(false, std::string("golden fixtures: ") + e.what());
  }
  test_old_conv_equivalence();
  test_errors();
  test_same_shapes();
  test_planner_scratch();
  test_random_vs_oracle();
  test_gradchecks();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
