// aic:gpu
// OpenCL tests of the encoder backward (LayerNorm, exact GELU, bidirectional masked attention; backends/adreno/kernels_encoder_src.cpp):
// the PyTorch float64 goldens of tests/data/encoder_grad run on the GPU executor, GPU against CPU on awkward shapes (T = 1, lens = 0,
// D = 128 and T = 1024 at the kernel limits, hidden sizes around the work-group width), a whole encoder layer, NaN in padded rows,
// extreme LayerNorm rows (eps = 1e-12) and determinism. Needs an OpenCL device (any runtime, incl. PoCL); exits 2 without one.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

#include "backends/adreno/adreno_executor.h"
#include "tests/encoder_grad_suite.h"

using namespace aic;
namespace eg = aic::test::eg;
namespace enc = aic::test::enc;
using eg::check;

static cl::Device* g_dev = nullptr;

// ---- the GPU as an Exec -----------------------------------------------------------------------------------------------------------
static eg::Grads gpu_exec(const Graph& g, int loss, const eg::Values& v, int keep, Tensor* kept) {
  std::vector<int> extra;
  if (keep >= 0) extra.push_back(keep);
  AdrenoExecutor ex(compile(g, loss, extra, AdrenoExecutor::program_alignment_floats(*g_dev)), *g_dev);
  const Graph& pg = ex.program().graph;
  for (int i = 0; i < static_cast<int>(pg.size()); ++i) {
    const Node& n = pg.node(i);
    if (n.op == Op::Param) ex.set_param(i, v.at(n.name));
    else if (n.op == Op::Input) ex.set_input(i, v.at(n.name));
  }
  ex.run();
  if (keep >= 0) *kept = ex.read(keep);
  eg::Grads out;
  for (const auto& [param, grad] : ex.program().param_grads) out[pg.node(param).name] = ex.read(grad);
  return out;
}
static const eg::GradFn gpu_grads = eg::make_grad_fn(gpu_exec);
static const eg::GradFn cpu_grads = eg::make_grad_fn(eg::cpu_exec);

// A forward-only program (raw backward nodes with exact inputs) on the GPU: the values of the nodes in `keep`.
static std::vector<Tensor> gpu_direct(const Graph& g, int root, const std::vector<int>& keep, const eg::Values& v) {
  AdrenoExecutor ex(compile(g, root, keep, AdrenoExecutor::program_alignment_floats(*g_dev), false), *g_dev);
  for (int i = 0; i < static_cast<int>(g.size()); ++i)
    if (g.node(i).op == Op::Input) ex.set_input(i, v.at(g.node(i).name));
  ex.run();
  std::vector<Tensor> out;
  for (int k : keep) out.push_back(ex.read(k));
  return out;
}

static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.1e", v); return b; }

// max over the common keys of max |a - b| / max(|b|, floor)
static double worst_diff(const eg::Grads& a, const eg::Grads& b, double floor) {
  double w = 0;
  for (const auto& [name, t] : b) w = std::max(w, eg::max_rel(a.at(name), t, floor));
  return w;
}
static bool bit_equal(const Tensor& a, const Tensor& b) { return a.same_shape(b) && std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) == 0; }

// ---- 1. goldens -----------------------------------------------------------------------------------------------------------------
static void goldens() {
  const eg::Golden gold = eg::load_golden("encoder_grad");
  std::printf("[PyTorch goldens on the GPU: %zu cases of tests/data/encoder_grad]\n", gold.meta.get("cases")->a.size());
  eg::Limits lim;  // float32 kernels and a float32 harness: the CPU's double accumulation limits become a few 1e-5
  lim.ln = 2e-4; lim.ln_extreme = 1e-3; lim.gelu = 2e-4; lim.attn = 2e-4; lim.attn_huge = 1e-3;
  eg::run_op_goldens(gold, gpu_grads, lim, "gpu");
}

// ---- 2. GPU against CPU ------------------------------------------------------------------------------------------------------------
static void layernorm_parity() {
  std::printf("[layernorm backward: GPU vs CPU]\n");
  struct C { int R, H; float eps; };
  // H around the 256-lane group and the 32-wide column tiles of dgamma; row counts around the 8-row tile
  for (const C& c : {C{1, 1, 1e-12f}, C{3, 2, 1e-12f}, C{5, 3, 1e-5f}, C{9, 31, 1e-12f}, C{9, 32, 1e-12f}, C{9, 33, 1e-12f}, C{4, 255, 1e-12f}, C{4, 256, 1e-12f},
                     C{4, 257, 1e-12f}, C{17, 384, 1e-12f}, C{6, 768, 1e-12f}, C{3, 1000, 1e-5f}, C{2, 4099, 1e-12f}, C{130, 96, 1e-12f}}) {
    Tensor x = Tensor::randn({c.R, c.H}, 100 + c.H, 2.0f), gamma = Tensor::randn({c.H}, 101, 0.3f), beta = Tensor::randn({c.H}, 102, 0.2f), w = Tensor::randn({c.R, c.H}, 103, 1.0f);
    for (int j = 0; j < c.H; ++j) gamma[static_cast<size_t>(j)] += 1.0f;
    eg::OpGraph o = eg::ln_graph(c.R, c.H, c.eps);
    const eg::Values v = {{"x", x}, {"gamma", gamma}, {"beta", beta}};
    const eg::Grads a = gpu_grads(o.g, o.y, v, w), b = cpu_grads(o.g, o.y, v, w);
    const double d = worst_diff(a, b, 1.0);
    char buf[120];
    std::snprintf(buf, sizeof buf, "layernorm R=%d H=%d eps=%.0e: GPU vs CPU max error %.1e (dx, dgamma, dbeta)", c.R, c.H, static_cast<double>(c.eps), d);
    check(d < 5e-4 && eg::all_finite(a.at("x")), buf);
  }
}

// LayerNormGradX / LayerNormGradGamma with an exact dy on the GPU against the double closed form, for rows with variance << eps.
static void layernorm_extreme() {
  std::printf("[layernorm backward: rows with variance far below eps = 1e-12, exact dy]\n");
  const int R = 12, H = 384;
  Tensor x = enc::ln_rows(R, H, 151), gamma = Tensor::randn({H}, 152, 0.2f), dy = Tensor::randn({R, H}, 153, 1.0f);
  for (int j = 0; j < H; ++j) gamma[static_cast<size_t>(j)] += 1.0f;
  Graph g;
  const int xi = g.input({R, H}, "x"), gi = g.input({H}, "gamma"), di = g.input({R, H}, "dy");
  const int gx = g.add_node(Op::LayerNormGradX, {xi, gi, di}, {R, H}, {}, 1e-12f);
  const int gw = g.add_node(Op::LayerNormGradGamma, {xi, di}, {H}, {}, 1e-12f);
  const std::vector<Tensor> out = gpu_direct(g, gx, {gx, gw}, {{"x", x}, {"gamma", gamma}, {"dy", dy}});
  std::vector<double> rx(static_cast<size_t>(R * H)), rg(static_cast<size_t>(H), 0.0);
  std::vector<double> row_err(static_cast<size_t>(R), 0.0);
  for (int r = 0; r < R; ++r) {
    long double m = 0, v = 0;
    for (int j = 0; j < H; ++j) m += x[static_cast<size_t>(r * H + j)];
    m /= H;
    for (int j = 0; j < H; ++j) { const long double d = x[static_cast<size_t>(r * H + j)] - m; v += d * d; }
    const long double rs = 1.0L / std::sqrt(v / H + static_cast<long double>(1e-12f));
    long double a = 0, b = 0;
    for (int j = 0; j < H; ++j) { const long double xh = (x[static_cast<size_t>(r * H + j)] - m) * rs, dh = static_cast<long double>(dy[static_cast<size_t>(r * H + j)]) * gamma[static_cast<size_t>(j)]; a += dh; b += dh * xh; }
    for (int j = 0; j < H; ++j) {
      const size_t i = static_cast<size_t>(r * H + j);
      const long double xh = (x[i] - m) * rs, dh = static_cast<long double>(dy[i]) * gamma[static_cast<size_t>(j)];
      rx[i] = static_cast<double>(rs * (dh - a / H - xh * b / H));
      rg[static_cast<size_t>(j)] += static_cast<double>(dy[i] * xh);
    }
  }
  // per row error, relative to the row's largest |dx| (the rows span 1 .. 3e6)
  double worst = 0;
  std::string worst_row;
  for (int r = 0; r < R; ++r) {
    double mx = 1e-30, e = 0;
    for (int j = 0; j < H; ++j) mx = std::max(mx, std::fabs(rx[static_cast<size_t>(r * H + j)]));
    for (int j = 0; j < H; ++j) e = std::max(e, std::fabs(out[0][static_cast<size_t>(r * H + j)] - rx[static_cast<size_t>(r * H + j)]));
    row_err[static_cast<size_t>(r)] = e / mx;
    if (e / mx > worst) { worst = e / mx; worst_row = std::to_string(r % 6); }
  }
  double eg_ = 0;
  for (int j = 0; j < H; ++j) eg_ = std::max(eg_, std::fabs(out[1][static_cast<size_t>(j)] - rg[static_cast<size_t>(j)]) / std::max(std::fabs(rg[static_cast<size_t>(j)]), 1.0));
  check(worst < 2e-3 && eg_ < 1e-3 && eg::all_finite(out[0]), "layernorm, 12 rows of 6 kinds (variance 1 ... 1e-18), eps 1e-12: GPU dx within " + sci(worst) + " of the double closed form (per row, relative to the row max; worst kind " + worst_row + "), dgamma " + sci(eg_));
  // constant rows: xhat = 0 exactly, dx = rs * (dh - mean(dh)); the row sum of dx is 0
  Tensor xc({4, 64}, 3.0f), dyc = Tensor::randn({4, 64}, 154, 1.0f);
  Graph g2;
  const int x2 = g2.input({4, 64}, "x"), ga2 = g2.input({64}, "gamma"), dy2 = g2.input({4, 64}, "dy");
  const int gx2 = g2.add_node(Op::LayerNormGradX, {x2, ga2, dy2}, {4, 64}, {}, 1e-12f);
  const std::vector<Tensor> o2 = gpu_direct(g2, gx2, {gx2}, {{"x", xc}, {"gamma", Tensor({64}, 1.0f)}, {"dy", dyc}});
  double rowsum = 0, mxv = 0;
  for (int r = 0; r < 4; ++r) { double s = 0; for (int j = 0; j < 64; ++j) { s += o2[0][static_cast<size_t>(r * 64 + j)]; mxv = std::max(mxv, std::fabs(static_cast<double>(o2[0][static_cast<size_t>(r * 64 + j)]))); } rowsum = std::max(rowsum, std::fabs(s)); }
  check(eg::all_finite(o2[0]) && rowsum < 1e-4 * mxv, "layernorm of constant rows: finite, row sums of dx vanish (" + sci(rowsum) + " vs max |dx| " + sci(mxv) + ")");
}

static void gelu_parity() {
  std::printf("[gelu backward: GPU vs CPU and large activations]\n");
  const int n = 100003;  // not a multiple of the work-group size
  Tensor x({n}), w = Tensor::randn({n}, 161, 1.0f);
  for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = -15.0f + 30.0f * static_cast<float>(i) / (n - 1);
  eg::OpGraph o = eg::gelu_graph(n);
  const eg::Grads a = gpu_grads(o.g, o.y, {{"x", x}}, w), b = cpu_grads(o.g, o.y, {{"x", x}}, w);
  const double d = worst_diff(a, b, 1.0);
  check(d < 5e-5 && eg::all_finite(a.at("x")), "gelu dx over [-15, 15], " + std::to_string(n) + " values: GPU vs CPU " + sci(d));
  // raw GeluGrad with dy = 1: the limits
  Graph g;
  const int xi = g.input({12}, "x"), di = g.input({12}, "dy");
  const int gg = g.add_node(Op::GeluGrad, {xi, di}, {12});
  const Tensor big({12}, std::vector<float>{-1e30f, -1e4f, -100.0f, -40.0f, 40.0f, 100.0f, 1e4f, 1e30f, INFINITY, -INFINITY, 0.0f, NAN});
  const Tensor r = gpu_direct(g, gg, {gg}, {{"x", big}, {"dy", Tensor({12}, 1.0f)}})[0];
  bool ok = true;
  for (size_t i = 0; i < 8; ++i) ok = ok && std::isfinite(r[i]) && std::fabs(r[i] - (big[i] > 0 ? 1.0f : 0.0f)) < 1e-6f;
  check(ok && r[8] == 1.0f && r[9] == 0.0f && std::fabs(r[10] - 0.5f) < 1e-6f && std::isnan(r[11]), "gelu derivative on the GPU: |x| >= 40 gives 1 / 0, +-inf the limits, 0 gives 0.5, NaN stays NaN");
}

struct AC { int B, T, H, D; std::vector<float> lens; };
static void attn_parity() {
  std::printf("[attn_bidir backward: GPU vs CPU]\n");
  const std::vector<AC> cases = {
      {1, 1, 1, 1, {1}},         {2, 1, 2, 4, {1, 0}},          {3, 7, 2, 8, {7, 3, 0}},      {2, 33, 3, 16, {33, 20}},
      {2, 64, 4, 32, {64, 1}},   {1, 65, 2, 33, {65}},          {2, 96, 2, 64, {80, 96}},     {2, 129, 12, 32, {129, 70}},
      {4, 128, 12, 32, {128, 100, 30, 0}},  {1, 300, 1, 128, {300}},  {2, 1024, 1, 128, {1024, 777}},  {1, 1024, 2, 64, {512}}};
  for (const AC& c : cases) {
    const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
    Tensor q = Tensor::randn({R, W}, 171, 1.0f), k = Tensor::randn({R, W}, 172, 1.0f), v = Tensor::randn({R, W}, 173, 1.0f), w = Tensor::randn({R, W}, 174, 1.0f), lt({c.B}, c.lens);
    eg::OpGraph o = eg::attn_graph(c.B, c.T, c.H, c.D);
    const eg::Values vals = {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}};
    const eg::Grads a = gpu_grads(o.g, o.y, vals, w), b = cpu_grads(o.g, o.y, vals, w);
    // exact zeros of padded key rows
    bool pad0 = true;
    for (int bb = 0; bb < c.B; ++bb)
      for (int s = static_cast<int>(c.lens[static_cast<size_t>(bb)]); s < c.T; ++s)
        for (int64_t j = 0; j < W; ++j) pad0 = pad0 && a.at("k")[static_cast<size_t>((bb * c.T + s) * W + j)] == 0.0f && a.at("v")[static_cast<size_t>((bb * c.T + s) * W + j)] == 0.0f;
    const double d = worst_diff(a, b, 1.0);
    char buf[160];
    std::snprintf(buf, sizeof buf, "attn B=%d T=%d H=%d D=%d lens[0]=%d: GPU vs CPU max error %.1e (dq dk dv), padded dk/dv exactly 0: %s", c.B, c.T, c.H, c.D, static_cast<int>(c.lens[0]), d, pad0 ? "yes" : "NO");
    check(d < 5e-4 && pad0 && eg::all_finite(a.at("q")) && eg::all_finite(a.at("k")) && eg::all_finite(a.at("v")), buf);
  }
  // beyond the kernel limits: refused when the executor is built, like the forward
  for (const AC& c : {AC{1, 4, 1, 129, {4}}, AC{1, 1025, 1, 8, {1025}}}) {
    eg::OpGraph o = eg::attn_graph(c.B, c.T, c.H, c.D);
    bool threw = false;
    try {
      const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
      gpu_grads(o.g, o.y, {{"q", Tensor({R, W}, 0.1f)}, {"k", Tensor({R, W}, 0.1f)}, {"v", Tensor({R, W}, 0.1f)}, {"lens", Tensor({c.B}, 1.0f)}}, Tensor({R, W}, 1.0f));
    } catch (const std::runtime_error&) { threw = true; }
    check(threw, "attn D=" + std::to_string(c.D) + " T=" + std::to_string(c.T) + " beyond the GPU limits (D <= 128, T <= 1024) throws std::runtime_error");
  }
}

static void attn_edge_cases() {
  std::printf("[attn_bidir backward on the GPU: junk in padded rows, lens rules]\n");
  const int B = 3, T = 6, H = 2, D = 8;
  const int64_t R = B * T, W = H * D;
  const std::vector<float> lens = {6, 3, 0};
  Tensor q = Tensor::randn({R, W}, 61), k = Tensor::randn({R, W}, 62), v = Tensor::randn({R, W}, 63), w = Tensor::randn({R, W}, 64), lt({B}, lens);
  // the loss reads the valid rows only, so dO of padded rows is exactly 0 while their outputs are NaN when q is NaN
  eg::OpGraph o = eg::attn_graph(B, T, H, D);
  const int idx = o.g.input({R}, "idx");
  o.y = o.g.gather_rows(o.y, idx);
  Tensor idxt({R}, -1.0f);
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < static_cast<int>(lens[static_cast<size_t>(b)]); ++t) idxt[static_cast<size_t>(b * T + t)] = static_cast<float>(b * T + t);
  for (size_t i = 0; i < w.numel(); ++i) if (idxt[i / static_cast<size_t>(W)] < 0) w[i] = 0.0f;
  const eg::Grads clean = gpu_grads(o.g, o.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}, {"idx", idxt}}, w);
  enc::AttnCase ac{B, T, H, D};
  Tensor qn = q, kn = k, vn = v;
  enc::scribble_padding(qn, ac, lens, 1.0f, true);
  enc::scribble_padding(kn, ac, lens, 1.0f, true);
  enc::scribble_padding(vn, ac, lens, 1.0f, true);
  const eg::Grads junk = gpu_grads(o.g, o.y, {{"q", qn}, {"k", kn}, {"v", vn}, {"lens", lt}, {"idx", idxt}}, w);
  bool same = true, finite = true, pad_zero = true;
  for (const char* name : {"q", "k", "v"}) {
    finite = finite && eg::all_finite(junk.at(name));
    for (size_t i = 0; i < clean.at(name).numel(); ++i) {
      const int b = static_cast<int>(i / W / T), t = static_cast<int>(i / W % T);
      const bool padded = t >= static_cast<int>(lens[static_cast<size_t>(b)]);
      if (padded) pad_zero = pad_zero && junk.at(name)[i] == 0.0f && clean.at(name)[i] == 0.0f;
      else same = same && junk.at(name)[i] == clean.at(name)[i];
    }
  }
  check(same, "gpu attn backward: NaN in the padded rows of q, k and v leaves the gradients of the valid rows bit-identical");
  check(finite && pad_zero, "gpu attn backward: padded rows (dO = 0 queries, keys, a sequence with lens = 0) get exactly 0 and no NaN reaches any gradient");
  const eg::Grads cpu_clean = cpu_grads(o.g, o.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}, {"idx", idxt}}, w);
  check(worst_diff(clean, cpu_clean, 1.0) < 5e-4, "gpu attn backward with the masked loss agrees with the CPU (" + sci(worst_diff(clean, cpu_clean, 1.0)) + ")");
  // lens = 0 everywhere: exact zeros; fractional / over / NaN lens round and clamp like the forward
  eg::OpGraph op = eg::attn_graph(B, T, H, D);
  const Tensor w1 = Tensor::randn({R, W}, 65);
  const eg::Grads z = gpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", Tensor({B}, 0.0f)}}, w1);
  bool allz = true;
  for (const char* name : {"q", "k", "v"}) for (size_t i = 0; i < z.at(name).numel(); ++i) allz = allz && z.at(name)[i] == 0.0f;
  check(allz, "gpu attn backward: lens = 0 everywhere gives exactly zero gradients");
  const eg::Grads gw = gpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", Tensor({B}, std::vector<float>{2.6f, 99.0f, NAN})}}, w1);
  const eg::Grads gr = gpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", Tensor({B}, std::vector<float>{3.0f, 6.0f, 0.0f})}}, w1);
  bool eq = true;
  for (const char* name : {"q", "k", "v"}) eq = eq && bit_equal(gw.at(name), gr.at(name));
  check(eq, "gpu attn backward: lens 2.6 / 99 / NaN behave as 3 / T / 0 (bit-identical)");
}

// ---- 3. a whole layer, determinism ----------------------------------------------------------------------------------------------
static void layer_parity() {
  std::printf("[a BERT encoder layer: every gradient GPU vs CPU, determinism]\n");
  const enc::BertCfg c{3, 20, 4, 16, 96, 1e-12f};  // hidden 64
  enc::BertW w = enc::make_bert_weights(c, 5);
  Tensor x = Tensor::randn({c.rows(), c.hid()}, 41, 1.0f), lt({c.B}, std::vector<float>{20.0f, 11.0f, 3.0f}), wt = Tensor::randn({c.rows(), c.hid()}, 42, 1.0f);
  // pooled-style loss: padded rows carry no gradient
  for (int b = 0; b < c.B; ++b)
    for (int t = static_cast<int>(lt[static_cast<size_t>(b)]); t < c.T; ++t)
      for (int j = 0; j < c.hid(); ++j) wt[static_cast<size_t>((b * c.T + t) * c.hid() + j)] = 0.0f;
  eg::LayerGraph lg = eg::layer_graph(c, w);
  const std::map<std::string, const Tensor*> weights = {{"Wq", &w.Wq}, {"bq", &w.bq}, {"Wk", &w.Wk}, {"bk", &w.bk}, {"Wv", &w.Wv}, {"bv", &w.bv}, {"Wo", &w.Wo}, {"bo", &w.bo},
                                                        {"g1", &w.g1}, {"be1", &w.be1}, {"W1", &w.W1}, {"bi", &w.bi}, {"W2", &w.W2}, {"bo2", &w.bo2}, {"g2", &w.g2}, {"be2", &w.be2}};
  eg::Values vals = {{"x", x}, {"lens", lt}};
  for (const auto& [n, t] : weights) vals[n] = *t;
  const eg::Grads a = gpu_grads(lg.g, lg.y, vals, wt), b = cpu_grads(lg.g, lg.y, vals, wt);
  // relative to each tensor's largest element (the key bias has gradient 0 analytically: noise next to the others)
  double gmax = 1e-12, worst = 0;
  std::string worst_name;
  for (const auto& [name, t] : b) for (size_t i = 0; i < t.numel(); ++i) gmax = std::max(gmax, std::fabs(static_cast<double>(t[i])));
  for (const auto& [name, t] : b) {
    double mx = 1e-2 * gmax, e = 0;
    for (size_t i = 0; i < t.numel(); ++i) mx = std::max(mx, std::fabs(static_cast<double>(t[i])));
    for (size_t i = 0; i < t.numel(); ++i) e = std::max(e, std::fabs(static_cast<double>(a.at(name)[i]) - t[i]));
    if (e / mx > worst) { worst = e / mx; worst_name = name; }
  }
  check(worst < 2e-3 && a.size() == 17, "layer: " + std::to_string(a.size()) + " gradients GPU vs CPU, worst " + sci(worst) + " (" + worst_name + "), relative to each tensor's largest element");
  const eg::Grads a2 = gpu_grads(lg.g, lg.y, vals, wt);
  bool same = a.size() == a2.size();
  for (const auto& [name, t] : a) same = same && bit_equal(t, a2.at(name));
  check(same, "two GPU runs of the layer's backward are bit-identical (" + std::to_string(a.size()) + " gradients)");
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  g_dev = dev.get();
  std::printf("device: %s\n", dev->name().c_str());
  try {
    goldens();
    layernorm_parity();
    layernorm_extreme();
    gelu_parity();
    attn_parity();
    attn_edge_cases();
    layer_parity();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    return 1;
  }
  if (eg::g_fail) { std::printf("\n%d FAILED\n", eg::g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
