#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "backends/cpu/ops.h"
#include "runtime/executor.h"
#include "tests/encoder_ref.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;

static void test_matmul_values() {
  Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
  Tensor y = cpu::matmul(a, b);
  const float expect[] = {58, 64, 139, 154};
  bool ok = y.dim(0) == 2 && y.dim(1) == 2;
  for (int i = 0; i < 4 && ok; ++i) ok = y[i] == expect[i];
  std::printf("%s %-28s\n", ok ? "ok  " : "FAIL", "matmul known values");
  if (!ok) ++g_failures;
}

static void test_shape_errors() {
  bool threw = false;
  try { cpu::matmul(Tensor({2, 3}), Tensor({2, 3})); } catch (const std::invalid_argument&) { threw = true; }
  std::printf("%s %-28s\n", threw ? "ok  " : "FAIL", "matmul rejects bad shapes");
  if (!threw) ++g_failures;
}

static void test_matmul_grad() {
  Tensor a = Tensor::randn({3, 4}, 1), b = Tensor::randn({4, 5}, 2), w = Tensor::randn({3, 5}, 3);
  Tensor da, db;
  cpu::matmul_backward(a, b, w, da, db);
  gradcheck("matmul dA", a, [&](const Tensor& x) { return weighted_sum(cpu::matmul(x, b), w); }, da);
  gradcheck("matmul dB", b, [&](const Tensor& x) { return weighted_sum(cpu::matmul(a, x), w); }, db);
}

static void test_bias_grad() {
  Tensor x = Tensor::randn({4, 3}, 4), bias = Tensor::randn({3}, 5), w = Tensor::randn({4, 3}, 6);
  Tensor dx, db;
  cpu::add_bias_backward(w, dx, db);
  gradcheck("add_bias dX", x, [&](const Tensor& t) { return weighted_sum(cpu::add_bias(t, bias), w); }, dx);
  gradcheck("add_bias dBias", bias, [&](const Tensor& t) { return weighted_sum(cpu::add_bias(x, t), w); }, db);
}

static void test_activations_grad() {
  Tensor x = Tensor::randn({4, 5}, 7), w = Tensor::randn({4, 5}, 8);
  for (size_t i = 0; i < x.numel(); ++i)  // keep away from the ReLU kink at 0
    if (std::fabs(x[i]) < 0.1f) x[i] += 0.3f;
  gradcheck("relu", x, [&](const Tensor& t) { return weighted_sum(cpu::relu(t), w); }, cpu::relu_backward(x, w));
  Tensor y = cpu::tanh_(x);
  gradcheck("tanh", x, [&](const Tensor& t) { return weighted_sum(cpu::tanh_(t), w); }, cpu::tanh_backward(y, w));
}

static void test_losses_grad() {
  Tensor p = Tensor::randn({4, 3}, 9), t = Tensor::randn({4, 3}, 10);
  gradcheck("mse", p, [&](const Tensor& x) { return cpu::mse_loss(x, t); }, cpu::mse_loss_backward(p, t));
  std::vector<int32_t> labels = {0, 2, 1, 2};
  Tensor lg = Tensor::randn({4, 3}, 11);
  gradcheck("softmax_ce", lg, [&](const Tensor& x) { return cpu::softmax_ce_loss(x, labels); },
            cpu::softmax_ce_backward(lg, labels));
  Tensor big({1, 3}, {1000.0f, 0.0f, -1000.0f});  // stability: must not be inf/nan
  const float l = cpu::softmax_ce_loss(big, {0});
  const bool ok = std::isfinite(l) && l < 1e-3f;
  std::printf("%s %-28s\n", ok ? "ok  " : "FAIL", "softmax_ce large logits");
  if (!ok) ++g_failures;
}

// ---- encoder ops (LayerNorm, Gelu, AttnBidir): CPU executor against double-precision references ----------------------
// Error metric: |got - ref| / max(|ref|, floor); floor 1 for O(1) outputs, 1e-30 for GELU (relative everywhere).
namespace enc = aic::test::enc;
using enc::AttnCase;
using enc::lens_sets;
using enc::scribble_padding;

static void ok(bool good, const std::string& name) {
  std::printf("%s %s\n", good ? "ok  " : "FAIL", name.c_str());
  if (!good) ++g_failures;
}
static double g_worst_ln = 0, g_worst_gelu = 0, g_worst_attn = 0, g_worst_layer = 0;
static const double kRefTol = 1e-5;  // CPU executor vs the double reference

static Tensor randt(std::vector<int64_t> shape, uint64_t seed, float scale = 1.0f) { return Tensor::randn(std::move(shape), seed, scale); }
static Tensor vec_t(const std::vector<float>& v) { return Tensor({static_cast<int64_t>(v.size())}, v); }

// Runs `out` of a forward-only program; the caller binds params/inputs first through `bind`.
template <class Bind>
static Tensor run_cpu(const Graph& g, int out, Bind bind) {
  Executor ex(compile(g, out, {}, 16, false));
  bind(ex);
  ex.run();
  Tensor t(g.node(out).shape);
  std::memcpy(t.data(), ex.value(out), sizeof(float) * t.numel());
  return t;
}

static void test_layernorm() {
  double worst = 0;
  for (int64_t H : {7, 32, 384, 1000})
    for (float eps : {1e-12f, 1e-5f}) {
      const int64_t R = 12;
      Tensor x = enc::ln_rows(R, H, 100 + H), gamma = randt({H}, 7 + H, 0.3f), beta = randt({H}, 8 + H, 0.5f);
      for (int64_t j = 0; j < H; ++j) gamma[j] += 1.0f;
      Graph g;
      const int xi = g.input({R, H}, "x"), gi = g.param({H}, "gamma", false), bi = g.param({H}, "beta", false);
      const int out = g.layer_norm(xi, gi, bi, eps);
      Tensor y = run_cpu(g, out, [&](Executor& ex) { ex.param(gi) = gamma; ex.param(bi) = beta; ex.set_input(xi, x); });
      const double err = enc::max_err(y.data(), enc::ref_layernorm(enc::to_d(x), enc::to_d(gamma), enc::to_d(beta), R, H, eps));
      bool const_rows_exact = true;  // a constant row has zero variance: the output is exactly beta
      for (int64_t r = 4; r < R; r += 6) for (int64_t j = 0; j < H; ++j) const_rows_exact = const_rows_exact && y[r * H + j] == beta[j];
      worst = std::max(worst, err);
      char name[160];
      std::snprintf(name, sizeof name, "layernorm H=%-4lld eps=%.0e: max err vs double %.2e, constant rows == beta", (long long)H, eps, err);
      ok(err < kRefTol && const_rows_exact, name);
    }
  g_worst_ln = worst;
  // Sensitivity of the test data: the E[x^2]-E[x]^2 shortcut in float (what the spec forbids) must visibly fail on the
  // row around 1000, otherwise these rows would not prove anything about the two-pass formula.
  const int64_t H = 1000;
  Tensor x = enc::ln_rows(6, H, 100 + H);
  float s = 0, s2 = 0;
  for (int64_t j = 0; j < H; ++j) { const float v = x[3 * H + j]; s += v; s2 += v * v; }
  const float mean = s / H, var_short = s2 / H - mean * mean;
  double sum = 0, ss = 0;
  for (int64_t j = 0; j < H; ++j) sum += x[3 * H + j];
  for (int64_t j = 0; j < H; ++j) { const double d = x[3 * H + j] - sum / H; ss += d * d; }
  char name[160];
  std::snprintf(name, sizeof name, "layernorm test rows defeat the E[x^2]-E[x]^2 shortcut (float var %.2e vs true %.2e)", var_short, ss / H);
  ok(std::fabs(var_short - ss / H) > 0.5 * (ss / H), name);
}

static void test_gelu() {
  const int64_t N = 40001;
  Tensor x({N});
  for (int64_t i = 0; i < N; ++i) x[i] = static_cast<float>(-20.0 + 0.001 * static_cast<double>(i));
  Graph g;
  const int xi = g.input({N}, "x");
  const int out = g.gelu(xi);
  Tensor y = run_cpu(g, out, [&](Executor& ex) { ex.set_input(xi, x); });
  enc::Vec ref(N);
  for (int64_t i = 0; i < N; ++i) ref[static_cast<size_t>(i)] = enc::ref_gelu(x[i]);
  const double err = enc::max_err(y.data(), ref, 1e-30);
  g_worst_gelu = err;
  char name[160];
  std::snprintf(name, sizeof name, "gelu sweep -20..20 (%lld points): max rel err vs double %.2e", (long long)N, err);
  ok(err < kRefTol, name);

  // tiny values, signed zero, and the limits: gelu(x) ~ x/2 near 0; +-inf must not turn into NaN
  const float inf = std::numeric_limits<float>::infinity();
  Tensor t({12}, {1e-8f, -1e-8f, 1e-20f, -1e-20f, 1e-30f, -1e-30f, 0.0f, -0.0f, 20.0f, -20.0f, inf, -inf});
  Graph g2;
  const int ti = g2.input({12}, "t");
  const int tout = g2.gelu(ti);
  Tensor ty = run_cpu(g2, tout, [&](Executor& ex) { ex.set_input(ti, t); });
  bool tiny_ok = true;
  for (int i = 0; i < 6; ++i) tiny_ok = tiny_ok && std::fabs(ty[i] - 0.5f * t[i]) <= 1e-6f * std::fabs(0.5f * t[i]);
  ok(tiny_ok && ty[6] == 0.0f && ty[7] == 0.0f, "gelu tiny values: ~x/2 to 1e-6 relative, gelu(0) == 0");
  ok(ty[8] == 20.0f && std::fabs(ty[9]) < 1e-30f && ty[10] == inf && ty[11] == 0.0f, "gelu(+-20) and (+-inf): 20, ~0, +inf, 0 (no NaN)");

  // independent known values: gelu(x) = x * Phi(x)
  Tensor k({5}, {1.0f, -1.0f, 2.0f, -2.0f, 0.5f});
  const double expect[5] = {0.8413447460685429, -0.15865525393145707, 2.0 * 0.9772498680518208, -2.0 * 0.022750131948179195, 0.5 * 0.6914624612740131};
  Graph g3;
  const int ki = g3.input({5}, "k");
  const int kout = g3.gelu(ki);
  Tensor ky = run_cpu(g3, kout, [&](Executor& ex) { ex.set_input(ki, k); });
  bool known = true;
  for (int i = 0; i < 5; ++i) known = known && std::fabs(ky[i] - expect[i]) <= 2e-7 * std::fabs(expect[i]);
  ok(known, "gelu known values x*Phi(x) at +-1, +-2, 0.5");
}

static Tensor run_attn(const AttnCase& c, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& lens) {
  const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
  Graph g;
  const int qi = g.input({R, W}, "q"), ki = g.input({R, W}, "k"), vi = g.input({R, W}, "v"), li = g.input({c.B}, "lens");
  const int out = g.attn_bidir(qi, ki, vi, li, c.T, c.H, c.D);
  return run_cpu(g, out, [&](Executor& ex) { ex.set_input(qi, q); ex.set_input(ki, k); ex.set_input(vi, v); ex.set_input(li, lens); });
}

static void test_attn_bidir() {
  const AttnCase cases[] = {{2, 16, 12, 32}, {1, 5, 3, 8}, {3, 40, 4, 64}, {2, 130, 2, 32}, {1, 512, 2, 128}, {2, 64, 16, 64}};
  double worst = 0;
  for (const AttnCase& c : cases) {
    const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
    const Tensor q = randt({R, W}, 1 + c.T, 1.0f), k = randt({R, W}, 2 + c.T, 1.0f), v = randt({R, W}, 3 + c.T, 1.0f);
    auto sets = lens_sets(c);
    if (c.T >= 512) sets = {{512}, {301}};
    if (c.H == 16) sets = {{64, 33}, {1, 0}};
    double case_err = 0, mask_diff = 0;
    bool finite = true, zeros_ok = true, mask_ok = true, nan_ok = true;
    for (const auto& ls : sets) {
      const Tensor lens = vec_t(ls);
      const Tensor o = run_attn(c, q, k, v, lens);
      case_err = std::max(case_err, enc::max_err(o.data(), enc::ref_attn_bidir(enc::to_d(q), enc::to_d(k), enc::to_d(v), enc::to_d(lens), c.B, c.T, c.H, c.D)));
      finite = finite && enc::all_finite(o.data(), o.numel());
      for (int b = 0; b < c.B; ++b)
        if (ls[static_cast<size_t>(b)] == 0) for (int64_t i = 0; i < static_cast<int64_t>(c.T) * W; ++i) zeros_ok = zeros_ok && o[(b * c.T) * W + i] == 0.0f;
      // padding-mask property: rows t >= lens[b] of q/k/v are irrelevant to the valid rows (bit for bit), even NaN in k/v
      for (int variant = 0; variant < 2; ++variant) {
        Tensor q2 = q, k2 = k, v2 = v;
        scribble_padding(q2, c, ls, 1e4f, false);
        scribble_padding(k2, c, ls, 1e4f, variant == 1);
        scribble_padding(v2, c, ls, 1e4f, variant == 1);
        const Tensor o2 = run_attn(c, q2, k2, v2, lens);
        for (int b = 0; b < c.B; ++b)
          for (int t = 0; t < c.T; ++t)
            for (int64_t j = 0; j < W; ++j) {
              const int64_t i = (static_cast<int64_t>(b) * c.T + t) * W + j;
              if (t < static_cast<int>(ls[static_cast<size_t>(b)])) { mask_ok = mask_ok && o2[i] == o[i]; mask_diff = std::max(mask_diff, std::fabs(static_cast<double>(o2[i]) - o[i])); }
              else if (ls[static_cast<size_t>(b)] > 0) nan_ok = nan_ok && std::isfinite(o2[i]);  // padded query rows stay finite
            }
      }
    }
    worst = std::max(worst, case_err);
    char name[200];
    std::snprintf(name, sizeof name, "attn_bidir B=%d T=%-3d H=%-2d D=%-3d: max err vs double %.2e, finite, lens 0 -> zeros", c.B, c.T, c.H, c.D, case_err);
    ok(case_err < kRefTol && finite && zeros_ok, name);
    std::snprintf(name, sizeof name, "attn_bidir B=%d T=%-3d H=%-2d D=%-3d: padded q/k/v rows (garbage, NaN in k/v) change nothing", c.B, c.T, c.H, c.D);
    ok(mask_ok && nan_ok && mask_diff == 0.0, name);
  }
  g_worst_attn = worst;

  // sequences never mix: rewriting all of sequence 1 leaves sequence 0 bit-identical
  {
    const AttnCase c{2, 16, 4, 32};
    const int64_t W = c.H * c.D, half = static_cast<int64_t>(c.T) * W;
    Tensor q = randt({32, W}, 11), k = randt({32, W}, 12), v = randt({32, W}, 13);
    const Tensor lens = vec_t({16, 16});
    const Tensor a = run_attn(c, q, k, v, lens);
    Tensor q2 = q, k2 = k, v2 = v;
    for (int64_t i = half; i < 2 * half; ++i) { q2[i] = -3.0f * q[i]; k2[i] += 5.0f; v2[i] = 100.0f; }
    const Tensor b = run_attn(c, q2, k2, v2, lens);
    bool same = true;
    for (int64_t i = 0; i < half; ++i) same = same && a[i] == b[i];
    ok(same, "attn_bidir: another sequence in the batch cannot influence this one");
  }
  // analytic case: all keys equal (k = 0) means uniform attention, so every row (padded ones too) is the mean of the valid v rows
  {
    const AttnCase c{2, 10, 3, 8};
    const int64_t W = c.H * c.D;
    Tensor q = randt({20, W}, 21), k({20, W}), v = randt({20, W}, 23);
    const std::vector<float> ls{7, 3};
    const Tensor o = run_attn(c, q, k, v, vec_t(ls));
    double err = 0;
    for (int b = 0; b < c.B; ++b)
      for (int t = 0; t < c.T; ++t)
        for (int64_t j = 0; j < W; ++j) {
          double mean = 0;
          for (int s = 0; s < static_cast<int>(ls[static_cast<size_t>(b)]); ++s) mean += v[(static_cast<int64_t>(b) * c.T + s) * W + j];
          mean /= ls[static_cast<size_t>(b)];
          err = std::max(err, std::fabs(o[(static_cast<int64_t>(b) * c.T + t) * W + j] - mean));
        }
    char name[100];
    std::snprintf(name, sizeof name, "attn_bidir equal keys -> mean of the valid v rows (max abs err %.1e)", err);
    ok(err < 1e-6, name);
  }
  // stability: logits of several hundred (exp overflows in float without the row-max subtraction)
  {
    const AttnCase c{2, 16, 4, 32};
    const int64_t R = 32, W = 128;
    const Tensor q = randt({R, W}, 31, 10.0f), k = randt({R, W}, 32, 10.0f), v = randt({R, W}, 33);
    const Tensor lens = vec_t({16, 9});
    const Tensor o = run_attn(c, q, k, v, lens);
    const double err = enc::max_err(o.data(), enc::ref_attn_bidir(enc::to_d(q), enc::to_d(k), enc::to_d(v), enc::to_d(lens), c.B, c.T, c.H, c.D));
    g_worst_attn = std::max(g_worst_attn, err);
    char name[100];
    std::snprintf(name, sizeof name, "attn_bidir large logits (~+-300): finite, max err vs double %.2e", err);
    ok(err < kRefTol && enc::all_finite(o.data(), o.numel()), name);
  }
  // the float count is rounded and clamped: > T means T, negative or NaN means 0
  {
    const AttnCase c{3, 8, 2, 16};
    const Tensor q = randt({24, 32}, 41), k = randt({24, 32}, 42), v = randt({24, 32}, 43);
    const Tensor a = run_attn(c, q, k, v, vec_t({13.0f, -2.0f, std::numeric_limits<float>::quiet_NaN()}));
    const Tensor b = run_attn(c, q, k, v, vec_t({8.0f, 0.0f, 0.0f}));
    bool same = true;
    for (size_t i = 0; i < a.numel(); ++i) same = same && a[i] == b[i];
    ok(same, "attn_bidir lens are clamped to 0..T (13 -> T, -2 and NaN -> 0)");
  }
}

// One BERT layer: attn_bidir + matmul(trans_b) + add_bias + add + layer_norm + gelu against the double reference.
static void test_bert_layer() {
  // the last one has MiniLM-L12's layer shape (hidden 384 = 12 heads x 32, ffn 1536)
  const enc::BertCfg cfgs[] = {{2, 16, 4, 32, 256, 1e-12f}, {3, 5, 2, 8, 40, 1e-12f}, {2, 12, 2, 16, 64, 1e-5f}, {2, 24, 12, 32, 1536, 1e-12f}};
  const std::vector<std::vector<float>> lens_of = {{16, 9}, {5, 2, 0}, {12, 1}, {24, 17}};
  for (size_t ci = 0; ci < 4; ++ci) {
    const enc::BertCfg& c = cfgs[ci];
    const enc::BertW w = enc::make_bert_weights(c, 5 + ci);
    for (int as_params = 0; as_params < 2; ++as_params) {
      enc::BertGraph bg = enc::build_bert_layer(c, w, as_params);
      Tensor x = randt({c.rows(), c.hid()}, 77 + ci);
      const Tensor lens = vec_t(lens_of[ci]);
      Tensor y = run_cpu(bg.g, bg.out, [&](Executor& ex) {
        for (auto& [id, t] : bg.weights) { if (as_params) ex.param(id) = *t; else ex.set_input(id, *t); }
        ex.set_input(bg.x, x); ex.set_input(bg.lens, lens);
      });
      const double err = enc::max_err(y.data(), enc::ref_bert_layer(c, w, enc::to_d(x), enc::to_d(lens)));
      g_worst_layer = std::max(g_worst_layer, err);
      char name[200];
      std::snprintf(name, sizeof name, "bert layer B=%d T=%d heads=%d D=%d ffn=%d (weights as %s): max err vs double %.2e", c.B, c.T, c.nh, c.D, c.ffn, as_params ? "params" : "inputs", err);
      ok(err < kRefTol && enc::all_finite(y.data(), y.numel()), name);
    }
  }
}

static bool throws_rt(const std::function<void()>& f, const char* needle) {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}

static void test_encoder_errors() {
  Graph g;
  const int x = g.input({6, 8}, "x"), gm = g.param({8}, "g", false), bt = g.param({8}, "b", false), bad = g.param({7}, "bad", false);
  ok(throws_rt([&] { g.layer_norm(x, bad, bt, 1e-12f); }, "gamma"), "layer_norm rejects a wrong gamma size (runtime_error names gamma)");
  ok(throws_rt([&] { g.layer_norm(x, gm, bad, 1e-12f); }, "beta"), "layer_norm rejects a wrong beta size (runtime_error names beta)");
  ok(throws_rt([&] { g.layer_norm(g.input({2, 3, 8}), gm, bt, 1e-12f); }, "layer_norm"), "layer_norm rejects a rank-3 input");
  ok(throws_rt([&] { g.layer_norm(x, gm, bt, -1.0f); }, "eps") && throws_rt([&] { g.layer_norm(x, gm, bt, std::nanf("")); }, "eps"), "layer_norm rejects negative / NaN eps");
  const int q = g.input({12, 32}, "q"), k = g.input({12, 32}, "k"), lens = g.input({3}, "lens");
  ok(throws_rt([&] { g.attn_bidir(q, k, k, lens, 4, 4, 9); }, "attn_bidir"), "attn_bidir rejects H*D != columns");
  ok(throws_rt([&] { g.attn_bidir(q, k, k, lens, 5, 4, 8); }, "multiple of T"), "attn_bidir rejects rows not divisible by T");
  ok(throws_rt([&] { g.attn_bidir(q, g.input({12, 16}), k, lens, 4, 4, 8); }, "k and v"), "attn_bidir rejects a k/v shape mismatch");
  ok(throws_rt([&] { g.attn_bidir(q, k, k, g.input({4}), 4, 4, 8); }, "lens"), "attn_bidir rejects lens of the wrong length");
  ok(throws_rt([&] { g.attn_bidir(q, k, k, g.input({3, 1}), 4, 4, 8); }, "lens"), "attn_bidir rejects a rank-2 lens");
  ok(throws_rt([&] { g.attn_bidir(q, k, k, lens, 0, 4, 8); }, "positive"), "attn_bidir rejects T = 0");
  ok(std::strcmp(op_name(Op::LayerNorm), "LayerNorm") == 0 && std::strcmp(op_name(Op::Gelu), "Gelu") == 0 && std::strcmp(op_name(Op::AttnBidir), "AttnBidir") == 0,
     "op_name knows LayerNorm, Gelu, AttnBidir");

  // autodiff: a trainable value upstream of an encoder op gets its gradient through the op's backward rule
  auto upstream = [&](const char* which) {
    Graph h;
    const int xi = h.input({4, 8}, "x"), w = h.param({8, 8}, "w"), lb = h.input({4}, "labels");
    const int hid = h.matmul(xi, w);
    int y = 0;
    if (std::strcmp(which, "LayerNorm") == 0) y = h.layer_norm(hid, h.param({8}, "g", false), h.param({8}, "b", false), 1e-12f);
    else if (std::strcmp(which, "Gelu") == 0) y = h.gelu(hid);
    else y = h.attn_bidir(hid, hid, hid, h.input({2}, "lens"), 2, 2, 4);
    const int loss = h.softmax_ce(y, lb);
    return std::pair<Graph, int>(std::move(h), loss);
  };
  // (the three encoder ops had no backward when this test was written and autodiff had to stop with an error; they have one now
  // (compiler/autodiff_encoder.cpp, tests/test_encoder_grad.cpp), so the same graphs must now compile to a gradient of w)
  for (const char* op : {"LayerNorm", "Gelu", "AttnBidir"}) {
    auto [h, loss] = upstream(op);
    bool compiled = true;
    Program pr;
    try { pr = compile(h, loss); } catch (const std::exception&) { compiled = false; }
    ok(compiled && pr.param_grads.size() == 1 && h.node(pr.param_grads[0].first).name == "w", std::string("autodiff reaching ") + op + " now yields a gradient for the trainable weight");
  }
  // a frozen encoder in front of a trainable head is the real use: autodiff never reaches the encoder ops
  {
    Graph h;
    const int xi = h.input({4, 8}, "x"), lb = h.input({4}, "labels"), lens = h.input({2}, "lens");
    const int a = h.attn_bidir(xi, xi, xi, lens, 2, 2, 4);
    const int n = h.gelu(h.layer_norm(a, h.param({8}, "g", false), h.param({8}, "b", false), 1e-12f));
    const int head = h.param({8, 3}, "head");
    const int loss = h.softmax_ce(h.matmul(n, head), lb);
    Executor ex(compile(h, loss));
    ok(ex.program().param_grads.size() == 1, "frozen encoder ops + trainable head compile (gradient only for the head)");
  }
}

// The planner must treat the encoder ops like any other: no two values that are alive at once may share memory.
static void test_encoder_planner() {
  const enc::BertCfg c{2, 16, 4, 32, 256, 1e-12f};
  const enc::BertW w = enc::make_bert_weights(c, 3);
  enc::BertGraph bg = enc::build_bert_layer(c, w, true);
  const Program p = compile(bg.g, bg.out, {}, 16, false);
  const Graph& G = p.graph;
  const int n = static_cast<int>(G.size());
  std::vector<int> last(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) last[static_cast<size_t>(i)] = i;
  for (int i = 0; i < n; ++i) for (int in : G.node(i).in) last[static_cast<size_t>(in)] = std::max(last[static_cast<size_t>(in)], i);
  last[static_cast<size_t>(bg.out)] = n;
  bool overlap = false;
  int shared = 0;
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b) {
      if (p.plan.offset[static_cast<size_t>(a)] < 0 || p.plan.offset[static_cast<size_t>(b)] < 0) continue;
      const int64_t as = p.plan.offset[static_cast<size_t>(a)], ae = as + numel_of(G.node(a).shape), bs = p.plan.offset[static_cast<size_t>(b)], be = bs + numel_of(G.node(b).shape);
      const bool touch = as < be && bs < ae;
      if (last[static_cast<size_t>(a)] < b) shared += touch;  // disjoint lifetimes: sharing is allowed (and wanted)
      else if (touch) overlap = true;
    }
  char name[200];
  std::snprintf(name, sizeof name, "planner on a BERT layer: live values never overlap (%d dead buffers reused), arena %.0f%% of naive", shared,
                100.0 * static_cast<double>(p.plan.arena_floats) / static_cast<double>(p.plan.naive_floats));
  ok(!overlap && p.plan.arena_floats < p.plan.naive_floats, name);
}

static void test_encoder_ops() {
  test_layernorm();
  test_gelu();
  test_attn_bidir();
  test_bert_layer();
  test_encoder_errors();
  test_encoder_planner();
  std::printf("     encoder ops, worst error vs double: LayerNorm %.2e, Gelu %.2e, AttnBidir %.2e, BERT layer %.2e (limit %.0e)\n",
              g_worst_ln, g_worst_gelu, g_worst_attn, g_worst_layer, kRefTol);
}

int main() {
  test_matmul_values();
  test_shape_errors();
  test_matmul_grad();
  test_bias_grad();
  test_activations_grad();
  test_losses_grad();
  test_encoder_ops();
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
