// CPU tests of the encoder backward (LayerNorm, exact GELU, bidirectional masked attention; compiler/autodiff_encoder.cpp and
// backends/cpu/kernels_encoder.cpp):
//   1. PyTorch goldens (tests/data/encoder_grad, scripts/make_encoder_grad_fixture.py): float64 torch.autograd gradients
//   2. float64 central finite differences of the independent double-precision references of tests/encoder_ref.h
//   3. a whole BERT encoder layer (post-LN, GELU, padded batch) against finite differences of its double reference
//   4. edge cases: T = 1, lens = 0, nearly constant rows with eps = 1e-12, huge activations, junk / NaN in padded rows
//   5. the memory planner keeps every forward value the backward reads alive; determinism
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>

#include "runtime/executor.h"
#include "tests/encoder_grad_suite.h"

using namespace aic;
namespace eg = aic::test::eg;
namespace enc = aic::test::enc;
using eg::check;

// ---- CPU gradient function (eg::cpu_exec of the shared suite) ----------------------------------------------------------------
static const eg::GradFn cpu_grads = eg::make_grad_fn(eg::cpu_exec);

// ---- finite differences ---------------------------------------------------------------------------------------------------
using Vec = enc::Vec;
// Central difference of f at x, element by element; step(i) is the step of element i. The evaluation point is rounded to float
// (the analytic gradient belongs to the float input), so the quotient uses the actual difference of the rounded points.
static Vec fd_grad(const std::function<double(const Vec&)>& f, const Vec& x, const std::function<double(size_t)>& step) {
  Vec g(x.size());
  Vec p = x;
  for (size_t i = 0; i < x.size(); ++i) {
    const double h = step(i);
    const double hi = static_cast<double>(static_cast<float>(x[i] + h)), lo = static_cast<double>(static_cast<float>(x[i] - h));
    p[i] = hi; const double fp = f(p);
    p[i] = lo; const double fm = f(p);
    p[i] = x[i];
    g[i] = (fp - fm) / (hi - lo);
  }
  return g;
}
static double wsum(const Vec& y, const Vec& w) {
  long double s = 0;
  for (size_t i = 0; i < y.size(); ++i) s += static_cast<long double>(y[i]) * w[i];
  return static_cast<double>(s);
}
// max |got - fd| / max(|fd|, floor)
static double err_vs(const Tensor& got, const Vec& fd, double floor) { return enc::max_err(got.data(), fd, floor); }
// max |got - fd| relative to the largest |fd| of the tensor (for gradients whose elements span orders of magnitude)
static double err_norm(const Tensor& got, const Vec& fd) {
  double mx = 1e-12, e = 0;
  for (double v : fd) mx = std::max(mx, std::fabs(v));
  for (size_t i = 0; i < fd.size(); ++i) e = std::max(e, std::fabs(static_cast<double>(got[i]) - fd[i]));
  return e / mx;
}
static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.1e", v); return b; }

// ---- 2. finite-difference gradchecks of the three ops ----------------------------------------------------------------------
static void fd_layernorm() {
  std::printf("[layernorm: float64 finite differences]\n");
  struct C { int R, H; float eps; const char* what; bool mixed; };
  for (const C& c : {C{6, 16, 1e-12f, "eps 1e-12, ordinary rows", false}, C{12, 24, 1e-12f, "eps 1e-12, rows from ordinary to variance << eps", true},
                     C{5, 40, 1e-5f, "eps 1e-5", false}, C{4, 1, 1e-12f, "H = 1", false}, C{7, 3, 1e-2f, "H = 3, eps 1e-2", false}}) {
    Tensor x = c.mixed ? enc::ln_rows(c.R, c.H, 11) : Tensor::randn({c.R, c.H}, 11, 1.5f);
    Tensor gamma = Tensor::randn({c.H}, 12, 0.3f), beta = Tensor::randn({c.H}, 13, 0.2f), w = Tensor::randn({c.R, c.H}, 14, 1.0f);
    for (int j = 0; j < c.H; ++j) gamma[static_cast<size_t>(j)] += 1.0f;
    eg::OpGraph o = eg::ln_graph(c.R, c.H, c.eps);
    const eg::Grads got = cpu_grads(o.g, o.y, {{"x", x}, {"gamma", gamma}, {"beta", beta}}, w);
    const Vec xd = enc::to_d(x), gd = enc::to_d(gamma), bd = enc::to_d(beta), wd = enc::to_d(w);
    auto f_x = [&](const Vec& v) { return wsum(enc::ref_layernorm(v, gd, bd, c.R, c.H, c.eps), wd); };
    auto f_g = [&](const Vec& v) { return wsum(enc::ref_layernorm(xd, v, bd, c.R, c.H, c.eps), wd); };
    auto f_b = [&](const Vec& v) { return wsum(enc::ref_layernorm(xd, gd, v, c.R, c.H, c.eps), wd); };
    // step per element: a small fraction of the row's own scale sqrt(var + eps), so rows with var ~ eps are probed where they bend
    Vec scale(static_cast<size_t>(c.R));
    for (int r = 0; r < c.R; ++r) {
      long double m = 0, v = 0;
      for (int j = 0; j < c.H; ++j) m += xd[static_cast<size_t>(r * c.H + j)];
      m /= c.H;
      for (int j = 0; j < c.H; ++j) { const long double d = xd[static_cast<size_t>(r * c.H + j)] - m; v += d * d; }
      scale[static_cast<size_t>(r)] = static_cast<double>(std::sqrt(v / c.H + static_cast<long double>(c.eps)));
    }
    // the input has float resolution: a step below ~2 float ulps of the value would round away, so never go below that
    auto step_x = [&](size_t i) { return std::max(1e-4 * scale[i / static_cast<size_t>(c.H)], 4.0 * std::fabs(xd[i]) * 1.2e-7 + 1e-30); };
    // A row whose float spacing is not much finer than its own scale sqrt(var + eps) (var ~ eps, or a large offset) cannot be probed
    // by a finite difference of float inputs: the step is a visible fraction of the scale and the secant is not the derivative. Those
    // rows are covered by the closed form of edge_cases() and by the torch golden ln_mixed_eps1e-12; the rest are compared here.
    std::vector<bool> probeable(static_cast<size_t>(c.R));
    int skipped = 0;
    for (int r = 0; r < c.R; ++r) {
      probeable[static_cast<size_t>(r)] = step_x(static_cast<size_t>(r * c.H)) < 1e-3 * scale[static_cast<size_t>(r)];
      skipped += probeable[static_cast<size_t>(r)] ? 0 : 1;
    }
    const Vec fx = fd_grad(f_x, xd, step_x);
    double ex = 0;
    for (size_t i = 0; i < fx.size(); ++i)
      if (probeable[i / static_cast<size_t>(c.H)]) ex = std::max(ex, std::fabs(static_cast<double>(got.at("x")[i]) - fx[i]) / std::max(std::fabs(fx[i]), 1.0));
    const double eg_ = err_vs(got.at("gamma"), fd_grad(f_g, gd, [](size_t) { return 1e-3; }), 1.0);
    const double eb = err_vs(got.at("beta"), fd_grad(f_b, bd, [](size_t) { return 1e-3; }), 1.0);
    check(ex < 2e-4 && eg_ < 2e-4 && eb < 2e-4 && (c.mixed || c.H == 1 ? skipped > 0 : skipped == 0),
          std::string("layernorm ") + c.what + ": dx " + sci(ex) + " dgamma " + sci(eg_) + " dbeta " + sci(eb) + (skipped ? " (" + std::to_string(skipped) + " of " + std::to_string(c.R) + " rows not probeable by FD, see closed form)" : ""));
  }
}

// The GeluGrad node run on its own (forward-only program): dx = gelu'(x) * dy for arbitrary x and dy.
static Tensor gelu_grad_direct(const Tensor& x, const Tensor& dy) {
  Graph g;
  const int xi = g.input(x.shape(), "x"), di = g.input(dy.shape(), "dy");
  const int out = g.add_node(Op::GeluGrad, {xi, di}, x.shape());
  Executor ex(compile(g, out, {}, 16, false));
  ex.set_input(xi, x);
  ex.set_input(di, dy);
  ex.run();
  Tensor r(x.shape());
  std::memcpy(r.data(), ex.value(out), r.numel() * sizeof(float));
  return r;
}

static void fd_gelu() {
  std::printf("[gelu: float64 finite differences]\n");
  const int n = 241;
  Tensor x({n}), w = Tensor::randn({n}, 21, 1.0f);
  for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = -12.0f + 24.0f * static_cast<float>(i) / (n - 1);
  eg::OpGraph o = eg::gelu_graph(n);
  const eg::Grads got = cpu_grads(o.g, o.y, {{"x", x}}, w);
  const Vec xd = enc::to_d(x), wd = enc::to_d(w);
  Vec g(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {  // d/dx of ref_gelu, through the independent long-double formula
    const double h = 1e-4, xi = xd[static_cast<size_t>(i)];
    g[static_cast<size_t>(i)] = wd[static_cast<size_t>(i)] * (enc::ref_gelu(xi + h) - enc::ref_gelu(xi - h)) / (2 * h);
  }
  const double e = err_vs(got.at("x"), g, 1.0);
  check(e < 1e-6, "gelu dx over [-12, 12] against central differences of the long double reference: " + sci(e));
  // large activations: the derivative tends to 1 / 0 and must stay finite; +-inf gives the limits, NaN stays NaN. The GeluGrad node
  // is run directly with dy = 1: through a loss the target would have to carry dy next to y ~ 1e30, and float cannot.
  Tensor big({10}, std::vector<float>{-1e4f, -1e3f, -100.0f, -40.0f, 40.0f, 100.0f, 1e3f, 1e4f, 1e30f, -1e30f});
  const Tensor gb = gelu_grad_direct(big, Tensor({10}, 1.0f));
  bool ok = true;
  for (size_t i = 0; i < 10; ++i) ok = ok && std::isfinite(gb[i]) && std::fabs(gb[i] - (big[i] > 0 ? 1.0f : 0.0f)) < 1e-6f;
  check(ok, "gelu derivative at |x| >= 40 is 1 / 0 (finite), also for 1e30");
  Tensor inf({4}, std::vector<float>{INFINITY, -INFINITY, 0.0f, NAN});
  const Tensor gi = gelu_grad_direct(inf, Tensor({4}, 1.0f));
  check(gi[0] == 1.0f && gi[1] == 0.0f && std::fabs(gi[2] - 0.5f) < 1e-7f && std::isnan(gi[3]), "gelu derivative: +inf -> 1, -inf -> 0, 0 -> 0.5, NaN -> NaN");
  // a zero dy gives exactly zero (including at x = 40 where Phi(x) = 1)
  const Tensor gz = gelu_grad_direct(Tensor({3}, std::vector<float>{0.3f, 40.0f, -40.0f}), Tensor({3}, 0.0f));
  check(gz[0] == 0.0f && gz[1] == 0.0f && gz[2] == 0.0f, "gelu derivative with dy = 0 is exactly 0");
}

static void fd_attn() {
  std::printf("[attn_bidir: float64 finite differences]\n");
  for (const enc::AttnCase& c : {enc::AttnCase{1, 1, 1, 4}, enc::AttnCase{2, 6, 2, 8}, enc::AttnCase{3, 5, 3, 4}, enc::AttnCase{2, 9, 2, 16}, enc::AttnCase{1, 40, 2, 8}}) {
    for (const std::vector<float>& lens : enc::lens_sets(c)) {
      const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
      Tensor q = Tensor::randn({R, W}, 31, 1.0f), k = Tensor::randn({R, W}, 32, 1.0f), v = Tensor::randn({R, W}, 33, 1.0f), w = Tensor::randn({R, W}, 34, 1.0f);
      Tensor lt({c.B});
      for (int b = 0; b < c.B; ++b) lt[static_cast<size_t>(b)] = lens[static_cast<size_t>(b)];
      eg::OpGraph o = eg::attn_graph(c.B, c.T, c.H, c.D);
      const eg::Grads got = cpu_grads(o.g, o.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}}, w);
      const Vec qd = enc::to_d(q), kd = enc::to_d(k), vd = enc::to_d(v), wd = enc::to_d(w), ld = enc::to_d(lt);
      auto f = [&](const Vec& a, const Vec& b, const Vec& cc) { return wsum(enc::ref_attn_bidir(a, b, cc, ld, c.B, c.T, c.H, c.D), wd); };
      const auto st = [](size_t) { return 1e-5; };
      const double eq = err_vs(got.at("q"), fd_grad([&](const Vec& a) { return f(a, kd, vd); }, qd, st), 1.0);
      const double ek = err_vs(got.at("k"), fd_grad([&](const Vec& a) { return f(qd, a, vd); }, kd, st), 1.0);
      const double ev = err_vs(got.at("v"), fd_grad([&](const Vec& a) { return f(qd, kd, a); }, vd, st), 1.0);
      bool pad0 = true;  // exact zeros for padded key rows
      for (int b = 0; b < c.B; ++b)
        for (int s = static_cast<int>(lens[static_cast<size_t>(b)]); s < c.T; ++s)
          for (int j = 0; j < W; ++j) pad0 = pad0 && got.at("k")[static_cast<size_t>((b * c.T + s) * W + j)] == 0.0f && got.at("v")[static_cast<size_t>((b * c.T + s) * W + j)] == 0.0f;
      std::string ls;
      for (float l : lens) ls += (ls.empty() ? "" : ",") + std::to_string(static_cast<int>(l));
      char buf[200];
      std::snprintf(buf, sizeof buf, "B=%d T=%d H=%d D=%d lens=[%s]: dq %.1e dk %.1e dv %.1e, padded dk/dv exactly 0: %s", c.B, c.T, c.H, c.D, ls.c_str(), eq, ek, ev, pad0 ? "yes" : "NO");
      check(eq < 2e-5 && ek < 2e-5 && ev < 2e-5 && pad0, buf);
    }
  }
}

// ---- 3. a whole encoder layer ---------------------------------------------------------------------------------------------
static void fd_layer() {
  std::printf("[a BERT encoder layer: gradients of the input and of every weight vs finite differences of the double reference]\n");
  const enc::BertCfg c{2, 5, 2, 8, 24, 1e-12f};  // B T heads D ffn eps (hidden 16)
  enc::BertW w = enc::make_bert_weights(c, 5);
  Tensor x = Tensor::randn({c.rows(), c.hid()}, 41, 1.0f), lt({c.B}, std::vector<float>{5.0f, 3.0f}), wt = Tensor::randn({c.rows(), c.hid()}, 42, 1.0f);
  // padded rows of the second sequence: the loss does not read them (what a pooled / masked loss does)
  for (int t = 3; t < 5; ++t) for (int j = 0; j < c.hid(); ++j) wt[static_cast<size_t>((5 + t) * c.hid() + j)] = 0.0f;
  eg::LayerGraph lg = eg::layer_graph(c, w);
  const std::map<std::string, const Tensor*> weights = {{"Wq", &w.Wq}, {"bq", &w.bq}, {"Wk", &w.Wk}, {"bk", &w.bk}, {"Wv", &w.Wv}, {"bv", &w.bv}, {"Wo", &w.Wo}, {"bo", &w.bo},
                                                        {"g1", &w.g1}, {"be1", &w.be1}, {"W1", &w.W1}, {"bi", &w.bi}, {"W2", &w.W2}, {"bo2", &w.bo2}, {"g2", &w.g2}, {"be2", &w.be2}};
  eg::Values vals = {{"x", x}, {"lens", lt}};
  for (const auto& [n, t] : weights) vals[n] = *t;
  const eg::Grads got = cpu_grads(lg.g, lg.y, vals, wt);
  const Vec wd = enc::to_d(wt), ld = enc::to_d(lt);
  // f(name, perturbed values of that tensor): rebuild the weights with the one tensor replaced
  auto f = [&](const std::string& name, const Vec& v) {
    enc::BertW ww = w;
    Vec xx = enc::to_d(x);
    Tensor* slot = name == "x" ? nullptr : &(name == "Wq" ? ww.Wq : name == "bq" ? ww.bq : name == "Wk" ? ww.Wk : name == "bk" ? ww.bk : name == "Wv" ? ww.Wv : name == "bv" ? ww.bv : name == "Wo" ? ww.Wo : name == "bo" ? ww.bo
                                                       : name == "g1" ? ww.g1 : name == "be1" ? ww.be1 : name == "W1" ? ww.W1 : name == "bi" ? ww.bi : name == "W2" ? ww.W2 : name == "bo2" ? ww.bo2 : name == "g2" ? ww.g2 : ww.be2);
    if (slot) for (size_t i = 0; i < v.size(); ++i) (*slot)[i] = static_cast<float>(v[i]);
    else xx = v;
    return wsum(enc::ref_bert_layer(c, ww, xx, ld), wd);
  };
  struct Pair { Vec fd, got; };
  std::map<std::string, Pair> pairs;
  std::vector<std::string> names = {"x"};
  for (const auto& [n, t] : weights) names.push_back(n);
  double gmax = 1e-12;
  for (const std::string& name : names) {
    const Tensor& base = name == "x" ? x : *weights.at(name);
    const Vec bd = enc::to_d(base);
    // every element of the small tensors, a deterministic sample of 40 elements of the large ones
    const size_t stride = std::max<size_t>(1, bd.size() / 40);
    Pair& pr = pairs[name];
    for (size_t i = 0; i < bd.size(); i += stride) {
      Vec p = bd;
      const double h = 1e-3;
      p[i] = static_cast<double>(static_cast<float>(bd[i] + h)); const double fp = f(name, p);
      const double hi = p[i];
      p[i] = static_cast<double>(static_cast<float>(bd[i] - h)); const double fm = f(name, p);
      pr.fd.push_back((fp - fm) / (hi - p[i]));
      pr.got.push_back(got.at(name)[i]);
      gmax = std::max(gmax, std::fabs(pr.fd.back()));
    }
  }
  // Error of each tensor relative to its own largest element, but never below 1e-2 of the largest gradient of the layer: the key bias
  // has an analytic gradient of exactly 0 (softmax is shift invariant), so its elements are pure rounding noise next to its own max.
  double worst = 0;
  std::string worst_name;
  for (const std::string& name : names) {
    const Pair& pr = pairs.at(name);
    double mx = 1e-2 * gmax, e = 0;
    for (double v : pr.fd) mx = std::max(mx, std::fabs(v));
    for (size_t i = 0; i < pr.fd.size(); ++i) e = std::max(e, std::fabs(pr.got[i] - pr.fd[i]));
    e /= mx;
    if (e > worst) { worst = e; worst_name = name; }
  }
  check(worst < 2e-3, "layer: all 17 gradients (x + 16 weights) match finite differences, worst " + sci(worst) + " (" + worst_name + "), relative to each tensor's largest element (floor 1e-2 of the layer's largest)");
}

// ---- 4. edge cases ---------------------------------------------------------------------------------------------------------
// LayerNormGradX / LayerNormGradGamma run on their own (forward-only program) with an exact dy: the weighted-loss harness delivers dy
// to ~1e-7 relative only, and for rows with variance << eps the result is a cancellation that amplifies that.
static void ln_grad_direct(const Tensor& x, const Tensor& gamma, const Tensor& dy, float eps, Tensor* dx, Tensor* dgamma) {
  Graph g;
  const int xi = g.input(x.shape(), "x"), gi = g.input(gamma.shape(), "gamma"), di = g.input(dy.shape(), "dy");
  const int gx = g.add_node(Op::LayerNormGradX, {xi, gi, di}, x.shape(), {}, eps);
  const int gw = g.add_node(Op::LayerNormGradGamma, {xi, di}, gamma.shape(), {}, eps);
  Executor ex(compile(g, gx, {gw}, 16, false));
  ex.set_input(xi, x);
  ex.set_input(gi, gamma);
  ex.set_input(di, dy);
  ex.run();
  *dx = Tensor(x.shape());
  *dgamma = Tensor(gamma.shape());
  std::memcpy(dx->data(), ex.value(gx), dx->numel() * sizeof(float));
  std::memcpy(dgamma->data(), ex.value(gw), dgamma->numel() * sizeof(float));
}

static void edge_cases() {
  std::printf("[edge cases]\n");
  // LayerNorm with variance << eps = 1e-12: dx is huge (rs ~ 1e6) but finite and equal to the closed form in double
  {
    const int R = 6, H = 32;
    Tensor x = enc::ln_rows(R, H, 51), gamma = Tensor::randn({H}, 52, 0.2f), beta({H}, 0.1f), w = Tensor::randn({R, H}, 53, 1.0f);
    for (int j = 0; j < H; ++j) gamma[static_cast<size_t>(j)] += 1.0f;
    Tensor gdx, gdg;
    ln_grad_direct(x, gamma, w, 1e-12f, &gdx, &gdg);
    eg::Grads got;
    got["x"] = gdx;
    got["gamma"] = gdg;
    Vec ref(static_cast<size_t>(R * H));
    for (int r = 0; r < R; ++r) {
      long double m = 0, v = 0;
      for (int j = 0; j < H; ++j) m += x[static_cast<size_t>(r * H + j)];
      m /= H;
      for (int j = 0; j < H; ++j) { const long double d = x[static_cast<size_t>(r * H + j)] - m; v += d * d; }
      const long double rs = 1.0L / std::sqrt(v / H + 1e-12L);
      long double a = 0, b = 0;
      for (int j = 0; j < H; ++j) { const long double xh = (x[static_cast<size_t>(r * H + j)] - m) * rs, dh = static_cast<long double>(w[static_cast<size_t>(r * H + j)]) * gamma[static_cast<size_t>(j)]; a += dh; b += dh * xh; }
      for (int j = 0; j < H; ++j) {
        const long double xh = (x[static_cast<size_t>(r * H + j)] - m) * rs, dh = static_cast<long double>(w[static_cast<size_t>(r * H + j)]) * gamma[static_cast<size_t>(j)];
        ref[static_cast<size_t>(r * H + j)] = static_cast<double>(rs * (dh - a / H - xh * b / H));
      }
    }
    const double e = err_vs(got.at("x"), ref, 1.0);
    double mx = 0;
    for (double v : ref) mx = std::max(mx, std::fabs(v));
    check(e < 2e-6 && eg::all_finite(got.at("x")) && eg::all_finite(got.at("gamma")), "layernorm eps 1e-12, rows with variance << eps: dx = closed form (rel err " + sci(e) + "), largest |dx| " + sci(mx) + ", all finite");
    // an exactly constant row: xhat = 0, dx = 0 * ... = exactly 0 for the part through xhat, dgamma contribution 0
    Tensor xc({2, 8}, 3.0f);
    eg::OpGraph oc = eg::ln_graph(2, 8, 1e-12f);
    const eg::Grads gc = cpu_grads(oc.g, oc.y, {{"x", xc}, {"gamma", Tensor({8}, 1.0f)}, {"beta", Tensor({8}, 0.0f)}}, Tensor({2, 8}, 1.0f));
    bool zero = true;
    for (size_t i = 0; i < 16; ++i) zero = zero && gc.at("x")[i] == 0.0f && gc.at("gamma")[i % 8] == 0.0f;
    check(zero, "layernorm of an exactly constant row with dy = 1: dx = 0 and dgamma = 0 (sum of dy is removed by the mean term)");
  }
  // attention: junk (NaN) in padded rows must not reach any gradient; sequences without a valid key give exact zeros
  {
    const int B = 3, T = 6, H = 2, D = 8;
    const int64_t R = B * T, W = H * D;
    const std::vector<float> lens = {6, 3, 0};
    Tensor q = Tensor::randn({R, W}, 61), k = Tensor::randn({R, W}, 62), v = Tensor::randn({R, W}, 63), w = Tensor::randn({R, W}, 64), lt({B}, lens);
    for (int b = 0; b < B; ++b)  // the loss does not read padded rows
      for (int t = static_cast<int>(lens[static_cast<size_t>(b)]); t < T; ++t)
        for (int j = 0; j < W; ++j) w[static_cast<size_t>((b * T + t) * W + j)] = 0.0f;
    // The loss reads the valid rows only (gather_rows with -1 for padding): with NaN in a padded q row that row's output is NaN too, and a
    // loss on it would be NaN. dO of the padded rows is then exactly 0, which is what a pooled / masked loss delivers.
    eg::OpGraph o = eg::attn_graph(B, T, H, D);
    const int idx = o.g.input({R}, "idx");
    o.y = o.g.gather_rows(o.y, idx);
    Tensor idxt({R}, -1.0f);
    for (int b = 0; b < B; ++b)
      for (int t = 0; t < static_cast<int>(lens[static_cast<size_t>(b)]); ++t) idxt[static_cast<size_t>(b * T + t)] = static_cast<float>(b * T + t);
    for (size_t i = 0; i < w.numel(); ++i) if (idxt[i / static_cast<size_t>(W)] < 0) w[i] = 0.0f;
    const eg::Grads clean = cpu_grads(o.g, o.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}, {"idx", idxt}}, w);
    enc::AttnCase ac{B, T, H, D};
    Tensor qn = q, kn = k, vn = v;
    enc::scribble_padding(qn, ac, lens, 1.0f, true);  // NaN
    enc::scribble_padding(kn, ac, lens, 1.0f, true);
    enc::scribble_padding(vn, ac, lens, 1.0f, true);
    const eg::Grads junk = cpu_grads(o.g, o.y, {{"q", qn}, {"k", kn}, {"v", vn}, {"lens", lt}, {"idx", idxt}}, w);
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
    check(same, "attn backward: NaN in the padded rows of q, k and v leaves the gradients of the valid rows bit-identical");
    check(finite && pad_zero, "attn backward: padded rows (queries with dO = 0, keys, a sequence with lens = 0) get exactly 0 and no NaN reaches any gradient");
    // lens = 0 for every sequence: all gradients are exactly zero even for a non-zero dO
    eg::OpGraph op = eg::attn_graph(B, T, H, D);
    Tensor l0({B}, 0.0f), w1 = Tensor::randn({R, W}, 65);
    const eg::Grads z = cpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", l0}}, w1);
    bool allz = true;
    for (const char* name : {"q", "k", "v"}) for (size_t i = 0; i < z.at(name).numel(); ++i) allz = allz && z.at(name)[i] == 0.0f;
    check(allz, "attn backward: lens = 0 everywhere gives exactly zero gradients");
    // lens fractional / over / negative / NaN are rounded and clamped like the forward
    Tensor lw({B}, std::vector<float>{2.6f, 99.0f, NAN});
    const eg::Grads gw = cpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lw}}, w1);
    Tensor lr({B}, std::vector<float>{3.0f, 6.0f, 0.0f});
    const eg::Grads gr = cpu_grads(op.g, op.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lr}}, w1);
    bool eq = true;
    for (const char* name : {"q", "k", "v"}) for (size_t i = 0; i < gw.at(name).numel(); ++i) eq = eq && gw.at(name)[i] == gr.at(name)[i];
    check(eq, "attn backward: lens 2.6 / 99 / NaN behave as 3 / T / 0, the rule of the forward kernel");
    // only q trainable: no k / v gradient is computed at all (frozen operands cost nothing)
    eg::OpGraph oq = eg::attn_graph(B, T, H, D, 1);
    Graph gq = oq.g;
    const int tq = gq.input(gq.node(oq.y).shape, "t");
    const int lq = gq.mse(oq.y, tq);
    Executor ex(compile(gq, lq, {}, 16));
    int nbwd = 0;
    for (const Node& n : ex.program().graph.nodes()) nbwd += n.op == Op::AttnBidirGradK || n.op == Op::AttnBidirGradV;
    check(nbwd == 0 && ex.program().param_grads.size() == 1, "attn backward: with only q trainable the graph has no dk / dv node");
  }
  // T = 1: softmax over one key is 1, so dq = dk = 0 and dv = dO (for a valid key)
  {
    const int B = 4, T = 1, H = 2, D = 4;
    const int64_t W = H * D;
    Tensor q = Tensor::randn({B, W}, 71), k = Tensor::randn({B, W}, 72), v = Tensor::randn({B, W}, 73), w = Tensor::randn({B, W}, 74), lt({B}, std::vector<float>{1, 1, 0, 1});
    eg::OpGraph o = eg::attn_graph(B, T, H, D);
    const eg::Grads g = cpu_grads(o.g, o.y, {{"q", q}, {"k", k}, {"v", v}, {"lens", lt}}, w);
    bool ok = true;
    for (int b = 0; b < B; ++b)
      for (int j = 0; j < W; ++j) {
        const size_t i = static_cast<size_t>(b * W + j);
        const float dv = lt[static_cast<size_t>(b)] > 0 ? w[i] : 0.0f;
        ok = ok && std::fabs(g.at("q")[i]) < 1e-6f && std::fabs(g.at("k")[i]) < 1e-6f && std::fabs(g.at("v")[i] - dv) < 1e-6f;
      }
    check(ok, "attn backward T = 1: dq = dk = 0, dv = dO (and everything 0 for lens = 0)");
  }
}

// ---- 5. planner liveness and determinism -----------------------------------------------------------------------------------
static void planner_and_determinism() {
  std::printf("[memory planner and determinism]\n");
  const enc::BertCfg c{2, 8, 2, 8, 32, 1e-12f};
  enc::BertW w = enc::make_bert_weights(c, 9);
  eg::LayerGraph lg = eg::layer_graph(c, w);
  Graph gl = lg.g;
  const int tl = gl.input(gl.node(lg.y).shape, "t_target");
  const int ll = gl.mse(lg.y, tl);
  Program p = compile(gl, ll, {}, 16);
  const Graph& g = p.graph;
  const int n = static_cast<int>(g.size());
  std::vector<int> last(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) last[static_cast<size_t>(i)] = i;
  for (int i = 0; i < n; ++i) for (int in : g.node(i).in) last[static_cast<size_t>(in)] = std::max(last[static_cast<size_t>(in)], i);
  last[static_cast<size_t>(p.loss)] = n;
  for (const auto& pg : p.param_grads) last[static_cast<size_t>(pg.second)] = n;
  int overlaps = 0, pairs = 0;
  for (int i = 0; i < n; ++i) {
    if (g.node(i).op == Op::Input || g.node(i).op == Op::Param) continue;
    for (int j = i + 1; j < n; ++j) {
      if (g.node(j).op == Op::Input || g.node(j).op == Op::Param) continue;
      if (last[static_cast<size_t>(i)] < j) continue;  // lifetimes disjoint: sharing is allowed
      ++pairs;
      const int64_t a0 = p.plan.offset[static_cast<size_t>(i)], a1 = a0 + numel_of(g.node(i).shape), b0 = p.plan.offset[static_cast<size_t>(j)], b1 = b0 + numel_of(g.node(j).shape);
      if (a0 < b1 && b0 < a1) ++overlaps;
    }
  }
  int encoder_grad_nodes = 0, read_forward = 0;
  for (int i = 0; i < n; ++i) {
    const Op op = g.node(i).op;
    if (op == Op::LayerNormGradX || op == Op::LayerNormGradGamma || op == Op::GeluGrad || op == Op::AttnBidirGradQ || op == Op::AttnBidirGradK || op == Op::AttnBidirGradV) {
      ++encoder_grad_nodes;
      for (int in : g.node(i).in) read_forward += in < i && g.node(in).op != Op::Input && g.node(in).op != Op::Param && last[static_cast<size_t>(in)] >= i;
    }
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "planner: %d simultaneously live value pairs, none share memory (%d overlaps); %d backward nodes read forward values that stay alive", pairs, overlaps, encoder_grad_nodes);
  check(overlaps == 0 && encoder_grad_nodes > 0 && read_forward > 0, buf);
  std::snprintf(buf, sizeof buf, "planner: arena %.1f%% of the sum of all buffers (%zu of %zu floats)", 100.0 * static_cast<double>(p.plan.arena_floats) / static_cast<double>(p.plan.naive_floats), p.plan.arena_floats, p.plan.naive_floats);
  check(p.plan.arena_floats < p.plan.naive_floats, buf);
  // determinism: two runs on fresh executors are bit-identical
  eg::Values vals = {{"x", Tensor::randn({c.rows(), c.hid()}, 81)}, {"lens", Tensor({c.B}, std::vector<float>{8.0f, 5.0f})}};
  const Tensor wdet = Tensor::randn({c.rows(), c.hid()}, 82);
  const std::map<std::string, const Tensor*> ws = {{"Wq", &w.Wq}, {"bq", &w.bq}, {"Wk", &w.Wk}, {"bk", &w.bk}, {"Wv", &w.Wv}, {"bv", &w.bv}, {"Wo", &w.Wo}, {"bo", &w.bo},
                                                   {"g1", &w.g1}, {"be1", &w.be1}, {"W1", &w.W1}, {"bi", &w.bi}, {"W2", &w.W2}, {"bo2", &w.bo2}, {"g2", &w.g2}, {"be2", &w.be2}};
  for (const auto& [name, t] : ws) vals[name] = *t;
  const eg::Grads a = cpu_grads(lg.g, lg.y, vals, wdet), b = cpu_grads(lg.g, lg.y, vals, wdet);
  bool same = a.size() == b.size();
  for (const auto& [name, t] : a) same = same && std::memcmp(t.data(), b.at(name).data(), t.numel() * sizeof(float)) == 0;
  check(same, "two runs of the layer's backward are bit-identical (" + std::to_string(a.size()) + " gradients)");
}

int main() {
  try {
    const eg::Golden gold = eg::load_golden("encoder_grad");
    std::printf("[PyTorch goldens: %zu cases of tests/data/encoder_grad]\n", gold.meta.get("cases")->a.size());
    eg::run_op_goldens(gold, cpu_grads, eg::Limits{}, "cpu");
    fd_layernorm();
    fd_gelu();
    fd_attn();
    fd_layer();
    edge_cases();
    planner_and_determinism();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (eg::g_fail) { std::printf("\n%d FAILED\n", eg::g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
