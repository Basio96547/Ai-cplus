// nn/recurrent on the CPU executor: LSTM / GRU (uni- and bidirectional, 1-2 layers, T up to 50, variable lengths, initial
// states, no bias) against float64 PyTorch goldens (tests/data/recurrent, scripts/make_recurrent_fixture.py): outputs, final
// states and the gradients w.r.t. the input, every weight and the initial states. The fused implementation (when enabled by
// RnnConfig::fused) must agree with the same goldens and with the unrolled graph. Also: padded steps leak nothing,
// builder validation, and the size of the unrolled graph at T = 100 (the numbers behind the fused implementation).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>

#include "compiler/memory_planner.h"
#include "nn/recurrent.h"
#include "runtime/executor.h"
#include "tests/golden_io.h"
#include "tests/rnn_golden.h"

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

static constexpr double kTol = 2e-4;  // float32 engine vs float64 torch, relative to the largest reference value

struct RunOut {
  std::map<std::string, Tensor> grads;
  Tensor y, h_n, c_n;
};

static RunOut run_case(const GoldenSet& G, const GCase& c, bool fused, double* worst_out, bool compare, const std::string& label) {
  RnnBuilt b = build_rnn_case(G, c, fused);
  Executor ex(compile(b.g, b.loss, {b.s, b.out.y, b.out.h_n, b.out.c_n >= 0 ? b.out.c_n : b.out.h_n}));
  for (auto& [n, t] : b.params) ex.param(n) = t;
  for (auto& [n, t] : b.inputs) ex.set_input(n, t);
  ex.set_input(b.target, Tensor({1}, 0.0f));
  ex.run();
  const float s = *ex.value(b.s);
  const float tgt = s - 0.5f;
  ex.set_input(b.target, Tensor({1}, tgt));
  ex.run();
  const double fac = 2.0 * (static_cast<double>(*ex.value(b.s)) - static_cast<double>(tgt));
  RunOut r;
  r.y = Tensor(b.g.node(b.out.y).shape); std::copy(ex.value(b.out.y), ex.value(b.out.y) + r.y.numel(), r.y.data());
  r.h_n = Tensor(b.g.node(b.out.h_n).shape); std::copy(ex.value(b.out.h_n), ex.value(b.out.h_n) + r.h_n.numel(), r.h_n.data());
  if (b.out.c_n >= 0) { r.c_n = Tensor(b.g.node(b.out.c_n).shape); std::copy(ex.value(b.out.c_n), ex.value(b.out.c_n) + r.c_n.numel(), r.c_n.data()); }
  std::map<int, int> grad_of;
  for (auto& pg : ex.program().param_grads) grad_of[pg.first] = pg.second;
  double worst = 0.0;
  bool ok = true;
  const auto cmp = [&](const char* what, const float* got, const Tensor& ref) {
    const double e = rel_err(got, ref.data(), ref.numel());
    worst = std::max(worst, e);
    if (!(e < kTol)) { ok = false; std::printf("      %s: %s error %.3e\n", label.c_str(), what, e); }
  };
  if (compare) {
    cmp("y", r.y.data(), G.get(c, "y"));
    cmp("h_n", r.h_n.data(), G.get(c, "h_n"));
    if (b.out.c_n >= 0) cmp("c_n", r.c_n.data(), G.get(c, "c_n"));
  }
  for (auto& [key, node] : b.grad_names) {
    if (!grad_of.count(node)) {
      // a parameter that never enters the graph (weight_hh when T = 1 and there is no initial state) has no gradient node: its
      // true gradient must be exactly zero
      const Tensor ref = G.get(c, key);
      bool zero = true;
      for (size_t i = 0; i < ref.numel(); ++i) zero = zero && ref[i] == 0.0f;
      if (!zero) { ok = false; std::printf("      %s: no gradient for %s\n", label.c_str(), key.c_str()); }
      r.grads[key] = Tensor(b.g.node(node).shape);
      continue;
    }
    Tensor gr(b.g.node(node).shape);
    const float* gp = ex.value(grad_of[node]);
    for (size_t i = 0; i < gr.numel(); ++i) gr[i] = static_cast<float>(gp[i] / fac);
    r.grads[key] = gr;
    if (compare) cmp(key.c_str(), gr.data(), G.get(c, key));
  }
  if (worst_out) *worst_out = worst;
  if (compare) {
    char msg[200];
    std::snprintf(msg, sizeof msg, "%-32s max err %.2e (%zu nodes)", label.c_str(), worst, ex.program().graph.size());
    check(ok, msg);
  }
  return r;
}

static void test_goldens(const GoldenSet& G, bool fused) {
  double worst_all = 0.0;
  for (const GCase& c : G.cases) {
    double w = 0.0;
    run_case(G, c, fused, &w, true, std::string(fused ? "fused " : "unrolled ") + c.name);
    worst_all = std::max(worst_all, w);
  }
  std::printf("     %zu cases (%s), worst error vs float64 PyTorch %.2e (limit %.0e)\n", G.cases.size(), fused ? "fused" : "unrolled", worst_all, kTol);
}

// Unrolled and fused graphs are two implementations of one function: they must agree to float rounding on everything.
static void test_fused_matches_unrolled(const GoldenSet& G) {
  double worst = 0.0;
  for (const GCase& c : G.cases) {
    const RunOut a = run_case(G, c, false, nullptr, false, "u"), f = run_case(G, c, true, nullptr, false, "f");
    worst = std::max({worst, rel_err(f.y.data(), a.y.data(), a.y.numel()), rel_err(f.h_n.data(), a.h_n.data(), a.h_n.numel())});
    for (auto& [k, ga] : a.grads) worst = std::max(worst, rel_err(f.grads.at(k).data(), ga.data(), ga.numel()));
  }
  check(worst < 1e-4, "fused == unrolled on every golden case: outputs, states and all gradients (max rel diff " + std::to_string(worst) + ")");
}

// A padded step must neither change the state nor produce output; a sequence of length 0 keeps its initial state.
static void test_padding_leaks_nothing(bool fused) {
  for (const auto kind : {nn::RnnKind::Lstm, nn::RnnKind::Gru}) {
    nn::RnnConfig cfg;
    cfg.kind = kind; cfg.input_size = 3; cfg.hidden_size = 4; cfg.num_layers = 2; cfg.bidirectional = true; cfg.batch = 3; cfg.seq = 6; cfg.fused = fused;
    Graph g;
    const int x = g.input({3, 6, 3}, "x"), mask = g.input({3, 6}, "mask");
    const int h0 = g.input({4, 3, 4}, "h0");
    nn::RnnInput in{x, mask, h0, kind == nn::RnnKind::Lstm ? g.input({4, 3, 4}, "c0") : -1};
    const nn::RnnOutput o = nn::build_rnn(g, cfg, in);
    std::vector<int> keep{o.y, o.h_n};
    if (o.c_n >= 0) keep.push_back(o.c_n);
    Program p = compile(g, o.h_n, keep, 16, false);
    Executor ex(std::move(p));
    for (auto& [name, node] : o.params) ex.param(node) = nn::rnn_init_param(g.node(node).shape, 4, std::hash<std::string>{}(name) & 0xFFFF);
    Tensor xv = Tensor::randn({3, 6, 3}, 5), hv = Tensor::randn({4, 3, 4}, 6, 0.5f), cv = Tensor::randn({4, 3, 4}, 7, 0.5f);
    Tensor mv({3, 6});
    nn::fill_length_mask(mv.data(), {6, 2, 0}, 6);
    const auto run = [&](const Tensor& xin) {
      ex.set_input(x, xin); ex.set_input(mask, mv); ex.set_input(h0, hv);
      if (in.c0 >= 0) ex.set_input(in.c0, cv);
      ex.run();
    };
    run(xv);
    Tensor y1(g.node(o.y).shape), h1(g.node(o.h_n).shape);
    std::copy(ex.value(o.y), ex.value(o.y) + y1.numel(), y1.data());
    std::copy(ex.value(o.h_n), ex.value(o.h_n) + h1.numel(), h1.data());
    // garbage in the padded positions (sequence 1 beyond t = 2, sequence 2 everywhere) must change nothing
    Tensor xg = xv;
    for (int b = 1; b < 3; ++b) for (int t = (b == 1 ? 2 : 0); t < 6; ++t) for (int i = 0; i < 3; ++i) xg[(static_cast<size_t>(b) * 6 + static_cast<size_t>(t)) * 3 + static_cast<size_t>(i)] = 1e3f * (t + 1) + 7.0f;
    run(xg);
    bool same = true, zeros = true, init = true;
    for (size_t i = 0; i < y1.numel(); ++i) same = same && ex.value(o.y)[i] == y1[i];
    for (size_t i = 0; i < h1.numel(); ++i) same = same && ex.value(o.h_n)[i] == h1[i];
    for (int t = 2; t < 6; ++t) for (int d = 0; d < 8; ++d) zeros = zeros && y1[(static_cast<size_t>(1) * 6 + static_cast<size_t>(t)) * 8 + static_cast<size_t>(d)] == 0.0f;
    for (int t = 0; t < 6; ++t) for (int d = 0; d < 8; ++d) zeros = zeros && y1[(static_cast<size_t>(2) * 6 + static_cast<size_t>(t)) * 8 + static_cast<size_t>(d)] == 0.0f;
    for (int l = 0; l < 4; ++l) for (int k = 0; k < 4; ++k) init = init && h1[(static_cast<size_t>(l) * 3 + 2) * 4 + static_cast<size_t>(k)] == hv[(static_cast<size_t>(l) * 3 + 2) * 4 + static_cast<size_t>(k)];
    const std::string tag = std::string(kind == nn::RnnKind::Lstm ? "lstm" : "gru") + (fused ? " fused" : " unrolled");
    check(same, tag + ": garbage in padded steps changes neither outputs nor final states (bit-exact)");
    check(zeros, tag + ": padded steps output exactly 0, including a whole sequence of length 0");
    check(init, tag + ": a sequence of length 0 keeps its initial state in h_n");
  }
}

static void test_validation() {
  nn::RnnConfig cfg;
  cfg.input_size = 3; cfg.hidden_size = 4; cfg.batch = 2; cfg.seq = 5;
  const auto build = [&](nn::RnnConfig c, const std::vector<int64_t>& xs, const std::vector<int64_t>* ms = nullptr, const std::vector<int64_t>* hs = nullptr, bool c0 = false) {
    Graph g;
    nn::RnnInput in;
    in.x = g.input(xs, "x");
    if (ms) in.mask = g.input(*ms, "mask");
    if (hs) in.h0 = g.input(*hs, "h0");
    if (c0) in.c0 = g.input({1, 2, 4}, "c0");
    nn::build_rnn(g, c, in);
  };
  check(throws_with([&] { build(cfg, {2, 5, 4}); }, "x must be"), "validation: wrong input width");
  const std::vector<int64_t> bad_mask{2, 4}, bad_h0{2, 2, 4};
  check(throws_with([&] { build(cfg, {2, 5, 3}, &bad_mask); }, "mask must be"), "validation: wrong mask shape");
  check(throws_with([&] { build(cfg, {2, 5, 3}, nullptr, &bad_h0); }, "h0 must be"), "validation: wrong h0 shape");
  nn::RnnConfig gru = cfg; gru.kind = nn::RnnKind::Gru;
  check(throws_with([&] { build(gru, {2, 5, 3}, nullptr, nullptr, true); }, "only exists for LSTM"), "validation: c0 for a GRU");
  nn::RnnConfig bad = cfg; bad.hidden_size = 0;
  check(throws_with([&] { build(bad, {2, 5, 3}); }, ">= 1"), "validation: hidden_size 0");
}

// How big does the unrolled graph get at OCR sizes? (the measurement that justifies the fused implementation)
static void measure_unrolled(int T, int B, int H, int I, bool bi, int L) {
  nn::RnnConfig cfg;
  cfg.kind = nn::RnnKind::Lstm; cfg.input_size = I; cfg.hidden_size = H; cfg.num_layers = L; cfg.bidirectional = bi; cfg.batch = B; cfg.seq = T;
  for (const bool fused : {false, true}) {
    cfg.fused = fused;
    Graph g;
    const int x = g.param({B, T, I}, "x", true);
    const nn::RnnOutput o = nn::build_rnn(g, cfg, {x});
    const int nodes_fwd = static_cast<int>(g.size());
    const int loss = g.mse(o.y, g.input({B, T, static_cast<int64_t>(H) * cfg.directions()}, "t"));
    const auto t0 = std::chrono::steady_clock::now();
    Program p = compile(g, loss);
    const double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("     %s T=%d B=%d H=%d L=%d %s: %d nodes forward, %zu with backward, compile (autodiff + memory plan) %.0f ms, arena %.1f MB\n",
                fused ? "fused   " : "unrolled", T, B, H, L, bi ? "bidirectional" : "unidirectional", nodes_fwd, p.graph.size(), compile_ms,
                static_cast<double>(p.plan.arena_floats) * 4 / 1e6);
  }
}

int main() {
  try {
    const GoldenSet G = load_golden_set("recurrent");
    test_goldens(G, false);
    test_goldens(G, true);
    test_fused_matches_unrolled(G);
    test_padding_leaks_nothing(false);
    test_padding_leaks_nothing(true);
    test_validation();
    measure_unrolled(100, 16, 256, 256, true, 2);
    measure_unrolled(200, 16, 128, 128, true, 2);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_fail) { std::printf("%d FAILED\n", g_fail); return 1; }
  std::printf("all passed\n");
  return 0;
}
