// aic:gpu
// OpenCL tests of the CTC loss: every golden case of tests/data/ctc (291 batches, 960 samples) on the GPU executor, compared
// with float64 PyTorch (loss, d/dlogits, d/dlog_probs) and with the CPU executor; awkward shapes (S' larger than one
// work-group, many classes, T = 1), hostile values, and an OCR-sized batch with its timing. Needs an OpenCL device (any
// runtime, incl. PoCL); exits 2 without one.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "core/graph_ctc.h"
#include "tests/ctc_golden.h"

using namespace aic;
using namespace aic::test;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static constexpr double kInf = std::numeric_limits<double>::infinity();
static constexpr double kTolRef = 1e-3;  // GPU float32 log-space vs float64 torch, relative to the largest reference value
static constexpr double kTolCpu = 1e-3;  // GPU vs CPU executor

static double scalar_err(double a, double b) {
  if (std::isinf(a) || std::isinf(b)) return a == b ? 0.0 : kInf;
  if (!(a == a) || !(b == b)) return kInf;
  return std::fabs(a - b) / std::max(1e-6, std::fabs(b));
}

struct Worst { double loss_ref = 0, loss_cpu = 0, grad_ref = 0, grad_cpu = 0; size_t cases = 0; };

static bool run_case(cl::Device& dev, const GoldenSet& G, const GCase& c, CtcMode mode, Worst& w) {
  CtcBuilt b = build_ctc_case(G, c, mode);
  const bool want_grad = G.has(c, mode == CtcMode::Logits ? "dlogits" : "dfree");
  std::vector<int> keep{b.per};
  if (b.s >= 0) keep.push_back(b.s);
  auto cpu = std::make_unique<Executor>(compile(b.g, b.loss, keep, 16, want_grad));
  auto gpu = std::make_unique<AdrenoExecutor>(compile(b.g, b.loss, keep, AdrenoExecutor::program_alignment_floats(dev), want_grad), dev);
  for (auto& [n, t] : b.params) { cpu->param(n) = t; gpu->set_param(n, t); }
  for (auto& [n, t] : b.inputs) { cpu->set_input(n, t); gpu->set_input(n, t); }
  double fac = 1.0;
  const auto run_both = [&](float target) {
    if (b.target >= 0) { cpu->set_input(b.target, Tensor({1}, target)); gpu->set_input(b.target, Tensor({1}, target)); }
    cpu->run(); gpu->run();
  };
  if (b.target >= 0) {
    run_both(0.0f);
    const float s = *cpu->value(b.s);
    const float tgt = std::isfinite(s) ? s - 0.5f : 0.0f;
    run_both(tgt);
    fac = std::isfinite(s) ? 2.0 * (static_cast<double>(*cpu->value(b.s)) - static_cast<double>(tgt)) : 1.0;
  } else {
    run_both(0.0f);
  }
  bool ok = true;
  const int B = c.inum("B");
  const Tensor gper = gpu->read(b.per);
  const Tensor per_ref = G.get(c, "per"), loss_ref = G.get(c, "loss");
  const size_t nl = c.str("reduction") == "none" ? static_cast<size_t>(B) : 1;
  double le_ref = 0, le_cpu = 0;
  for (size_t i = 0; i < nl; ++i) {
    le_ref = std::max(le_ref, scalar_err(gper[i], c.str("reduction") == "none" ? per_ref[i] : loss_ref[0]));
    le_cpu = std::max(le_cpu, scalar_err(gper[i], cpu->value(b.per)[i]));
  }
  w.loss_ref = std::max(w.loss_ref, le_ref); w.loss_cpu = std::max(w.loss_cpu, le_cpu);
  if (!(le_ref < kTolRef) || !(le_cpu < kTolCpu)) { ok = false; std::printf("      %s: loss error vs torch %.3e, vs CPU %.3e (gpu %.9g torch %.9g)\n", c.name.c_str(), le_ref, le_cpu, static_cast<double>(gper[0]), static_cast<double>(loss_ref[0])); }
  if (want_grad) {
    int gnode = -1;
    for (auto& pg : gpu->program().param_grads) if (pg.first == b.x) gnode = pg.second;
    if (gnode < 0) { ok = false; std::printf("      %s: no gradient\n", c.name.c_str()); }
    else {
      const Tensor gg = gpu->read(gnode);
      Tensor gr(gg.shape()), gc(gg.shape());
      for (size_t i = 0; i < gg.numel(); ++i) { gr[i] = static_cast<float>(gg[i] / fac); gc[i] = static_cast<float>(cpu->value(gnode)[i] / fac); }
      const Tensor ref = G.get(c, mode == CtcMode::Logits ? "dlogits" : "dfree");
      const double e_ref = rel_err(gr.data(), ref.data(), ref.numel()), e_cpu = rel_err(gr.data(), gc.data(), gc.numel());
      w.grad_ref = std::max(w.grad_ref, e_ref); w.grad_cpu = std::max(w.grad_cpu, e_cpu);
      if (!(e_ref < kTolRef) || !(e_cpu < kTolCpu)) { ok = false; std::printf("      %s: gradient error vs torch %.3e, vs CPU %.3e\n", c.name.c_str(), e_ref, e_cpu); }
    }
  }
  ++w.cases;
  return ok;
}

static void test_goldens(cl::Device& dev, const GoldenSet& G) {
  Worst w;
  size_t bad = 0;
  for (const GCase& c : G.cases) {
    bool ok = run_case(dev, G, c, CtcMode::Logits, w);
    ok = run_case(dev, G, c, CtcMode::FreeLogp, w) && ok;
    if (!ok) ++bad;
  }
  std::printf("     %zu graph runs; worst error: loss vs torch %.2e / vs CPU %.2e, gradient vs torch %.2e / vs CPU %.2e (limits %.0e)\n", w.cases, w.loss_ref, w.loss_cpu, w.grad_ref, w.grad_cpu, kTolRef);
  check(bad == 0, "goldens on the GPU: loss and gradients of all " + std::to_string(G.cases.size()) + " cases agree with torch and with the CPU executor (" + std::to_string(bad) + " failed)");
}

// Shapes the goldens do not reach: more states than one work-group (S' > 128), many classes, many repeats of one label.
static void test_large_states(cl::Device& dev) {
  struct Cfg { int B, T, C, S; const char* name; };
  for (const Cfg c : {Cfg{3, 300, 40, 150, "S'=301 (> 128 lanes)"}, Cfg{2, 40, 3000, 20, "C=3000"}, Cfg{4, 60, 4, 30, "4 classes, many repeats"}}) {
    Graph g;
    const int x = g.param({c.B, c.T, c.C}, "x", true), tg = g.input({c.B, c.S}), il = g.input({c.B}), tl = g.input({c.B});
    const int loss = g.ctc_loss(g.log_softmax(x), tg, il, tl, 0, 1, true);
    Tensor xv = Tensor::randn({c.B, c.T, c.C}, 5, 1.5f), tgv({c.B, c.S}), ilv({c.B}), tlv({c.B});
    for (int b = 0; b < c.B; ++b) {
      for (int k = 0; k < c.S; ++k) tgv[static_cast<size_t>(b * c.S + k)] = static_cast<float>(1 + (k * 7 + b * 3 + (k / 3)) % (c.C - 1));
      ilv[static_cast<size_t>(b)] = static_cast<float>(c.T - 5 * b);
      tlv[static_cast<size_t>(b)] = static_cast<float>(c.S - 2 * b);
    }
    Executor cpu(compile(g, loss));
    AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
    cpu.param(x) = xv; gpu.set_param(x, xv);
    for (auto [n, t] : {std::make_pair(tg, tgv), std::make_pair(il, ilv), std::make_pair(tl, tlv)}) { cpu.set_input(n, t); gpu.set_input(n, t); }
    cpu.run(); gpu.run();
    const double le = scalar_err(gpu.loss(), cpu.loss());
    const Tensor gg = gpu.read(gpu.program().param_grads[0].second);
    const double ge = rel_err(gg.data(), cpu.value(cpu.program().param_grads[0].second), gg.numel());
    check(le < 1e-4 && ge < 1e-3, std::string("GPU == CPU on ") + c.name + ": loss " + std::to_string(cpu.loss()) + ", errors " + std::to_string(le) + " / " + std::to_string(ge));
  }
}

static void test_hostile(cl::Device& dev) {
  const int B = 6, T = 5, C = 4, S = 3;
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  struct H { std::vector<float> tg, il, tl; };
  const std::vector<H> cases = {
      {{9, 1, 1, 0, 1, 1, 1.5f, 2, 1, nan, 1, 1, -1, 2, 1, 1e9f, 1, 1}, {5, 5, 5, 5, 5, 5}, {3, 3, 3, 3, 3, 3}},
      {{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3}, {nan, -4, inf, 99, 2.9f, 5}, {1, 2, 3, 99, nan, -inf}}};
  bool all = true;
  for (const H& h : cases)
    for (const int red : {1, 2})
      for (const bool zi : {false, true}) {
        Graph g;
        const int x = g.param({B, T, C}, "x", true), tg = g.input({B, S}), il = g.input({B}), tl = g.input({B});
        const int loss = g.ctc_loss(x, tg, il, tl, 0, red, zi);
        Tensor lp = Tensor::randn({B, T, C}, 5, 0.5f);
        lp[3] = nan; lp[7] = -inf; lp[11] = inf; lp[40] = -1e38f;
        Executor cpu(compile(g, loss));
        AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
        cpu.param(x) = lp; gpu.set_param(x, lp);
        for (auto [n, t] : {std::make_pair(tg, Tensor({B, S}, h.tg)), std::make_pair(il, Tensor({B}, h.il)), std::make_pair(tl, Tensor({B}, h.tl))}) { cpu.set_input(n, t); gpu.set_input(n, t); }
        cpu.run(); gpu.run();
        const float lg = gpu.loss(), lc = cpu.loss();
        const Tensor gg = gpu.read(gpu.program().param_grads[0].second);
        bool finite = true;
        for (size_t i = 0; i < gg.numel(); ++i) finite = finite && std::isfinite(gg[i]);
        const bool same = (std::isinf(lg) && std::isinf(lc)) || scalar_err(lg, lc) < 1e-3;
        if (!(finite && lg == lg && same)) { all = false; std::printf("      hostile case red=%d zi=%d: gpu loss %g cpu loss %g finite grads %d\n", red, zi, static_cast<double>(lg), static_cast<double>(lc), finite); }
      }
  check(all, "hostile inputs on the GPU: no crash, no NaN, finite gradients, same loss as the CPU executor");
}

// The numbers behind the OCR model: B=16 lines, T=100 frames, 80 classes, 24 characters per line.
static void test_ocr_sized(cl::Device& dev) {
  const int B = 16, T = 100, C = 80, S = 24;
  Graph g;
  const int x = g.param({B, T, C}, "x", true), tg = g.input({B, S}), il = g.input({B}), tl = g.input({B});
  const int loss = g.ctc_loss(g.log_softmax(x), tg, il, tl, 0, 1, true);
  Tensor xv = Tensor::randn({B, T, C}, 11, 2.0f), tgv({B, S}), ilv({B}, 100.0f), tlv({B});
  for (int b = 0; b < B; ++b) { for (int k = 0; k < S; ++k) tgv[static_cast<size_t>(b * S + k)] = static_cast<float>(1 + (k * 5 + b) % (C - 1)); tlv[static_cast<size_t>(b)] = static_cast<float>(S - b % 5); }
  Executor cpu(compile(g, loss));
  AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  cpu.param(x) = xv; gpu.set_param(x, xv);
  for (auto [n, t] : {std::make_pair(tg, tgv), std::make_pair(il, ilv), std::make_pair(tl, tlv)}) { cpu.set_input(n, t); gpu.set_input(n, t); }
  gpu.run(); gpu.loss();  // warm-up: kernel compilation
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 5; ++i) { gpu.run(); gpu.loss(); }
  const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
  const auto t1 = std::chrono::steady_clock::now();
  cpu.run();
  const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
  const Tensor gg = gpu.read(gpu.program().param_grads[0].second);
  const double ge = rel_err(gg.data(), cpu.value(cpu.program().param_grads[0].second), gg.numel());
  std::printf("     OCR-sized CTC (B=16 T=100 C=80 S=24), log_softmax + loss + backward: GPU %.2f ms, CPU executor %.2f ms\n", gpu_ms, cpu_ms);
  check(scalar_err(gpu.loss(), cpu.loss()) < 1e-4 && ge < 1e-3, "GPU == CPU at OCR size: loss " + std::to_string(cpu.loss()) + ", gradient error " + std::to_string(ge));
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const GoldenSet G = load_golden_set("ctc");
    std::printf("[ctc goldens on the GPU]\n");
    test_goldens(*dev, G);
    std::printf("[ctc large state counts, many classes]\n");
    test_large_states(*dev);
    std::printf("[ctc hostile values]\n");
    test_hostile(*dev);
    std::printf("[ctc at OCR size]\n");
    test_ocr_sized(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_fail ? "\n%d FAILED\n" : "\nall passed\n", g_fail);
  return g_fail ? 1 : 0;
}
