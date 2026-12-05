// aic:gpu
// Cross-attention op (xattn family, core/xattn.h) on the OpenCL backend (PoCL on a PC, Adreno on the phone). The GPU must
// agree with the PyTorch goldens (tests/data/xattn) and with the CPU executor on y and on dq / dk / dv for a few hundred
// random shapes (padding, causal, D not a multiple of 4, more keys or queries than lanes), the kernels must stay inside
// their buffers (guard zones), sliced launches must give the same bits as one launch, and the 1500-frame sizes of Whisper
// must run (and be timed).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>

#include "backends/adreno/adreno_executor.h"
#include "backends/adreno/xattn_launch.h"
#include "compiler/memory_planner.h"
#include "core/xattn.h"
#include "tests/gradcheck.h"
#include "tests/xattn_fixture.h"

using namespace aic;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++test::g_failures;
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Parity { double y = 0, grads = 0, gold_y = 0, gold_g = 0; std::vector<Tensor> gpu_out; };

// One case on both executors with identical values.
static Parity run_case(cl::Device& dev, const xfx::Built& b, const std::map<int, Tensor>& values, const xfx::Case* gc = nullptr, const xfx::Golden* gold = nullptr) {
  Executor cpu(compile(b.g, b.loss, {b.y}));
  AdrenoExecutor gpu(compile(b.g, b.loss, {b.y}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (const auto& [n, t] : values) {
    if (b.g.node(n).op == Op::Param) { cpu.param(n) = t; gpu.set_param(n, t); }
    else { cpu.set_input(n, t); gpu.set_input(n, t); }
  }
  cpu.run();
  gpu.run();
  Parity p;
  double gscale = 0;  // the largest gradient value: a gradient that is mathematically zero (one key: softmax is constant) is judged against it
  for (const auto& [pn, gn] : cpu.program().param_grads)
    for (int64_t i = 0; i < numel_of(b.g.node(pn).shape); ++i) gscale = std::max(gscale, std::fabs(static_cast<double>(cpu.value(gn)[i])));
  const double floor = std::max(1e-8, 1e-2 * gscale);
  const Tensor gy = gpu.read(b.y);
  p.y = xfx::scaled_err(gy.data(), cpu.value(b.y), gy.numel());
  p.gpu_out.push_back(gy);
  if (gc) { const Tensor ref = gold->tensor(*gc, "y"); p.gold_y = xfx::scaled_err(gy.data(), ref.data(), ref.numel()); }
  for (const auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn);
    p.grads = std::max(p.grads, xfx::scaled_err(gg.data(), cpu.value(gn), gg.numel(), floor));
    if (gc) { const Tensor ref = gold->tensor(*gc, std::string("d") + b.g.node(pn).name); p.gold_g = std::max(p.gold_g, xfx::scaled_err(gg.data(), ref.data(), ref.numel(), floor)); }
    p.gpu_out.push_back(std::move(gg));
  }
  return p;
}

// ---- 1. PyTorch goldens ---------------------------------------------------------------------------------------------
static void test_goldens(cl::Device& dev, const xfx::Golden& gold) {
  double wy = 0, wg = 0, wcy = 0, wcg = 0;
  for (const xfx::Case& c : gold.cases) {
    xfx::Built b = xfx::build(c);
    std::map<int, Tensor> v{{b.q, gold.tensor(c, "q")}, {b.k, gold.tensor(c, "k")}, {b.v, gold.tensor(c, "v")}, {b.t, gold.tensor(c, "t")}};
    if (b.lens >= 0) v[b.lens] = gold.tensor(c, "lens");
    const Parity p = run_case(dev, b, v, &c, &gold);
    wy = std::max(wy, p.gold_y); wg = std::max(wg, p.gold_g); wcy = std::max(wcy, p.y); wcg = std::max(wcg, p.grads);
    char buf[200];
    std::snprintf(buf, sizeof buf, "golden %-36s GPU vs torch y %.1e grads %.1e | GPU vs CPU y %.1e grads %.1e", c.name.c_str(), p.gold_y, p.gold_g, p.y, p.grads);
    check(p.gold_y < 3e-5 && p.gold_g < 3e-5 && p.y < 3e-5 && p.grads < 3e-5, buf);
  }
  std::printf("     %zu cases: worst GPU vs PyTorch float64: y %.2e, gradients %.2e; GPU vs CPU: y %.2e, gradients %.2e\n", gold.cases.size(), wy, wg, wcy, wcg);
}

// ---- 2. random shapes, GPU vs CPU -----------------------------------------------------------------------------------
static void test_random(cl::Device& dev, int count, unsigned seed) {
  std::mt19937 r(seed);
  auto U = [&](int lo, int hi) { return lo + static_cast<int>(r() % static_cast<unsigned>(hi - lo + 1)); };
  double worst_y = 0, worst_g = 0;
  int bad = 0;
  std::string worst_name;
  for (int it = 0; it < count; ++it) {
    const bool causal = U(0, 3) == 0, has_lens = U(0, 1) == 0;
    const int B = U(1, 3), H = U(1, 4);
    const int D = U(0, 4) == 0 ? U(1, 3) * 32 + U(0, 1) * 5 : U(1, 24);  // odd and even sizes, up to 101
    const int Tk = U(0, 5) == 0 ? U(65, 200) : U(1, 40);
    int Tq = U(0, 5) == 0 ? U(65, 140) : U(1, 30);
    if (causal) Tq = Tk;
    const float scale = U(0, 4) == 0 ? 0.37f : 0.0f;
    xfx::Built b = xfx::build(B, Tq, Tk, H, D, causal, has_lens, scale);
    std::map<int, Tensor> v;
    for (int pn : {b.q, b.k, b.v}) v[pn] = xfx::random_tensor(b.g.node(pn).shape, r, 1.2f);
    v[b.t] = xfx::random_tensor(b.g.node(b.y).shape, r, 0.7f);
    if (has_lens) {
      Tensor l({B});
      for (int i = 0; i < B; ++i) l[static_cast<size_t>(i)] = static_cast<float>(U(0, Tk + 2)) + (U(0, 3) == 0 ? 0.3f : 0.0f);
      v[b.lens] = l;
    }
    const Parity p = run_case(dev, b, v);
    const double e = std::max(p.y, p.grads);
    char name[120];
    std::snprintf(name, sizeof name, "B%d Tq%d Tk%d H%d D%d%s%s%s", B, Tq, Tk, H, D, causal ? " causal" : "", has_lens ? " lens" : "", scale != 0 ? " scale" : "");
    if (e >= 3e-5) { ++bad; std::printf("FAIL random %s y %.1e grads %.1e\n", name, p.y, p.grads); }
    if (e >= worst_y) { worst_y = e; worst_name = name; }
    worst_g = std::max(worst_g, p.grads);
  }
  char buf[200];
  std::snprintf(buf, sizeof buf, "%d random shapes GPU vs CPU (y and dq/dk/dv): worst scaled error %.2e (%s)", count, worst_y, worst_name.c_str());
  check(bad == 0, buf);
}

// ---- 3. determinism -------------------------------------------------------------------------------------------------
static void test_determinism(cl::Device& dev) {
  std::mt19937 r(5);
  xfx::Built b = xfx::build(2, 40, 300, 4, 16, false, true, 0);
  AdrenoExecutor gpu(compile(b.g, b.loss, {b.y}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (int pn : {b.q, b.k, b.v}) gpu.set_param(pn, xfx::random_tensor(b.g.node(pn).shape, r));
  gpu.set_input(b.lens, Tensor({2}, std::vector<float>{300.0f, 123.0f}));
  gpu.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, r));
  gpu.run();
  std::vector<Tensor> first{gpu.read(b.y)};
  for (auto& pg : gpu.program().param_grads) first.push_back(gpu.read(pg.second));
  gpu.run();
  bool same = true;
  same = same && std::equal(first[0].data(), first[0].data() + first[0].numel(), gpu.read(b.y).data());
  for (size_t i = 0; i < gpu.program().param_grads.size(); ++i) {
    const Tensor g = gpu.read(gpu.program().param_grads[i].second);
    same = same && std::equal(first[i + 1].data(), first[i + 1].data() + g.numel(), g.data());
  }
  check(same, "two GPU runs are bit-identical (y, dq, dk, dv)");
}

// ---- 4. kernels stay in their buffers; sliced launches are the same bits as one launch -----------------------------------
struct Guarded { cl::cl_mem parent = nullptr, sub = nullptr; size_t n = 0; };
constexpr size_t kGuard = 1024;
static Guarded make_guarded(cl::Device& dev, const float* data, size_t n) {
  Guarded g;
  g.n = n;
  std::vector<float> host(n + 2 * kGuard, std::nanf(""));
  if (data) std::copy(data, data + n, host.begin() + static_cast<std::ptrdiff_t>(kGuard));
  g.parent = dev.alloc(host.size() * 4);
  dev.write(g.parent, host.data(), host.size() * 4);
  g.sub = dev.sub_buffer(g.parent, kGuard * 4, n * 4);
  return g;
}
// copies the data out; false when a guard float is no longer NaN
static bool read_guarded(cl::Device& dev, const Guarded& g, std::vector<float>& out) {
  std::vector<float> host(g.n + 2 * kGuard);
  dev.read(g.parent, host.data(), host.size() * 4);
  bool ok = true;
  for (size_t i = 0; i < kGuard; ++i) ok = ok && std::isnan(host[i]) && std::isnan(host[kGuard + g.n + i]);
  out.assign(host.begin() + static_cast<std::ptrdiff_t>(kGuard), host.begin() + static_cast<std::ptrdiff_t>(kGuard + g.n));
  return ok;
}

static void test_guards(cl::Device& dev) {
  std::mt19937 r(9);
  struct Cfg { int B, Tq, Tk, H, D; bool causal, lens; };
  const Cfg cfgs[] = {{2, 5, 70, 3, 8, false, true}, {1, 66, 66, 2, 16, true, false}, {2, 9, 9, 2, 5, true, true}, {1, 3, 130, 1, 128, false, false}, {1, 70, 9, 2, 96, false, true}};
  int nodes = 0, bad = 0;
  for (const Cfg& c : cfgs) {
    xfx::Built b = xfx::build(c.B, c.Tq, c.Tk, c.H, c.D, c.causal, c.lens, 0);
    Program prog = compile(b.g, b.loss, {b.y});
    std::vector<int> keep;
    for (size_t i = 0; i < prog.graph.size(); ++i) {
      const Node& n = prog.graph.node(static_cast<int>(i));
      if (!is_xattn_op(n.op)) continue;
      keep.push_back(static_cast<int>(i));
      for (int in : n.in) keep.push_back(in);
    }
    Executor cpu(compile(b.g, b.loss, keep));
    for (int pn : {b.q, b.k, b.v}) cpu.param(pn) = xfx::random_tensor(b.g.node(pn).shape, r, 1.1f);
    cpu.set_input(b.t, xfx::random_tensor(b.g.node(b.y).shape, r));
    if (c.lens) {
      Tensor l({c.B});
      for (int i = 0; i < c.B; ++i) l[static_cast<size_t>(i)] = static_cast<float>(c.Tk - 3 * i - 1);
      cpu.set_input(b.lens, l);
    }
    cpu.run();
    const Graph& g = cpu.program().graph;
    for (size_t i = 0; i < g.size(); ++i) {
      const Node& n = g.node(static_cast<int>(i));
      if (!is_xattn_op(n.op)) continue;
      std::vector<Guarded> ins;
      std::vector<cl::cl_mem> in_mem;
      for (int in : n.in) { ins.push_back(make_guarded(dev, cpu.value(in), static_cast<size_t>(numel_of(g.node(in).shape)))); in_mem.push_back(ins.back().sub); }
      const size_t on = static_cast<size_t>(numel_of(n.shape));
      std::vector<std::vector<float>> results;
      for (int slices : {1, 3}) {
        Guarded out = make_guarded(dev, nullptr, on);
        launch_xattn_node(dev, n, in_mem.data(), out.sub, slices, [&] {});
        std::vector<float> got;
        const bool guards_ok = read_guarded(dev, out, got);
        const double e = xfx::scaled_err(got.data(), cpu.value(static_cast<int>(i)), on);
        ++nodes;
        if (!guards_ok || e > 3e-5) {
          ++bad;
          std::printf("FAIL guard test %s (B%d Tq%d Tk%d H%d D%d) slices %d: guards %s, err %.1e\n", op_name(n.op), c.B, c.Tq, c.Tk, c.H, c.D, slices, guards_ok ? "ok" : "OVERWRITTEN", e);
        }
        results.push_back(std::move(got));
        dev.release(out.sub); dev.release(out.parent);
      }
      if (results[0] != results[1]) { ++bad; std::printf("FAIL %s: sliced launch differs from the single launch\n", op_name(n.op)); }
      for (auto& gd : ins) { dev.release(gd.sub); dev.release(gd.parent); }
    }
  }
  check(bad == 0, std::to_string(nodes) + " node launches inside NaN guard zones, one launch vs three slices: values match the CPU kernels, guards intact, slices bit-identical");
}

// ---- 5. limits ------------------------------------------------------------------------------------------------------
static void test_limits(cl::Device& dev) {
  auto try_build = [&](int Tk, int D) {
    xfx::Built b = xfx::build(1, 2, Tk, 1, D, false, false, 0);
    AdrenoExecutor gpu(compile(b.g, b.loss, {b.y}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
  };
  bool ok1500 = true;
  try { try_build(1500, 64); try_build(1536, 128); } catch (const std::exception& e) { ok1500 = false; std::printf("     %s\n", e.what()); }
  check(ok1500, "1500 keys x D=64 and 1536 keys x D=128 build on the GPU");
  for (auto [tk, d] : {std::pair<int, int>{1537, 64}, {100, 129}}) {
    bool threw = false;
    std::string msg;
    try { try_build(tk, d); } catch (const std::runtime_error& e) { threw = true; msg = e.what(); }
    check(threw && msg.find("xattn") != std::string::npos, "Tk=" + std::to_string(tk) + " D=" + std::to_string(d) + " is refused with a readable message: " + msg);
  }
}

// ---- 6. real sizes --------------------------------------------------------------------------------------------------
static void test_real_size(cl::Device& dev) {
  std::mt19937 r(3);
  struct Row { const char* what; int B, Tq, Tk, H, D; bool causal; };
  const Row rows[] = {{"whisper-tiny decode step: 1 query over 1500 frames, 6 heads x 64", 1, 1, 1500, 6, 64, false},
                      {"whisper-small decode step: 1 query over 1500 frames, 12 heads x 64", 1, 1, 1500, 12, 64, false},
                      {"whisper decoder self-attention, 448 tokens, causal", 1, 448, 448, 6, 64, true},
                      {"whisper-tiny encoder layer: 1500 x 1500, 6 heads x 64", 1, 1500, 1500, 6, 64, false}};
  for (const Row& rw : rows) {
    xfx::Built b = xfx::build(rw.B, rw.Tq, rw.Tk, rw.H, rw.D, rw.causal, false, 0);
    AdrenoExecutor gpu(compile(b.g, b.loss, {b.y}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
    Executor cpu(compile(b.g, b.loss, {b.y}, 16, false));
    const Tensor q = xfx::random_tensor(b.g.node(b.q).shape, r), k = xfx::random_tensor(b.g.node(b.k).shape, r), v = xfx::random_tensor(b.g.node(b.v).shape, r),
                 t = xfx::random_tensor(b.g.node(b.y).shape, r);
    cpu.param(b.q) = q; cpu.param(b.k) = k; cpu.param(b.v) = v; cpu.set_input(b.t, t);
    gpu.set_param(b.q, q); gpu.set_param(b.k, k); gpu.set_param(b.v, v); gpu.set_input(b.t, t);
    gpu.run(); gpu.read(b.y);  // warm-up (kernel compilation)
    const int reps = rw.Tq < 16 ? 20 : 2;
    const double t0 = now_ms();
    for (int i = 0; i < reps; ++i) gpu.run();
    const Tensor y = gpu.read(b.y);
    const double gms = (now_ms() - t0) / reps;
    cpu.run();
    const double e = xfx::scaled_err(y.data(), cpu.value(b.y), y.numel());
    char buf[240];
    std::snprintf(buf, sizeof buf, "real size on %s: %-66s %8.2f ms/run, vs CPU %.1e", dev.name().c_str(), rw.what, gms, e);
    check(e < 3e-5, buf);
  }
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const xfx::Golden gold = xfx::load();
    test_goldens(*dev, gold);
  } catch (const std::exception& e) {
    check(false, std::string("golden fixtures: ") + e.what());
  }
  test_random(*dev, 120, 77);
  test_determinism(*dev);
  test_guards(*dev);
  test_limits(*dev);
  test_real_size(*dev);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
