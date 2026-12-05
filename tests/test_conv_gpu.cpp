// aic:gpu
// Convolution family on the OpenCL backend (PoCL on a PC, Adreno on the phone): conv2d_ex / conv2d_same / conv1d /
// conv_transpose2d / conv_transpose1d. The GPU executor must agree with the CPU executor on every forward output and on
// the gradient of every parameter (<= 2e-4 scaled error), on the PyTorch goldens (tests/data/conv) and on a few hundred
// random geometries; the weight gradient must be bit-for-bit reproducible (fixed summation order, no atomics).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>

#include "backends/adreno/adreno_executor.h"
#include "backends/adreno/conv_launch.h"
#include "compiler/autodiff.h"
#include "compiler/memory_planner.h"
#include "core/conv_geom.h"
#include "tests/conv_fixture.h"
#include "tests/gradcheck.h"

using namespace aic;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++test::g_failures;
}

struct Parity {
  double y = 0, grads = 0;          // GPU vs CPU executor
  double gold_y = 0, gold_g = 0;    // GPU vs PyTorch (golden cases only)
  std::vector<Tensor> gpu_grads;    // in param_grads order, for the determinism test
  size_t ngrads = 0;
};

// Runs graph `g` (loss node `loss`, output `y`) on both executors with identical params/inputs and compares.
static Parity run_parity(cl::Device& dev, const Graph& g, int loss, int y, const std::vector<std::pair<int, Tensor>>& values, const convfx::Case* gc = nullptr,
                         const convfx::Golden* gold = nullptr, const std::map<int, std::string>* names = nullptr) {
  Executor cpu(compile(g, loss, {y}));
  AdrenoExecutor gpu(compile(g, loss, {y}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (const auto& [n, t] : values) {
    if (g.node(n).op == Op::Param) { cpu.param(n) = t; gpu.set_param(n, t); }
    else { cpu.set_input(n, t); gpu.set_input(n, t); }
  }
  cpu.run();
  gpu.run();
  Parity p;
  const Tensor gy = gpu.read(y);
  p.y = convfx::scaled_err(gy.data(), cpu.value(y), gy.numel());
  if (gc) { const Tensor ref = gold->tensor(*gc, "y"); p.gold_y = convfx::scaled_err(gy.data(), ref.data(), ref.numel()); }
  for (const auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn);
    p.grads = std::max(p.grads, convfx::scaled_err(gg.data(), cpu.value(gn), gg.numel()));
    if (gc) { const Tensor ref = gold->tensor(*gc, "d" + names->at(pn)); p.gold_g = std::max(p.gold_g, convfx::scaled_err(gg.data(), ref.data(), ref.numel())); }
    p.gpu_grads.push_back(std::move(gg));
    ++p.ngrads;
  }
  return p;
}

// ---- memory-safety harness for the kernels -----------------------------------------------------------------------------------------
// PoCL runs the kernels on the host without bounds checking, so the kernels are launched directly (launch_conv_node) on
// buffers that sit between two NaN-filled guard zones of 1024 floats: an out-of-range write overwrites a guard, an
// out-of-range read or an unwritten output element turns into a NaN that propagates to the result. Every conv-family node
// of the compiled forward + backward program is checked this way against the CPU kernels. Scratch is NaN-filled too.
struct Guarded {
  cl::cl_mem parent = nullptr, sub = nullptr;
  size_t n = 0;
};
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
// copies the data out; returns false when a guard float is no longer NaN
static bool read_guarded(cl::Device& dev, const Guarded& g, std::vector<float>& out) {
  std::vector<float> host(g.n + 2 * kGuard);
  dev.read(g.parent, host.data(), host.size() * 4);
  bool intact = true;
  for (size_t i = 0; i < kGuard; ++i) intact = intact && std::isnan(host[i]) && std::isnan(host[kGuard + g.n + i]);
  out.assign(host.begin() + static_cast<std::ptrdiff_t>(kGuard), host.begin() + static_cast<std::ptrdiff_t>(kGuard + g.n));
  return intact;
}
static void free_guarded(cl::Device& dev, Guarded& g) { dev.release(g.sub); dev.release(g.parent); g = {}; }

struct GuardResult { int nodes = 0, guard_broken = 0; double worst = 0; };

static GuardResult guarded_check(cl::Device& dev, const Graph& g, int loss, const std::vector<std::pair<int, Tensor>>& values) {
  // a CPU program that keeps EVERY value (no buffer reuse) so each node's inputs and output can be read back afterwards
  Graph g2 = g;
  const GradResult gr = build_backward(g2, loss);
  std::vector<int> keep(g2.size());
  for (size_t i = 0; i < keep.size(); ++i) keep[i] = static_cast<int>(i);
  Program prog;
  prog.loss = loss;
  prog.param_grads = gr.param_grads;
  prog.plan = plan_memory(g2, keep);
  prog.graph = g2;
  Executor cpu(std::move(prog));
  for (const auto& [n, t] : values) { if (g.node(n).op == Op::Param) cpu.param(n) = t; else cpu.set_input(n, t); }
  cpu.run();
  const Graph& pg = cpu.program().graph;
  GuardResult res;
  for (int id = 0; id < static_cast<int>(pg.size()); ++id) {
    const Op op = pg.node(id).op;
    if (op != Op::Conv2dEx && op != Op::ConvTranspose2d && op != Op::Conv2dExGradX && op != Op::Conv2dExGradW && op != Op::Conv2dExGradB) continue;
    const std::vector<int>& ins = pg.node(id).in;
    std::vector<cl::cl_mem> buf(pg.size(), nullptr);
    std::vector<Guarded> in_bufs;
    for (int in : ins) {
      in_bufs.push_back(make_guarded(dev, cpu.value(in), static_cast<size_t>(numel_of(pg.node(in).shape))));
      buf[static_cast<size_t>(in)] = in_bufs.back().sub;
    }
    Guarded out = make_guarded(dev, nullptr, static_cast<size_t>(numel_of(pg.node(id).shape)));  // starts as NaN
    buf[static_cast<size_t>(id)] = out.sub;
    const int64_t sc = node_scratch_floats(pg, id);
    Guarded scratch;
    if (sc > 0) scratch = make_guarded(dev, nullptr, static_cast<size_t>(sc));
    launch_conv_node(dev, pg, id, buf, sc > 0 ? scratch.sub : nullptr);
    dev.finish();
    std::vector<float> got, tmp;
    bool intact = read_guarded(dev, out, got);
    for (size_t i = 0; i < ins.size(); ++i) {  // inputs must come back untouched, guards included
      intact = read_guarded(dev, in_bufs[i], tmp) && intact;
      const float* ref = cpu.value(ins[i]);
      for (size_t k = 0; intact && k < tmp.size(); ++k) intact = tmp[k] == ref[k];
    }
    if (sc > 0) intact = read_guarded(dev, scratch, tmp) && intact;
    ++res.nodes;
    res.guard_broken += !intact;
    res.worst = std::max(res.worst, convfx::scaled_err(got.data(), cpu.value(id), got.size()));
    for (Guarded& o : in_bufs) free_guarded(dev, o);
    free_guarded(dev, out);
    if (sc > 0) free_guarded(dev, scratch);
  }
  return res;
}

// ---- 1. PyTorch golden cases: GPU vs CPU executor and vs PyTorch ------------------------------------------------------------
static void test_goldens(cl::Device& dev, const convfx::Golden& gold) {
  double wy = 0, wg = 0, gy = 0, gg = 0;
  std::string nwy, nwg;
  int n = 0, bad = 0;
  for (const convfx::Case& c : gold.cases) {
    convfx::Built b = convfx::build(c, gold);
    std::vector<std::pair<int, Tensor>> values;
    std::map<int, std::string> names;
    for (auto& [nm, node] : b.params) { values.emplace_back(node, gold.tensor(c, nm)); names[node] = nm; }
    values.emplace_back(b.t, gold.tensor(c, "t"));
    const Parity p = run_parity(dev, b.g, b.loss, b.y, values, &c, &gold, &names);
    if (p.y > wy) { wy = p.y; nwy = c.name; }
    if (p.grads > wg) { wg = p.grads; nwg = c.name; }
    gy = std::max(gy, p.gold_y);
    gg = std::max(gg, p.gold_g);
    const bool ok = p.y < 2e-4 && p.grads < 2e-4 && p.gold_y < 2e-4 && p.gold_g < 2e-4;
    ++n;
    if (!ok) {
      ++bad;
      check(false, "golden " + c.name + " GPU-vs-CPU y " + std::to_string(p.y) + " grads " + std::to_string(p.grads) + "; GPU-vs-torch y " + std::to_string(p.gold_y) + " grads " + std::to_string(p.gold_g));
    }
  }
  char buf[260];
  std::snprintf(buf, sizeof buf, "%d golden cases on GPU: vs CPU executor worst y %.2e (%s) grads %.2e (%s); vs PyTorch float64 worst y %.2e grads %.2e", n, wy, nwy.c_str(), wg,
                nwg.c_str(), gy, gg);
  check(bad == 0, buf);
}

// ---- 2. random geometries, GPU vs CPU -----------------------------------------------------------------------------------------
static void test_random(cl::Device& dev, int count, bool big, unsigned seed, const char* label) {
  std::mt19937 rng(seed);
  double worst = 0;
  int n_conv = 0, n_t = 0, bad = 0, splits_seen = 0, dw_seen = 0, pw_seen = 0, guard_nodes = 0, guard_broken = 0;
  double guard_worst = 0;
  for (int it = 0; it < count; ++it) {
    const bool transposed = it % 4 == 3;
    convfx::Rand r;
    if (!convfx::build_random(convfx::random_cfg(rng, big), transposed, rng, r)) continue;
    std::vector<std::pair<int, Tensor>> values{{r.x, Tensor::randn(r.g.node(r.x).shape, seed + it * 5 + 1)},
                                               {r.w, Tensor::randn(r.g.node(r.w).shape, seed + it * 5 + 2, 0.4f)},
                                               {r.b, Tensor::randn(r.g.node(r.b).shape, seed + it * 5 + 3)},
                                               {r.t, Tensor::randn(r.g.node(r.y).shape, seed + it * 5 + 4)}};
    const Parity p = run_parity(dev, r.g, r.loss, r.y, values);
    const GuardResult gd = guarded_check(dev, r.g, r.loss, values);
    guard_nodes += gd.nodes; guard_broken += gd.guard_broken; guard_worst = std::max(guard_worst, gd.worst);
    const ConvGeom d = conv_geom(r.g, r.y);
    dw_seen += conv_use_depthwise(d);
    pw_seen += d.pointwise();
    splits_seen += conv_gw_plan(d).splits > 1;
    worst = std::max({worst, p.y, p.grads});
    (transposed ? n_t : n_conv)++;
    if (p.y > 2e-4 || p.grads > 2e-4) {
      ++bad;
      std::printf("FAIL cfg %d %s y %.2e grads %.2e: %s\n", it, transposed ? "convT" : "conv", p.y, p.grads, convfx::describe(r.c, r.oph, r.opw).c_str());
    }
  }
  char buf[260];
  std::snprintf(buf, sizeof buf, "%s: %d conv + %d conv_transpose2d GPU vs CPU, worst scaled err %.2e (%d depthwise-kernel, %d pointwise, %d split-K weight gradients); %d guarded kernel launches, worst %.1e, %d with a guard/input/NaN violation", label, n_conv, n_t, worst,
                dw_seen, pw_seen, splits_seen, guard_nodes, guard_worst, guard_broken);
  check(bad == 0 && guard_broken == 0 && guard_worst < 2e-4, buf);
}

// ---- 3. hand-picked cases that force every kernel path -----------------------------------------------------------------------
static void run_cfg(cl::Device& dev, const char* name, convfx::Cfg c, bool transposed, const char* expect, bool expect_splits = false, bool expect_dw = false, bool expect_pw = false) {
  std::mt19937 rng(7);
  convfx::Rand r;
  if (!convfx::build_random(c, transposed, rng, r)) { check(false, std::string(name) + ": invalid config"); return; }
  std::vector<std::pair<int, Tensor>> values{{r.x, Tensor::randn(r.g.node(r.x).shape, 1)},
                                             {r.w, Tensor::randn(r.g.node(r.w).shape, 2, 0.3f)},
                                             {r.b, Tensor::randn(r.g.node(r.b).shape, 3)},
                                             {r.t, Tensor::randn(r.g.node(r.y).shape, 4)}};
  const Parity p = run_parity(dev, r.g, r.loss, r.y, values);
  const GuardResult gd = guarded_check(dev, r.g, r.loss, values);
  const ConvGeom d = conv_geom(r.g, r.y);
  const ConvGwPlan plan = conv_gw_plan(d);
  const bool path_ok = (!expect_splits || plan.splits > 1) && (!expect_dw || conv_use_depthwise(d)) && (!expect_pw || d.pointwise());
  char buf[300];
  std::snprintf(buf, sizeof buf, "%-34s %s: GPU vs CPU y %.2e grads %.2e, guarded nodes %d (err %.1e, guards broken %d) [%s, dw-slices %d, scratch %lld floats]", name,
                transposed ? "convT" : "conv ", p.y, p.grads, gd.nodes, gd.worst, gd.guard_broken, expect, plan.splits, static_cast<long long>(plan.scratch_floats));
  check(path_ok && p.y < 2e-4 && p.grads < 2e-4 && gd.worst < 2e-4 && gd.guard_broken == 0 && gd.nodes >= 3, buf);
}

static void test_paths(cl::Device& dev) {
  using convfx::Cfg;
  //             N  C   H   W   F  KH KW sh sw pt pb pl pr dh dw  G
  run_cfg(dev, "split-K 3 slices",       Cfg{4, 8, 20, 20, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false, "implicit GEMM", true);
  run_cfg(dev, "split-K 16 slices",      Cfg{8, 4, 32, 32, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false, "implicit GEMM", true);
  run_cfg(dev, "split-K, Fg=40 (large tile)", Cfg{3, 8, 24, 24, 40, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false, "implicit GEMM, 64-row tile", true);
  run_cfg(dev, "split-K grouped (G=4)",  Cfg{4, 16, 34, 34, 24, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 4}, false, "grouped implicit GEMM", true);
  run_cfg(dev, "pointwise 1x1",          Cfg{3, 24, 17, 13, 40, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1}, false, "pointwise GEMM", false, false, true);
  run_cfg(dev, "pointwise 1x1 grouped",  Cfg{2, 32, 9, 9, 48, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 4}, false, "pointwise grouped GEMM", false, false, true);
  run_cfg(dev, "pointwise 1x1 large",    Cfg{4, 16, 30, 30, 20, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1}, false, "pointwise GEMM + split-K", true, false, true);
  run_cfg(dev, "1x1 stride 2 (projection)", Cfg{2, 24, 11, 11, 32, 1, 1, 2, 2, 0, 0, 0, 0, 1, 1, 1}, false, "general gather");
  run_cfg(dev, "1x1 with padding",       Cfg{2, 5, 6, 6, 7, 1, 1, 1, 1, 1, 1, 2, 2, 1, 1, 1}, false, "general gather");
  run_cfg(dev, "depthwise 3x3",          Cfg{3, 16, 15, 15, 16, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 16}, false, "depthwise kernels", false, true);
  run_cfg(dev, "depthwise 5x5 s2 dil2",  Cfg{2, 12, 21, 19, 12, 5, 5, 2, 2, 4, 4, 4, 4, 2, 2, 12}, false, "depthwise kernels", false, true);
  run_cfg(dev, "depthwise multiplier 8", Cfg{2, 4, 9, 9, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 4}, false, "depthwise kernels, Fg = 8", false, true);
  run_cfg(dev, "channel multiplier 9 (> 8)", Cfg{2, 3, 9, 9, 27, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3}, false, "implicit GEMM with Cg = 1");
  run_cfg(dev, "depthwise 23x23 (> 1024 taps)", Cfg{1, 2, 24, 24, 4, 23, 23, 1, 1, 0, 0, 0, 0, 1, 1, 2}, false, "falls back to implicit GEMM");
  run_cfg(dev, "single channel in/out",  Cfg{2, 1, 11, 7, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1}, false, "depthwise kernels (Cg=1, Fg=1)", false, true);
  run_cfg(dev, "asymmetric 1x7 / TF-same pad", Cfg{2, 6, 9, 11, 10, 1, 7, 1, 2, 0, 0, 3, 2, 1, 1, 1}, false, "implicit GEMM");
  run_cfg(dev, "convT stride 2 k4 p1",   Cfg{2, 8, 9, 9, 6, 4, 4, 2, 2, 1, 1, 1, 1, 1, 1, 1}, true, "gather dx kernel");
  run_cfg(dev, "convT 32 -> 48 grouped", Cfg{2, 32, 6, 6, 48, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 4}, true, "gather dx kernel, 64-row tile, groups");
  run_cfg(dev, "convT depthwise s2",     Cfg{2, 8, 7, 7, 8, 4, 4, 2, 2, 1, 1, 1, 1, 1, 1, 8}, true, "depthwise gather", false, true);
  run_cfg(dev, "convT pointwise",        Cfg{3, 20, 6, 6, 24, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1}, true, "pointwise", false, false, true);
  run_cfg(dev, "convT split-K weight grad", Cfg{4, 6, 20, 20, 6, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1}, true, "split-K", true);
}

// ---- 4. determinism: the same program gives bit-identical gradients, also across executors -----------------------------------------
static void test_determinism(cl::Device& dev) {
  Graph g;
  const int x = g.param({6, 6, 28, 28}, "x"), w = g.param({10, 6, 3, 3}, "w"), b = g.param({10}, "b"), t = g.input({6, 10, 28, 28}, "t");
  const int y = g.conv2d_ex(x, w, b, 1, 1, 1, 1, 1, 1, 1);
  const int loss = g.mse(y, t);
  const ConvGwPlan plan = [&] {
    Program p = compile(g, loss);
    for (int i = 0; i < static_cast<int>(p.graph.size()); ++i) if (p.graph.node(i).op == Op::Conv2dExGradW) return conv_gw_plan(conv_geom(p.graph, i));
    return ConvGwPlan{};
  }();
  std::vector<std::pair<int, Tensor>> values{{x, Tensor::randn({6, 6, 28, 28}, 1)}, {w, Tensor::randn({10, 6, 3, 3}, 2, 0.3f)}, {b, Tensor::randn({10}, 3)}, {t, Tensor::randn({6, 10, 28, 28}, 4)}};
  const Parity a = run_parity(dev, g, loss, y, values);
  const Parity c = run_parity(dev, g, loss, y, values);  // a second pair of executors
  bool same = a.gpu_grads.size() == c.gpu_grads.size() && !a.gpu_grads.empty();
  for (size_t i = 0; same && i < a.gpu_grads.size(); ++i) same = std::memcmp(a.gpu_grads[i].data(), c.gpu_grads[i].data(), a.gpu_grads[i].numel() * 4) == 0;
  // and the same executor run twice
  AdrenoExecutor gpu(compile(g, loss, {y}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (const auto& [n, tt] : values) { if (g.node(n).op == Op::Param) gpu.set_param(n, tt); else gpu.set_input(n, tt); }
  gpu.run();
  std::vector<Tensor> first;
  for (auto& [pn, gn] : gpu.program().param_grads) first.push_back(gpu.read(gn));
  gpu.run();
  size_t k = 0;
  for (auto& [pn, gn] : gpu.program().param_grads) { const Tensor again = gpu.read(gn); same = same && std::memcmp(first[k].data(), again.data(), again.numel() * 4) == 0; ++k; }
  char buf[160];
  std::snprintf(buf, sizeof buf, "dx/dw/db are bit-identical across runs and executors (dw summed in %d fixed-order slices)", plan.splits);
  check(same && plan.splits > 1, buf);
}

// ---- 5. frozen weights and shared weights on the GPU ---------------------------------------------------------------------------
static void test_frozen_shared(cl::Device& dev, const convfx::Golden& gold) {
  for (const char* nm : {"resnet_3x3_64_64", "mnv3_dw5x5_s2", "convT_k4_s2_p1", "shufflenet_gconv1x1_g4"}) {
    const convfx::Case* c = nullptr;
    for (const auto& k : gold.cases) if (k.name == nm) c = &k;
    if (!c) { check(false, std::string("missing golden ") + nm); continue; }
    convfx::Built b = convfx::build(*c, gold, true, false);  // frozen weights: dx only
    std::vector<std::pair<int, Tensor>> values;
    for (auto& [name, node] : b.params) values.emplace_back(node, gold.tensor(*c, name));
    values.emplace_back(b.t, gold.tensor(*c, "t"));
    const Parity p = run_parity(dev, b.g, b.loss, b.y, values);
    char buf[160];
    std::snprintf(buf, sizeof buf, "GPU frozen weights %-24s only dx (%zu gradient), vs CPU y %.2e dx %.2e", nm, p.ngrads, p.y, p.grads);
    check(p.ngrads == 1 && p.y < 2e-4 && p.grads < 2e-4, buf);
  }
  const convfx::Case* c = nullptr;
  for (const auto& k : gold.cases) if (k.name == "shared_weight_two_convs") c = &k;
  if (!c) { check(false, "missing shared-weight golden"); return; }
  convfx::Built b = convfx::build(*c, gold);
  std::vector<std::pair<int, Tensor>> values;
  std::map<int, std::string> names;
  for (auto& [name, node] : b.params) { values.emplace_back(node, gold.tensor(*c, name)); names[node] = name; }
  values.emplace_back(b.t, gold.tensor(*c, "t"));
  const Parity p = run_parity(dev, b.g, b.loss, b.y, values, c, &gold, &names);
  char buf[160];
  std::snprintf(buf, sizeof buf, "GPU weight shared by two convs: gradients accumulate (vs torch y %.2e grads %.2e)", p.gold_y, p.gold_g);
  check(p.gold_y < 2e-4 && p.gold_g < 2e-4 && p.ngrads == 3, buf);
}

// ---- 6. a small CNN trains on the GPU with the new ops ------------------------------------------------------------------------------
static void test_training(cl::Device& dev) {
  const int B = 24;
  Graph g;
  const int x = g.input({B, 1, 8, 8}, "x"), lab = g.input({B}, "labels");
  const int w1 = g.param({6, 1, 3, 3}, "w1"), b1 = g.param({6}, "b1"), w2 = g.param({8, 6, 3, 3}, "w2"), b2 = g.param({8}, "b2");
  const int fw = g.param({8 * 4 * 4, 2}, "fw"), fb = g.param({2}, "fb");
  int h = g.relu(g.conv2d_ex(x, w1, b1, 1, 1, 1, 1, 1, 1, 1));
  h = g.relu(g.conv2d_ex(h, w2, b2, 2, 2, 1, 1, 1, 1, 1));  // 8x8 -> 4x4
  const int loss = g.softmax_ce(g.add_bias(g.matmul(g.reshape(h, {B, 8 * 4 * 4}), fw), fb), lab);
  AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  // class 0: bright left half, class 1: bright right half
  Tensor xs({B, 1, 8, 8}), ys({B});
  const Tensor noise = Tensor::randn({B, 1, 8, 8}, 5, 0.2f);
  for (int i = 0; i < B; ++i) {
    ys[i] = static_cast<float>(i % 2);
    for (int r = 0; r < 8; ++r) for (int c2 = 0; c2 < 8; ++c2) xs[(i * 8 + r) * 8 + c2] = ((c2 < 4) == (i % 2 == 0) ? 1.0f : 0.0f) + noise[(i * 8 + r) * 8 + c2];
  }
  gpu.set_param(w1, Tensor::randn({6, 1, 3, 3}, 1, 0.4f)); gpu.set_param(b1, Tensor({6}, 0.0f));
  gpu.set_param(w2, Tensor::randn({8, 6, 3, 3}, 2, 0.2f)); gpu.set_param(b2, Tensor({8}, 0.0f));
  gpu.set_param(fw, Tensor::randn({8 * 4 * 4, 2}, 3, 0.1f)); gpu.set_param(fb, Tensor({2}, 0.0f));
  gpu.set_input(x, xs); gpu.set_input(lab, ys);
  gpu.use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = gpu.train_step();
  float last = first;
  for (int i = 0; i < 60; ++i) last = gpu.train_step();
  char buf[120];
  std::snprintf(buf, sizeof buf, "GPU trains conv(3x3) -> conv(3x3, s2) -> linear: loss %.3f -> %.4f", first, last);
  check(last < 0.05f && last < first * 0.3f, buf);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const convfx::Golden gold = convfx::load();
    test_goldens(*dev, gold);
    test_frozen_shared(*dev, gold);
  } catch (const std::exception& e) {
    check(false, std::string("golden fixtures: ") + e.what());
  }
  test_paths(*dev);
  test_determinism(*dev);
  test_random(*dev, 160, false, 1000, "random small geometries");
  test_random(*dev, 60, true, 5000, "random large geometries");
  test_training(*dev);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
