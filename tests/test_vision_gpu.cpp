// aic:gpu
// Vision family on the OpenCL backend (PoCL on a PC, Adreno on the phone): every PyTorch golden case plus a few
// hundred random configurations run on the GPU and on the CPU reference executor; the forward output, the loss,
// the batch statistics and EVERY gradient must agree (<= 2e-4, normalised max error). The GPU backward passes are
// gathers per input pixel / fixed-order workgroup reductions, the CPU ones scatter: two independent derivations.
// Also: runs are deterministic (bit-identical on repeat), and the golden cases are checked against PyTorch directly.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>

#include "backends/adreno/adreno_executor.h"
#include "tests/gradcheck.h"
#include "tests/vision_cases.h"

using namespace aic;
using vt::Built;
using vt::Case;
using vt::Golden;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static vt::Result run_gpu(const Built& b, const vt::Values& vals, cl::Device& dev, int repeats = 1) {
  AdrenoExecutor gpu(compile(b.g, b.loss, vt::keep_list(b), AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (const auto& [name, node] : b.params) gpu.set_param(node, vals.at(name));
  gpu.set_input(b.target, vals.at("target"));
  for (int i = 0; i < repeats; ++i) gpu.run();
  vt::Result r;
  r.y = gpu.read(b.y);
  if (b.stats >= 0) r.stats = gpu.read(b.stats);
  r.loss = gpu.loss();
  for (const auto& [pn, gn] : gpu.program().param_grads)
    for (const auto& [name, node] : b.params)
      if (node == pn) r.grads[name] = gpu.read(gn);
  return r;
}

// Largest |a - ref| over the tensor / max(largest |ref|, floor).
static double norm_err_floor(const Tensor& a, const Tensor& ref, double floor) {
  if (!a.same_shape(ref)) return 1e9;
  double mx = 0.0, diff = 0.0;
  for (size_t i = 0; i < a.numel(); ++i) {
    if (!std::isfinite(a[i])) return 1e9;
    mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
    diff = std::max(diff, static_cast<double>(std::fabs(a[i] - ref[i])));
  }
  return diff / std::max(mx, floor);
}

// BatchNorm (batch statistics) and GroupNorm with <= 2 values per statistic: the normalised outputs are +-1 whatever the
// input, so dx is mathematically ~0 (only the eps term survives, about 1e-4 of the terms it is the difference of) and
// float32 can only resolve it to a few ulp of those terms (PyTorch's own float32 kernels behave the same). Returns the
// magnitude of the cancelling terms, max |gamma| * invstd * max |dy| with dy = 2 (y - target) / numel for the Mse loss,
// or 0 when the configuration is well conditioned. compare() then normalises the dx error by max(max|dx|, 0.06 * that):
// "error <= 2e-4" means "<= 1.2e-5 (about 100 float32 epsilons) of the terms being cancelled".
static double cancel_scale(const Built& b, const vt::Values& vals, const Tensor& y) {
  const Node& n = b.g.node(b.y);
  if (n.op != Op::BatchNormTrain && n.op != Op::GroupNorm) return 0.0;
  const Tensor& x = vals.at("x");
  const Tensor& gamma = vals.at("gamma");
  const int64_t N = x.shape()[0], C = x.shape()[1], HW = static_cast<int64_t>(x.numel()) / (N * C);
  const bool gn = n.op == Op::GroupNorm;
  const int64_t groups = gn ? n.attr[0] : C, cg = C / groups;
  if ((gn ? cg * HW : N * HW) > 2) return 0.0;
  // one statistic = (batch row n or all rows, channels c0..c1)
  double invstd_gamma = 0.0;
  for (int64_t g = 0; g < groups; ++g) {
    for (int64_t b0 = 0; b0 < (gn ? N : 1); ++b0) {
      std::vector<double> v;
      for (int64_t nb = gn ? b0 : 0; nb < (gn ? b0 + 1 : N); ++nb)
        for (int64_t c = g * cg; c < (g + 1) * cg; ++c)
          for (int64_t i = 0; i < HW; ++i) v.push_back(x[(nb * C + c) * HW + i]);
      double mean = 0.0, var = 0.0;
      for (double e : v) mean += e;
      mean /= static_cast<double>(v.size());
      for (double e : v) var += (e - mean) * (e - mean);
      var /= static_cast<double>(v.size());
      for (int64_t c = g * cg; c < (g + 1) * cg; ++c) invstd_gamma = std::max(invstd_gamma, std::fabs(gamma[c]) / std::sqrt(var + n.fattr));
    }
  }
  double dy = 0.0;
  for (size_t i = 0; i < y.numel(); ++i) dy = std::max(dy, std::fabs(2.0 * (y[i] - vals.at("target")[i]) / static_cast<double>(y.numel())));
  return invstd_gamma * dy;
}

struct Diff { double y = 0, grad = 0, loss = 0, stats = 0; bool same_grad_set = true; };
// `cancel` (from cancel_scale) relaxes only the dx comparison of a degenerate normalisation.
static Diff compare(const vt::Result& a, const vt::Result& ref, double cancel = 0.0) {
  Diff d;
  d.y = vt::norm_err(a.y, ref.y);
  d.loss = std::fabs(a.loss - ref.loss) / std::max(std::fabs(ref.loss), 1e-6f);
  if (ref.stats.numel()) d.stats = vt::norm_err(a.stats, ref.stats);
  d.same_grad_set = a.grads.size() == ref.grads.size();
  for (const auto& kv : ref.grads) {
    const auto it = a.grads.find(kv.first);
    const double e = it == a.grads.end() ? 1e9 : norm_err_floor(it->second, kv.second, kv.first == "x" && cancel > 0 ? 0.06 * cancel : 1e-6);
    d.grad = std::max(d.grad, e);
  }
  return d;
}

static bool bit_equal(const vt::Result& a, const vt::Result& b) {
  auto eq = [](const Tensor& x, const Tensor& y) { return x.same_shape(y) && std::memcmp(x.data(), y.data(), x.numel() * sizeof(float)) == 0; };
  if (!eq(a.y, b.y) || !eq(a.stats, b.stats) || a.grads.size() != b.grads.size()) return false;
  for (const auto& kv : a.grads) if (!b.grads.count(kv.first) || !eq(kv.second, b.grads.at(kv.first))) return false;
  return true;
}

static void test_goldens(const Golden& gold, cl::Device& dev) {
  constexpr double kTol = 2e-4;
  double wy = 0, wg = 0, wl = 0, ws = 0, w_gold = 0;
  int bad = 0;
  for (const Case& c : gold.cases) {
    Built b = vt::build(c);
    const vt::Values vals = vt::golden_values(b, gold, c);
    const vt::Result cpu = vt::run_cpu_values(b, vals), gpu = run_gpu(b, vals, dev);
    const double cancel = cancel_scale(b, vals, cpu.y);
    const Diff d = compare(gpu, cpu, cancel);
    // and straight against PyTorch
    double eg = vt::norm_err(gpu.y, gold.get(c, "y"));
    for (const auto& kv : gpu.grads)
      eg = std::max(eg, norm_err_floor(kv.second, gold.get(c, "g_" + kv.first), kv.first == "x" && cancel > 0 ? 0.06 * cancel : 1e-6));
    wy = std::max(wy, d.y); wg = std::max(wg, d.grad); wl = std::max(wl, d.loss); ws = std::max(ws, d.stats); w_gold = std::max(w_gold, eg);
    const bool ok = d.y < kTol && d.grad < kTol && d.loss < kTol && d.stats < kTol && d.same_grad_set && eg < 1e-3;
    if (!ok) { ++bad; check(false, c.name + ": GPU vs CPU y " + std::to_string(d.y) + " grads " + std::to_string(d.grad) + " loss " + std::to_string(d.loss) + " vs torch " + std::to_string(eg)); }
  }
  char msg[300];
  std::snprintf(msg, sizeof msg, "%zu golden cases, GPU vs CPU: y %.1e, grads %.1e, loss %.1e, batch stats %.1e; GPU vs PyTorch %.1e", gold.cases.size(), wy, wg, wl, ws, w_gold);
  check(bad == 0, msg);
}

static void test_random(cl::Device& dev, int iterations) {
  int compared = 0, rejected = 0, degenerate = 0;
  double wy = 0, wg = 0;
  std::map<std::string, int> per_op;
  for (int it = 0; it < iterations; ++it) {
    vt::Rng rng(5000 + it);
    vt::Spec sp = vt::random_spec(rng);
    Built b;
    try { b = vt::build_from(sp.c, sp.in); } catch (const std::invalid_argument&) { ++rejected; continue; }
    const vt::Values vals = vt::random_values(b, 31 + it);
    const vt::Result cpu = vt::run_cpu_values(b, vals), gpu = run_gpu(b, vals, dev);
    const double cancel = cancel_scale(b, vals, cpu.y);
    const Diff d = compare(gpu, cpu, cancel);
    wy = std::max(wy, d.y); wg = std::max(wg, d.grad);
    ++compared; ++per_op[sp.c.op];
    if (cancel > 0) ++degenerate;
    if (!(d.y < 2e-4 && d.grad < 2e-4 && d.loss < 2e-4 && d.stats < 2e-4 && d.same_grad_set)) {
      char m[300];
      std::snprintf(m, sizeof m, "random %s #%d: GPU vs CPU y %.2e grads %.2e loss %.2e stats %.2e", sp.c.op.c_str(), it, d.y, d.grad, d.loss, d.stats);
      check(false, m);
      return;
    }
  }
  char msg[240];
  std::snprintf(msg, sizeof msg, "%d random configurations over %zu ops, GPU == CPU (y %.1e, grads %.1e; %d degenerate norms judged by ulp); %d rejected by the builders", compared, per_op.size(), wy, wg, degenerate, rejected);
  check(compared > iterations / 2 && per_op.size() >= 17, msg);
}

static void test_determinism(const Golden& gold, cl::Device& dev) {
  int n = 0;
  bool same = true;
  for (const Case& c : gold.cases) {
    if (c.op != "batchnorm2d_train" && c.op != "groupnorm" && c.op != "maxpool2d" && c.op != "upsample_bilinear2d" && c.op != "adaptive_avg_pool2d") continue;
    Built b = vt::build(c);
    const vt::Values vals = vt::golden_values(b, gold, c);
    same = same && bit_equal(run_gpu(b, vals, dev), run_gpu(b, vals, dev, 3));  // a second executor and a different number of runs
    ++n;
  }
  check(same && n > 10, "GPU results are bit-identical across executors and repeated runs (" + std::to_string(n) + " cases, no float atomics)");
}

// Sizes the goldens do not reach: wide channels / long reductions (several strides of the 128-lane workgroup),
// a big batch, a non-square large map; and a CNN trained for a few steps on the GPU.
static void test_larger_shapes(cl::Device& dev) {
  struct Cfg { const char* op; std::vector<int64_t> x; std::function<void(Case&)> attrs; };
  const std::vector<Cfg> cfgs = {
      {"batchnorm2d_train", {4, 32, 20, 33}, [](Case& c) { vt::set_attr(c, "eps", 1e-5); }},
      {"groupnorm", {3, 32, 17, 19}, [](Case& c) { vt::set_attr(c, "groups", 8); vt::set_attr(c, "eps", 1e-5); }},
      {"groupnorm", {2, 64, 1, 1}, [](Case& c) { vt::set_attr(c, "groups", 32); vt::set_attr(c, "eps", 1e-5); }},
      {"adaptive_avg_pool2d", {2, 8, 56, 57}, [](Case& c) { vt::set_attr(c, "oh", 1); vt::set_attr(c, "ow", 1); }},
      {"adaptive_avg_pool2d", {2, 8, 56, 57}, [](Case& c) { vt::set_attr(c, "oh", 7); vt::set_attr(c, "ow", 5); }},
      {"maxpool2d", {2, 8, 56, 57}, [](Case& c) { for (auto k : {"kh", "kw"}) vt::set_attr(c, k, 3); for (auto k : {"sh", "sw"}) vt::set_attr(c, k, 2); for (auto k : {"ph", "pw"}) vt::set_attr(c, k, 1); for (auto k : {"dh", "dw"}) vt::set_attr(c, k, 1); vt::set_attr(c, "ceil", 0); }},
      {"upsample_bilinear2d", {2, 8, 23, 29}, [](Case& c) { vt::set_attr(c, "oh", 92); vt::set_attr(c, "ow", 87); vt::set_attr(c, "ac", 0); }},
      {"pixel_shuffle", {2, 36, 14, 15}, [](Case& c) { vt::set_attr(c, "r", 3); }},
  };
  for (const Cfg& cfg : cfgs) {
    Case c;
    c.name = cfg.op; c.op = cfg.op;
    cfg.attrs(c);
    vt::Inputs in;
    in["x"] = {cfg.x, true};
    if (c.op == "batchnorm2d_train" || c.op == "groupnorm") { in["gamma"] = {{cfg.x[1]}, true}; in["beta"] = {{cfg.x[1]}, true}; }
    Built b = vt::build_from(c, in);
    const vt::Values vals = vt::random_values(b, 77);
    const auto t0 = std::chrono::steady_clock::now();
    const vt::Result cpu = vt::run_cpu_values(b, vals);
    const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const vt::Result gpu = run_gpu(b, vals, dev);
    const Diff d = compare(gpu, cpu, cancel_scale(b, vals, cpu.y));
    char msg[240];
    std::snprintf(msg, sizeof msg, "%-20s x %lldx%lldx%lldx%lld: GPU == CPU (y %.1e, grads %.1e; CPU fwd+bwd %.0f ms)", cfg.op, (long long)cfg.x[0], (long long)cfg.x[1], (long long)cfg.x[2], (long long)cfg.x[3], d.y, d.grad, cpu_ms);
    check(d.y < 2e-4 && d.grad < 2e-4 && d.loss < 2e-4 && d.stats < 2e-4, msg);
  }
}

static void test_training(cl::Device& dev) {
  // conv -> batchnorm (batch statistics) -> relu -> maxpool -> global pool -> linear, SGD on the GPU. Two classes:
  // a bright vertical bar on the left or on the right of a noisy 8x8 image.
  const int B = 16;
  Graph g;
  const int x = g.input({B, 1, 8, 8}, "x"), lab = g.input({B}, "labels");
  const int w1 = g.param({6, 1, 3, 3}, "w1"), b1 = g.param({6}, "b1"), ga = g.param({6}, "g"), be = g.param({6}, "b");
  const int fw = g.param({6, 2}, "fw"), fb = g.param({2}, "fb");
  int h = g.conv2d(x, w1, b1, 1);
  int stats = -1;
  h = g.relu(g.batchnorm2d_train(h, ga, be, 1e-5f, &stats));
  h = g.maxpool2d(h, 2, 2);
  h = g.reshape(g.global_avg_pool(h), {B, 6});
  const int loss = g.softmax_ce(g.add_bias(g.matmul(h, fw), fb), lab);
  AdrenoExecutor gpu(compile(g, loss, {stats}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  gpu.set_param(w1, Tensor::randn({6, 1, 3, 3}, 1, 0.3f)); gpu.set_param(b1, Tensor({6}, 0.0f));
  gpu.set_param(ga, Tensor({6}, 1.0f)); gpu.set_param(be, Tensor({6}, 0.0f));
  gpu.set_param(fw, Tensor::randn({6, 2}, 2, 0.3f)); gpu.set_param(fb, Tensor({2}, 0.0f));
  Tensor xs = Tensor::randn({B, 1, 8, 8}, 3, 0.3f), ys({B});
  for (int i = 0; i < B; ++i) {
    ys[i] = static_cast<float>(i % 2);
    for (int r = 0; r < 8; ++r) for (int c = 0; c < 2; ++c) xs[(static_cast<size_t>(i) * 8 + r) * 8 + (i % 2 ? 6 + c : c)] += 2.0f;
  }
  gpu.set_input(x, xs); gpu.set_input(lab, ys);
  gpu.use_sgd({0.2f, 0.9f, 0.0f});
  const float first = gpu.train_step();
  float last = first;
  for (int i = 0; i < 60; ++i) last = gpu.train_step();
  const Tensor st = gpu.read(stats);
  bool finite = true;
  for (size_t i = 0; i < st.numel(); ++i) finite = finite && std::isfinite(st[i]);
  char msg[160];
  std::snprintf(msg, sizeof msg, "GPU trains conv + batchnorm(batch stats) + maxpool CNN: loss %.3f -> %.4f", first, last);
  check(last < 0.1f * first && finite, msg);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  Golden gold;
  try { gold = vt::load_golden(); }
  catch (const std::exception& e) { std::printf("FAIL cannot load the golden data: %s\n", e.what()); return 1; }
  test_goldens(gold, *dev);
  test_determinism(gold, *dev);
  test_random(*dev, std::getenv("AIC_FUZZ_ITERS") ? std::atoi(std::getenv("AIC_FUZZ_ITERS")) : 700);
  test_larger_shapes(*dev);
  test_training(*dev);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
