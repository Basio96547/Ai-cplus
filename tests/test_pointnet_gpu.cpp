// aic:gpu
// PointNet on the OpenCL executor (PoCL on a PC, Adreno on the phone): every PyTorch fixture case (cls / seg, with and without
// T-Nets, the paper's (64,64) MLP, odd sizes, duplicated points, ignored labels) must agree with the CPU executor and with
// PyTorch: logits, transforms, loss, the BatchNorm statistics and the gradient of every trainable parameter. Also: bit-identical
// repeat runs, the full-size model (published widths, N = 1024, batch 32) forward + training step with time and peak memory, a
// full-width comparison with PyTorch when AIC_POINTNET_FULL_DIR is set (see tests/test_pointnet_scale.cpp), and a GPU training
// loop that must overfit one batch. Needs an OpenCL device; exits 2 without one.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

#include "backends/adreno/adreno_executor.h"
#include "tests/gradcheck.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
namespace pn = aic::test::pn;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static double rel_diff(double a, double b) { return std::fabs(a - b) / std::max(1e-3, std::fabs(b)); }

static double ms_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

struct GpuResult {
  pn::Run run;
  double arena_mb = 0, ms = 0;
};

static GpuResult run_gpu(const nn::PointNetModel& m, const nn::PointNetWeights& w, const Tensor& points, const Tensor& labels, cl::Device& dev, bool backward, int repeats = 1) {
  AdrenoExecutor gpu(compile(m.g, backward ? m.loss : m.logits, m.keep(), AdrenoExecutor::program_alignment_floats(dev), backward), dev);
  for (const auto& [name, t] : w) gpu.set_param(m.params.at(name), t);
  for (const auto& [id, t] : m.constants) gpu.set_input(id, t);
  gpu.set_input(m.points, points);
  if (m.labels >= 0) gpu.set_input(m.labels, labels);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i) gpu.run();
  GpuResult r;
  r.run = pn::collect(m, gpu.program(), [&](int node) { return gpu.read(node); }, backward);
  r.ms = ms_since(t0) / repeats;
  r.arena_mb = static_cast<double>(gpu.program().plan.arena_floats) * 4.0 / 1e6;
  return r;
}

static bool bit_equal(const pn::Run& a, const pn::Run& b) {
  auto eq = [](const Tensor& x, const Tensor& y) { return x.numel() == y.numel() && std::memcmp(x.data(), y.data(), x.numel() * 4) == 0; };
  if (!eq(a.logits, b.logits) || a.loss != b.loss || a.grads.size() != b.grads.size()) return false;
  for (const auto& kv : a.grads) if (!b.grads.count(kv.first) || !eq(kv.second, b.grads.at(kv.first))) return false;
  for (const auto& kv : a.stats) if (!b.stats.count(kv.first) || !eq(kv.second, b.stats.at(kv.first))) return false;
  return true;
}

static nn::PointNetModel build(const nn::PointNetConfig& c, nn::BnMode bn, bool loss) {
  nn::PointNetConfig cfg = c;
  cfg.bn = bn;
  cfg.with_loss = loss;
  return nn::build_pointnet(cfg);
}

static void test_fixtures(const std::vector<pn::Case>& cases, cl::Device& dev) {
  double w_eval = 0, w_cpu = 0, w_cpu_grad = 0, w_torch = 0, w_stats = 0, w_rel = 0;
  int bad = 0;
  for (const pn::Case& c : cases) {
    const nn::PointNetModel train = build(c.cfg, nn::BnMode::Batch, true), eval = build(c.cfg, nn::BnMode::Running, false);
    const pn::Fixture f = pn::load_fixture(c, train);
    const pn::Run e = run_gpu(eval, f.weights, f.points, f.labels, dev, false).run;
    double ee = pn::norm_err(e.logits, f.io.at("eval.logits"));
    if (eval.trans >= 0) ee = std::max(ee, pn::norm_err(e.trans, f.io.at("eval.trans")));
    if (eval.trans_feat >= 0) ee = std::max(ee, pn::norm_err(e.trans_feat, f.io.at("eval.trans_feat")));
    const pn::Run g = run_gpu(train, f.weights, f.points, f.labels, dev, true).run;
    const pn::Run cpu = pn::run_cpu(train, f.weights, f.points, f.labels, true);
    double ec = std::max(pn::norm_err(g.logits, cpu.logits), rel_diff(g.loss, cpu.loss));
    if (train.trans >= 0) ec = std::max(ec, pn::norm_err(g.trans, cpu.trans));
    if (train.trans_feat >= 0) ec = std::max(ec, pn::norm_err(g.trans_feat, cpu.trans_feat));
    double es = 0;
    for (const auto& kv : cpu.stats) es = std::max(es, pn::norm_err(g.stats.at(kv.first), kv.second, 1e-5));
    const pn::GradCmp gcpu = pn::compare_grads(g.grads, cpu.grads);
    std::map<std::string, Tensor> want;
    for (const auto& kv : f.io) if (kv.first.rfind("grad.", 0) == 0) want[kv.first.substr(5)] = kv.second;
    const pn::GradCmp gt = pn::compare_grads(g.grads, want);
    const double et = std::max({pn::norm_err(g.logits, f.io.at("train.logits")), rel_diff(g.loss, f.io.at("train.loss")[0])});
    w_eval = std::max(w_eval, ee); w_cpu = std::max(w_cpu, ec); w_cpu_grad = std::max(w_cpu_grad, gcpu.bound); w_torch = std::max(w_torch, gt.bound);
    w_stats = std::max(w_stats, es); w_rel = std::max({w_rel, gcpu.rel, gt.rel});
    const bool ok = ee < 2e-4 && ec < 2e-4 && es < 2e-4 && gcpu.same_set && gcpu.bound <= 1.0 && gcpu.rel < 2e-3 && gt.same_set && gt.bound <= 1.0 && gt.rel < 2e-3 && et < 2e-4;
    if (!ok) {
      ++bad;
      char msg[400];
      std::snprintf(msg, sizeof msg, "%s: eval vs torch %.1e, train GPU vs CPU %.1e, stats %.1e, grads GPU vs CPU %.2f (%s) rel %.1e, grads vs torch %.2f (%s) rel %.1e, train vs torch %.1e", c.name.c_str(),
                    ee, ec, es, gcpu.bound, gcpu.worst.c_str(), gcpu.rel, gt.bound, gt.worst.c_str(), gt.rel, et);
      check(false, msg);
    }
  }
  char msg[400];
  std::snprintf(msg, sizeof msg, "%zu fixture cases on the GPU: eval vs PyTorch %.1e; train GPU vs CPU %.1e (BN statistics %.1e); gradients of every parameter GPU vs CPU %.2f and vs PyTorch %.2f of the allowance (signal-carrying gradients to %.1e)",
                cases.size(), w_eval, w_cpu, w_stats, w_cpu_grad, w_torch, w_rel);
  check(bad == 0, msg);
}

static void test_determinism(const std::vector<pn::Case>& cases, cl::Device& dev) {
  int n = 0;
  bool same = true;
  for (const pn::Case& c : cases) {
    if (c.name != "cls_tnets" && c.name != "seg_tnets" && c.name != "cls_dup") continue;
    const nn::PointNetModel train = build(c.cfg, nn::BnMode::Batch, true);
    const pn::Fixture f = pn::load_fixture(c, train);
    same = same && bit_equal(run_gpu(train, f.weights, f.points, f.labels, dev, true).run, run_gpu(train, f.weights, f.points, f.labels, dev, true, 3).run);  // other executor, other number of runs
    ++n;
  }
  check(same && n == 3, "GPU runs are bit-identical across executors and repeated runs (loss, logits, statistics and every gradient; " + std::to_string(n) + " cases)");
}

static void test_scale_task(cl::Device& dev, nn::PointNetTask task, int B, int N) {
  {
    const bool seg = task == nn::PointNetTask::Seg;
    nn::PointNetConfig cfg;
    cfg.task = task; cfg.batch = B; cfg.points = N; cfg.classes = seg ? 50 : 40;
    const nn::PointNetModel inf = build(cfg, nn::BnMode::Running, false), train = build(cfg, nn::BnMode::Batch, true);
    const nn::PointNetWeights w = nn::init_pointnet_weights(train, 3);
    nn::PointNetWeights w2 = w;
    for (const std::string& layer : train.tnet_out_layers) w2.at(layer + ".weight") = Tensor::randn(w2.at(layer + ".weight").shape(), 9, 0.01f);
    const Tensor pts = pn::random_points(B, N, 5), lab = pn::random_labels(seg ? static_cast<int64_t>(B) * N : B, cfg.classes);
    const GpuResult f = run_gpu(inf, w, pts, lab, dev, false);
    bool finite = true;
    for (size_t i = 0; i < f.run.logits.numel(); ++i) finite = finite && std::isfinite(f.run.logits[i]);
    char msg[300];
    std::snprintf(msg, sizeof msg, "full-size %s forward on the GPU, B=%d N=%d: %.0f ms, planned arena %.0f MB, peak process memory %.0f MB", seg ? "segmentation" : "classification", B, N, f.ms, f.arena_mb, pn::vm_hwm_mb());
    check(finite, msg);
    const GpuResult t = run_gpu(train, w2, pts, lab, dev, true);
    size_t trainable = 0;
    for (const auto& [n, id] : train.params) trainable += train.g.node(id).trainable;
    bool gfinite = t.run.grads.size() == trainable;
    for (const auto& kv : t.run.grads) for (size_t i = 0; i < kv.second.numel(); ++i) gfinite = gfinite && std::isfinite(kv.second[i]);
    std::snprintf(msg, sizeof msg, "full-size %s train step on the GPU (fwd + bwd, 3.5 M parameters), B=%d N=%d: %.0f ms, loss %.3f (ln k %.3f), reg %.3f, planned arena %.0f MB, peak process memory %.0f MB",
                  seg ? "segmentation" : "classification", B, N, t.ms, t.run.loss, std::log(static_cast<double>(cfg.classes)), t.run.reg, t.arena_mb, pn::vm_hwm_mb());
    check(gfinite && std::isfinite(t.run.loss), msg);
  }
}

// A phone GPU caps one allocation (Adreno 830: 1 GiB) and the published widths at batch 32 x 1024 points plan a bigger activation arena:
// the engine refuses that readably, and the test then halves the batch, as a user would.
static void test_scale(cl::Device& dev, int B, int N) {
  for (const nn::PointNetTask task : {nn::PointNetTask::Cls, nn::PointNetTask::Seg}) {
    for (int b = B; b >= 1; b /= 2) {
      try { test_scale_task(dev, task, b, N); break; }
      catch (const std::runtime_error& e) {
        if (b == 1 || !std::strstr(e.what(), "max single allocation")) throw;
        std::printf("      %s B=%d: %s -> halving the batch\n", task == nn::PointNetTask::Seg ? "segmentation" : "classification", b, e.what());
      }
    }
  }
}

// Same full-width model, small batch: GPU vs the CPU executor (the CPU needs seconds, not minutes, at B = 8, N = 256).
static void test_full_width_vs_cpu(cl::Device& dev) {
  nn::PointNetConfig cfg;
  cfg.batch = 8; cfg.points = 256; cfg.classes = 40;
  const nn::PointNetModel train = build(cfg, nn::BnMode::Batch, true);
  nn::PointNetWeights w = nn::init_pointnet_weights(train, 4);
  for (auto& [name, t] : w) {  // non-trivial T-Nets and BatchNorm affine: random everything
    if (name.find("running_var") != std::string::npos) continue;
    if (name.find("running_mean") != std::string::npos) continue;
    const Tensor noise = Tensor::randn(t.shape(), 100 + name.size() * 7 + name.back(), name.find("fc3") != std::string::npos && name.find("stn") != std::string::npos ? 0.02f : 0.05f);
    for (size_t i = 0; i < t.numel(); ++i) t[i] += noise[i];
  }
  const Tensor pts = pn::random_points(8, 256, 8), lab = pn::random_labels(8, 40);
  const GpuResult g = run_gpu(train, w, pts, lab, dev, true);
  const pn::Run c = pn::run_cpu(train, w, pts, lab, true);
  const pn::GradCmp gc = pn::compare_grads(g.run.grads, c.grads);
  const double e = std::max({pn::norm_err(g.run.logits, c.logits), pn::norm_err(g.run.trans, c.trans), pn::norm_err(g.run.trans_feat, c.trans_feat), rel_diff(g.run.loss, c.loss)});
  char msg[300];
  std::snprintf(msg, sizeof msg, "published widths B=8 N=256: GPU vs CPU outputs %.1e, %zu gradients %.2f of the allowance (signal-carrying %.1e)", e, c.grads.size(), gc.bound, gc.rel);
  check(e < 5e-4 && gc.same_set && gc.bound <= 1.0 && gc.rel < 2e-3, msg);
}

static void test_full_width_torch(const std::string& dir, cl::Device& dev) {
  for (const std::string name : {"full_cls", "full_seg"}) {
    pn::Case c;
    c.name = name; c.dir = dir + "/" + name; c.cfg = pn::read_config(c.dir);
    const nn::PointNetModel train = build(c.cfg, nn::BnMode::Batch, true), eval = build(c.cfg, nn::BnMode::Running, false);
    const pn::Fixture f = pn::load_fixture(c, train);
    const pn::Run a = run_gpu(eval, f.weights, f.points, f.labels, dev, false).run, b = run_gpu(train, f.weights, f.points, f.labels, dev, true).run;
    const std::map<std::string, Tensor> want = pn::prefixed(f.io, "grad.");
    const pn::TolCmp gc = pn::compare_grads_tol(b.grads, want, pn::prefixed(f.io, "tol."));
    const double e_l = pn::norm_err(a.logits, f.io.at("eval.logits")), e_t = pn::norm_err(a.trans, f.io.at("eval.trans")), e_f = pn::norm_err(a.trans_feat, f.io.at("eval.trans_feat"));
    const double ee = std::max({e_l, e_t, e_f});
    const pn::Run ca = pn::run_cpu(eval, f.weights, f.points, f.labels, false);
    std::printf("     (eval GPU vs CPU: logits %.1e, T-Net 3x3 %.1e, T-Net 64x64 %.1e; CPU vs PyTorch: logits %.1e)\n", pn::norm_err(a.logits, ca.logits), pn::norm_err(a.trans, ca.trans), pn::norm_err(a.trans_feat, ca.trans_feat), pn::norm_err(ca.logits, f.io.at("eval.logits")));
    const double el = std::fabs(b.loss - f.io.at("train.loss")[0]) / std::fabs(f.io.at("train.loss")[0]);
    char msg[500];
    std::snprintf(msg, sizeof msg, "%s on the GPU (published widths) vs PyTorch: eval logits %.1e, T-Net 3x3 %.1e, T-Net 64x64 %.1e, loss %.1e, %zu gradients vs the float64 reference %.2f of 5x PyTorch's own float32 error (worst %s, largest error %.1e of the largest gradient)", name.c_str(), e_l, e_t, e_f, el, want.size(), gc.ratio, gc.worst.c_str(), gc.err);
    check(ee < 2e-4 && el < 1e-4 && gc.same_set && gc.ratio <= 1.0, msg);
  }
}

// AdamW on the GPU with the BatchNorm running statistics folded in on the host: one batch must be overfitted, and then the
// frozen-statistics (inference) graph with the trained weights must classify that batch correctly too.
static void test_overfit(cl::Device& dev) {
  nn::PointNetConfig cfg;
  cfg.batch = 8; cfg.points = 64; cfg.classes = 4;
  cfg.mlp1 = {16}; cfg.mlp2 = {32, 64}; cfg.tnet_local = {16, 32, 64}; cfg.tnet_global = {32, 16}; cfg.head = {32, 16};
  cfg.reg_weight = 0.01f;
  const nn::PointNetModel m = build(cfg, nn::BnMode::Batch, true);
  AdrenoExecutor gpu(compile(m.g, m.loss, m.keep(), AdrenoExecutor::program_alignment_floats(dev)), dev);
  nn::PointNetWeights w = nn::init_pointnet_weights(m, 1);
  for (const auto& [name, t] : w) gpu.set_param(m.params.at(name), t);
  for (const auto& [id, t] : m.constants) gpu.set_input(id, t);
  Tensor pts({8, 3, 1, 64}), lab({8});
  for (int b = 0; b < 8; ++b) {  // class = which axis the points spread along (plus the sign), noisy
    lab[b] = static_cast<float>(b % 4);
    const Tensor noise = Tensor::randn({3, 64}, 20 + b, 0.1f);
    for (int n = 0; n < 64; ++n) {
      const float s = (n % 8 - 3.5f) / 3.5f;
      for (int c = 0; c < 3; ++c) pts[static_cast<size_t>((b * 3 + c) * 64 + n)] = noise[static_cast<size_t>(c * 64 + n)] + (c == b % 3 ? s : 0.0f) + (b % 4 == 3 ? 0.5f * s : 0.0f);
    }
  }
  gpu.set_input(m.points, pts); gpu.set_input(m.labels, lab);
  gpu.use_adamw({3e-3f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = gpu.train_step();
  float last = first;
  for (int i = 0; i < 150; ++i) {
    last = gpu.train_step();
    for (const nn::PointNetBn& b : m.bns) {
      const Tensor st = gpu.read(b.stats);
      Tensor rm = w.at(b.name + ".running_mean"), rv = w.at(b.name + ".running_var");
      nn::update_running_stats(rm, rv, st.data(), 0.1f);
      w[b.name + ".running_mean"] = rm; w[b.name + ".running_var"] = rv;
    }
  }
  check(std::isfinite(last) && last < 0.1f * first, "AdamW on the GPU overfits one batch: loss " + std::to_string(first) + " -> " + std::to_string(last));
  for (const auto& [name, id] : m.params) if (m.g.node(id).trainable) w[name] = gpu.get_param(id);
  const nn::PointNetModel inf = build(cfg, nn::BnMode::Running, false);
  const pn::Run r = run_gpu(inf, w, pts, lab, dev, false).run;
  int hit = 0;
  for (int b = 0; b < 8; ++b) {
    int best = 0;
    for (int k = 1; k < 4; ++k) if (r.logits[static_cast<size_t>(b * 4 + k)] > r.logits[static_cast<size_t>(b * 4 + best)]) best = k;
    hit += best == static_cast<int>(lab[b]);
  }
  check(hit == 8, "inference graph (running statistics folded in on the host) classifies the training batch: " + std::to_string(hit) + "/8");
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const std::vector<pn::Case> cases = pn::load_cases();
    test_fixtures(cases, *dev);
    test_determinism(cases, *dev);
    test_overfit(*dev);
    test_full_width_vs_cpu(*dev);
    if (const char* d = std::getenv("AIC_POINTNET_FULL_DIR")) test_full_width_torch(d, *dev);
    test_scale(*dev, std::getenv("AIC_PN_BATCH") ? std::atoi(std::getenv("AIC_PN_BATCH")) : 32, std::getenv("AIC_PN_POINTS") ? std::atoi(std::getenv("AIC_PN_POINTS")) : 1024);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
