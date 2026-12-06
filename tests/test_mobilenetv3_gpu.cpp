// aic:gpu
// MobileNetV3 on the OpenCL backend (PoCL on a PC, Adreno on the phone). Same checks as tests/test_mobilenetv3.cpp, now with the GPU
// executor: eval taps, the batch-statistics training step (loss, every gradient, BatchNorm statistics) and the frozen-BN step against
// timm's float64 reference AND against the CPU executor; real-size Large / Small forward + one training step on the GPU and the CPU
// executor (time, activation arena, process peak VmHWM, GPU-vs-CPU agreement); the image classifier pipeline (engine/imgcls.cpp) on
// a synthetic photo set with the GPU executor, head-only and full fine-tuning, compared with the CPU executor.
// Env: AIC_TEST_REAL=small|large runs one real-size architecture, AIC_TEST_SECTION=model,imgcls,real: the groups to run (default all).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "engine/imgcls.h"
#include "engine/runner.h"
#include "nn/batchnorm_stats.h"
#include "tests/mobilenetv3_fixture.h"

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_fail;
}

// GPU kernels sum in another order than the CPU reference and than torch; the float32 noise of the model itself is ~4e-5 (see the CPU test),
// the GPU adds a little. Measured worst cases are printed with every check.
static constexpr double kGpuEvalTol = 2e-4, kGpuGradTol = 3e-3, kGpuVsCpuTol = 1e-4;

// ---- 1. eval forward -----------------------------------------------------------------------------------------------------
static void test_eval(Case& c, cl::Device& dev) {
  std::printf("[%s: eval forward on the GPU, taps vs timm (float64) and vs the CPU executor]\n", c.name.c_str());
  const MobileNetV3Model m = build_mobilenetv3(c.cfg);
  std::vector<int> keep;
  for (const auto& [n, id] : m.taps) keep.push_back(id);
  AdrenoExecutor gpu(compile(m.g, m.logits, keep, AdrenoExecutor::program_alignment_floats(dev), false), dev);
  Executor cpu(compile(m.g, m.logits, keep, 16, false));
  auto set = [&](int id, const Tensor& t) { gpu.set_param(id, t); cpu.param(id) = t; };
  load_mobilenetv3(m, *c.weights, set);
  const Tensor in = c.exp->load("input");
  gpu.set_input(m.image, in);
  cpu.set_input(m.image, in);
  gpu.run();
  cpu.run();
  double w_ref = 0, w_cpu = 0;
  std::string wn;
  for (const auto& [name, id] : m.taps) {
    const Tensor g = gpu.read(id);
    const double e = rel_err(g.data(), c.exp->load("eval." + name));
    if (e > w_ref) { w_ref = e; wn = name; }
    w_cpu = std::max(w_cpu, rel_err(g.data(), [&] { Tensor t(m.g.node(id).shape); std::memcpy(t.data(), cpu.value(id), t.numel() * sizeof(float)); return t; }()));
  }
  check(w_ref < kGpuEvalTol, std::to_string(m.taps.size()) + " taps vs timm float64: worst relative error " + std::to_string(w_ref) + " (" + wn + ", limit " + std::to_string(kGpuEvalTol) + ")");
  check(w_cpu < kGpuVsCpuTol, "taps vs the CPU executor: worst relative error " + std::to_string(w_cpu) + " (limit " + std::to_string(kGpuVsCpuTol) + ")");
}

// ---- 2. training-mode step and frozen-BN step ----------------------------------------------------------------------------------
struct StepOut {
  float loss = 0;
  std::map<std::string, Tensor> grads;
  Tensor logits;
  std::map<std::string, Tensor> stats;  // BatchNorm [2, C] statistics, by layer name
};

static StepOut run_step(Case& c, const MobileNetV3Config& cfg, bool gpu_dev, cl::Device& dev) {
  const MobileNetV3Model m = build_mobilenetv3(cfg);
  std::vector<int> keep{m.logits};
  for (const auto& b : m.bns) if (b.stats >= 0) keep.push_back(b.stats);
  StepOut out;
  const Tensor in = c.exp->load("input"), lab = c.exp->load("labels");
  if (gpu_dev) {
    AdrenoExecutor ex(compile(m.g, m.loss, keep, AdrenoExecutor::program_alignment_floats(dev), true), dev);
    load_mobilenetv3(m, *c.weights, [&](int id, const Tensor& t) { ex.set_param(id, t); });
    ex.set_input(m.image, in);
    ex.set_input(m.labels, lab);
    ex.run();
    out.loss = ex.loss();
    out.logits = ex.read(m.logits);
    for (const auto& [pn, gn] : ex.program().param_grads)
      for (const auto& [name, id] : m.params) if (id == pn) out.grads[name] = ex.read(gn);
    for (const auto& b : m.bns) if (b.stats >= 0) out.stats[b.name] = ex.read(b.stats);
  } else {
    Executor ex(compile(m.g, m.loss, keep, 16, true));
    load_mobilenetv3(m, *c.weights, [&](int id, const Tensor& t) { ex.param(id) = t; });
    ex.set_input(m.image, in);
    ex.set_input(m.labels, lab);
    ex.run();
    out.loss = ex.loss();
    auto copy = [&](int node) { Tensor t(ex.program().graph.node(node).shape); std::memcpy(t.data(), ex.value(node), t.numel() * sizeof(float)); return t; };
    out.logits = copy(m.logits);
    for (const auto& [pn, gn] : ex.program().param_grads)
      for (const auto& [name, id] : m.params) if (id == pn) out.grads[name] = copy(gn);
    for (const auto& b : m.bns) if (b.stats >= 0) out.stats[b.name] = copy(b.stats);
  }
  return out;
}

static void test_steps(Case& c, cl::Device& dev) {
  struct Mode { const char* label; MnV3BnMode bn; bool affine; const char* prefix; };
  for (const Mode& md : {Mode{"batch-statistics BatchNorm", MnV3BnMode::Train, true, "train"}, Mode{"frozen BatchNorm, affine trains", MnV3BnMode::Infer, true, "frozen"},
                         Mode{"frozen BatchNorm, nothing of BN trains", MnV3BnMode::Infer, false, "frozen"}}) {
    std::printf("[%s: training step on the GPU, %s]\n", c.name.c_str(), md.label);
    MobileNetV3Config cfg = c.cfg;
    cfg.tune = Tune::All; cfg.bn = md.bn; cfg.train_bn_affine = md.affine; cfg.with_loss = true;
    const StepOut g = run_step(c, cfg, true, dev), ref = run_step(c, cfg, false, dev);
    const double ref_loss = c.exp->load(std::string(md.prefix) + ".loss")[0];
    check(std::fabs(g.loss - ref_loss) < 2e-4 * std::max(1.0, std::fabs(ref_loss)) && std::fabs(g.loss - ref.loss) < 1e-4 * std::max(1.0f, std::fabs(ref.loss)),
          "loss " + std::to_string(g.loss) + " (torch " + std::to_string(ref_loss) + ", CPU executor " + std::to_string(ref.loss) + ")");
    if (md.bn == MnV3BnMode::Train) check(rel_err(g.logits.data(), c.exp->load("train.logits")) < kGpuEvalTol, "train-mode logits vs torch");
    const double gfloor = 1e-4 * max_abs_of(*c.exp, std::string(md.prefix) + ".grad.");
    double w_ref = 0, w_cpu = 0;
    std::string wn;
    size_t n = 0;
    for (const auto& [name, info] : c.exp->tensors()) {
      const std::string pre = std::string(md.prefix) + ".grad.";
      if (name.rfind(pre, 0) != 0) continue;
      const std::string pname = name.substr(pre.size());
      auto it = g.grads.find(pname);
      if (it == g.grads.end()) { if (md.affine || (pname.find(".bn") == std::string::npos && pname.rfind("bn1.", 0) != 0)) check(false, "no gradient for " + pname); continue; }
      const double e = rel_err(it->second.data(), c.exp->load(name), gfloor);
      if (e > w_ref) { w_ref = e; wn = pname; }
      w_cpu = std::max(w_cpu, rel_err(it->second.data(), ref.grads.at(pname), gfloor));
      ++n;
    }
    check(n > 5 && w_ref < kGpuGradTol, std::to_string(n) + " gradients vs torch: worst relative error " + std::to_string(w_ref) + " (" + wn + ", limit " + std::to_string(kGpuGradTol) + ")");
    check(w_cpu < kGpuGradTol, "gradients vs the CPU executor: worst relative error " + std::to_string(w_cpu));
    if (md.bn == MnV3BnMode::Train) {  // running statistics: the host update from the GPU's batch statistics gives torch's numbers
      const MobileNetV3Model m = build_mobilenetv3(cfg);
      double ws = 0;
      for (const auto& b : m.bns) {
        Tensor mean = c.weights->load(b.name + ".running_mean"), var = c.weights->load(b.name + ".running_var");
        update_running_stats(mean, var, g.stats.at(b.name).data(), 0.1f);
        ws = std::max({ws, rel_err(mean.data(), c.exp->load("train.run_mean." + b.name)), rel_err(var.data(), c.exp->load("train.run_var." + b.name))});
      }
      check(ws < 1e-4, "running mean / var after one step (host update from the GPU's batch statistics) equal torch's: worst relative error " + std::to_string(ws));
    }
  }
}

// ---- 3. real-size Large / Small ---------------------------------------------------------------------------------------------------
struct RealOut { double fwd_ms = 0, step_ms = 0, arena_fwd = 0, arena_train = 0; Tensor logits; float loss = 0; double gsum = 0; };

static void fwd_and_step(const char* arch, int batch, bool gpu, cl::Device* dev, RealOut* out) {
  MobileNetV3Config cfg = mobilenetv3_config_for(arch);
  cfg.batch = batch; cfg.image = 224;
  const Tensor img = Tensor::randn({batch, 3, 224, 224}, 9, 1.0f);
  {  // forward only
    const MobileNetV3Model m = build_mobilenetv3(cfg);
    Program p = compile(m.g, m.logits, {}, gpu ? AdrenoExecutor::program_alignment_floats(*dev) : 16, false);
    out->arena_fwd = static_cast<double>(p.plan.arena_floats) * 4 / 1048576.0;
    if (gpu) {
      AdrenoExecutor ex(std::move(p), *dev);
      init_mobilenetv3_random(m, [&](int id, const Tensor& t) { ex.set_param(id, t); }, 5);
      ex.set_input(m.image, img);
      ex.run();
      (void)ex.read(m.logits);  // first run includes kernel compilation
      const double t0 = now_s();
      ex.run();
      out->logits = ex.read(m.logits);
      out->fwd_ms = 1000 * (now_s() - t0);
    } else {
      Executor ex(std::move(p));
      init_mobilenetv3_random(m, [&](int id, const Tensor& t) { ex.param(id) = t; }, 5);
      ex.set_input(m.image, img);
      const double t0 = now_s();
      ex.run();
      out->fwd_ms = 1000 * (now_s() - t0);
      out->logits = Tensor(m.g.node(m.logits).shape);
      std::memcpy(out->logits.data(), ex.value(m.logits), out->logits.numel() * sizeof(float));
    }
  }
  {  // one training step, frozen BN (the phone default)
    MobileNetV3Config tc = cfg;
    tc.tune = Tune::All; tc.bn = MnV3BnMode::Infer; tc.with_loss = true;
    const MobileNetV3Model m = build_mobilenetv3(tc);
    Program p = compile(m.g, m.loss, {m.logits}, gpu ? AdrenoExecutor::program_alignment_floats(*dev) : 16, true);
    out->arena_train = static_cast<double>(p.plan.arena_floats) * 4 / 1048576.0;
    Tensor lab({batch});
    for (int i = 0; i < batch; ++i) lab[static_cast<size_t>(i)] = static_cast<float>((i * 37) % 1000);
    if (gpu) {
      AdrenoExecutor ex(std::move(p), *dev);
      init_mobilenetv3_random(m, [&](int id, const Tensor& t) { ex.set_param(id, t); }, 5);
      ex.set_input(m.image, img);
      ex.set_input(m.labels, lab);
      const double t0 = now_s();
      ex.run();
      out->loss = ex.loss();
      out->step_ms = 1000 * (now_s() - t0);
      for (const auto& [pn, gn] : ex.program().param_grads) {
        const Tensor g = ex.read(gn);
        for (size_t i = 0; i < g.numel(); ++i) out->gsum += std::fabs(g[i]);
      }
    } else {
      Executor ex(std::move(p));
      init_mobilenetv3_random(m, [&](int id, const Tensor& t) { ex.param(id) = t; }, 5);
      ex.set_input(m.image, img);
      ex.set_input(m.labels, lab);
      const double t0 = now_s();
      ex.run();
      out->loss = ex.loss();
      out->step_ms = 1000 * (now_s() - t0);
      for (const auto& [pn, gn] : ex.program().param_grads) {
        const size_t n = static_cast<size_t>(numel_of(m.g.node(pn).shape));
        for (size_t i = 0; i < n; ++i) out->gsum += std::fabs(ex.value(gn)[i]);
      }
    }
  }
}

static void test_real(cl::Device& dev) {
  std::printf("[real-size graphs, batch 8, 224 px, random weights: GPU executor vs CPU executor]\n");
  const char* only = std::getenv("AIC_TEST_REAL");
  for (const char* arch : {"mobilenetv3_small_100", "mobilenetv3_large_100"}) {
    if (only && std::string(arch).find(only) == std::string::npos) continue;
    RealOut g, c;
    const double rss0 = vm_hwm_mb();
    fwd_and_step(arch, 8, true, &dev, &g);
    const double rss_gpu = vm_hwm_mb();
    std::printf("  %s GPU: forward %.0f ms (arena %.1f MB), train step %.0f ms (arena %.1f MB), loss %.4f, process peak VmHWM %.0f MB (was %.0f MB before)\n", arch, g.fwd_ms, g.arena_fwd, g.step_ms,
                g.arena_train, g.loss, rss_gpu, rss0);
    fwd_and_step(arch, 8, false, nullptr, &c);
    std::printf("  %s CPU: forward %.0f ms, train step %.0f ms, loss %.4f, process peak VmHWM %.0f MB (cumulative)\n", arch, c.fwd_ms, c.step_ms, c.loss, vm_hwm_mb());
    check(std::isfinite(g.loss) && g.gsum > 0 && std::isfinite(g.gsum), std::string(arch) + ": GPU training step finite (loss " + std::to_string(g.loss) + ", gradient L1 sum " + std::to_string(g.gsum) + ")");
    const double e = rel_err(g.logits.data(), c.logits);
    check(e < 5e-4, std::string(arch) + ": GPU forward logits equal the CPU executor's (relative error " + std::to_string(e) + ")");
    check(std::fabs(g.loss - c.loss) < 2e-3 * std::max(1.0f, std::fabs(c.loss)) && std::fabs(g.gsum - c.gsum) < 2e-2 * c.gsum,
          std::string(arch) + ": loss and gradient L1 sum agree with the CPU executor (" + std::to_string(g.loss) + " vs " + std::to_string(c.loss) + ", " + std::to_string(g.gsum) + " vs " + std::to_string(c.gsum) + ")");
    check(g.arena_train < 1000.0, std::string(arch) + ": training activations " + std::to_string(static_cast<int>(g.arena_train)) + " MB < 1000 MB at batch 8, 224 px");
  }
}

// ---- 4. the image classifier pipeline on the GPU ----------------------------------------------------------------------------------
static void test_pipeline(const Work& w, engine::Session& session) {
  std::printf("[image classifier pipeline with the GPU executor (synthetic photos: PNG + JPEG)]\n");
  const std::string model = synth::make_model_dir(w.dir("model"), "large", 0.5, 256, 10, 48, 3);
  const std::string tsv = synth::write_dataset(w.dir("data"), 40, 11, jpeg_lines());
  eng::Control ctl;
  const eng::ImgExecFactory gpu = eng::gpu_img_exec_factory(session), cpu = eng::cpu_img_exec_factory();

  // head-only: features on the GPU, fit on the host; the same run on the CPU executor must give the same classifier
  eng::ImgClsSpec s = base_spec(model, tsv, w.dir("out_head_gpu"));
  s.steps = 100; s.aug_copies = 2;
  Logs lg;
  double t0 = now_s();
  const eng::ImgClsResult rg = eng::train_image_classifier(gpu, s, lg.sink(), ctl);
  const double gpu_s = now_s() - t0;
  s.out_dir = w.dir("out_head_cpu");
  Logs lc;
  t0 = now_s();
  const eng::ImgClsResult rc = eng::train_image_classifier(cpu, s, lc.sink(), ctl);
  const double cpu_s = now_s() - t0;
  std::printf("  head-only: GPU held-out accuracy %.1f%% in %.1fs, CPU executor %.1f%% in %.1fs; %d training / %d held-out images\n", 100 * rg.accuracy_after, gpu_s, 100 * rc.accuracy_after, cpu_s, rg.train_images, rg.heldout_images);
  check(lg.has("OpenCL"), "the log names the OpenCL device");
  check(rg.accuracy_after >= 0.85, "GPU head-only held-out accuracy " + std::to_string(rg.accuracy_after) + " >= 0.85");
  check(std::fabs(rg.accuracy_after - rc.accuracy_after) <= 1.0 / rg.heldout_images + 1e-9 && std::fabs(rg.loss_after - rc.loss_after) < 2e-2, "GPU and CPU executors reach the same held-out accuracy and loss (" + std::to_string(rg.loss_after) + " vs " + std::to_string(rc.loss_after) + ")");
  const Tensor hg = io::SafetensorsFile(w.dir("out_head_gpu") + "/head.safetensors").load("classifier.weight"), hc = io::SafetensorsFile(w.dir("out_head_cpu") + "/head.safetensors").load("classifier.weight");
  double mx = 0, dm = 0;
  for (size_t i = 0; i < hg.numel(); ++i) { mx = std::max(mx, std::fabs(static_cast<double>(hc[i]))); dm = std::max(dm, std::fabs(static_cast<double>(hg[i]) - hc[i])); }
  check(dm / mx < 5e-2, "the two heads agree (max |difference| " + std::to_string(dm / mx) + " of the largest weight; features differ only in float rounding)");

  std::vector<int> truth;
  const auto files = fresh_photos(w, "fresh", 900000, 18, &truth);
  eng::ImgPredictSpec ps;
  ps.model_dir = w.dir("out_head_gpu"); ps.images = files; ps.topk = 3; ps.batch = 6;
  eng::ImgPredictStats st;
  const auto pg = eng::predict_images(gpu, ps, &st);
  const auto pc = eng::predict_images(cpu, ps);
  int ok = 0, same = 0;
  double dp = 0;
  for (size_t i = 0; i < pg.size(); ++i) {
    ok += pg[i].top[0].label == synth::class_name(truth[i]);
    same += pg[i].top[0].label == pc[i].top[0].label;
    dp = std::max(dp, std::fabs(pg[i].top[0].probability - pc[i].top[0].probability));
  }
  std::printf("  predict on 18 unseen photos: %d correct, GPU %.1f ms per image after loading in %.2fs\n", ok, st.ms_per_image, st.load_s);
  check(ok >= 15 && same == static_cast<int>(pg.size()) && dp < 1e-3, "predict(): unseen photos classified, same labels as the CPU executor, max probability difference " + std::to_string(dp));

  // full fine-tuning: batch statistics from the random model, then frozen BN with new class names (same chain as the CPU test)
  const std::string tsv_a = synth::write_dataset(w.dir("fdata"), 24, 21, jpeg_lines());  // the data of the CPU test: same chain, comparable numbers
  eng::ImgClsSpec a = base_spec(model, tsv_a, w.dir("out_full_bn"));
  a.mode = eng::TrainMode::Full; a.freeze_bn = false; a.batch = 8; a.steps = 100; a.lr = 3e-3;
  Logs la;
  t0 = now_s();
  const eng::ImgClsResult ra = eng::train_image_classifier(gpu, a, la.sink(), ctl);
  std::printf("  full, batch-statistics BN: held-out accuracy %.1f%%, loss %.4f, %.0f ms/step, %.1fs, peak %.0f MB\n", 100 * ra.accuracy_after, ra.loss_after, ra.ms_per_step, now_s() - t0, ra.peak_mb);
  // 18 held-out photos: one is 5.6%, and a 1-pixel change of the cached crops reshuffles a 100-step run from random init by a photo or two
  // (see the same check in test_mobilenetv3.cpp). 15/18 is far above chance (0.33); the loss is the tight, continuous check.
  check(!ra.cancelled && ra.steps_done == 100 && ra.accuracy_after >= 0.8 && ra.loss_after < 0.6 * std::log(3.0), "GPU full fine-tuning (batch-statistics BN): held-out accuracy " + std::to_string(ra.accuracy_after) + " >= 0.8, loss below chance");
  {
    const io::SafetensorsFile base(model + "/model.safetensors"), saved(w.dir("out_full_bn") + "/model.safetensors");
    const Tensor x = base.load("bn1.running_mean"), y = saved.load("bn1.running_mean");
    double d = 0;
    for (size_t i = 0; i < x.numel(); ++i) d = std::max(d, std::fabs(static_cast<double>(x[i]) - y[i]));
    check(d > 1e-4, "BatchNorm running statistics were updated on the host from the GPU's batch statistics (max |diff| " + std::to_string(d) + ")");
  }
  const std::string tsv_b = synth::write_dataset(w.dir("data_b"), 24, 61, jpeg_lines());
  {
    std::string t = slurp(tsv_b);
    for (const char* from : {"\tdisc", "\tsquare", "\ttriangle"}) {
      const std::string to = std::string("\tcls_") + (from + 1);
      for (size_t at = 0; (at = t.find(from, at)) != std::string::npos; at += to.size()) t.replace(at, std::strlen(from), to);
    }
    spit(tsv_b, t);
  }
  eng::ImgClsSpec b = base_spec(w.dir("out_full_bn"), tsv_b, w.dir("out_full_frozen"));
  b.mode = eng::TrainMode::Full; b.freeze_bn = true; b.batch = 8; b.steps = 60; b.lr = 1e-3;
  Logs lb;
  t0 = now_s();
  const eng::ImgClsResult rb = eng::train_image_classifier(gpu, b, lb.sink(), ctl);
  std::printf("  full, frozen BN, new head: held-out accuracy %.1f%%, loss %.4f, %.0f ms/step, %.1fs, peak %.0f MB\n", 100 * rb.accuracy_after, rb.loss_after, rb.ms_per_step, now_s() - t0, rb.peak_mb);
  check(!rb.cancelled && rb.steps_done == 60 && rb.accuracy_after >= 0.85, "GPU full fine-tuning (frozen BN, new head): held-out accuracy " + std::to_string(rb.accuracy_after) + " >= 0.85");
  {
    const io::SafetensorsFile before(w.dir("out_full_bn") + "/model.safetensors"), after(w.dir("out_full_frozen") + "/model.safetensors");
    const Tensor x = before.load("bn1.running_var"), y = after.load("bn1.running_var");
    bool same_stats = true;
    for (size_t i = 0; i < x.numel(); ++i) same_stats = same_stats && x[i] == y[i];
    check(same_stats, "frozen BatchNorm: the saved running variance is exactly the pretrained one");
  }
  ps.model_dir = w.dir("out_full_frozen"); ps.topk = 1;
  const auto pf = eng::predict_images(gpu, ps);
  int okf = 0;
  for (size_t i = 0; i < pf.size(); ++i) okf += pf[i].top[0].label == std::string("cls_") + synth::class_name(truth[i]);
  check(okf >= 15, "predict() from the frozen-BN output on the GPU: " + std::to_string(okf) + "/18 unseen photos correct");

  // determinism of the GPU pipeline: the same seed twice gives a byte-identical head
  eng::ImgClsSpec d = s;
  d.out_dir = w.dir("out_head_gpu2");
  Logs ld;
  eng::train_image_classifier(gpu, d, ld.sink(), ctl);
  check(slurp(w.dir("out_head_gpu") + "/head.safetensors") == slurp(w.dir("out_head_gpu2") + "/head.safetensors"), "GPU head-only training is deterministic for a seed (byte-identical head.safetensors)");
}

static bool want(const char* group) {
  const char* e = std::getenv("AIC_TEST_SECTION");
  return !e || !*e || std::string(e).find(group) != std::string::npos;  // e.g. "model,imgcls"
}

int main() {
  engine::Session session;
  try { session = engine::open_session(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", session.dev->name().c_str());
  try {
    if (find_data("mobilenetv3").empty()) { std::printf("FAIL fixture tests/data/mobilenetv3 not found (run from the repo root or set AIC_TEST_DATA)\n"); return 1; }
    if (want("model")) {
      Case large = open_case("large_w25"), small = open_case("small_w50");
      for (Case* c : {&large, &small}) { test_eval(*c, *session.dev); test_steps(*c, *session.dev); }
    }
    if (want("imgcls")) {
      Work w;
      test_pipeline(w, session);
    }
    if (want("real")) test_real(*session.dev);
  } catch (const std::exception& e) {
    std::printf("  FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_fail ? "\nFAILURES: %d\n" : "\nmobilenetv3 GPU tests passed\n", g_fail);
  return g_fail ? 1 : 0;
}
