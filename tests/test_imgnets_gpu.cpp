// aic:gpu
// The image networks (nn/imgnets, engine/imgnet_train) on the OpenCL backend (PoCL on a PC, Adreno on the phone):
//   * every PyTorch golden case (tests/data/imgnets): forward in training and inference mode, loss, the gradient of EVERY parameter
//     and the BatchNorm batch statistics agree with torch float64 and with the CPU executor
//   * training through the trainer on the GPU backend and on the CPU backend with the same seed gives the same learning curve
//     (the same AdamW update on both), and the GPU run learns (PSNR / mean IoU far above the untrained network)
//   * tiled inference on the GPU gives the same 8-bit image as the CPU
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>

#include "backends/adreno/adreno_executor.h"
#include "compiler/autodiff.h"
#include "engine/imgnet_train.h"
#include "nn/batchnorm_stats.h"
#include "tests/gradcheck.h"
#include "tests/imgnets_fixture.h"

using namespace aic;
using namespace aic::nn;
using namespace aic::engine;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

struct GpuCase { double y = 0, loss = 0, grads = 0, vs_cpu_y = 0, vs_cpu_g = 0, y_eval = 0, stats = 0; size_t n_grads = 0; };

static GpuCase run_case(cl::Device& dev, const imgfx::Golden& gold, const imgfx::Case& c) {
  GpuCase r;
  ImgNetConfig cfg = imgnet_config_from_json(c.config);
  cfg.training = true;
  const ImgNetModel m = build_imgnet(cfg);
  const int64_t align = AdrenoExecutor::program_alignment_floats(dev);
  AdrenoExecutor gpu(compile(m.g, m.loss, m.keep(), align), dev);
  Executor cpu(compile(m.g, m.loss, m.keep()));
  auto bind_inputs = [&](auto&& set_in, const ImgNetModel& mm) {
    set_in(mm.input, gold.tensor(c, "x"));
    if (mm.base >= 0) set_in(mm.base, gold.tensor(c, "base"));
    if (mm.target >= 0) {
      const Tensor t = gold.tensor(c, "target");
      set_in(mm.target, Tensor(mm.g.node(mm.target).shape, std::vector<float>(t.data(), t.data() + t.numel())));
    }
  };
  for (const auto& [n, id] : m.params) { gpu.set_param(id, gold.tensor(c, "w:" + n)); cpu.param(id) = gold.tensor(c, "w:" + n); }
  bind_inputs([&](int id, const Tensor& t) { gpu.set_input(id, t); }, m);
  bind_inputs([&](int id, const Tensor& t) { cpu.set_input(id, t); }, m);
  gpu.run();
  cpu.run();
  const Tensor y = gold.tensor(c, "y_train"), yg = gpu.read(m.result);
  r.y = imgfx::scaled_err(yg.data(), y.data(), y.numel());
  r.vs_cpu_y = imgfx::scaled_err(yg.data(), cpu.value(m.result), y.numel());
  const float want_loss = gold.tensor(c, "loss_train")[0];
  r.loss = std::fabs(gpu.loss() - want_loss) / std::max(1e-6f, std::fabs(want_loss));
  double gmax = 0;  // gradients are compared relative to max(own scale, 1e-3 * the largest gradient): the bias of a conv in front of a BatchNorm has a
                    // mathematically zero gradient, which is float32 rounding noise (~1e-7 of the largest gradient) in both implementations
  for (const auto& kv : c.t) {
    if (kv.first.rfind("g:", 0) != 0) continue;
    const Tensor g = gold.tensor(c, kv.first);
    for (size_t i = 0; i < g.numel(); ++i) gmax = std::max(gmax, static_cast<double>(std::fabs(g[i])));
  }
  std::set<std::string> want, have;
  for (const auto& kv : c.t) if (kv.first.rfind("g:", 0) == 0) want.insert(kv.first.substr(2));
  for (const auto& [pn, gn] : gpu.program().param_grads) {
    const std::string name = m.g.node(pn).name;
    have.insert(name);
    const Tensor gg = gpu.read(gn);
    if (want.count(name)) { const Tensor ref = gold.tensor(c, "g:" + name); r.grads = std::max(r.grads, imgfx::scaled_err(gg.data(), ref.data(), ref.numel(), 1e-3 * gmax)); }
    r.vs_cpu_g = std::max(r.vs_cpu_g, imgfx::scaled_err(gg.data(), cpu.value(gn), gg.numel(), 1e-3 * gmax));
  }
  r.n_grads = have.size();
  if (want != have) r.grads = 1e9;
  for (const BatchNormStatsRef& b : m.bn_stats) {
    const std::string full = m.g.node(b.running_mean).name;
    const std::string name = full.substr(0, full.size() - std::string(".running_mean").size());
    Tensor rm = gold.tensor(c, "w:" + name + ".running_mean"), rv = gold.tensor(c, "w:" + name + ".running_var");
    update_running_stats(rm, rv, gpu.read(b.stats).data(), 0.1f);
    const Tensor rm1 = gold.tensor(c, "rm_after:" + name), rv1 = gold.tensor(c, "rv_after:" + name);
    r.stats = std::max({r.stats, imgfx::scaled_err(rm.data(), rm1.data(), rm.numel()), imgfx::scaled_err(rv.data(), rv1.data(), rv.numel())});
  }
  ImgNetConfig icfg = cfg;
  icfg.training = false; icfg.with_loss = false;
  const ImgNetModel im = build_imgnet(icfg);
  AdrenoExecutor ig(compile(im.g, im.result, {}, align, false), dev);
  for (const auto& [n, id] : im.params) ig.set_param(id, gold.tensor(c, "w:" + n));
  bind_inputs([&](int id, const Tensor& t) { ig.set_input(id, t); }, im);
  ig.run();
  const Tensor ye = gold.tensor(c, "y_eval"), yeg = ig.read(im.result);
  r.y_eval = imgfx::scaled_err(yeg.data(), ye.data(), ye.numel());
  return r;
}

static void test_goldens(cl::Device& dev, const imgfx::Golden& gold) {
  double wy = 0, wg = 0, wc = 0;
  for (const imgfx::Case& c : gold.cases) {
    GpuCase r;
    bool threw = false;
    try { r = run_case(dev, gold, c); } catch (const std::exception& e) { std::printf("     exception: %s\n", e.what()); threw = true; }
    char msg[300];
    std::snprintf(msg, sizeof msg, "GPU %-26s y %.1e loss %.1e grads(%zu) %.1e  y_eval %.1e bn %.1e   (vs CPU executor: y %.1e, grads %.1e)", c.name.c_str(), r.y, r.loss, r.n_grads, r.grads, r.y_eval, r.stats, r.vs_cpu_y, r.vs_cpu_g);
    check(!threw && r.y < 5e-4 && r.loss < 5e-4 && r.grads < 1e-3 && r.y_eval < 5e-4 && r.stats < 5e-4 && r.vs_cpu_y < 5e-4 && r.vs_cpu_g < 1e-3, msg);
    wy = std::max(wy, r.y); wg = std::max(wg, r.grads); wc = std::max(wc, r.vs_cpu_g);
  }
  std::printf("     worst over %zu golden cases on the GPU: y %.2e vs torch, grads %.2e vs torch, grads %.2e vs the CPU executor\n", gold.cases.size(), wy, wg, wc);
}

// ---- trainer on both backends ----------------------------------------------------------------------------------------------------------------

struct TrainOut { ImgTrainResult r; std::map<std::string, Tensor> w; };

static TrainOut train_on(ImgBackend& be, const std::string& task, const ImgNetConfig& net, const std::string& dir, int steps, double lr) {
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = dir; sp.steps = steps; sp.lr = lr; sp.seed = 3; sp.log_every = std::max(1, steps / 4); sp.eval_patches = 16;
  sp.synthetic_images = 24; sp.synthetic_size = 80;
  Control c;
  TrainOut o;
  o.r = task == "sr" ? train_super_resolution(be, sp, nullptr, c) : task == "denoise" ? train_denoise(be, sp, nullptr, c) : train_segmentation(be, sp, nullptr, c);
  o.w = load_imgnet_model(dir).weights;
  return o;
}

static void test_training(Session& session) {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / ("aic_imgnets_gpu_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000003));
  fs::create_directories(tmp);
  std::unique_ptr<ImgBackend> cpu = make_cpu_backend(), gpu = make_gpu_backend(session);
  struct T { std::string name, task; ImgNetConfig net; int steps; double lr; double need_gain; };
  std::vector<T> ts;
  {
    ImgNetConfig c = imgnet_preset("fsrcnn-s"); c.scale = 2; c.height = c.width = 12; c.batch = 8;
    ts.push_back({"FSRCNN-s x2", "sr", c, 60, 2e-3, 5.0});
    ImgNetConfig e = imgnet_preset("espcn"); e.f1 = 16; e.f2 = 8; e.scale = 3; e.height = e.width = 10; e.batch = 8;
    ts.push_back({"ESPCN x3", "sr", e, 60, 2e-3, 3.0});
    ImgNetConfig d = imgnet_preset("dncnn"); d.depth = 5; d.features = 12; d.height = d.width = 24; d.batch = 4;
    ts.push_back({"DnCNN-5", "denoise", d, 60, 2e-3, 0.0});
    ImgNetConfig u = imgnet_preset("unet-small"); u.base = 8; u.levels = 2; u.classes = 4; u.height = u.width = 32; u.batch = 4;
    ts.push_back({"U-Net (BatchNorm, bilinear)", "seg", u, 60, 2e-3, 0.0});
    u.norm = UnetNorm::Group; u.bilinear = false;
    ts.push_back({"U-Net (GroupNorm, transposed)", "seg", u, 100, 3e-3, 0.0});
  }
  for (const T& t : ts) {
    const auto t0 = std::chrono::steady_clock::now();
    const TrainOut c = train_on(*cpu, t.task, t.net, (tmp / "cpu").string(), t.steps, t.lr);
    const auto t1 = std::chrono::steady_clock::now();
    const TrainOut g = train_on(*gpu, t.task, t.net, (tmp / "gpu").string(), t.steps, t.lr);
    const auto t2 = std::chrono::steady_clock::now();
    double werr = 0, wmax = 1e-6;
    for (const auto& [name, w] : c.w) {
      const Tensor& o = g.w.at(name);
      for (size_t i = 0; i < w.numel(); ++i) { werr = std::max(werr, static_cast<double>(std::fabs(w[i] - o[i]))); wmax = std::max(wmax, static_cast<double>(std::fabs(w[i]))); }
    }
    char msg[400];
    std::snprintf(msg, sizeof msg, "%s, %d steps: CPU %.2f -> %.2f, GPU %.2f -> %.2f (%s; baseline %.2f), weights differ by %.1e of their scale, loss %.4f vs %.4f, CPU %.1f / GPU %.1f ms per step",
                  t.name.c_str(), t.steps, c.r.metric_before, c.r.metric_after, g.r.metric_before, g.r.metric_after, t.task == "seg" ? "mean IoU" : "dB", c.r.baseline, werr / wmax, c.r.loss_last, g.r.loss_last, c.r.ms_per_step, g.r.ms_per_step);
    const double gain = t.task == "seg" ? 0.1 : (t.task == "denoise" ? 1.0 : t.need_gain);
    const bool same_curve = std::fabs(c.r.loss_last - g.r.loss_last) < 0.05 * std::max(1e-3, std::fabs(c.r.loss_last)) + 1e-4 && werr / wmax < 0.05;
    check(g.r.metric_after > g.r.metric_before + gain && same_curve && std::fabs(c.r.metric_after - g.r.metric_after) < (t.task == "seg" ? 0.08 : 0.8), msg);
    (void)t0; (void)t1; (void)t2;
  }

  // tiled inference: GPU == CPU
  {
    const ImgModel m = load_imgnet_model((tmp / "gpu").string());  // the last model: the GroupNorm U-Net
    SyntheticSpec ss; ss.count = 1; ss.size = 90; ss.channels = 3; ss.seed = 31;
    const io::Image photo = make_synthetic(ss).images[0];
    ApplyOptions ao; ao.tile = 64; ao.overlap = 8;
    const SegResult a = apply_seg(*cpu, m, photo, ao), b = apply_seg(*gpu, m, photo, ao);
    size_t same = 0;
    for (size_t i = 0; i < a.labels.size(); ++i) same += a.labels[i] == b.labels[i];
    check(static_cast<double>(same) >= 0.995 * static_cast<double>(a.labels.size()), "apply_seg on the GPU backend: labels equal the CPU backend's on " + std::to_string(100.0 * static_cast<double>(same) / static_cast<double>(a.labels.size())) + "% of the pixels");
    ImgModel sr;
    sr.cfg = imgnet_preset("fsrcnn-s"); sr.cfg.scale = 3; sr.cfg.channels = 1; sr.task = "sr";
    ImgNetConfig sc = sr.cfg; sc.height = sc.width = 8; sc.batch = 1; sc.training = false; sc.with_loss = false;
    sr.weights = init_imgnet_params(build_imgnet(sc), 4);
    ss.channels = 1; ss.size = 50;
    const io::Image lr = make_synthetic(ss).images[0];
    ApplyOptions ao2; ao2.tile = 24; ao2.overlap = 6;
    const io::Image x = apply_sr(*cpu, sr, lr, ao2), y = apply_sr(*gpu, sr, lr, ao2);
    int maxd = 0;
    for (size_t i = 0; i < x.pixels.size(); ++i) maxd = std::max(maxd, std::abs(static_cast<int>(x.pixels[i]) - static_cast<int>(y.pixels[i])));
    check(x.width == 150 && maxd <= 1, "apply_sr x3 on the GPU backend: the 8-bit image equals the CPU backend's within " + std::to_string(maxd) + " level");
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);
}

int main() {
  Session session;
  try { session = open_session(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", session.dev->name().c_str());
  try {
    const imgfx::Golden gold = imgfx::load();
    test_goldens(*session.dev, gold);
  } catch (const std::exception& e) {
    check(false, std::string("golden fixtures: ") + e.what());
  }
  try { test_training(session); } catch (const std::exception& e) { check(false, std::string("training: ") + e.what()); }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
