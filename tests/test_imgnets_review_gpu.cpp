// aic:gpu
// The other half of the regression tests for the independent review of the image networks (the library half is
// tests/test_imgnets_review.cpp). This file is in the GPU suite because it is the one that links the command line (engine/imgnet_cli.cpp
// opens OpenCL sessions) and the OpenCL backend:
//   * apply-seg of a one-logit (--classes 1, BCE) model prints both classes in "pixels per class" and a real IoU against --mask
//     (it used to print one class and a perfect score), and counts the mask pixels it cannot score
//   * apply-denoise --weights with a KAIR-like DnCNN whose body convs have biases: a warning on stderr that names --body-bias 1 without the
//     flag, no warning and the checkpoint's exact output with it
//   * apply-sr on a short wide strip uses the full receptive radius as margin
//   * a refused --patch reports the patch, not the synthetic generator
//   * the FSRCNN 9x9 deconvolution (polyphase conv + pixel_shuffle, nn::subpixel_deconv): a training step on the OpenCL backend equals the CPU
//     executor's (loss, every gradient) and the forward at the published size is within a small factor of the CPU executor (the transposed
//     convolution kernel was ~60x slower on PoCL)
//   * the BCE loss with void pixels (-1 targets) and the one-logit head agree between the OpenCL backend and the CPU executor: loss and the
//     gradient of every parameter; training the one-logit net on the OpenCL backend learns the right polarity
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>

#include "backends/adreno/adreno_executor.h"
#include "engine/imgnet_cli.h"
#include "engine/imgnet_train.h"
#include "io/image_decode.h"
#include "io/png_indexed.h"
#include "io/safetensors.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static void write_png_file(const fs::path& p, const io::Image& img) {
  const std::vector<uint8_t> b = io::encode_png(img);
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// Runs f with file descriptor `fd` (1 = stdout, 2 = stderr) redirected to a file and returns what was written to it.
static std::string capture(int fd, const fs::path& scratch, const std::function<void()>& f) {
  std::fflush(stdout); std::fflush(stderr);
  const int saved = dup(fd);
  const int out = open(scratch.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  dup2(out, fd);
  close(out);
  try { f(); } catch (...) { std::fflush(stdout); std::fflush(stderr); dup2(saved, fd); close(saved); throw; }
  std::fflush(stdout); std::fflush(stderr);
  dup2(saved, fd);
  close(saved);
  std::ifstream in(scratch);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

struct Cli { int rc = -1; std::string out, err; };

static Cli run_cli(const fs::path& tmp, const std::vector<std::string>& args) {
  std::vector<std::string> store{"aic_lora"};
  store.insert(store.end(), args.begin(), args.end());
  std::vector<char*> argv;
  for (std::string& s : store) argv.push_back(s.data());
  Cli c;
  c.err = capture(2, tmp / "stderr.txt", [&] { c.out = capture(1, tmp / "stdout.txt", [&] { c.rc = imgnet_cli(static_cast<int>(argv.size()), argv.data()); }); });
  return c;
}

// ---- one-logit model through the command line ---------------------------------------------------------------------------------------------

static void test_cli_one_logit(const fs::path& tmp) {
  nn::ImgNetConfig net = nn::imgnet_preset("unet-small");
  net.base = 6; net.levels = 2; net.classes = 1; net.channels = 3; net.height = net.width = 32; net.batch = 4; net.loss = nn::ImgLoss::Bce;
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = (tmp / "one_logit").string(); sp.steps = 160; sp.lr = 3e-3; sp.seed = 2; sp.log_every = 80; sp.eval_patches = 24;
  sp.synthetic_images = 36; sp.synthetic_size = 80;
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  Control ctl;
  const ImgTrainResult r = train_segmentation(*be, sp, nullptr, ctl);
  SyntheticSpec ss; ss.count = 1; ss.size = 80; ss.classes = 2; ss.masks = true; ss.channels = 3; ss.seed = 4242;
  const ImgDataset fresh = make_synthetic(ss);
  write_png_file(tmp / "photo.png", fresh.images[0]);
  io::Image mk; mk.width = mk.height = 80; mk.channels = 1; mk.pixels = fresh.masks[0];
  write_png_file(tmp / "mask.png", mk);
  const Cli c = run_cli(tmp, {"apply-seg", "--device", "cpu", "--model", sp.out_dir, "--image", (tmp / "photo.png").string(), "--mask", (tmp / "mask.png").string(), "--out", (tmp / "o.png").string(),
                              "--labels-out", (tmp / "l.png").string(), "--tile", "64"});
  const size_t hp = c.out.find("pixels per class:");
  const std::string line = hp == std::string::npos ? "" : c.out.substr(hp, c.out.find('\n', hp) - hp);
  const size_t rp = c.out.find("result: task=seg miou=");
  const double miou = rp == std::string::npos ? -1 : std::atof(c.out.c_str() + rp + 22);
  check(c.rc == 0 && line.find(" 0:") != std::string::npos && line.find(" 1:") != std::string::npos && miou > 0.5 && miou < 0.99,
        "apply-seg --mask on the one-logit model (trainer IoU " + std::to_string(r.metric_after) + "): '" + line + "', mean IoU " + std::to_string(miou));
  const io::Image labels = io::decode_image_file((tmp / "l.png").string());
  size_t agree = 0;
  for (size_t i = 0; i < labels.pixels.size(); ++i) agree += labels.pixels[i] == fresh.masks[0][i];
  check(static_cast<double>(agree) > 0.8 * static_cast<double>(labels.pixels.size()), "the labels written by apply-seg agree with the mask on " + std::to_string(100.0 * static_cast<double>(agree) / static_cast<double>(labels.pixels.size())) + "% of the pixels (an inverted head: < 20%)");
  io::Image mk3 = mk;
  for (size_t i = 0; i < mk3.pixels.size(); ++i) if (i % 9 == 0) mk3.pixels[i] = 255;
  write_png_file(tmp / "mask3.png", mk3);
  const Cli c3 = run_cli(tmp, {"apply-seg", "--device", "cpu", "--model", sp.out_dir, "--image", (tmp / "photo.png").string(), "--mask", (tmp / "mask3.png").string(), "--out", (tmp / "o3.png").string(), "--tile", "64"});
  check(c3.rc == 0 && c3.out.find("mask pixels (255 or ids >= 2) are not counted") != std::string::npos, "apply-seg --mask reports the void mask pixels it did not count");
}

// ---- foreign DnCNN checkpoint with biases, through the command line -----------------------------------------------------------------------------

static void test_cli_foreign_biases(const fs::path& tmp) {
  nn::ImgNetConfig cfg = nn::imgnet_preset("dncnn");
  cfg.depth = 5; cfg.features = 8; cfg.channels = 1; cfg.head_bias = cfg.body_bias = cfg.tail_bias = true; cfg.height = cfg.width = 8; cfg.batch = 1; cfg.training = false; cfg.with_loss = false;
  const nn::ImgNetModel full = nn::build_imgnet(cfg);
  std::map<std::string, Tensor> w = nn::init_imgnet_params(full, 3);
  uint64_t seed = 100;
  std::vector<std::pair<std::string, Tensor>> file;
  for (const nn::ParamInfo& p : full.infos) {
    Tensor t = w.at(p.name);
    if (p.role == nn::ParamRole::ConvBias) t = Tensor::randn(t.shape(), ++seed, 0.5f);
    if (p.role == nn::ParamRole::NormRunningMean) t = Tensor::randn(t.shape(), ++seed, 0.3f);
    if (p.role == nn::ParamRole::NormRunningVar) { t = Tensor::randn(t.shape(), ++seed, 0.2f); for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f + std::fabs(t[i]); }
    if (p.role == nn::ParamRole::ConvWeight && p.name == "dncnn." + std::to_string(3 * cfg.depth - 4) + ".weight") for (size_t i = 0; i < t.numel(); ++i) t[i] *= 8.0f;
    file.emplace_back("model." + p.name.substr(6), t);  // KAIR: model.N.*
  }
  const std::string st = (tmp / "kair_like.safetensors").string();
  io::write_safetensors(st, file);
  io::Image in; in.width = 48; in.height = 40; in.channels = 1; in.pixels.resize(48 * 40);
  ImgRng r(7);
  for (uint8_t& v : in.pixels) v = static_cast<uint8_t>(r.below(256));
  write_png_file(tmp / "in.png", in);
  const std::vector<std::string> base{"apply-denoise", "--device", "cpu", "--weights", st, "--net", "dncnn", "--depth", "5", "--features", "8", "--channels", "1", "--name-map", "kair", "--image", (tmp / "in.png").string()};
  auto args = [&](std::vector<std::string> extra, const std::string& out) { std::vector<std::string> a = base; a.insert(a.end(), extra.begin(), extra.end()); a.push_back("--out"); a.push_back((tmp / out).string()); return a; };
  const Cli plain = run_cli(tmp, args({}, "plain.png"));
  const Cli flagged = run_cli(tmp, args({"--body-bias", "1"}, "biased.png"));
  check(plain.rc == 0 && plain.err.find("warning:") != std::string::npos && plain.err.find("--body-bias 1") != std::string::npos && plain.err.find("model.2.bias") != std::string::npos,
        "apply-denoise --weights without --body-bias warns on stderr and names the flag: " + plain.err.substr(0, 110));
  check(flagged.rc == 0 && flagged.err.empty(), "with --body-bias 1 there is no warning");
  const ImgModel exact = load_imgnet_weights_file(cfg, st, nn::name_map_preset("kair"), "denoise");
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  const io::Image want = apply_denoise(*be, exact, in, ApplyOptions{});
  const io::Image got = io::decode_image_file((tmp / "biased.png").string()), dropped = io::decode_image_file((tmp / "plain.png").string());
  int d = 0;
  for (size_t i = 0; i < got.pixels.size(); ++i) d = std::max(d, std::abs(static_cast<int>(dropped.pixels[i]) - static_cast<int>(got.pixels[i])));
  check(got.pixels == want.pixels && d > 3, "the CLI output with --body-bias 1 is the checkpoint's own result; without it the image differs by up to " + std::to_string(d) + " grey levels");
  const Cli all3 = run_cli(tmp, args({"--head-bias", "1", "--body-bias", "1", "--tail-bias", "1"}, "all3.png"));
  check(all3.rc == 0 && all3.err.empty() && io::decode_image_file((tmp / "all3.png").string()).pixels == got.pixels, "--head-bias 1 --body-bias 1 --tail-bias 1 are accepted (the config already has them)");
  const Cli bad = run_cli(tmp, args({"--body-bias", "maybe"}, "bad.png"));
  check(bad.rc == 1 && bad.err.find("--body-bias needs 0 or 1") != std::string::npos, "a bad --body-bias value is a readable error");
}

// ---- strip, settings ----------------------------------------------------------------------------------------------------------------------------

static void test_cli_strip_and_settings(const fs::path& tmp) {
  ImgModel sr;
  sr.cfg = nn::imgnet_preset("fsrcnn-s"); sr.cfg.scale = 2; sr.cfg.channels = 1; sr.task = "sr";
  nn::ImgNetConfig sc = sr.cfg; sc.height = sc.width = 8; sc.batch = 1; sc.training = false; sc.with_loss = false;
  sr.weights = nn::init_imgnet_params(nn::build_imgnet(sc), 9);
  save_imgnet_model((tmp / "sr_model").string(), sr);
  io::Image strip; strip.width = 400; strip.height = 10; strip.channels = 1; strip.pixels.resize(4000);
  ImgRng r(3);
  for (uint8_t& v : strip.pixels) v = static_cast<uint8_t>(60 + r.below(120));
  write_png_file(tmp / "strip.png", strip);
  const Cli c = run_cli(tmp, {"apply-sr", "--device", "cpu", "--model", (tmp / "sr_model").string(), "--image", (tmp / "strip.png").string(), "--out", (tmp / "strip_x2.png").string(), "--tile", "128"});
  check(c.rc == 0 && c.out.find("tiles of 128x10, margin 5)") != std::string::npos && c.out.find("note:") == std::string::npos, "apply-sr on a 400x10 strip, tile 128: margin 5 = the receptive radius, no warning note");
  const Cli p = run_cli(tmp, {"train-sr", "--device", "cpu", "--steps", "1", "--patch", "100000", "--out", (tmp / "x").string()});
  check(p.rc == 1 && p.err.find("height must be") != std::string::npos && p.err.find("synthetic data: count") == std::string::npos, "train-sr --patch 100000: '" + p.err.substr(0, 80) + "'");
}

// ---- OpenCL backend: BCE with void pixels, the one-logit head -----------------------------------------------------------------------------

static void test_gpu_loss(cl::Device& dev) {
  for (const int K : {3, 1}) {
    nn::ImgNetConfig cfg = nn::imgnet_preset("unet-small");
    cfg.base = 4; cfg.levels = 2; cfg.classes = K; cfg.channels = 1; cfg.height = cfg.width = 8; cfg.batch = 2; cfg.loss = nn::ImgLoss::Bce; cfg.norm = nn::UnetNorm::Batch;
    cfg.training = true; cfg.with_loss = true;
    const nn::ImgNetModel m = nn::build_imgnet(cfg);
    const std::map<std::string, Tensor> w = nn::init_imgnet_params(m, 5);
    Tensor image = Tensor::randn({2, 1, 8, 8}, 11, 1.0f);
    Tensor target({2, K, 8, 8}, -1.0f);
    const size_t hw = 64;
    for (size_t b = 0; b < 2; ++b)
      for (size_t i = 0; i < hw; ++i) {
        if ((i % 7 == 0) || (b == 1 && i >= 40)) continue;  // void pixels
        const size_t cls = (i * 5 + b) % std::max(K, 2);
        for (int c = 0; c < K; ++c) target[(b * static_cast<size_t>(K) + static_cast<size_t>(c)) * hw + i] = K == 1 ? (cls == 1 ? 1.0f : 0.0f) : (static_cast<size_t>(c) == cls ? 1.0f : 0.0f);
      }
    const int64_t align = AdrenoExecutor::program_alignment_floats(dev);
    AdrenoExecutor gpu(compile(m.g, m.loss, m.keep(), align), dev);
    Executor cpu(compile(m.g, m.loss, m.keep()));
    for (const auto& [n, id] : m.params) { gpu.set_param(id, w.at(n)); cpu.param(id) = w.at(n); }
    gpu.set_input(m.input, image); cpu.set_input(m.input, image);
    gpu.set_input(m.target, target); cpu.set_input(m.target, target);
    gpu.run(); cpu.run();
    double gmax = 0, gerr = 0;
    for (const auto& [pn, gn] : cpu.program().param_grads) {
      const Tensor gg = gpu.read(gn);
      for (size_t i = 0; i < gg.numel(); ++i) gmax = std::max(gmax, static_cast<double>(std::fabs(cpu.value(gn)[i])));
    }
    for (const auto& [pn, gn] : cpu.program().param_grads) {
      const Tensor gg = gpu.read(gn);
      for (size_t i = 0; i < gg.numel(); ++i) gerr = std::max(gerr, static_cast<double>(std::fabs(gg[i] - cpu.value(gn)[i])));
    }
    char buf[300];
    std::snprintf(buf, sizeof buf, "OpenCL BCE with void pixels, %d logit%s: loss %.6f vs CPU %.6f, largest gradient difference %.1e of %.1e", K, K == 1 ? "" : "s", gpu.loss(), cpu.loss(), gerr, gmax);
    check(std::fabs(gpu.loss() - cpu.loss()) < 2e-4 * std::max(1.0f, std::fabs(cpu.loss())) && gerr < 1e-3 * std::max(1e-3, gmax), buf);
  }
}

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static void test_gpu_fsrcnn(cl::Device& dev) {
  const int64_t align = AdrenoExecutor::program_alignment_floats(dev);
  // a training step, small: loss and the gradient of every parameter equal the CPU executor's
  {
    nn::ImgNetConfig cfg = nn::imgnet_preset("fsrcnn-s");
    cfg.scale = 3; cfg.channels = 1; cfg.height = 10; cfg.width = 13; cfg.batch = 2;
    cfg.training = true; cfg.with_loss = true;
    const nn::ImgNetModel m = nn::build_imgnet(cfg);
    const std::map<std::string, Tensor> w = nn::init_imgnet_params(m, 9);
    const Tensor image = Tensor::randn({2, 1, 10, 13}, 21, 1.0f), target = Tensor::randn(m.g.node(m.target).shape, 22, 1.0f);
    AdrenoExecutor gpu(compile(m.g, m.loss, m.keep(), align), dev);
    Executor cpu(compile(m.g, m.loss, m.keep()));
    for (const auto& [n, id] : m.params) { gpu.set_param(id, Tensor(w.at(n))); cpu.param(id) = w.at(n); }
    gpu.set_input(m.input, image); cpu.set_input(m.input, image);
    gpu.set_input(m.target, target); cpu.set_input(m.target, target);
    gpu.run(); cpu.run();
    double gmax = 0, gerr = 0;
    for (const auto& [pn, gn] : cpu.program().param_grads) {
      const Tensor gg = gpu.read(gn);
      for (size_t i = 0; i < gg.numel(); ++i) { gmax = std::max(gmax, static_cast<double>(std::fabs(cpu.value(gn)[i]))); gerr = std::max(gerr, static_cast<double>(std::fabs(gg[i] - cpu.value(gn)[i]))); }
    }
    char buf[300];
    std::snprintf(buf, sizeof buf, "FSRCNN (scale 3) training step: OpenCL loss %.6f vs CPU %.6f, largest gradient difference %.1e of %.1e", gpu.loss(), cpu.loss(), gerr, gmax);
    check(std::fabs(gpu.loss() - cpu.loss()) < 2e-4 * std::max(1.0f, std::fabs(cpu.loss())) && gerr < 1e-3 * std::max(1e-3, gmax), buf);
  }
  // the published size (d 56, s 12, m 4), forward only: no longer 60x slower than the CPU executor
  {
    nn::ImgNetConfig cfg = nn::imgnet_preset("fsrcnn");
    cfg.scale = 3; cfg.channels = 1; cfg.height = cfg.width = 96; cfg.batch = 2;
    cfg.training = false; cfg.with_loss = false;
    const nn::ImgNetModel m = nn::build_imgnet(cfg);
    const std::map<std::string, Tensor> w = nn::init_imgnet_params(m, 3);
    const Tensor image = Tensor::randn({2, 1, 96, 96}, 31, 1.0f);
    AdrenoExecutor gpu(compile(m.g, m.result, m.keep(), align, false), dev);
    Executor cpu(compile(m.g, m.result, m.keep(), 16, false));
    for (const auto& [n, id] : m.params) { gpu.set_param(id, Tensor(w.at(n))); cpu.param(id) = w.at(n); }
    gpu.set_input(m.input, image); cpu.set_input(m.input, image);
    gpu.run(); (void)gpu.read(m.result);  // builds the kernels
    cpu.run();
    double tg = 1e30, tc = 1e30;
    for (int rep = 0; rep < 2; ++rep) {
      auto t = Clock::now(); gpu.run(); const Tensor yg = gpu.read(m.result); tg = std::min(tg, ms_since(t));
      t = Clock::now(); cpu.run(); tc = std::min(tc, ms_since(t));
      if (rep == 1) {
        double d = 0;
        for (size_t i = 0; i < yg.numel(); ++i) d = std::max(d, static_cast<double>(std::fabs(yg[i] - cpu.value(m.result)[i])));
        char buf[300];
        std::snprintf(buf, sizeof buf, "FSRCNN 2x96x96 -> x3 forward: OpenCL %.0f ms, CPU executor %.0f ms (%.1fx), results differ by %.1e", tg, tc, tg / tc, d);
        check(d < 1e-3 && tg < 20.0 * tc, buf);
      }
    }
  }
}

static void test_gpu_training(Session& session, const fs::path& tmp) {
  std::unique_ptr<ImgBackend> cpu = make_cpu_backend(), gpu = make_gpu_backend(session);
  nn::ImgNetConfig net = nn::imgnet_preset("unet-small");
  net.base = 6; net.levels = 2; net.classes = 1; net.channels = 3; net.height = net.width = 32; net.batch = 4; net.loss = nn::ImgLoss::Bce;
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = (tmp / "gpu_one_logit").string(); sp.steps = 120; sp.lr = 3e-3; sp.seed = 2; sp.log_every = 60; sp.eval_patches = 24;
  sp.synthetic_images = 36; sp.synthetic_size = 80;
  Control ctl;
  const ImgTrainResult r = train_segmentation(*gpu, sp, nullptr, ctl);
  const ImgModel m = load_imgnet_model(sp.out_dir);
  SyntheticSpec ss; ss.count = 2; ss.size = 80; ss.classes = 2; ss.masks = true; ss.channels = 3; ss.seed = 99;
  const ImgDataset fresh = make_synthetic(ss);
  ApplyOptions ao; ao.tile = 64; ao.overlap = 8;
  size_t agree = 0, all = 0, same = 0;
  for (size_t i = 0; i < fresh.images.size(); ++i) {
    const SegResult g = apply_seg(*gpu, m, fresh.images[i], ao), c = apply_seg(*cpu, m, fresh.images[i], ao);
    for (size_t p = 0; p < g.labels.size(); ++p) { agree += g.labels[p] == fresh.masks[i][p]; same += g.labels[p] == c.labels[p]; ++all; }
  }
  char buf[300];
  std::snprintf(buf, sizeof buf, "one-logit U-Net trained on the OpenCL backend: held-out IoU %.3f -> %.3f, labels agree with the masks on %.1f%%, with the CPU backend's labels on %.2f%%", r.metric_before, r.metric_after,
                100.0 * static_cast<double>(agree) / static_cast<double>(all), 100.0 * static_cast<double>(same) / static_cast<double>(all));
  check(r.metric_after > 0.5 && static_cast<double>(agree) > 0.8 * static_cast<double>(all) && static_cast<double>(same) > 0.995 * static_cast<double>(all), buf);
}

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("aic_imgnets_review_gpu_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007));
  fs::create_directories(tmp);
  Session session;
  try { session = open_session(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", session.dev->name().c_str());
  try {
    test_cli_one_logit(tmp);
    test_cli_foreign_biases(tmp);
    test_cli_strip_and_settings(tmp);
    test_gpu_loss(*session.dev);
    test_gpu_fsrcnn(*session.dev);
    test_gpu_training(session, tmp);
  } catch (const std::exception& e) {
    check(false, std::string("unexpected exception: ") + e.what());
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
