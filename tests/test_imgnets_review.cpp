// Regression tests for the findings of the independent review of the image networks (nn/imgnets, engine/imgnet_*):
//   1. a one-logit (--classes 1, BCE) U-Net is trained with the SAME polarity apply_seg labels with (target = foreground indicator),
//      its mask check prints a real IoU over two classes and the pixels-per-class line shows both
//   2. a foreign DnCNN checkpoint whose convs in front of the BatchNorm have biases: the weight report names the unused biases and the flag
//      to set, and the network built with the bias flags reproduces the checkpoint's own graph (the command line half is in
//      tests/test_imgnets_review_gpu.cpp, the only suite that links the CLI)
//   3. the default tile margin follows the tiled axes: a short wide strip (or a tall narrow one) is tiled with the full receptive radius
//      and equals the one-tile result, and the "tile borders may show" note appears when the margin had to be capped there
//   4. void pixels (255 / ids >= classes) are ignored by the BCE loss like by the CE loss: they are -1 in the target, they take no part in
//      the mean and give no gradient (loss and every parameter gradient equal those of the batch without them)
//   5. oversized --patch / --synthetic-* settings fail with a message that names the real cause, before any data is made
//   6. the default output folders of the trainers are in .gitignore
//   7. the FSRCNN deconvolution is evaluated as a sub-pixel convolution (the OpenCL transposed-convolution kernel is ~40x slower than that on PoCL):
//      forward, input gradient, weight gradient and bias gradient equal those of the ConvTranspose2d for every scale and odd image sizes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>

#include "engine/imgnet_train.h"
#include "io/image_decode.h"
#include "io/json.h"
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

template <class F>
static std::string error_of(F&& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}

static fs::path make_tmp_dir() {
  const fs::path d = fs::temp_directory_path() / ("aic_imgnets_review_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007));
  fs::create_directories(d);
  return d;
}

static void write_png_file(const fs::path& p, const io::Image& img) {
  const std::vector<uint8_t> b = io::encode_png(img);
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// ---- 4 + 1: void pixels in the BCE loss, the target of the one-logit net ---------------------------------------------------------------------------

static nn::ImgNetConfig tiny_unet(int classes, int batch, bool with_loss) {
  nn::ImgNetConfig c = nn::imgnet_preset("unet-small");
  c.base = 4; c.levels = 2; c.classes = classes; c.channels = 1; c.height = c.width = 8; c.batch = batch;
  c.loss = nn::ImgLoss::Bce; c.norm = nn::UnetNorm::Group;  // per-sample statistics: a batch of two equals two batches of one
  c.training = true; c.with_loss = with_loss;
  return c;
}

struct Grad { float loss = 0; std::map<std::string, Tensor> g; Tensor logits; };

static Grad run_loss(const nn::ImgNetConfig& cfg, const std::map<std::string, Tensor>& w, const Tensor& image, const Tensor& target) {
  const nn::ImgNetModel m = nn::build_imgnet(cfg);
  Executor ex(compile(m.g, m.loss, m.keep()));
  for (const auto& [n, id] : m.params) ex.param(id) = w.at(n);
  ex.set_input(m.input, image);
  ex.set_input(m.target, target);
  ex.run();
  Grad r;
  r.loss = ex.loss();
  for (const auto& [pn, gn] : ex.program().param_grads) {
    Tensor t(m.g.node(pn).shape);
    std::copy(ex.value(gn), ex.value(gn) + t.numel(), t.data());
    r.g[m.g.node(pn).name] = t;
  }
  r.logits = Tensor(m.g.node(m.result).shape);
  std::copy(ex.value(m.result), ex.value(m.result) + r.logits.numel(), r.logits.data());
  return r;
}

static double softplus(double x) { return std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x))); }

static void test_bce_void() {
  const int K = 3, N = 2, S = 8;
  const nn::ImgNetConfig cfg = tiny_unet(K, N, true);
  const std::map<std::string, Tensor> w = nn::init_imgnet_params(nn::build_imgnet(cfg), 5);
  Tensor image = Tensor::randn({N, 1, S, S}, 11, 1.0f);
  // targets: sample 0 one-hot with a void band (-1 in all channels), sample 1 completely void
  Tensor target({N, K, S, S}, -1.0f);
  const size_t hw = static_cast<size_t>(S * S);
  size_t valid = 0;
  for (size_t i = 0; i < hw; ++i) {
    if (i / S >= 6) continue;  // the two bottom rows of sample 0 stay void
    const size_t k = (i * 7 + i / 5) % K;
    for (size_t c = 0; c < static_cast<size_t>(K); ++c) target[c * hw + i] = c == k ? 1.0f : 0.0f;
    ++valid;
  }
  const Grad a = run_loss(cfg, w, image, target);
  // the loss is the mean of softplus(x) - x t over the valid elements only
  double want = 0;
  for (size_t c = 0; c < static_cast<size_t>(K); ++c)
    for (size_t i = 0; i < hw; ++i) {
      const float t = target[c * hw + i];
      if (t < 0) continue;
      const double x = a.logits[c * hw + i];
      want += softplus(x) - x * t;
    }
  want /= static_cast<double>(valid * K);
  char buf[300];
  std::snprintf(buf, sizeof buf, "BCE with void pixels: loss %.6f = mean over the %zu valid elements (%.6f)", a.loss, valid * K, want);
  check(std::fabs(a.loss - want) < 1e-5 * std::max(1.0, std::fabs(want)), buf);

  // a batch whose second sample is entirely void equals the batch of one sample: same loss, same gradient of every parameter
  nn::ImgNetConfig one = cfg;
  one.batch = 1;
  Tensor image1({1, 1, S, S}), target1({1, K, S, S});
  std::copy(image.data(), image.data() + hw, image1.data());
  std::copy(target.data(), target.data() + target1.numel(), target1.data());
  // (the channels of sample 0 are the first K*hw values of the batch target: layout [N,K,H,W])
  const Grad b = run_loss(one, w, image1, target1);
  double gmax = 0, gerr = 0;
  for (const auto& [n, t] : b.g) {
    const Tensor& u = a.g.at(n);
    for (size_t i = 0; i < t.numel(); ++i) { gmax = std::max(gmax, static_cast<double>(std::fabs(t[i]))); gerr = std::max(gerr, static_cast<double>(std::fabs(t[i] - u[i]))); }
  }
  std::snprintf(buf, sizeof buf, "void sample in the batch: loss %.6f vs %.6f without it, largest gradient difference %.1e of %.1e", a.loss, b.loss, gerr, gmax);
  check(std::fabs(a.loss - b.loss) < 1e-5 * std::max(1.0f, std::fabs(b.loss)) && gerr < 2e-5 * std::max(1.0, gmax), buf);

  // nothing valid at all: loss 0, finite gradients that are all zero (the convention of the CE loss)
  Tensor all_void({N, K, S, S}, -1.0f);
  const Grad z = run_loss(cfg, w, image, all_void);
  bool zero = z.loss == 0.0f;
  for (const auto& kv : z.g) for (size_t i = 0; i < kv.second.numel(); ++i) zero = zero && kv.second[i] == 0.0f;
  check(zero, "BCE with every pixel void: loss 0 and zero gradients");

  // the same one-hot targets without any void: still the plain BCE mean (what torch gives)
  Tensor plain({N, K, S, S}, 0.0f);
  for (size_t b2 = 0; b2 < static_cast<size_t>(N); ++b2)
    for (size_t i = 0; i < hw; ++i) plain[(b2 * K + (i + b2) % K) * hw + i] = 1.0f;
  const Grad p = run_loss(cfg, w, image, plain);
  double want_p = 0;
  for (size_t i = 0; i < plain.numel(); ++i) want_p += softplus(p.logits[i]) - static_cast<double>(p.logits[i]) * plain[i];
  want_p /= static_cast<double>(plain.numel());
  check(std::fabs(p.loss - want_p) < 1e-5 * std::max(1.0, std::fabs(want_p)), "BCE without void pixels is the mean of softplus(x) - x t over all elements");
}

static void test_one_logit_target() {
  // photo 8x8 (3 channels), mask with ids 0, 1, 2 and 255
  ImgDataset ds;
  ds.has_masks = true;
  io::Image im; im.width = im.height = 8; im.channels = 3; im.pixels.assign(8 * 8 * 3, 100);
  ds.images.push_back(im);
  std::vector<uint8_t> mask(64);
  for (size_t i = 0; i < 64; ++i) mask[i] = i < 16 ? 0 : i < 32 ? 1 : i < 48 ? 2 : 255;
  ds.masks.push_back(mask);
  ds.names.push_back("m");
  nn::ImgNetConfig c = nn::imgnet_preset("unet-small");
  c.levels = 2; c.height = c.width = 8; c.batch = 1; c.channels = 3; c.classes = 1; c.loss = nn::ImgLoss::Bce;
  ImgRng rng(1);
  const SegBatch b = make_seg_batch(ds, {0}, rng, c, false);
  bool ok = b.target.numel() == 64;
  for (size_t i = 0; ok && i < 64; ++i) ok = b.target[i] == (i < 16 ? 0.0f : i < 32 ? 1.0f : -1.0f);
  check(ok, "one-logit net: the BCE target is the foreground indicator (id 1 -> 1, id 0 -> 0), ids >= 2 and 255 are void (-1)");
  check(c.mask_classes() == 2, "one-logit net: mask_classes() is 2 (background, foreground)");
  c.classes = 3;
  ImgRng rng2(1);
  const SegBatch b3 = make_seg_batch(ds, {0}, rng2, c, false);
  bool ok3 = b3.target.numel() == 3 * 64;
  for (size_t i = 0; ok3 && i < 64; ++i) {
    const int id = mask[i];
    for (size_t k = 0; k < 3; ++k) {
      const float v = b3.target[k * 64 + i];
      ok3 = ok3 && v == (id >= 3 ? -1.0f : (static_cast<size_t>(id) == k ? 1.0f : 0.0f));
    }
  }
  check(ok3, "3-class BCE target: one-hot, ids >= 3 and 255 are -1 in every channel");
}

static void test_one_logit_end_to_end(const fs::path& tmp) {
  nn::ImgNetConfig net = nn::imgnet_preset("unet-small");
  net.base = 6; net.levels = 2; net.classes = 1; net.channels = 3; net.height = net.width = 32; net.batch = 4; net.loss = nn::ImgLoss::Bce;
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = (tmp / "one_logit").string(); sp.steps = 160; sp.lr = 3e-3; sp.seed = 2; sp.log_every = 80; sp.eval_patches = 24;
  sp.synthetic_images = 36; sp.synthetic_size = 80;
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  Control ctl;
  std::vector<std::string> log;
  const ImgTrainResult r = train_segmentation(*be, sp, [&](const Event& e) { if (e.kind == Event::Kind::Log) log.push_back(e.text); }, ctl);
  std::string notes;
  for (const std::string& l : log) if (l.rfind("note:", 0) == 0) notes += l;
  check(notes.empty(), "one-logit training of a 0 / 1 data set logs no 'ids ignored' note");

  const ImgModel m = load_imgnet_model(sp.out_dir);
  SyntheticSpec ss; ss.count = 3; ss.size = 80; ss.classes = 2; ss.masks = true; ss.channels = 3; ss.seed = 4242;
  const ImgDataset fresh = make_synthetic(ss);
  ApplyOptions ao; ao.tile = 64; ao.overlap = 8;
  SegConfusion total(2);
  size_t agree = 0, all = 0, ones = 0;
  SegResult last;
  for (size_t i = 0; i < fresh.images.size(); ++i) {
    const SegResult s = apply_seg(*be, m, fresh.images[i], ao);
    last = s;
    for (size_t p = 0; p < s.labels.size(); ++p) { total.add(fresh.masks[i][p], s.labels[p]); agree += s.labels[p] == fresh.masks[i][p]; ++all; ones += s.labels[p] == 1; }
  }
  char buf[300];
  std::snprintf(buf, sizeof buf, "one-logit U-Net: trainer mean IoU %.3f -> %.3f, on new images the labels agree with the masks on %.1f%% of the pixels (an inverted head would give < 20%%), mean IoU %.3f",
                r.metric_before, r.metric_after, 100.0 * static_cast<double>(agree) / static_cast<double>(all), total.miou());
  check(r.metric_after > 0.5 && static_cast<double>(agree) > 0.8 * static_cast<double>(all) && total.miou() > 0.5, buf);
  check(last.classes == 2 && last.histogram.size() == 2 && last.histogram[1] > 0 && ones > 0, "apply_seg of the one-logit net reports 2 classes, both occur");
  check(std::fabs(r.metric_after - total.miou()) < 0.2, "the trainer's held-out IoU and the apply-time IoU measure the same polarity (" + std::to_string(r.metric_after) + " vs " + std::to_string(total.miou()) + ")");
}

// ---- 2: a foreign DnCNN with biases in front of the BatchNorm -------------------------------------------------------------------------------

static void test_foreign_biases(const fs::path& tmp) {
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
    if (p.role == nn::ParamRole::ConvWeight && p.name.find("dncnn.0.") == std::string::npos && p.name.find("dncnn." + std::to_string(3 * cfg.depth - 4)) == std::string::npos) {
      for (size_t i = 0; i < t.numel(); ++i) t[i] *= 1.5f;
    }
    if (p.role == nn::ParamRole::ConvWeight && p.name == "dncnn." + std::to_string(3 * cfg.depth - 4) + ".weight") for (size_t i = 0; i < t.numel(); ++i) t[i] *= 8.0f;  // a visible noise estimate
    w[p.name] = t;
    file.emplace_back("model." + p.name.substr(6), t);  // KAIR: model.N.*
  }
  const std::string st = (tmp / "kair_like.safetensors").string();
  io::write_safetensors(st, file);

  // library: without the flag the report names the three body biases and the flag to set; with it every tensor matches
  nn::ImgNetConfig plain = cfg;
  plain.body_bias = false;
  const ImgModel lost = load_imgnet_weights_file(plain, st, nn::name_map_preset("kair"), "denoise");
  check(!lost.report.clean() && lost.report.unused_biases.size() == 3 && lost.notes.find("--body-bias 1") != std::string::npos && lost.notes.find("body_bias") != std::string::npos,
        "foreign DnCNN with body biases, body_bias off: the report names the 3 unused biases and the flag to set (" + lost.notes.substr(0, 90) + "...)");
  const ImgModel exact = load_imgnet_weights_file(cfg, st, nn::name_map_preset("kair"), "denoise");
  check(exact.report.clean() && exact.notes == "every tensor matched", "the same file with head / body / tail bias on: every tensor matched");
  plain.head_bias = plain.tail_bias = false;
  const ImgModel lost3 = load_imgnet_weights_file(plain, st, nn::name_map_preset("kair"), "denoise");
  check(lost3.report.unused_biases.size() == 5 && lost3.notes.find("head_bias") != std::string::npos && lost3.notes.find("tail_bias") != std::string::npos, "head and tail biases are named as well");
  // a net with no bias flag (the U-Net): the same kind of unused tensor is reported without a flag name
  {
    nn::ImgNetConfig u = nn::imgnet_preset("unet-small");
    u.base = 4; u.levels = 1; u.classes = 2; u.channels = 1; u.height = u.width = 4; u.batch = 1; u.training = false; u.with_loss = false;
    const nn::ImgNetModel um = nn::build_imgnet(u);
    std::map<std::string, Tensor> uw = nn::init_imgnet_params(um, 1);
    std::vector<std::pair<std::string, Tensor>> uf(uw.begin(), uw.end());
    uf.emplace_back("inc.double_conv.0.bias", Tensor({4}, 0.5f));
    const std::string up = (tmp / "unet_bias.safetensors").string();
    io::write_safetensors(up, uf);
    nn::WeightReport rep;
    nn::read_imgnet_weights(um, up, {}, &rep);
    check(rep.unused_biases.size() == 1 && rep.hint.find("bias") != std::string::npos && !rep.clean(), "a U-Net checkpoint with a conv bias the net does not have is reported (" + rep.hint.substr(0, 60) + "...)");
  }

  // the network built with the bias flags is the checkpoint's own graph: compare with a direct executor run of that graph
  io::Image in; in.width = 48; in.height = 40; in.channels = 1; in.pixels.resize(48 * 40);
  ImgRng r(7);
  for (uint8_t& v : in.pixels) v = static_cast<uint8_t>(r.below(256));
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  const io::Image got = apply_denoise(*be, exact, in, ApplyOptions{});
  const io::Image dropped = apply_denoise(*be, lost, in, ApplyOptions{});
  int d_dropped = 0;
  for (size_t i = 0; i < got.pixels.size(); ++i) d_dropped = std::max(d_dropped, std::abs(static_cast<int>(dropped.pixels[i]) - static_cast<int>(got.pixels[i])));
  nn::ImgNetConfig ic = cfg;
  ic.height = in.height; ic.width = in.width;
  const nn::ImgNetModel im = nn::build_imgnet(ic);
  Executor ex(compile(im.g, im.result, {}, 16, false));
  for (const auto& [n, id] : im.params) ex.param(id) = w.at(n);
  Tensor x({1, 1, in.height, in.width});
  for (size_t i = 0; i < in.pixels.size(); ++i) x[i] = static_cast<float>(in.pixels[i]) / 255.0f;
  ex.set_input(im.input, x);
  ex.run();
  int worst = 0;
  for (size_t i = 0; i < in.pixels.size(); ++i) {
    const float v = std::min(255.0f, std::max(0.0f, std::nearbyint(ex.value(im.result)[i] * 255.0f)));
    worst = std::max(worst, std::abs(static_cast<int>(v) - static_cast<int>(got.pixels[i])));
  }
  check(worst <= 1 && d_dropped > 3, "apply_denoise with the bias flags equals the checkpoint's own graph (worst " + std::to_string(worst) + " grey level); dropping the biases changes the image by up to " + std::to_string(d_dropped) + " grey levels");
}

// ---- 3: tile margin on strips ---------------------------------------------------------------------------------------------------------------

static io::Image strip(int w, int h, int channels, uint64_t seed) {
  io::Image im; im.width = w; im.height = h; im.channels = channels; im.pixels.resize(static_cast<size_t>(w) * h * channels);
  ImgRng r(seed);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < channels; ++c) {
        const double v = 128 + 70 * std::sin(0.11 * x + 0.5 * c) + 40 * std::sin(0.9 * y + 0.07 * x) + 25 * r.normal() + ((x / 13 + y / 3) % 2 ? 30 : -30);
        im.pixels[(static_cast<size_t>(y) * w + x) * channels + c] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, v)));
      }
  return im;
}

static void test_strip_margin() {
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  ImgModel sr;
  sr.cfg = nn::imgnet_preset("fsrcnn-s"); sr.cfg.scale = 2; sr.cfg.channels = 1; sr.task = "sr";
  {
    nn::ImgNetConfig sc = sr.cfg; sc.height = sc.width = 8; sc.batch = 1; sc.training = false; sc.with_loss = false;
    sr.weights = nn::init_imgnet_params(nn::build_imgnet(sc), 9);
    for (auto& [n, t] : sr.weights) if (n.find("last_part.weight") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] *= 300.0f;  // a deconvolution that does something
  }
  const int radius = sr.cfg.receptive_radius();
  for (const bool wide : {true, false}) {
    const io::Image img = wide ? strip(300, 10, 1, 3) : strip(10, 300, 1, 4);
    ApplyOptions tiled; tiled.tile = 64; tiled.overlap = 8;
    ApplyOptions whole; whole.tile = 4096;
    ApplyStats st_t, st_w;
    const io::Image a = apply_sr(*be, sr, img, tiled, &st_t), b = apply_sr(*be, sr, img, whole, &st_w);
    int maxd = 0;
    size_t differ = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i) { const int d = std::abs(static_cast<int>(a.pixels[i]) - static_cast<int>(b.pixels[i])); maxd = std::max(maxd, d); differ += d > 0; }
    char buf[300];
    std::snprintf(buf, sizeof buf, "FSRCNN-s x2 on a %dx%d strip, tile 64: %d tiles, margin %d (receptive radius %d), %zu of %zu pixels differ from the one-tile result (max %d)", img.width, img.height, st_t.tiles, st_t.margin, radius, differ, a.pixels.size(), maxd);
    check(st_t.tiles > 1 && st_w.tiles == 1 && st_t.margin == radius && st_t.note.empty() && maxd == 0, buf);
    // the test is not vacuous: a margin below the radius (what the old cap gave on a strip) shows seams on this image
    ApplyOptions thin = tiled; thin.margin = 1;
    const io::Image c = apply_sr(*be, sr, img, thin);
    int maxc = 0;
    for (size_t i = 0; i < c.pixels.size(); ++i) maxc = std::max(maxc, std::abs(static_cast<int>(c.pixels[i]) - static_cast<int>(b.pixels[i])));
    check(maxc > 0, "FSRCNN-s strip: with --margin 1 the tiled image differs from the one-tile one (max " + std::to_string(maxc) + "), so the equality above is a real test");
  }
  // DnCNN the same way (every channel of a 3-channel photo through the 1-channel net)
  ImgModel dn;
  dn.cfg = nn::imgnet_preset("dncnn"); dn.cfg.depth = 5; dn.cfg.features = 8; dn.cfg.channels = 1; dn.task = "denoise";
  {
    nn::ImgNetConfig dc = dn.cfg; dc.height = dc.width = 8; dc.batch = 1; dc.training = false; dc.with_loss = false;
    dn.weights = nn::init_imgnet_params(nn::build_imgnet(dc), 2);
    for (auto& [n, t] : dn.weights) if (n == "dncnn." + std::to_string(3 * dn.cfg.depth - 4) + ".weight") for (size_t i = 0; i < t.numel(); ++i) t[i] *= 20.0f;
  }
  for (const bool wide : {true, false}) {
    const io::Image img = wide ? strip(400, 12, 1, 5) : strip(12, 400, 1, 6);
    ApplyOptions tiled; tiled.tile = 64; tiled.overlap = 8;
    ApplyOptions whole; whole.tile = 4096;
    ApplyStats st_t;
    const io::Image a = apply_denoise(*be, dn, img, tiled, &st_t), b = apply_denoise(*be, dn, img, whole);
    int maxd = 0;
    for (size_t i = 0; i < a.pixels.size(); ++i) maxd = std::max(maxd, std::abs(static_cast<int>(a.pixels[i]) - static_cast<int>(b.pixels[i])));
    check(st_t.tiles > 1 && st_t.margin == dn.cfg.receptive_radius() && maxd == 0, "DnCNN-5 on a " + std::to_string(img.width) + "x" + std::to_string(img.height) + " strip, tile 64: margin " + std::to_string(st_t.margin) + ", equals the one-tile result (max " + std::to_string(maxd) + ")");
    ApplyOptions thin = tiled; thin.margin = 1;
    const io::Image c = apply_denoise(*be, dn, img, thin);
    int maxc = 0;
    for (size_t i = 0; i < c.pixels.size(); ++i) maxc = std::max(maxc, std::abs(static_cast<int>(c.pixels[i]) - static_cast<int>(b.pixels[i])));
    check(maxc > 0, "DnCNN strip: with --margin 1 the tiled image differs from the one-tile one (max " + std::to_string(maxc) + ")");
  }
  // the note: a tile that is too small along the tiled axis still warns, even though the image is short on the other axis; one tile never does
  {
    ApplyOptions tiny; tiny.tile = 12; tiny.overlap = 2;
    ApplyStats st;
    apply_sr(*be, sr, strip(100, 10, 1, 8), tiny, &st);
    check(st.tiles > 1 && st.margin < radius && st.note.find("receptive field") != std::string::npos, "a 12 px tile on a wide strip: margin capped at " + std::to_string(st.margin) + " < radius " + std::to_string(radius) + ", the 'tile borders may show' note is given");
    ApplyOptions big; big.tile = 4096;
    ApplyStats one;
    apply_sr(*be, sr, strip(30, 10, 1, 8), big, &one);
    check(one.tiles == 1 && one.note.empty(), "one tile: no note");
    ApplyOptions fixed = tiny; fixed.margin = radius;
    ApplyStats st2;
    apply_sr(*be, sr, strip(100, 10, 1, 8), fixed, &st2);
    check(st2.margin == radius && st2.note.empty(), "an explicit --margin is used as given, without a note");
  }
}

// ---- 5 + 6: settings and housekeeping ---------------------------------------------------------------------------------------------------

static std::string train_error(const std::string& task, nn::ImgNetConfig net, const std::function<void(ImgTrainSpec&)>& tweak, const fs::path& out) {
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = out.string(); sp.steps = 1;
  tweak(sp);
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  Control ctl;
  return error_of([&] {
    if (task == "sr") train_super_resolution(*be, sp, nullptr, ctl);
    else if (task == "denoise") train_denoise(*be, sp, nullptr, ctl);
    else train_segmentation(*be, sp, nullptr, ctl);
  });
}

static void test_settings(const fs::path& tmp) {
  nn::ImgNetConfig sr = nn::imgnet_preset("fsrcnn-s");
  sr.scale = 2; sr.height = sr.width = 100000; sr.batch = 16;
  const std::string e1 = train_error("sr", sr, [](ImgTrainSpec&) {}, tmp / "p1");
  check(e1.find("height must be") != std::string::npos && e1.find("synthetic data:") == std::string::npos, "--patch 100000: the error names the patch, not the synthetic generator ('" + e1 + "')");
  sr.height = sr.width = 3000; sr.batch = 1;
  const std::string e2 = train_error("sr", sr, [](ImgTrainSpec&) {}, tmp / "p2");
  check(e2.find("at most 4096") != std::string::npos && e2.find("--patch") != std::string::npos && e2.find("--data") != std::string::npos, "a patch beyond what the synthetic data can supply says so and what to do ('" + e2.substr(0, 120) + "...')");
  nn::ImgNetConfig dn = nn::imgnet_preset("dncnn");
  dn.depth = 5; dn.channels = 3; dn.height = dn.width = 2500; dn.batch = 1;
  const std::string e3 = train_error("denoise", dn, [](ImgTrainSpec&) {}, tmp / "p3");
  check(e3.find("--max-mb") != std::string::npos && e3.find("synthetic data") != std::string::npos, "synthetic data that would not fit --max-mb is refused up front ('" + e3.substr(0, 120) + "...')");
  const std::string e4 = train_error("sr", [] { nn::ImgNetConfig c = nn::imgnet_preset("fsrcnn-s"); c.height = c.width = 8; c.batch = 2; return c; }(), [](ImgTrainSpec& s) { s.synthetic_size = 5000; }, tmp / "p4");
  check(e4.find("4096") != std::string::npos && e4.find("--synthetic-size") != std::string::npos, "--synthetic-size 5000 is refused with its range ('" + e4 + "')");
  nn::ImgNetConfig un = nn::imgnet_preset("unet-small");
  un.height = un.width = 70; un.batch = 2;  // not a multiple of 16
  const std::string e5 = train_error("seg", un, [](ImgTrainSpec&) {}, tmp / "p5");
  check(e5.find("multiples of 16") != std::string::npos, "a U-Net patch that is not a multiple of 2^levels is refused before the data is made ('" + e5.substr(0, 80) + "...')");
  check(!fs::exists(tmp / "p1" / "model.safetensors") && !fs::exists(tmp / "p2" / "model.safetensors"), "nothing is saved by a refused run");
}

// ---- 7: the polyphase form of the FSRCNN deconvolution is the ConvTranspose2d ------------------------------------------------------------------------

struct DeconvRun { Tensor y; float loss = 0; std::map<std::string, Tensor> g; };

static DeconvRun run_deconv(bool polyphase, int scale, int D, int C, int H, int W, const Tensor& x, const Tensor& w, const Tensor& b, const Tensor& target) {
  Graph g;
  const int xi = g.param({1, D, H, W}, "x");  // a parameter so that its gradient is compared too
  const int wi = g.param({D, C, 9, 9}, "w");
  const int bi = g.param({C}, "b");
  const int ti = g.input({1, C, static_cast<int64_t>(H) * scale, static_cast<int64_t>(W) * scale}, "t");
  const int y = polyphase ? nn::subpixel_deconv(g, xi, wi, bi, scale) : g.conv_transpose2d(xi, wi, bi, scale, scale, 4, 4, scale - 1, scale - 1, 1, 1, 1);
  const int loss = g.mse(y, ti);
  Executor ex(compile(g, loss, {y}));
  ex.param(xi) = x; ex.param(wi) = w; ex.param(bi) = b;
  ex.set_input(ti, target);
  ex.run();
  DeconvRun r;
  r.loss = ex.loss();
  r.y = Tensor(g.node(y).shape);
  std::copy(ex.value(y), ex.value(y) + r.y.numel(), r.y.data());
  for (const auto& [pn, gn] : ex.program().param_grads) {
    Tensor t(g.node(pn).shape);
    std::copy(ex.value(gn), ex.value(gn) + t.numel(), t.data());
    r.g[g.node(pn).name] = t;
  }
  return r;
}

static double max_abs_diff(const Tensor& a, const Tensor& b, double* mag) {
  double d = 0, m = 0;
  for (size_t i = 0; i < a.numel(); ++i) { d = std::max(d, static_cast<double>(std::fabs(a[i] - b[i]))); m = std::max(m, static_cast<double>(std::fabs(b[i]))); }
  *mag = m;
  return d;
}

static void test_subpixel_deconv() {
  for (int scale : {1, 2, 3, 4, 5}) {
    for (int C : {1, 3}) {
      const int D = 5, H = 7, W = 9;
      const Tensor x = Tensor::randn({1, D, H, W}, 100 + scale, 1.0f), w = Tensor::randn({D, C, 9, 9}, 200 + scale, 0.2f), b = Tensor::randn({C}, 300 + scale, 0.5f);
      const Tensor target = Tensor::randn({1, C, H * scale, W * scale}, 400 + scale, 1.0f);
      const DeconvRun ref = run_deconv(false, scale, D, C, H, W, x, w, b, target);
      const DeconvRun sub = run_deconv(true, scale, D, C, H, W, x, w, b, target);
      double mag = 0;
      const double dy = max_abs_diff(sub.y, ref.y, &mag);
      double worst = dy / std::max(mag, 1e-3), mag_w = 0;
      std::string where = "output";
      for (const char* n : {"x", "w", "b"}) {
        const double d = max_abs_diff(sub.g.at(n), ref.g.at(n), &mag_w);
        if (d / std::max(mag_w, 1e-3) > worst) { worst = d / std::max(mag_w, 1e-3); where = std::string("gradient of ") + n; }
      }
      char buf[300];
      std::snprintf(buf, sizeof buf, "sub-pixel deconvolution = ConvTranspose2d(scale %d, %d channel%s): output %s, loss %.6f vs %.6f, worst relative difference %.1e (%s)", scale, C, C == 1 ? "" : "s",
                    sub.y.numel() == ref.y.numel() ? "same shape" : "SHAPE DIFFERS", sub.loss, ref.loss, worst, where.c_str());
      check(sub.y.numel() == ref.y.numel() && worst < 1e-4 && std::fabs(sub.loss - ref.loss) < 1e-5 * std::max(1.0f, std::fabs(ref.loss)), buf);
    }
  }
  // the model itself uses it: no ConvTranspose2d node is left in an FSRCNN graph (but the U-Net up-convolution keeps its own)
  nn::ImgNetConfig c = nn::imgnet_preset("fsrcnn-s");
  c.scale = 3; c.height = c.width = 12;
  const nn::ImgNetModel m = nn::build_imgnet(c);
  bool has_transposed = false;
  for (const Node& n : m.g.nodes()) has_transposed = has_transposed || n.op == Op::ConvTranspose2d;
  check(!has_transposed, "FSRCNN graph: the 9x9 deconvolution is the polyphase conv + pixel_shuffle, no transposed convolution node");
  check(m.g.node(m.params.at("last_part.weight")).shape == std::vector<int64_t>({c.d, c.channels, 9, 9}), "FSRCNN checkpoint tensor stays the ConvTranspose2d weight [d, C, 9, 9]");
}

static void test_gitignore() {
  std::vector<std::string> lines;
  for (const char* d : {".gitignore", "../.gitignore", "../../.gitignore"}) {
    std::ifstream f(d);
    if (!f) continue;
    std::string l;
    while (std::getline(f, l)) lines.push_back(l);
    break;
  }
  auto has = [&](const char* e) { return std::find(lines.begin(), lines.end(), e) != lines.end(); };
  check(has("imgnets_out/") && has("imgnet_out/"), ".gitignore lists the default output folders imgnets_out/ (scripts/imgnets_phone.sh) and imgnet_out/ (the trainers)");
}

int main() {
  const fs::path tmp = make_tmp_dir();
  try {
    test_bce_void();
    test_one_logit_target();
    test_one_logit_end_to_end(tmp);
    test_foreign_biases(tmp);
    test_strip_margin();
    test_settings(tmp);
    test_subpixel_deconv();
    test_gitignore();
  } catch (const std::exception& e) {
    check(false, std::string("unexpected exception: ") + e.what());
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
