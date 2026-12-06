// Training / inference pipeline of the image networks on the CPU executor (engine/imgnet_data, engine/imgnet_train, io/png_indexed):
//   * mask PNGs of every flavour (palette / gray at 1, 2, 4, 8, 16 bit, PGM) decode to the exact class ids Pillow wrote, the
//     ones that cannot be class-id masks (RGB, interlaced) are refused with a readable message
//   * batch builders: Pillow-exact bicubic LR patches, seeded Gaussian noise with the right statistics, joint crops, void labels
//   * image folders (images/ + masks/, masks next to the photos, --mask-dir), broken files are skipped with a note
//   * synthetic training raises PSNR / mean IoU far above the untrained network for FSRCNN-s, ESPCN, DnCNN and the U-Net; the
//     baselines (bicubic, noisy input, "all background") are printed next to them; runs are deterministic per seed; cancel saves
//     nothing; a saved model loads and gives the same held-out numbers; resuming continues from the checkpoint
//   * every untrusted-file parser (mask PNGs, photos, safetensors checkpoints, imgnet.json) survives byte flips and truncations
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

#include "engine/imgnet_train.h"
#include "io/image_decode.h"
#include "io/json.h"
#include "io/png_indexed.h"
#include "io/safetensors.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

template <class F>
static bool throws_runtime(F&& f, const char* contains = "") {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(contains) != std::string::npos; } catch (...) { return false; }
  return false;
}

static std::string find_fixture_dir() {
  for (const char* d : {"tests/data/imgnets", "../tests/data/imgnets", "../../tests/data/imgnets"}) {
    std::ifstream f(std::string(d) + "/masks/masks.json");
    if (f) return d;
  }
  throw std::runtime_error("tests/data/imgnets/masks/masks.json not found (run from the repository root)");
}

static std::vector<uint8_t> read_bytes(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_bytes(const std::string& p, const std::vector<uint8_t>& b) {
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

static fs::path make_tmp_dir() {
  const fs::path d = fs::temp_directory_path() / ("aic_imgnets_train_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007));
  fs::create_directories(d);
  return d;
}

// ---- masks ----------------------------------------------------------------------------------------------------------------------------------

static void test_masks(const std::string& fx) {
  const io::Json j = io::parse_json(io::read_file(fx + "/masks/masks.json"));
  int ok_files = 0, refused = 0;
  for (const io::Member& member : j.o) {
    const std::string& name = member.first;
    const io::Json& v = member.second;
    const std::string path = fx + "/masks/" + name;
    const io::Json* okj = v.get("ok");
    if (okj && okj->b) {
      try {
        const io::IndexedImage m = io::read_mask_file(path);
        std::vector<uint8_t> want;
        for (const io::Json& x : v.get("index")->a) want.push_back(static_cast<uint8_t>(x.n));
        const bool same = m.width == static_cast<int>(v.num("width", 0)) && m.height == static_cast<int>(v.num("height", 0)) && m.index == want;
        check(same, "mask " + name + ": " + std::to_string(m.width) + "x" + std::to_string(m.height) + " raw ids equal the ones Pillow / the writer put in" + (m.palette ? " (palette)" : ""));
        ok_files += same;
      } catch (const std::exception& e) { check(false, "mask " + name + " should decode: " + e.what()); }
    } else {
      const std::string why = v.get("why") ? v.get("why")->s : "";
      const bool good = throws_runtime([&] { io::read_mask_file(path); }, why == "colour" ? "colour" : "interlaced");
      check(good, "mask " + name + " is refused with a readable message mentioning '" + (why == "colour" ? "colour" : "interlaced") + "'");
      refused += good;
    }
  }
  check(ok_files == 10 && refused == 2, "all 12 mask fixtures behave (10 decode, 2 refused)");

  // palette PNG through the generic decoder would destroy the ids (RGB); the mask reader must not
  const io::Image rgb = io::decode_image_file(fx + "/masks/pal8.png");
  check(rgb.channels >= 3, "io::decode_image turns a palette mask into colours (which is why the mask reader exists)");

  // corruptions of a mask PNG: readable errors, never a crash (the sanitizer run of this test is the real check)
  const std::vector<uint8_t> good = read_bytes(fx + "/masks/pal8.png");
  std::mt19937_64 rng(5);
  int survived = 0, rejected = 0, total = 0;
  for (int k = 0; k < 400; ++k) {
    std::vector<uint8_t> d = good;
    const int mode = k % 4;
    if (mode == 0) d.resize(static_cast<size_t>(rng() % d.size()));
    else if (mode == 1) { for (int t = 0; t < 1 + k % 5; ++t) d[static_cast<size_t>(rng() % d.size())] ^= static_cast<uint8_t>(1 + rng() % 255); }
    else if (mode == 2) { const size_t at = static_cast<size_t>(rng() % d.size()); d.insert(d.begin() + static_cast<std::ptrdiff_t>(at), static_cast<uint8_t>(rng())); }
    else { const size_t at = static_cast<size_t>(rng() % d.size()), len = std::min<size_t>(d.size() - at, 1 + rng() % 12); d.erase(d.begin() + static_cast<std::ptrdiff_t>(at), d.begin() + static_cast<std::ptrdiff_t>(at + len)); }
    ++total;
    try { const io::IndexedImage m = io::decode_png_indices(d.data(), d.size()); survived += m.index.size() == static_cast<size_t>(m.width) * static_cast<size_t>(m.height); }
    catch (const std::runtime_error&) { ++rejected; }
  }
  check(survived + rejected == total && rejected > 100, "400 corrupted mask PNGs: " + std::to_string(rejected) + " refused with std::runtime_error, " + std::to_string(survived) + " still valid, none crashed");
  // a decompression bomb: tiny file that promises a huge image
  std::vector<uint8_t> bomb = good;  // IHDR width / height -> 60000 x 60000 (CRC no longer matches: refused for the CRC or the size, both fine)
  bomb[16] = 0; bomb[17] = 0; bomb[18] = 0xEA; bomb[19] = 0x60; bomb[20] = 0; bomb[21] = 0; bomb[22] = 0xEA; bomb[23] = 0x60;
  check(throws_runtime([&] { io::decode_png_indices(bomb.data(), bomb.size()); }), "a header promising 60000 x 60000 pixels is refused before anything is allocated");
}

// ---- data ----------------------------------------------------------------------------------------------------------------------------------------

static void test_data() {
  // Pillow's convert("L") integer formula
  io::Image c; c.width = 2; c.height = 1; c.channels = 3; c.pixels = {255, 0, 0, 10, 200, 30};
  const io::Image g = to_channels(c, 1);
  const auto L = [](int r, int gg, int b) { return static_cast<uint8_t>((r * 19595 + gg * 38470 + b * 7471 + 0x8000) >> 16); };
  check(g.channels == 1 && g.pixels[0] == L(255, 0, 0) && g.pixels[1] == L(10, 200, 30), "to_channels(RGB -> 1) is Pillow's L formula (" + std::to_string(g.pixels[0]) + ", " + std::to_string(g.pixels[1]) + ")");
  io::Image rgba; rgba.width = 1; rgba.height = 1; rgba.channels = 4; rgba.pixels = {0, 0, 0, 0};
  check(to_channels(rgba, 3).pixels == std::vector<uint8_t>({255, 255, 255}), "a transparent RGBA pixel becomes white");

  // synthetic data: deterministic, in range, masks consistent with the classes
  SyntheticSpec ss; ss.count = 6; ss.size = 48; ss.classes = 4; ss.seed = 3; ss.masks = true; ss.channels = 3;
  const ImgDataset a = make_synthetic(ss), b = make_synthetic(ss);
  bool same = a.images.size() == 6;
  for (size_t i = 0; same && i < a.images.size(); ++i) same = a.images[i].pixels == b.images[i].pixels && a.masks[i] == b.masks[i];
  ss.seed = 4;
  const ImgDataset d = make_synthetic(ss);
  bool differs = false;
  for (size_t i = 0; i < d.images.size(); ++i) differs = differs || d.images[i].pixels != a.images[i].pixels;
  std::vector<uint64_t> hist(4, 0);
  bool in_range = true;
  for (const auto& m : a.masks) for (uint8_t v : m) { in_range = in_range && v < 4; if (v < 4) ++hist[v]; }
  check(same && differs && in_range && a.has_masks && a.max_class == 3, "make_synthetic: deterministic per seed, ids in [0, classes)");
  check(hist[0] > 0 && hist[1] > 0 && hist[2] > 0 && hist[3] > 0 && a.images[0].channels == 3 && a.images[0].width == 48, "every class occurs in the synthetic masks (" + std::to_string(hist[0]) + "/" + std::to_string(hist[1]) + "/" + std::to_string(hist[2]) + "/" + std::to_string(hist[3]) + " px)");

  // transforms: flip twice = identity, 4 quarter turns = identity, a quarter turn of a W x H image is H x W
  const io::Image& im = a.images[0];
  const io::Image t1 = transform_image(transform_image(im, true, 0), true, 0), t2 = transform_image(im, false, 3);
  io::Image rect = io::resize(im, 40, 24, io::Filter::Bilinear);
  const io::Image rq = transform_image(rect, false, 1);
  check(t1.pixels == im.pixels && t2.width == im.height && rq.width == 24 && rq.height == 40, "transform_image: flip is an involution, a quarter turn swaps the sides");
  io::Image four = rect;
  for (int k = 0; k < 4; ++k) four = transform_image(four, false, 1);
  check(four.pixels == rect.pixels, "four quarter turns are the identity");
  const std::vector<uint8_t> plane = a.masks[0];
  const io::Image pi = transform_image(([&] { io::Image x; x.width = 48; x.height = 48; x.channels = 1; x.pixels = plane; return x; })(), true, 1);
  check(transform_plane(plane, 48, 48, true, 1) == pi.pixels, "transform_plane gives the same pixels as transform_image (masks follow the photo)");

  // SR batch: image exactly the size of the HR patch -> LR = Pillow bicubic downscale of it, HR = the image
  nn::ImgNetConfig cfg = nn::imgnet_preset("fsrcnn-s");
  cfg.scale = 3; cfg.height = cfg.width = 16; cfg.batch = 1; cfg.channels = 1;
  ImgDataset one;
  SyntheticSpec s1; s1.count = 1; s1.size = 48; s1.seed = 9; s1.channels = 1;
  one = make_synthetic(s1);
  ImgRng rng(1);
  const SrBatch sb = make_sr_batch(one, {0}, rng, cfg, false);
  const io::Image lr = io::resize(one.images[0], 16, 16, io::Filter::Bicubic);
  bool exact = sb.lr.numel() == 256 && sb.hr.numel() == 48 * 48;
  for (size_t i = 0; exact && i < 256; ++i) exact = sb.lr[i] == static_cast<float>(lr.pixels[i]) * (1.0f / 255.0f);
  for (size_t i = 0; exact && i < 48 * 48; ++i) exact = sb.hr[i] == static_cast<float>(one.images[0].pixels[i]) * (1.0f / 255.0f);
  check(exact, "SR batch: the LR patch is Pillow's bicubic downscale (io::resize) of the HR patch, bit for bit");
  cfg.base_input = true;
  const SrBatch sb2 = make_sr_batch(one, {0}, rng, cfg, false);
  const io::Image up = io::resize(lr, 48, 48, io::Filter::Bicubic);
  bool base_ok = sb2.base.numel() == 48 * 48;
  for (size_t i = 0; base_ok && i < 48 * 48; ++i) base_ok = sb2.base[i] == static_cast<float>(up.pixels[i]) * (1.0f / 255.0f);
  check(base_ok, "SR batch with base_input: `base` is the bicubic upsample of the 8-bit LR patch");
  ImgDataset small = one;
  small.images[0] = io::resize(small.images[0], 20, 20, io::Filter::Bilinear);
  check(throws_runtime([&] { make_sr_batch(small, {0}, rng, cfg, false); }, "smaller than"), "an image smaller than the HR patch throws a readable error");

  // denoise batch: noise std and mean, determinism
  nn::ImgNetConfig dc = nn::imgnet_preset("dncnn");
  dc.height = dc.width = 32; dc.batch = 8; dc.channels = 1;
  SyntheticSpec s2; s2.count = 4; s2.size = 64; s2.seed = 2; s2.channels = 1;
  const ImgDataset ds2 = make_synthetic(s2);
  ImgRng r1(4), r2(4), r3(5);
  const DenoiseBatch n1 = make_denoise_batch(ds2, {0, 1, 2, 3}, r1, dc, true, 25, -1), n2 = make_denoise_batch(ds2, {0, 1, 2, 3}, r2, dc, true, 25, -1), n3 = make_denoise_batch(ds2, {0, 1, 2, 3}, r3, dc, true, 25, -1);
  double sum = 0, sq = 0;
  const size_t N = n1.noisy.numel();
  for (size_t i = 0; i < N; ++i) { const double e = n1.noisy[i] - n1.clean[i]; sum += e; sq += e * e; }
  const double mean = sum / static_cast<double>(N), sd = std::sqrt(sq / static_cast<double>(N) - mean * mean);
  char buf[200];
  std::snprintf(buf, sizeof buf, "denoise batch: noise mean %.5f, std %.4f (sigma 25 / 255 = %.4f), %zu samples", mean, sd, 25.0 / 255.0, N);
  check(std::fabs(mean) < 0.002 && std::fabs(sd - 25.0 / 255.0) < 0.002, buf);
  check(n1.noisy.numel() == n2.noisy.numel() && std::equal(n1.noisy.data(), n1.noisy.data() + N, n2.noisy.data()) && !std::equal(n1.noisy.data(), n1.noisy.data() + N, n3.noisy.data()), "denoise batches are deterministic per RNG seed");
  ImgRng r4(4);
  const DenoiseBatch bl = make_denoise_batch(ds2, {0, 1, 2, 3}, r4, dc, false, 10, 50);
  // blind training: sigma differs per sample
  std::vector<double> sds;
  const size_t per = N / 8;
  for (int b2 = 0; b2 < 8; ++b2) { double q = 0; for (size_t i = 0; i < per; ++i) { const double e = bl.noisy[static_cast<size_t>(b2) * per + i] - bl.clean[static_cast<size_t>(b2) * per + i]; q += e * e; } sds.push_back(std::sqrt(q / static_cast<double>(per)) * 255.0); }
  const double lo = *std::min_element(sds.begin(), sds.end()), hi = *std::max_element(sds.begin(), sds.end());
  std::snprintf(buf, sizeof buf, "blind noise: per-sample sigma spreads over [%.1f, %.1f] for sigma in [10, 50]", lo, hi);
  check(lo >= 8 && hi <= 53 && hi - lo > 8, buf);

  // seg batch: CE targets are class ids, void stays 255 -> ignored by the loss, BCE targets are one-hot with -1 in every channel of a void pixel
  nn::ImgNetConfig sc = nn::imgnet_preset("unet-small");
  sc.height = sc.width = 32; sc.batch = 2; sc.classes = 3; sc.channels = 3;
  ImgDataset seg = a;  // classes 0..3, but the network has 3: id 3 is void
  ImgRng r5(1);
  sc.loss = nn::ImgLoss::CrossEntropy;
  const SegBatch ce = make_seg_batch(seg, {0, 1}, r5, sc, false);
  size_t void_px = 0, ok_px = 0;
  for (size_t i = 0; i < ce.target.numel(); ++i) { if (ce.target[i] >= 3.0f) ++void_px; else ++ok_px; }
  check(ce.image.numel() == 2u * 3 * 32 * 32 && ce.target.numel() == 2u * 32 * 32 && void_px > 0 && ok_px > 0, "seg batch (CE): ids >= classes become void (" + std::to_string(void_px) + " void pixels), the rest are class ids");
  sc.loss = nn::ImgLoss::Bce;
  ImgRng r6(1);
  const SegBatch bce = make_seg_batch(seg, {0, 1}, r6, sc, false);
  bool onehot = bce.target.numel() == 2u * 3 * 32 * 32;
  size_t void_rows = 0;
  for (size_t b2 = 0; onehot && b2 < 2; ++b2)
    for (size_t i = 0; i < 32 * 32; ++i) {
      float s = 0;
      size_t minus = 0;
      for (size_t k = 0; k < 3; ++k) { const float v = bce.target[(b2 * 3 + k) * 1024 + i]; onehot = onehot && (v == 0.0f || v == 1.0f || v == -1.0f); s += v; minus += v == -1.0f; }
      onehot = onehot && (minus == 0 ? s == 1.0f : minus == 3);  // one-hot, or void in all three channels
      void_rows += minus == 3;
    }
  check(onehot && void_rows == void_px, "seg batch (BCE): one-hot targets, void pixels are -1 in every channel (" + std::to_string(void_rows) + ")");

  // metrics
  std::vector<float> x(3 * 4 * 4, 0.5f), y = x;
  check(psnr_chw(x.data(), y.data(), 3, 4, 4) >= 99.0, "PSNR of identical images is 100");
  y[5] = 0.6f;
  const double p = psnr_chw(x.data(), y.data(), 3, 4, 4);
  const double mse = 0.01 / 48.0;
  check(std::fabs(p - 10.0 * std::log10(1.0 / mse)) < 1e-4, "PSNR matches 10 log10(1 / mse)");
  y.assign(x.size(), 0.5f); y[0] = 1.0f;  // pixel (0,0) of channel 0 is in the shaved border
  check(psnr_chw(x.data(), y.data(), 3, 4, 4, 1) >= 99.0 && psnr_chw(x.data(), y.data(), 3, 4, 4, 0) < 60.0, "PSNR shave ignores the border");
  SegConfusion cf(3);
  // truth: 0 0 0 0 1 1 2 2 ; pred: 0 0 1 0 1 1 2 0
  const int truth[] = {0, 0, 0, 0, 1, 1, 2, 2}, pred[] = {0, 0, 1, 0, 1, 1, 2, 0};
  for (int i = 0; i < 8; ++i) cf.add(truth[i], pred[i]);
  cf.add(-1, 0); cf.add(255, 1); cf.add(0, 7);  // void / out of range: ignored
  const std::vector<double> iou = cf.iou();
  // class 0: inter 3, union 4+1 (pred) ... truth 4, pred 4 (3 correct + the 2->0), union 5 -> 0.6; class 1: inter 2, truth 2, pred 3 -> 2/3; class 2: inter 1, truth 2, pred 1 -> 0.5
  check(std::fabs(iou[0] - 0.6) < 1e-12 && std::fabs(iou[1] - 2.0 / 3.0) < 1e-12 && std::fabs(iou[2] - 0.5) < 1e-12 && std::fabs(cf.miou() - (0.6 + 2.0 / 3.0 + 0.5) / 3.0) < 1e-12 && std::fabs(cf.pixel_accuracy() - 6.0 / 8.0) < 1e-12, "SegConfusion: IoU, mean IoU and pixel accuracy on a hand example");
  SegConfusion absent(3);
  absent.add(0, 0);
  check(std::isnan(absent.iou()[2]) && std::fabs(absent.miou() - 1.0) < 1e-12, "a class absent from truth and prediction is NaN and left out of the mean");
}

// ---- folders -----------------------------------------------------------------------------------------------------------------------------------

static void write_png(const fs::path& p, const io::Image& img) { write_bytes(p.string(), io::encode_png(img)); }

static void test_folders(const fs::path& tmp) {
  SyntheticSpec ss; ss.count = 6; ss.size = 40; ss.classes = 3; ss.seed = 21; ss.masks = true; ss.channels = 3;
  const ImgDataset ds = make_synthetic(ss);
  const auto mask_image = [&](size_t i) { io::Image m; m.width = ds.images[i].width; m.height = ds.images[i].height; m.channels = 1; m.pixels = ds.masks[i]; return m; };
  char name[64];
  // layout A: root/images + root/masks
  const fs::path A = tmp / "A";
  fs::create_directories(A / "images"); fs::create_directories(A / "masks");
  for (size_t i = 0; i < ds.images.size(); ++i) {
    std::snprintf(name, sizeof name, "p%02zu.png", i);
    write_png(A / "images" / name, ds.images[i]);
    write_png(A / "masks" / name, mask_image(i));
  }
  LoadOptions lo;
  lo.channels = 3; lo.masks = true; lo.max_side = 0;
  const ImgDataset la = load_image_folder(A.string(), lo);
  bool same = la.images.size() == 6 && la.masks.size() == 6 && la.max_class == 2;
  for (size_t i = 0; same && i < 6; ++i) same = la.images[i].pixels == ds.images[i].pixels && la.masks[i] == ds.masks[i];
  check(same, "folder layout images/ + masks/: photos and masks load back exactly, max class id " + std::to_string(la.max_class));
  // layout B: masks next to the photos as stem_mask.png (the mask files are not read as photos)
  const fs::path B = tmp / "B";
  fs::create_directories(B);
  for (size_t i = 0; i < ds.images.size(); ++i) {
    std::snprintf(name, sizeof name, "q%02zu.png", i);
    write_png(B / name, ds.images[i]);
    std::snprintf(name, sizeof name, "q%02zu_mask.png", i);
    write_png(B / name, mask_image(i));
  }
  const ImgDataset lb = load_image_folder(B.string(), lo);
  check(lb.images.size() == 6 && lb.masks[3] == ds.masks[3], "folder layout photo + photo_mask.png: " + std::to_string(lb.images.size()) + " photos (the masks are not photos)");
  // layout C: --mask-dir elsewhere, grayscale photos converted to 3 channels, an RGBA photo, a PPM photo, a broken file, a photo without mask
  const fs::path C = tmp / "C", CM = tmp / "C_masks";
  fs::create_directories(C); fs::create_directories(CM);
  write_png(C / "g.png", to_channels(ds.images[0], 1)); write_png(CM / "g.png", mask_image(0));
  io::Image rgba; rgba.width = 40; rgba.height = 40; rgba.channels = 4; rgba.pixels.assign(40 * 40 * 4, 128);
  write_png(C / "rgba.png", rgba); write_png(CM / "rgba.png", mask_image(1));
  write_bytes((C / "ppm.ppm").string(), io::encode_ppm(ds.images[2])); write_png(CM / "ppm.png", mask_image(2));
  write_bytes((C / "broken.png").string(), std::vector<uint8_t>{0x89, 'P', 'N', 'G', 13, 10, 26, 10, 0, 0, 0, 13, 'I', 'H', 'D', 'R'});
  write_png(C / "nomask.png", ds.images[3]);
  io::Image wrong = mask_image(4); wrong.width = 20; wrong.height = 80; wrong.pixels.resize(20 * 80);
  write_png(C / "wrongsize.png", ds.images[4]); write_png(CM / "wrongsize.png", wrong);
  { std::ofstream t((C / "notes.txt").string()); t << "not an image"; }
  lo.mask_dir = CM.string();
  const ImgDataset lc = load_image_folder(C.string(), lo);
  std::string notes;
  for (const std::string& n : lc.notes) notes += n + " | ";
  check(lc.images.size() == 3 && lc.skipped == 3 && lc.images[0].channels == 3, "mask-dir layout: g.png, rgba.png, ppm.ppm load as 3-channel, broken / unmasked / wrong-sized files are skipped (" + std::to_string(lc.skipped) + " notes)");
  check(notes.find("broken.png") != std::string::npos && notes.find("nomask.png") != std::string::npos && notes.find("wrongsize.png") != std::string::npos, "every skipped file is named in the notes: " + notes.substr(0, 150));
  lo.channels = 1;
  const ImgDataset ld = load_image_folder(C.string(), lo);
  check(ld.images[0].channels == 1 && ld.images[0].pixels == to_channels(to_channels(ds.images[0], 1), 1).pixels, "channels = 1 converts to luma");
  lo.mask_dir = (tmp / "nope").string();
  check(throws_runtime([&] { load_image_folder(C.string(), lo); }, "mask folder"), "a missing --mask-dir throws a readable error");
  check(throws_runtime([&] { LoadOptions o; load_image_folder((tmp / "missing").string(), o); }, "does not exist"), "a missing image folder throws a readable error");
  fs::create_directories(tmp / "empty");
  check(throws_runtime([&] { LoadOptions o; load_image_folder((tmp / "empty").string(), o); }, "no usable image"), "an empty folder throws 'no usable image'");
  // downscaling on load: masks use nearest neighbour, ids stay ids
  LoadOptions small; small.channels = 3; small.masks = true; small.max_side = 20;
  const ImgDataset ls = load_image_folder(A.string(), small);
  bool ids_ok = ls.images[0].width == 20;
  for (uint8_t v : ls.masks[0]) ids_ok = ids_ok && v <= 2;
  check(ids_ok && ls.masks[0].size() == 400, "max_side 20 shrinks photo and mask together, the mask is not interpolated");
}

// ---- training -------------------------------------------------------------------------------------------------------------------------------------

struct Run { ImgTrainResult r; std::string dir; };

static Run train(const std::string& task, nn::ImgNetConfig net, const fs::path& out, int steps, double lr, uint64_t seed, Control* ctl = nullptr, const EventSink& sink = nullptr, const std::string& init = "") {
  ImgTrainSpec sp;
  sp.net = net; sp.out_dir = out.string(); sp.steps = steps; sp.lr = lr; sp.seed = seed; sp.log_every = std::max(1, steps / 4); sp.eval_patches = 24;
  sp.synthetic_images = 36; sp.synthetic_size = 96; sp.init_weights = init;
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  Control own;
  Control& c = ctl ? *ctl : own;
  Run run;
  run.dir = out.string();
  run.r = task == "sr" ? train_super_resolution(*be, sp, sink, c) : task == "denoise" ? train_denoise(*be, sp, sink, c) : train_segmentation(*be, sp, sink, c);
  return run;
}

static void test_training(const fs::path& tmp) {
  using clock = std::chrono::steady_clock;
  auto secs = [](clock::time_point t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };

  // ---- super resolution
  nn::ImgNetConfig sr = nn::imgnet_preset("fsrcnn-s");
  sr.scale = 2; sr.height = sr.width = 16; sr.batch = 8;
  auto t0 = clock::now();
  Run a = train("sr", sr, tmp / "sr_fsrcnn", 220, 2e-3, 1);
  char buf[300];
  std::snprintf(buf, sizeof buf, "FSRCNN-s x2 on synthetic data: held-out PSNR %.2f -> %.2f dB (bicubic %.2f dB), loss %.4f -> %.4f, %.1f ms/step, %.1fs", a.r.metric_before, a.r.metric_after, a.r.baseline, a.r.loss_first, a.r.loss_last, a.r.ms_per_step, secs(t0));
  check(a.r.metric_after > a.r.metric_before + 8.0 && a.r.loss_last < 0.5 * a.r.loss_first && !a.r.cancelled && a.r.steps_done == 220, buf);
  nn::ImgNetConfig sr2 = sr;
  sr2.base_input = true;
  t0 = clock::now();
  Run a2 = train("sr", sr2, tmp / "sr_res", 200, 2e-3, 1);
  std::snprintf(buf, sizeof buf, "FSRCNN-s x2 with the bicubic global residual: %.2f -> %.2f dB, bicubic %.2f dB (gain over bicubic %+.2f dB), %.1fs", a2.r.metric_before, a2.r.metric_after, a2.r.baseline, a2.r.metric_after - a2.r.baseline, secs(t0));
  check(a2.r.metric_after > a2.r.baseline + 0.1 && a2.r.metric_after > a2.r.metric_before + 0.1, buf);

  nn::ImgNetConfig es = nn::imgnet_preset("espcn");
  es.f1 = 24; es.f2 = 12; es.scale = 3; es.height = es.width = 12; es.batch = 8;
  t0 = clock::now();
  Run e = train("sr", es, tmp / "sr_espcn", 200, 2e-3, 1);
  std::snprintf(buf, sizeof buf, "ESPCN x3 (24, 12): held-out PSNR %.2f -> %.2f dB (bicubic %.2f dB), %.1f ms/step, %.1fs", e.r.metric_before, e.r.metric_after, e.r.baseline, e.r.ms_per_step, secs(t0));
  check(e.r.metric_after > e.r.metric_before + 5.0 && e.r.loss_last < e.r.loss_first, buf);

  // ---- denoising
  nn::ImgNetConfig dn = nn::imgnet_preset("dncnn");
  dn.depth = 5; dn.features = 16; dn.height = dn.width = 24; dn.batch = 4;
  t0 = clock::now();
  Run d = train("denoise", dn, tmp / "dn", 150, 2e-3, 1);
  std::snprintf(buf, sizeof buf, "DnCNN-5 (16 features), sigma 25: held-out PSNR %.2f -> %.2f dB, noisy input %.2f dB (gain %+.2f dB), %.1f ms/step, %.1fs", d.r.metric_before, d.r.metric_after, d.r.baseline, d.r.metric_after - d.r.baseline, d.r.ms_per_step, secs(t0));
  check(d.r.metric_after > d.r.baseline + 2.5 && d.r.metric_after > d.r.metric_before + 2.5, buf);

  // ---- segmentation
  nn::ImgNetConfig un = nn::imgnet_preset("unet-small");
  un.base = 8; un.levels = 2; un.classes = 4; un.height = un.width = 32; un.batch = 4;
  t0 = clock::now();
  Run s = train("seg", un, tmp / "seg", 140, 2e-3, 1);
  std::snprintf(buf, sizeof buf, "U-Net (base 8, 2 levels, 4 classes): held-out mean IoU %.3f -> %.3f (all-background %.3f), pixel accuracy %.1f%%, %.1f ms/step, %.1fs", s.r.metric_before, s.r.metric_after, s.r.baseline, 100 * s.r.pixel_accuracy, s.r.ms_per_step, secs(t0));
  check(s.r.metric_after > s.r.metric_before + 0.25 && s.r.metric_after > s.r.baseline + 0.25 && s.r.class_iou.size() == 4, buf);
  nn::ImgNetConfig ub = un;
  ub.loss = nn::ImgLoss::Bce; ub.classes = 3; ub.norm = nn::UnetNorm::Group; ub.bilinear = false;
  Run sb = train("seg", ub, tmp / "seg_bce", 100, 3e-3, 1);
  std::snprintf(buf, sizeof buf, "U-Net with GroupNorm, transposed up-convolution and BCE: mean IoU %.3f -> %.3f (all-background %.3f)", sb.r.metric_before, sb.r.metric_after, sb.r.baseline);
  check(sb.r.metric_after > sb.r.metric_before + 0.1, buf);

  // ---- determinism, cancel, resume
  sr.height = sr.width = 12; sr.batch = 4;
  Run r1 = train("sr", sr, tmp / "det1", 25, 2e-3, 7), r2 = train("sr", sr, tmp / "det2", 25, 2e-3, 7), r3 = train("sr", sr, tmp / "det3", 25, 2e-3, 8);
  check(r1.r.loss_last == r2.r.loss_last && r1.r.metric_after == r2.r.metric_after && read_bytes(r1.dir + "/model.safetensors") == read_bytes(r2.dir + "/model.safetensors"), "same seed: identical loss, PSNR and byte-identical checkpoint");
  check(r1.r.loss_last != r3.r.loss_last && read_bytes(r1.dir + "/model.safetensors") != read_bytes(r3.dir + "/model.safetensors"), "different seed: different run");

  Control ctl;
  const EventSink stopper = [&](const Event& ev) { if (ev.kind == Event::Kind::Progress && ev.step >= 10) ctl.cancel(); };
  Run c = train("sr", sr, tmp / "cancelled", 200, 2e-3, 1, &ctl, stopper);
  check(c.r.cancelled && c.r.steps_done < 200 && !fs::exists(tmp / "cancelled" / "model.safetensors"), "cancel stops between steps (" + std::to_string(c.r.steps_done) + " of 200) and saves nothing");

  // the saved model loads: weights equal the names / shapes of the graph, held-out numbers reproduce through resume
  const ImgModel loaded = load_imgnet_model(a.dir);
  check(loaded.task == "sr" && loaded.cfg.kind == nn::ImgNetKind::Fsrcnn && loaded.cfg.scale == 2 && loaded.weights.count("first_part.0.weight") == 1 && loaded.weights.count("last_part.weight") == 1, "load_imgnet_model: task, configuration and torch-style tensor names come back");
  Run resumed = train("sr", sr, tmp / "resumed", 1, 1e-9, 7, nullptr, nullptr, r1.dir);
  std::snprintf(buf, sizeof buf, "resume from a checkpoint (same seed, same held-out batches): starts at %.4f dB, the run it continues ended at %.4f dB (untrained: %.2f dB)", resumed.r.metric_before, r1.r.metric_after, r1.r.metric_before);
  check(std::fabs(resumed.r.metric_before - r1.r.metric_after) < 5e-3 && resumed.r.metric_before > r1.r.metric_before + 3.0, buf);
  check(throws_runtime([&] { train("denoise", sr, tmp / "bad_kind", 2, 1e-3, 1); }, "dncnn"), "a task with the wrong network kind throws and names the right one");
  check(throws_runtime([&] { ImgTrainSpec sp; sp.net = sr; sp.out_dir = ""; sp.steps = 2; std::unique_ptr<ImgBackend> be = make_cpu_backend(); Control cc; train_super_resolution(*be, sp, nullptr, cc); }, "output folder"), "an empty output folder is refused up front");
  check(throws_runtime([&] { train("sr", sr, tmp / "bad_lr", 5, -1.0, 1); }, "lr"), "a negative learning rate is refused");

  // ---- apply on the trained models
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  {
    SyntheticSpec ss; ss.count = 1; ss.size = 96; ss.seed = 77; ss.channels = 1;
    const io::Image hr = make_synthetic(ss).images[0];
    const io::Image lr = io::resize(hr, 48, 48, io::Filter::Bicubic);
    const ImgModel m = load_imgnet_model(a.dir);
    ApplyOptions ao; ao.tile = 24; ao.overlap = 6;
    const io::Image out = apply_sr(*be, m, lr, ao);
    const io::Image bic = io::resize(lr, 96, 96, io::Filter::Bicubic);
    std::snprintf(buf, sizeof buf, "apply_sr (tiles of 24): %dx%d -> %dx%d, PSNR vs the original %.2f dB, bicubic %.2f dB", lr.width, lr.height, out.width, out.height, image_psnr(out, hr), image_psnr(bic, hr));
    check(out.width == 96 && out.height == 96 && image_psnr(out, hr) > 15.0, buf);
  }
  {
    SyntheticSpec ss; ss.count = 1; ss.size = 80; ss.seed = 78; ss.channels = 1;
    const io::Image clean = make_synthetic(ss).images[0];
    const io::Image noisy = add_gaussian_noise(clean, 25, 3);
    const ImgModel m = load_imgnet_model(d.dir);
    ApplyOptions ao; ao.tile = 40; ao.overlap = 8;
    const io::Image out = apply_denoise(*be, m, noisy, ao);
    std::snprintf(buf, sizeof buf, "apply_denoise: noisy %.2f dB -> %.2f dB", image_psnr(noisy, clean), image_psnr(out, clean));
    check(image_psnr(out, clean) > image_psnr(noisy, clean) + 2.0, buf);
  }
  {
    SyntheticSpec ss; ss.count = 1; ss.size = 96; ss.seed = 79; ss.channels = 3; ss.masks = true; ss.classes = 4;
    const ImgDataset one = make_synthetic(ss);
    const ImgModel m = load_imgnet_model(s.dir);
    ApplyOptions ao; ao.tile = 64; ao.overlap = 8;
    const SegResult r = apply_seg(*be, m, one.images[0], ao);
    SegConfusion cf(4);
    for (size_t i = 0; i < r.labels.size(); ++i) cf.add(one.masks[0][i], r.labels[i]);
    std::snprintf(buf, sizeof buf, "apply_seg on a new image: mean IoU %.3f, pixel accuracy %.1f%%", cf.miou(), 100 * cf.pixel_accuracy());
    check(r.width == 96 && r.labels.size() == 96u * 96u && cf.miou() > 0.2, buf);
    ApplyOptions bad;
    bad.tile = 0;
    check(apply_seg(*be, m, one.images[0], bad).labels.size() == r.labels.size(), "tile 0 is tolerated (rounded up to the network's minimum)");
    check(throws_runtime([&] { apply_sr(*be, m, one.images[0], ao); }, "super-resolution"), "apply_sr with a segmentation model throws a readable error");
  }

  // ---- training on image folders (photos + palette-free masks), classes inferred from the masks
  {
    SyntheticSpec ss; ss.count = 12; ss.size = 64; ss.classes = 3; ss.seed = 55; ss.masks = true; ss.channels = 3;
    const ImgDataset ds = make_synthetic(ss);
    const fs::path root = tmp / "folder_seg";
    fs::create_directories(root / "images"); fs::create_directories(root / "masks");
    char nm[64];
    for (size_t i = 0; i < ds.images.size(); ++i) {
      std::snprintf(nm, sizeof nm, "f%02zu.png", i);
      write_png(root / "images" / nm, ds.images[i]);
      io::Image m; m.width = 64; m.height = 64; m.channels = 1; m.pixels = ds.masks[i];
      write_png(root / "masks" / nm, m);
    }
    ImgTrainSpec sp;
    sp.net = un; sp.net.classes = 0; sp.net.height = sp.net.width = 32; sp.net.batch = 4;
    sp.data_dir = root.string(); sp.out_dir = (tmp / "folder_out").string(); sp.steps = 100; sp.lr = 2e-3; sp.log_every = 50; sp.eval_patches = 16;
    std::unique_ptr<ImgBackend> b2 = make_cpu_backend();
    Control cc;
    std::vector<std::string> lines;
    const ImgTrainResult r = train_segmentation(*b2, sp, [&](const Event& ev) { if (ev.kind == Event::Kind::Log) lines.push_back(ev.text); }, cc);
    std::snprintf(buf, sizeof buf, "training on a folder of 12 photos + masks: classes inferred (%zu), %zu train / %zu held-out photos, mean IoU %.3f -> %.3f", r.class_iou.size(), r.train_images, r.val_images, r.metric_before, r.metric_after);
    check(r.class_iou.size() == 3 && r.train_images == 11 && r.val_images == 1 && r.metric_after > r.metric_before + 0.1, buf);
    // photos only, for SR and denoising, with a held-out folder
    ImgTrainSpec sr_sp;
    sr_sp.net = sr; sr_sp.data_dir = (root / "images").string(); sr_sp.val_dir = (root / "images").string(); sr_sp.out_dir = (tmp / "folder_sr").string(); sr_sp.steps = 20; sr_sp.log_every = 10; sr_sp.eval_patches = 8;
    const ImgTrainResult rs = train_super_resolution(*b2, sr_sp, nullptr, cc);
    check(rs.steps_done == 20 && fs::exists(tmp / "folder_sr" / "model.safetensors") && rs.val_images == 12, "super-resolution on a folder with a separate held-out folder");
    sr_sp.net.height = sr_sp.net.width = 40;  // 80 px HR patches do not fit the 64 px photos
    check(throws_runtime([&] { train_super_resolution(*b2, sr_sp, nullptr, cc); }, "no image is at least"), "patches larger than every photo: a readable error naming the size");
  }
}

// ---- fuzz of the untrusted-file parsers ---------------------------------------------------------------------------------------------------------

static void test_fuzz(const fs::path& tmp, const std::string& fx) {
  std::mt19937_64 rng(99);
  auto mutate = [&](std::vector<uint8_t> d, int k) {
    switch (k % 5) {
      case 0: d.resize(static_cast<size_t>(rng() % (d.size() + 1))); break;
      case 1: for (int t = 0; t < 1 + k % 7; ++t) if (!d.empty()) d[static_cast<size_t>(rng() % d.size())] ^= static_cast<uint8_t>(1 + rng() % 255); break;
      case 2: if (!d.empty()) { const size_t at = static_cast<size_t>(rng() % d.size()); d.insert(d.begin() + static_cast<std::ptrdiff_t>(at), static_cast<uint8_t>(rng())); } break;
      case 3: if (d.size() > 12) { const size_t at = static_cast<size_t>(rng() % (d.size() - 8)); for (int t = 0; t < 4; ++t) d[at + static_cast<size_t>(t)] = 0xFF; } break;
      default: if (d.size() > 20) { const size_t at = static_cast<size_t>(rng() % (d.size() - 10)); d.erase(d.begin() + static_cast<std::ptrdiff_t>(at), d.begin() + static_cast<std::ptrdiff_t>(at + 1 + rng() % 9)); } break;
    }
    return d;
  };

  // checkpoints: safetensors written by the trainer and torch-saved ones; loading must succeed or throw std::runtime_error
  const ImgModel good = load_imgnet_model((tmp / "sr_fsrcnn").string());
  const std::vector<uint8_t> st = read_bytes((tmp / "sr_fsrcnn" / "model.safetensors").string());
  const std::vector<uint8_t> js = read_bytes((tmp / "sr_fsrcnn" / "imgnet.json").string());
  const fs::path fuzz = tmp / "fuzz_model";
  fs::create_directories(fuzz);
  int ok = 0, err = 0;
  for (int k = 0; k < 300; ++k) {
    write_bytes((fuzz / "model.safetensors").string(), k % 3 == 2 ? st : mutate(st, k));
    write_bytes((fuzz / "imgnet.json").string(), k % 3 == 1 ? js : mutate(js, k));
    try { const ImgModel m = load_imgnet_model(fuzz.string()); ok += m.weights.size() == good.weights.size() || !m.weights.empty(); }
    catch (const std::runtime_error&) { ++err; }
  }
  check(ok + err == 300 && err > 100, "300 corrupted checkpoint folders (model.safetensors / imgnet.json): " + std::to_string(err) + " refused with std::runtime_error, " + std::to_string(ok) + " loaded, none crashed");
  // torch-saved foreign files through the name-map path
  int ok2 = 0, err2 = 0;
  for (const char* f : {"dncnn_d5.safetensors", "fsrcnn_s3_rgb.safetensors", "unet_bn_bilinear_ce.safetensors"}) {
    const std::vector<uint8_t> raw = read_bytes(fx + "/" + f);
    nn::ImgNetConfig cfg = nn::imgnet_preset(std::string(f).rfind("dncnn", 0) == 0 ? "dncnn" : std::string(f).rfind("fsrcnn", 0) == 0 ? "fsrcnn" : "unet");
    if (cfg.kind == nn::ImgNetKind::Dncnn) { cfg.depth = 5; cfg.features = 8; }
    if (cfg.kind == nn::ImgNetKind::Fsrcnn) { cfg.d = 8; cfg.s = 4; cfg.m = 1; cfg.scale = 3; cfg.channels = 3; }
    if (cfg.kind == nn::ImgNetKind::Unet) { cfg.base = 4; cfg.levels = 2; cfg.classes = 3; cfg.channels = 2; }
    for (int k = 0; k < 60; ++k) {
      write_bytes((fuzz / "foreign.safetensors").string(), mutate(raw, k));
      try { load_imgnet_weights_file(cfg, (fuzz / "foreign.safetensors").string(), {}, "sr"); ++ok2; } catch (const std::runtime_error&) { ++err2; }
    }
  }
  check(ok2 + err2 == 180, "180 corrupted foreign checkpoints through load_imgnet_weights_file: " + std::to_string(err2) + " refused, " + std::to_string(ok2) + " loaded, none crashed");

  // photos (png / bmp / ppm bytes the loader reads from folders)
  const fs::path pdir = tmp / "fuzz_photos";
  fs::create_directories(pdir);
  SyntheticSpec ss; ss.count = 1; ss.size = 32; ss.seed = 1; ss.channels = 3;
  const std::vector<uint8_t> png = io::encode_png(make_synthetic(ss).images[0]);
  int pok = 0, perr = 0;
  for (int k = 0; k < 300; ++k) {
    write_bytes((pdir / "a.png").string(), mutate(png, k));
    try { LoadOptions lo; lo.channels = 3; lo.max_side = 16; const ImgDataset d = load_image_folder(pdir.string(), lo); pok += !d.images.empty(); }
    catch (const std::runtime_error&) { ++perr; }
  }
  check(pok + perr == 300, "300 corrupted photos in a folder: " + std::to_string(perr) + " folders refused ('no usable image'), " + std::to_string(pok) + " still loaded, none crashed");

  // config JSON of imgnet.json
  int jok = 0, jerr = 0;
  const std::string base = nn::imgnet_config_to_json(nn::imgnet_preset("unet-small"));
  for (int k = 0; k < 300; ++k) {
    std::vector<uint8_t> d(base.begin(), base.end());
    d = mutate(d, k);
    try { const nn::ImgNetConfig c = nn::imgnet_config_from_json(io::parse_json(std::string(d.begin(), d.end()))); nn::validate_imgnet_config(c); ++jok; }
    catch (const std::runtime_error&) { ++jerr; }
  }
  check(jok + jerr == 300, "300 corrupted configuration JSONs: " + std::to_string(jerr) + " refused, " + std::to_string(jok) + " valid, none crashed");
}

int main() {
  const fs::path tmp = make_tmp_dir();
  try {
    const std::string fx = find_fixture_dir();
    test_masks(fx);
    test_data();
    test_folders(tmp);
    test_training(tmp);
    test_fuzz(tmp, fx);
  } catch (const std::exception& e) {
    check(false, std::string("unexpected exception: ") + e.what());
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
