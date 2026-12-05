// engine/tile (overlapped-tile inference) and the apply_* functions built on it, CPU executor only.
//   * plan level: with an identity / nearest-neighbour "network" the blended result is exact for every size, tile, overlap,
//     margin and scale; every pixel is covered; impossible settings throw.
//   * network level: tiled == untiled (single tile) up to float rounding on FSRCNN (scale 2, 3), ESPCN, DnCNN and the BatchNorm
//     U-Net with a transposed convolution or align_corners=false; with a margin below the receptive field the test must FAIL
//     (negative control); the networks that are not exactly tileable (GroupNorm, align_corners=true) are measured and reported.
//   * apply_sr / apply_denoise / apply_seg with a tile much smaller than the image give the same 8-bit result as one big tile.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

#include "engine/imgnet_train.h"
#include "engine/tile.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::engine;
using namespace aic::nn;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

template <class F>
static bool throws_runtime(F&& f, const char* contains = "") {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(contains) != std::string::npos; } catch (...) { return false; }
  return false;
}

static double max_abs_diff(const Tensor& a, const Tensor& b) {
  if (a.shape() != b.shape()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < a.numel(); ++i) m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
  return m;
}

static Tensor random_image(int C, int H, int W, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  Tensor t({C, H, W});
  // smooth + edges, like a picture: random low-frequency field plus a few sharp rectangles
  for (int c = 0; c < C; ++c)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x) t[(static_cast<size_t>(c) * H + y) * W + x] = 0.5f + 0.35f * std::sin(0.11f * x + 0.7f * c) * std::cos(0.07f * y - 0.3f * c) + 0.05f * u(rng);
  for (int k = 0; k < 6; ++k) {
    const int x0 = static_cast<int>(rng() % static_cast<uint64_t>(W)), y0 = static_cast<int>(rng() % static_cast<uint64_t>(H));
    const int w = 3 + static_cast<int>(rng() % 12), h = 3 + static_cast<int>(rng() % 12);
    const float v = u(rng);
    for (int c = 0; c < C; ++c)
      for (int y = y0; y < std::min(H, y0 + h); ++y)
        for (int x = x0; x < std::min(W, x0 + w); ++x) t[(static_cast<size_t>(c) * H + y) * W + x] = v;
  }
  return t;
}

// ---- plan level ---------------------------------------------------------------------------------------------------------------------------

static void test_plan() {
  // nearest-neighbour "network": out(y, x) = in(y / s, x / s) of the tile -> blending must reproduce it exactly (all weights are
  // normalised per pixel, so identical tile outputs blend to themselves) for every geometry
  int combos = 0, bad = 0;
  double worst = 0;
  for (int scale : {1, 2, 3}) {
    for (int align : {1, 4}) {
      for (int tile : {align * 6, align * 11}) {
        for (int margin : {0, 2, 5}) {
          for (int overlap : {0, 1, 4, 100}) {
            for (auto hw : {std::pair<int, int>{tile, tile}, {tile + 3, tile + 17}, {3 * tile + 1, tile - 1}, {tile * 2, tile * 3}}) {
              TileConfig c;
              c.tile_h = c.tile_w = tile; c.margin = margin; c.overlap = overlap; c.scale = scale; c.align = align;
              if (tile - 2 * margin < 1) continue;
              const int H = std::max(1, hw.first), W = std::max(1, hw.second);
              const Tensor img = random_image(2, H, W, 17 + static_cast<uint64_t>(combos));
              Tensor got;
              try {
                got = tile_apply(img, c, 2, [&](const TileRect&, const float* in, float* out) {
                  for (int ch = 0; ch < 2; ++ch)
                    for (int y = 0; y < tile * scale; ++y)
                      for (int x = 0; x < tile * scale; ++x) out[(static_cast<size_t>(ch) * tile * scale + y) * tile * scale + x] = in[(static_cast<size_t>(ch) * tile + y / scale) * tile + x / scale];
                });
              } catch (const std::exception& e) { std::printf("     %dx%d tile %d margin %d overlap %d scale %d align %d: %s\n", W, H, tile, margin, overlap, scale, align, e.what()); ++bad; ++combos; continue; }
              ++combos;
              // expected: the nearest-neighbour upsample of the (padded, then cropped) image = of the image itself
              double err = 0;
              if (got.dim(1) != static_cast<int64_t>(H) * scale || got.dim(2) != static_cast<int64_t>(W) * scale) err = 1e9;
              else
                for (int ch = 0; ch < 2 && err < 1e9; ++ch)
                  for (int y = 0; y < H * scale; ++y)
                    for (int x = 0; x < W * scale; ++x)
                      err = std::max(err, static_cast<double>(std::fabs(got[(static_cast<size_t>(ch) * H * scale + y) * W * scale + x] - img[(static_cast<size_t>(ch) * H + y / scale) * W + x / scale])));
              worst = std::max(worst, err);
              if (err > 5e-6) { ++bad; std::printf("     %dx%d tile %d margin %d overlap %d scale %d align %d: error %.3g\n", W, H, tile, margin, overlap, scale, align, err); }
            }
          }
        }
      }
    }
  }
  check(bad == 0, "blending reproduces a nearest-neighbour network exactly: " + std::to_string(combos) + " geometries (scale 1..3, align 1 / 4, margins, overlaps), worst error " + std::to_string(worst));

  // every tile is called with the tile the plan promised, tile origins are multiples of align and cover the image
  {
    TileConfig c; c.tile_h = c.tile_w = 32; c.margin = 4; c.overlap = 6; c.scale = 1; c.align = 8;
    const TilePlan p = make_tile_plan(100, 77, c);
    bool aligned = true;
    for (int x : p.xs) aligned = aligned && x % 8 == 0;
    for (int y : p.ys) aligned = aligned && y % 8 == 0;
    check(aligned && p.pad_h % 8 == 0 && p.pad_w % 8 == 0 && p.xs.back() + 32 == p.pad_w && p.ys.back() + 32 == p.pad_h, "tile origins are multiples of align and the last tile ends at the padded edge");
    check(p.tiles() == p.xs.size() * p.ys.size() && p.tiles() > 1, "100x77 image with 32 px tiles needs several tiles (" + std::to_string(p.tiles()) + ")");
  }
  {
    TileConfig c; c.tile_h = c.tile_w = 64; c.margin = 8; c.overlap = 16; c.scale = 2; c.align = 1;
    const TilePlan one = make_tile_plan(20, 30, c);
    check(one.tiles() == 1 && one.pad_h == 64 && one.pad_w == 64, "an image smaller than the tile is one padded tile");
    const Tensor img = random_image(1, 20, 30, 5);
    const Tensor pad = tile_pad(img, one);
    bool same = true;
    for (int y = 0; y < 20; ++y) for (int x = 0; x < 30; ++x) same = same && pad[static_cast<size_t>(y) * 64 + x] == img[static_cast<size_t>(y) * 30 + x];
    check(same && pad[static_cast<size_t>(20) * 64 + 3] == img[static_cast<size_t>(18) * 30 + 3] && pad[static_cast<size_t>(5) * 64 + 31] == img[static_cast<size_t>(5) * 30 + 27], "padding mirrors the image (edge pixel not repeated)");
  }
  TileConfig c; c.tile_h = c.tile_w = 16; c.margin = 8; c.overlap = 4;
  check(throws_runtime([&] { make_tile_plan(40, 40, c); }, "margin"), "a margin that leaves nothing of the tile throws, naming the margin");
  c.margin = 2; c.align = 8; c.tile_w = 12;
  check(throws_runtime([&] { make_tile_plan(40, 40, c); }, "multiple of 8"), "a tile size that is not a multiple of align throws");
  c.tile_w = 16; c.align = 1;
  check(throws_runtime([&] { make_tile_plan(4000, 4000, c, 100); }, "tiles"), "a plan above max_tiles throws");
  check(throws_runtime([&] { make_tile_plan(0, 5, c); }, "empty"), "an empty image throws");
  c.scale = 0;
  check(throws_runtime([&] { make_tile_plan(10, 10, c); }, ""), "scale 0 throws");
}

// ---- network level ------------------------------------------------------------------------------------------------------------------------

// Parameters with every role non-trivial: He weights, biases / BatchNorm shift and statistics / PReLU slopes randomised, so a
// wrongly handled border changes the result (zero biases would hide most of it).
static std::map<std::string, Tensor> weights_for(const ImgNetConfig& cfg, uint64_t seed) {
  ImgNetConfig c = cfg;
  c.training = false; c.with_loss = false; c.batch = 1; c.height = c.width = std::max(c.size_multiple(), 4); c.base_input = false;
  const ImgNetModel m = build_imgnet(c);
  std::map<std::string, Tensor> w = init_imgnet_params(m, seed);
  std::mt19937_64 rng(seed * 7 + 1);
  std::normal_distribution<float> n(0.0f, 1.0f);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  for (const ParamInfo& p : m.infos) {
    Tensor& t = w.at(p.name);
    for (size_t i = 0; i < t.numel(); ++i) {
      switch (p.role) {
        case ParamRole::ConvBias: case ParamRole::DeconvBias: case ParamRole::NormBeta: t[i] = 0.1f * n(rng); break;
        case ParamRole::NormGamma: t[i] = 1.0f + 0.2f * n(rng); break;
        case ParamRole::NormRunningMean: t[i] = 0.2f * n(rng); break;
        case ParamRole::NormRunningVar: t[i] = 0.5f + u(rng); break;
        case ParamRole::PreluSlope: t[i] = 0.5f * u(rng); break;
        case ParamRole::DeconvWeight: t[i] *= 50.0f; break;  // N(0, 0.001) of the FSRCNN reference init would make the output nearly constant
        default: break;
      }
    }
  }
  return w;
}

// network output [Co, H*s, W*s] of `image` through tiles of th x tw
static Tensor run_tiled(const ImgNetConfig& base, const std::map<std::string, Tensor>& w, const Tensor& image, int th, int tw, int margin, int overlap, size_t* tiles = nullptr) {
  ImgNetConfig cfg = base;
  cfg.training = false; cfg.with_loss = false; cfg.batch = 1; cfg.height = th; cfg.width = tw; cfg.base_input = false;
  const ImgNetModel m = build_imgnet(cfg);
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  std::unique_ptr<ImgProgram> prog = be->compile(m, false, {});
  for (const ParamInfo& p : m.infos) prog->set_param(p.node, w.at(p.name));
  TileConfig tc;
  tc.tile_h = th; tc.tile_w = tw; tc.margin = margin; tc.overlap = overlap; tc.scale = cfg.out_scale(); tc.align = cfg.size_multiple();
  if (tiles) *tiles = make_tile_plan(static_cast<int>(image.dim(1)), static_cast<int>(image.dim(2)), tc).tiles();
  Tensor in({1, cfg.channels, th, tw});
  return tile_apply(image, tc, static_cast<int>(m.g.node(m.result).shape[1]), [&](const TileRect&, const float* src, float* dst) {
    std::copy(src, src + in.numel(), in.data());
    prog->set_input(m.input, in);
    prog->run();
    const Tensor y = prog->read(m.result);
    std::copy(y.data(), y.data() + y.numel(), dst);
  });
}

struct NetCase { std::string name; ImgNetConfig cfg; int H, W, tile, overlap; };

static ImgNetConfig mk(ImgNetKind k) { ImgNetConfig c; c.kind = k; if (k == ImgNetKind::Unet) c.loss = ImgLoss::CrossEntropy; return c; }

static void test_networks() {
  std::vector<NetCase> cases;
  {
    ImgNetConfig c = mk(ImgNetKind::Fsrcnn); c.d = 16; c.s = 6; c.m = 2; c.scale = 2; c.channels = 1;
    cases.push_back({"FSRCNN x2 (d16 s6 m2), 1 channel", c, 53, 61, 24, 6});
    c.scale = 3; c.channels = 3;
    cases.push_back({"FSRCNN x3 (d16 s6 m2), RGB", c, 41, 50, 22, 4});
    c.d = 56; c.s = 12; c.m = 4; c.scale = 4; c.channels = 1;
    cases.push_back({"FSRCNN x4, published size (56, 12, 4)", c, 40, 36, 24, 8});
  }
  {
    ImgNetConfig c = mk(ImgNetKind::Espcn); c.scale = 3; c.channels = 3; c.f1 = 16; c.f2 = 8;
    cases.push_back({"ESPCN x3 tanh, RGB", c, 38, 45, 16, 4});
    c.scale = 2; c.channels = 1; c.tanh_act = false;
    cases.push_back({"ESPCN x2 relu", c, 33, 29, 12, 3});
  }
  {
    ImgNetConfig c = mk(ImgNetKind::Dncnn); c.depth = 7; c.features = 8; c.channels = 1;
    cases.push_back({"DnCNN depth 7 (BatchNorm, running statistics)", c, 50, 44, 24, 6});
    c.depth = 17; c.features = 4; c.channels = 3;
    cases.push_back({"DnCNN depth 17, RGB", c, 70, 61, 48, 8});
  }
  {
    ImgNetConfig c = mk(ImgNetKind::Unet); c.base = 4; c.levels = 2; c.classes = 3; c.channels = 1; c.bilinear = false;
    cases.push_back({"U-Net levels 2, transposed up, BatchNorm", c, 112, 96, 64, 16});
    c.bilinear = true; c.align_corners = false;
    cases.push_back({"U-Net levels 2, bilinear half-pixel up, BatchNorm", c, 96, 112, 64, 16});
  }
  for (const NetCase& nc : cases) {
    const std::map<std::string, Tensor> w = weights_for(nc.cfg, 11);
    const Tensor img = random_image(nc.cfg.channels, nc.H, nc.W, 3);
    const int radius = nc.cfg.receptive_radius();
    size_t tiles = 0;
    const Tensor tiled = run_tiled(nc.cfg, w, img, nc.tile, nc.tile, radius, nc.overlap, &tiles);
    const Tensor whole = run_tiled(nc.cfg, w, img, nc.H, nc.W, 0, 0);
    double scale = 0;
    for (size_t i = 0; i < whole.numel(); ++i) scale = std::max(scale, static_cast<double>(std::fabs(whole[i])));
    const double err = max_abs_diff(tiled, whole);
    char buf[256];
    std::snprintf(buf, sizeof buf, "tiled == untiled: %s, %dx%d in %zu tiles of %d (margin %d = receptive radius), max |diff| %.2e (output peak %.2f)", nc.name.c_str(), nc.W, nc.H, tiles, nc.tile, radius, err, scale);
    check(err < 5e-6 * std::max(1.0, scale), buf);
  }

  // negative control on a super-resolution net too
  {
    ImgNetConfig c = mk(ImgNetKind::Fsrcnn); c.d = 16; c.s = 6; c.m = 2; c.scale = 2; c.channels = 1;
    const std::map<std::string, Tensor> w = weights_for(c, 11);
    const Tensor img = random_image(1, 53, 61, 3);
    const Tensor whole = run_tiled(c, w, img, 53, 61, 0, 0);
    const Tensor bad = run_tiled(c, w, img, 24, 24, 0, 6);
    const double e0 = max_abs_diff(bad, whole);
    char buf[200];
    std::snprintf(buf, sizeof buf, "negative control (FSRCNN x2): margin 0 differs from the untiled result by %.3f", e0);
    check(e0 > 1e-3, buf);
  }

  // negative control: a margin of 0 (tile borders see zero padding) must differ clearly, otherwise the equality above proves nothing
  {
    ImgNetConfig c = mk(ImgNetKind::Dncnn); c.depth = 7; c.features = 8; c.channels = 1;
    const std::map<std::string, Tensor> w = weights_for(c, 11);
    const Tensor img = random_image(1, 50, 44, 3);
    const Tensor whole = run_tiled(c, w, img, 50, 44, 0, 0);
    const Tensor bad = run_tiled(c, w, img, 24, 24, 0, 6);
    const Tensor half = run_tiled(c, w, img, 24, 24, c.receptive_radius() / 2, 6);
    const double e0 = max_abs_diff(bad, whole), e1 = max_abs_diff(half, whole);
    char buf[200];
    std::snprintf(buf, sizeof buf, "negative control: margin 0 differs from the untiled result by %.3f, half the receptive radius by %.3f (both clearly visible)", e0, e1);
    check(e0 > 1e-3 && e1 > 1e-4, buf);
  }

  // not exactly tileable: measured, not asserted away
  {
    ImgNetConfig c = mk(ImgNetKind::Unet); c.base = 4; c.levels = 2; c.classes = 3; c.channels = 1; c.bilinear = true; c.align_corners = true;
    const std::map<std::string, Tensor> w = weights_for(c, 11);
    const Tensor img = random_image(1, 96, 112, 3);
    const Tensor whole = run_tiled(c, w, img, 96, 112, 0, 0);
    const Tensor tiled = run_tiled(c, w, img, 64, 64, c.receptive_radius(), 16);
    std::printf("     U-Net bilinear align_corners=true: tiled vs untiled max |diff| %.3g (the interpolation grid depends on the tile size: not exactly tileable, use align_corners=false or the transposed convolution)\n", max_abs_diff(tiled, whole));
    c.align_corners = false; c.norm = UnetNorm::Group;
    const std::map<std::string, Tensor> wg = weights_for(c, 11);
    const Tensor whole_g = run_tiled(c, wg, img, 96, 112, 0, 0);
    const Tensor tiled_g = run_tiled(c, wg, img, 64, 64, c.receptive_radius(), 16);
    std::printf("     U-Net GroupNorm:                   tiled vs untiled max |diff| %.3g (statistics over the whole tile: not exactly tileable)\n", max_abs_diff(tiled_g, whole_g));
    check(true, "non-tileable U-Net variants measured and reported");
  }
}

// ---- apply_* ----------------------------------------------------------------------------------------------------------------------------------

static io::Image gray_or_rgb(int channels, int w, int h, uint64_t seed) {
  const Tensor t = random_image(channels, h, w, seed);
  io::Image img;
  img.width = w; img.height = h; img.channels = channels;
  img.pixels.resize(static_cast<size_t>(w) * h * channels);
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < channels; ++c)
    img.pixels[(static_cast<size_t>(y) * w + x) * channels + c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(t[(static_cast<size_t>(c) * h + y) * w + x] * 255.0f))));
  return img;
}

static double diff8(const io::Image& a, const io::Image& b, int* max_level = nullptr) {
  if (a.width != b.width || a.height != b.height || a.channels != b.channels) return 1e9;
  double s = 0;
  int m = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) { const int d = std::abs(static_cast<int>(a.pixels[i]) - static_cast<int>(b.pixels[i])); s += d; m = std::max(m, d); }
  if (max_level) *max_level = m;
  return s / static_cast<double>(a.pixels.size());
}

static void test_apply() {
  std::unique_ptr<ImgBackend> be = make_cpu_backend();
  ApplyOptions big, small;
  big.tile = 512; big.overlap = 16;
  small.tile = 32; small.overlap = 8;

  {  // FSRCNN x2, luma network on an RGB photo (luma through the net, chroma bicubic) and on a gray photo
    ImgModel m;
    m.cfg = mk(ImgNetKind::Fsrcnn); m.cfg.d = 16; m.cfg.s = 6; m.cfg.m = 2; m.cfg.scale = 2; m.cfg.channels = 1; m.task = "sr";
    m.weights = weights_for(m.cfg, 5);
    for (int ch : {3, 1}) {
      const io::Image in = gray_or_rgb(ch, 83, 71, 9);
      ApplyStats s1, s2;
      const io::Image a = apply_sr(*be, m, in, big, &s1), b = apply_sr(*be, m, in, small, &s2);
      int ml = 0;
      const double d = diff8(a, b, &ml);
      char buf[200];
      std::snprintf(buf, sizeof buf, "apply_sr x2 %s photo: %d tile(s) vs %d tiles, output %dx%d, mean |diff| %.4f levels, max %d", ch == 3 ? "RGB" : "gray", s1.tiles, s2.tiles, a.width, a.height, d, ml);
      check(a.width == 166 && a.height == 142 && s2.tiles > s1.tiles && ml <= 1 && d < 0.01, buf);
    }
    // the global-residual variant (network output + bicubic upsample of the photo)
    ImgModel r = m;
    r.cfg.base_input = true;
    const io::Image in = gray_or_rgb(1, 83, 71, 9);
    const io::Image a = apply_sr(*be, r, in, big), b = apply_sr(*be, r, in, small);
    int ml = 0;
    const double d = diff8(a, b, &ml);
    check(ml <= 1 && d < 0.01, "apply_sr with the bicubic global residual: tiled == untiled (max " + std::to_string(ml) + " level)");
  }
  {  // DnCNN RGB network on an RGB photo, gray network on a gray and an RGB photo
    ImgModel m;
    m.cfg = mk(ImgNetKind::Dncnn); m.cfg.depth = 6; m.cfg.features = 8; m.cfg.channels = 3; m.task = "denoise";
    m.weights = weights_for(m.cfg, 6);
    const io::Image in = gray_or_rgb(3, 90, 77, 4);
    int ml = 0;
    const double d = diff8(apply_denoise(*be, m, in, big), apply_denoise(*be, m, in, small), &ml);
    check(ml <= 1 && d < 0.01, "apply_denoise RGB network: tiled == untiled (max " + std::to_string(ml) + " level)");
    ImgModel g = m;
    g.cfg.channels = 1;
    g.weights = weights_for(g.cfg, 6);
    const io::Image gin = gray_or_rgb(3, 90, 77, 4);
    const io::Image out = apply_denoise(*be, g, gin, small);
    ml = 0;
    const double d2 = diff8(out, apply_denoise(*be, g, gin, big), &ml);
    check(out.channels == 3 && ml <= 1 && d2 < 0.01, "apply_denoise gray network on an RGB photo runs channel by channel, tiled == untiled");
  }
  {  // U-Net: labels
    ImgModel m;
    m.cfg = mk(ImgNetKind::Unet); m.cfg.base = 4; m.cfg.levels = 2; m.cfg.classes = 4; m.cfg.channels = 3; m.cfg.bilinear = false; m.task = "seg";
    m.weights = weights_for(m.cfg, 8);
    const io::Image in = gray_or_rgb(3, 210, 190, 12);
    ApplyOptions s = small;
    s.tile = 120; s.overlap = 16;  // the tile must be >= 4 x the receptive radius (29) for the margin not to be capped
    ApplyStats st;
    const SegResult a = apply_seg(*be, m, in, big), b = apply_seg(*be, m, in, s, &st);
    size_t same = 0;
    for (size_t i = 0; i < a.labels.size(); ++i) same += a.labels[i] == b.labels[i];
    const double frac = static_cast<double>(same) / static_cast<double>(a.labels.size());
    uint64_t total = 0;
    for (uint64_t h : a.histogram) total += h;
    char buf[200];
    std::snprintf(buf, sizeof buf, "apply_seg: %d tiles agree with the single tile on %.3f%% of the pixels (%dx%d, not a multiple of 4: the last rows / columns see mirrored context)", st.tiles, 100 * frac, in.width, in.height);
    check(frac > 0.98 && total == a.labels.size(), buf);
    // the same on a size that is a multiple of 2^levels is exact
    const io::Image in4 = gray_or_rgb(3, 208, 184, 12);
    const SegResult a4 = apply_seg(*be, m, in4, big), b4 = apply_seg(*be, m, in4, s);
    size_t same4 = 0;
    for (size_t i = 0; i < a4.labels.size(); ++i) same4 += a4.labels[i] == b4.labels[i];
    check(same4 >= a4.labels.size() - a4.labels.size() / 2000, "apply_seg on a 208x184 photo (multiple of 4): tiled == untiled on " + std::to_string(100.0 * static_cast<double>(same4) / static_cast<double>(a4.labels.size())) + "% of the pixels");
  }
  {  // helpers
    ImgModel m;
    m.cfg = mk(ImgNetKind::Unet); m.cfg.base = 4; m.cfg.levels = 2; m.cfg.classes = 3; m.cfg.channels = 1; m.task = "seg";
    SegResult r;
    r.width = 5; r.height = 3; r.classes = 3; r.labels.assign(15, 0); r.histogram.assign(3, 0);
    for (int i = 0; i < 15; ++i) { r.labels[static_cast<size_t>(i)] = static_cast<uint8_t>(i % 3); ++r.histogram[static_cast<size_t>(i % 3)]; }
    const io::Image col = colorize_labels(r), gray = labels_to_gray(r);
    check(col.channels == 3 && col.width == 5 && col.height == 3 && col.pixels[0] == 0 && col.pixels[1] == 0 && col.pixels[2] == 0 && (col.pixels[3] | col.pixels[4] | col.pixels[5]) != 0, "colorize_labels: class 0 black, other classes coloured");
    check(gray.channels == 1 && gray.pixels[1] == 1 && gray.pixels[2] == 2 && gray.pixels[3] == 0, "labels_to_gray writes the class ids");
    const io::Image ov = overlay_labels(gray_or_rgb(3, 5, 3, 1), r);
    check(ov.channels == 3 && ov.width == 5, "overlay_labels keeps the photo size");
    // add_gaussian_noise / image_psnr
    const io::Image img = gray_or_rgb(1, 64, 64, 2);
    const io::Image n1 = add_gaussian_noise(img, 25, 7), n2 = add_gaussian_noise(img, 25, 7), n3 = add_gaussian_noise(img, 25, 8);
    check(n1.pixels == n2.pixels && n1.pixels != n3.pixels, "add_gaussian_noise is deterministic per seed");
    const double p = image_psnr(n1, img);
    check(p > 19.0 && p < 22.5, "noise sigma 25 gives about 20 dB (" + std::to_string(p) + ", a little more where it clips)");
    check(image_psnr(img, img) >= 99.0, "identical images: PSNR 100");
    io::Image wrong = gray_or_rgb(3, 64, 64, 2);
    check(throws_runtime([&] { image_psnr(img, wrong); }, ""), "PSNR of images with different channels throws");
  }
}

int main() {
  try {
    test_plan();
    test_networks();
    test_apply();
  } catch (const std::exception& e) {
    check(false, std::string("unexpected exception: ") + e.what());
  }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
