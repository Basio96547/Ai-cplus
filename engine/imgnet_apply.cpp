// aic:cpu-only
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "engine/imgnet_train.h"
#include "io/json.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

// The weights of a checkpoint need a model object only for names and shapes: the smallest valid graph of the configuration.
nn::ImgNetModel shape_model(nn::ImgNetConfig cfg) {
  cfg.training = false; cfg.with_loss = false; cfg.batch = 1;
  cfg.height = cfg.width = std::max(cfg.size_multiple(), 4);
  return nn::build_imgnet(cfg);
}

int round_up(int v, int m) { return (v + m - 1) / m * m; }

Tensor image_to_chw(const io::Image& img) {
  const size_t C = static_cast<size_t>(img.channels), H = static_cast<size_t>(img.height), W = static_cast<size_t>(img.width);
  Tensor t({static_cast<int64_t>(C), static_cast<int64_t>(H), static_cast<int64_t>(W)});
  for (size_t y = 0; y < H; ++y) for (size_t x = 0; x < W; ++x) for (size_t c = 0; c < C; ++c) t[(c * H + y) * W + x] = static_cast<float>(img.pixels[(y * W + x) * C + c]) * (1.0f / 255.0f);
  return t;
}

io::Image chw_to_image(const Tensor& t) {
  io::Image img;
  img.channels = static_cast<int>(t.dim(0)); img.height = static_cast<int>(t.dim(1)); img.width = static_cast<int>(t.dim(2));
  const size_t C = static_cast<size_t>(img.channels), H = static_cast<size_t>(img.height), W = static_cast<size_t>(img.width);
  img.pixels.resize(C * H * W);
  for (size_t y = 0; y < H; ++y) for (size_t x = 0; x < W; ++x) for (size_t c = 0; c < C; ++c) {
    const float v = t[(c * H + y) * W + x];
    img.pixels[(y * W + x) * C + c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::nearbyint(v * 255.0f))));
  }
  return img;
}

Tensor plane_of(const Tensor& chw, int c) {  // [1,H,W]
  const size_t n = static_cast<size_t>(chw.dim(1)) * static_cast<size_t>(chw.dim(2));
  Tensor p({1, chw.dim(1), chw.dim(2)});
  std::copy(chw.data() + static_cast<size_t>(c) * n, chw.data() + (static_cast<size_t>(c) + 1) * n, p.data());
  return p;
}

// One network instance compiled for a tile size, driven over a whole image.
struct TileNet {
  nn::ImgNetModel model;
  std::unique_ptr<ImgProgram> prog;
  TileConfig tc;
  int margin_note = 0;

  TileNet(ImgBackend& be, const ImgModel& m, int height, int width, const ApplyOptions& opt) {
    nn::ImgNetConfig cfg = m.cfg;
    cfg.training = false; cfg.with_loss = false; cfg.batch = 1;
    const int mult = cfg.size_multiple();
    const int tile = std::max(mult, round_up(std::max(opt.tile, 1), mult));
    cfg.height = std::min(tile, round_up(height, mult));
    cfg.width = std::min(tile, round_up(width, mult));
    model = nn::build_imgnet(cfg);
    prog = be.compile(model, false, {});
    for (const nn::ParamInfo& p : model.infos) {
      const auto it = m.weights.find(p.name);
      need(it != m.weights.end(), "the model has no tensor " + p.name);
      prog->set_param(p.node, it->second);
    }
    tc.tile_h = cfg.height; tc.tile_w = cfg.width; tc.scale = cfg.out_scale(); tc.align = mult; tc.overlap = std::max(0, opt.overlap);
    const int radius = cfg.receptive_radius();
    // The margin is only discarded along an axis that is cut into several tiles (an axis the whole image fits in is one tile that
    // keeps everything), and there it may take at most a quarter of the tile from each side, so that half of it is kept. The cap
    // therefore comes from the tiled axes only: a short wide strip is tiled along its long axis and is capped by that tile side,
    // not by its few rows.
    const bool tiled_h = height > cfg.height, tiled_w = width > cfg.width;
    int cap = radius;
    if (tiled_h) cap = std::min(cap, std::max(0, (cfg.height - 1) / 4));
    if (tiled_w) cap = std::min(cap, std::max(0, (cfg.width - 1) / 4));
    tc.margin = opt.margin >= 0 ? opt.margin : cap;
    if (opt.margin < 0 && radius > cap) margin_note = radius;
  }

  // chw [C,H,W] -> network output [Co,H*s,W*s]. `base` (padded, bicubic) feeds the global-residual input of SR nets.
  Tensor run(const Tensor& chw, ApplyStats* stats) {
    const TilePlan plan = make_tile_plan(static_cast<int>(chw.dim(1)), static_cast<int>(chw.dim(2)), tc);
    const Tensor padded = tile_pad(chw, plan);
    Tensor base_full;
    if (model.base >= 0) {
      const int s = tc.scale, C = static_cast<int>(padded.dim(0));
      base_full = Tensor({C, plan.pad_h * s, plan.pad_w * s});
      for (int c = 0; c < C; ++c) {
        io::Image plane = chw_to_image(plane_of(padded, c));
        const io::Image up = io::resize(plane, plan.pad_w * s, plan.pad_h * s, io::Filter::Bicubic);
        const size_t n = up.pixels.size();
        for (size_t i = 0; i < n; ++i) base_full[static_cast<size_t>(c) * n + i] = static_cast<float>(up.pixels[i]) * (1.0f / 255.0f);
      }
    }
    const int C = static_cast<int>(chw.dim(0)), Co = static_cast<int>(model.g.node(model.result).shape[1]);
    need(C == model.cfg.channels, "internal error: channel count of the image does not match the network");
    Tensor tile_in({1, model.cfg.channels, tc.tile_h, tc.tile_w});
    Tensor tile_base;
    if (model.base >= 0) tile_base = Tensor({1, model.cfg.channels, tc.tile_h * tc.scale, tc.tile_w * tc.scale});
    const TileFn fn = [&](const TileRect& job, const float* in, float* out) {
      std::copy(in, in + tile_in.numel(), tile_in.data());
      prog->set_input(model.input, tile_in);
      if (model.base >= 0) {
        const int s = tc.scale, bh = tc.tile_h * s, bw = tc.tile_w * s, PH = plan.pad_h * s, PW = plan.pad_w * s;
        for (int c = 0; c < model.cfg.channels; ++c)
          for (int y = 0; y < bh; ++y)
            std::copy_n(base_full.data() + (static_cast<size_t>(c) * static_cast<size_t>(PH) + static_cast<size_t>(job.y0 * s + y)) * static_cast<size_t>(PW) + static_cast<size_t>(job.x0 * s), bw,
                        tile_base.data() + (static_cast<size_t>(c) * static_cast<size_t>(bh) + static_cast<size_t>(y)) * static_cast<size_t>(bw));
        prog->set_input(model.base, tile_base);
      }
      prog->run();
      const Tensor y = prog->read(model.result);
      std::copy(y.data(), y.data() + y.numel(), out);
    };
    Tensor out = tile_crop(tile_run(padded, plan, Co, fn), plan);
    if (stats) {
      stats->tiles += static_cast<int>(plan.tiles());
      stats->tile_h = tc.tile_h; stats->tile_w = tc.tile_w; stats->margin = tc.margin;
      if (margin_note) stats->note = "the tile is smaller than twice the receptive field (" + std::to_string(margin_note) + " px): tile borders may show; use a bigger --tile";
    }
    return out;
  }
};

io::Image plane_image(const std::vector<uint8_t>& p, int w, int h) {
  io::Image i; i.width = w; i.height = h; i.channels = 1; i.pixels = p; return i;
}

uint8_t clamp8(double v) { return static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::nearbyint(v)))); }

}  // namespace

// ---- model files ---------------------------------------------------------------------------------------------------------------------------

void save_imgnet_model(const std::string& dir, const ImgModel& m, const std::string& metrics_json) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  need(!ec, "cannot create " + dir);
  nn::write_imgnet_weights(dir + "/model.safetensors.tmp", m.weights);
  const std::string js = dir + "/imgnet.json.tmp";
  {
    std::ofstream f(js);
    need(static_cast<bool>(f), "cannot write " + js);
    f << "{\"format\": 1, \"task\": \"" << m.task << "\", \"config\": " << nn::imgnet_config_to_json(m.cfg) << ", \"metrics\": " << (metrics_json.empty() ? "{}" : metrics_json) << "}\n";
    need(static_cast<bool>(f), "cannot write " + js);
  }
  fs::rename(dir + "/model.safetensors.tmp", dir + "/model.safetensors", ec);  // replace both files only once both were written
  need(!ec, "cannot write " + dir + "/model.safetensors");
  fs::rename(js, dir + "/imgnet.json", ec);
  need(!ec, "cannot write " + dir + "/imgnet.json");
}

ImgModel load_imgnet_model(const std::string& dir) {
  const std::string jp = dir + "/imgnet.json", wp = dir + "/model.safetensors";
  need(fs::exists(jp), dir + "/imgnet.json not found (a folder written by train-sr / train-denoise / train-seg; for a foreign checkpoint use --weights FILE and the architecture flags)");
  const io::Json j = io::parse_json(io::read_file(jp));
  need(j.type == io::Json::Type::Obj && j.get("config"), jp + ": no \"config\" object");
  need(j.num("format", 0) == 1, jp + ": unknown format version");
  ImgModel m;
  m.cfg = nn::imgnet_config_from_json(*j.get("config"));
  if (const io::Json* t = j.get("task")) { need(t->type == io::Json::Type::Str, jp + ": \"task\" must be a string"); m.task = t->s; }
  m.weights = nn::read_imgnet_weights(shape_model(m.cfg), wp);
  return m;
}

ImgModel load_imgnet_weights_file(const nn::ImgNetConfig& cfg, const std::string& path, const nn::NameMap& names, const std::string& task) {
  ImgModel m;
  m.cfg = cfg;
  m.task = task;
  m.weights = nn::read_imgnet_weights(shape_model(cfg), path, names, &m.report);
  m.notes = m.report.text();
  return m;
}

// ---- helpers --------------------------------------------------------------------------------------------------------------------------------

io::Image add_gaussian_noise(const io::Image& img, double sigma, uint64_t seed) {
  need(std::isfinite(sigma) && sigma >= 0 && sigma <= 255, "noise sigma must be in [0, 255]");
  ImgRng r(seed);
  io::Image out = img;
  for (uint8_t& v : out.pixels) v = clamp8(static_cast<double>(v) + sigma * r.normal());
  return out;
}

double image_psnr(const io::Image& a, const io::Image& b) {
  need(a.width == b.width && a.height == b.height && a.channels == b.channels, "PSNR needs two images of the same size and channels");
  double se = 0;
  for (size_t i = 0; i < a.pixels.size(); ++i) { const double d = static_cast<double>(a.pixels[i]) - b.pixels[i]; se += d * d; }
  const double mse = se / static_cast<double>(a.pixels.size());
  return mse < 1e-10 ? 100.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

// ---- super resolution --------------------------------------------------------------------------------------------------------------------------

io::Image apply_sr(ImgBackend& be, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats) {
  need(m.cfg.is_sr(), "this model is not a super-resolution network");
  const auto t0 = Clock::now();
  if (stats) *stats = ApplyStats{};
  const io::Image src = in.channels == 4 ? io::to_rgb(in) : in;
  const int s = m.cfg.scale, C = m.cfg.channels;
  need(static_cast<int64_t>(src.width) * s < 32768 && static_cast<int64_t>(src.height) * s < 32768, "the upscaled image would be larger than 32767 pixels on a side");
  TileNet net(be, m, src.height, src.width, opt);
  io::Image out;
  if (C == 3) {
    out = chw_to_image(net.run(image_to_chw(to_channels(src, 3)), stats));
    if (src.channels == 1) out = to_channels(out, 1);
  } else if (src.channels == 1) {
    out = chw_to_image(net.run(image_to_chw(src), stats));
  } else {
    // luma through the network, chroma bicubic (the protocol of the SR papers), recombined with the JPEG / Pillow YCbCr matrix
    const io::Image y_lr = to_channels(src, 1);
    const io::Image y_hr = chw_to_image(net.run(image_to_chw(y_lr), stats));
    std::vector<uint8_t> cb(static_cast<size_t>(src.width) * static_cast<size_t>(src.height)), cr(cb.size());
    for (size_t i = 0; i < cb.size(); ++i) {
      const double r = src.pixels[3 * i], g = src.pixels[3 * i + 1], b = src.pixels[3 * i + 2];
      cb[i] = clamp8(128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b);
      cr[i] = clamp8(128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b);
    }
    const io::Image cbh = io::resize(plane_image(cb, src.width, src.height), y_hr.width, y_hr.height, io::Filter::Bicubic);
    const io::Image crh = io::resize(plane_image(cr, src.width, src.height), y_hr.width, y_hr.height, io::Filter::Bicubic);
    out.width = y_hr.width; out.height = y_hr.height; out.channels = 3;
    out.pixels.resize(y_hr.pixels.size() * 3);
    for (size_t i = 0; i < y_hr.pixels.size(); ++i) {
      const double y = y_hr.pixels[i], u = cbh.pixels[i] - 128.0, v = crh.pixels[i] - 128.0;
      out.pixels[3 * i] = clamp8(y + 1.402 * v);
      out.pixels[3 * i + 1] = clamp8(y - 0.344136 * u - 0.714136 * v);
      out.pixels[3 * i + 2] = clamp8(y + 1.772 * u);
    }
  }
  if (stats) stats->seconds = std::chrono::duration<double>(Clock::now() - t0).count();
  return out;
}

// ---- denoising --------------------------------------------------------------------------------------------------------------------------------------

io::Image apply_denoise(ImgBackend& be, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats) {
  need(m.cfg.kind == nn::ImgNetKind::Dncnn, "this model is not a denoising network");
  const auto t0 = Clock::now();
  if (stats) *stats = ApplyStats{};
  const io::Image src = in.channels == 4 ? io::to_rgb(in) : in;
  TileNet net(be, m, src.height, src.width, opt);
  io::Image out;
  if (m.cfg.channels == 3) {
    out = chw_to_image(net.run(image_to_chw(to_channels(src, 3)), stats));
    if (src.channels == 1) out = to_channels(out, 1);
  } else {  // a gray network denoises every channel on its own
    const Tensor chw = image_to_chw(src);
    Tensor res({chw.dim(0), chw.dim(1), chw.dim(2)});
    const size_t n = static_cast<size_t>(chw.dim(1)) * static_cast<size_t>(chw.dim(2));
    for (int c = 0; c < static_cast<int>(chw.dim(0)); ++c) {
      const Tensor y = net.run(plane_of(chw, c), stats);
      std::copy(y.data(), y.data() + n, res.data() + static_cast<size_t>(c) * n);
    }
    out = chw_to_image(res);
  }
  if (stats) stats->seconds = std::chrono::duration<double>(Clock::now() - t0).count();
  return out;
}

// ---- segmentation ----------------------------------------------------------------------------------------------------------------------------------------

SegResult apply_seg(ImgBackend& be, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats) {
  need(m.cfg.kind == nn::ImgNetKind::Unet, "this model is not a segmentation network");
  need(m.cfg.classes <= 255, "label images hold 8-bit class ids: at most 255 classes");
  const auto t0 = Clock::now();
  if (stats) *stats = ApplyStats{};
  const io::Image src = in.channels == 4 ? io::to_rgb(in) : in;
  TileNet net(be, m, src.height, src.width, opt);
  const Tensor logits = net.run(image_to_chw(to_channels(src, m.cfg.channels)), stats);  // [K,H,W]
  SegResult r;
  r.width = src.width; r.height = src.height; r.classes = m.cfg.mask_classes();  // the one-logit binary head labels 0 / 1: two classes
  const size_t hw = static_cast<size_t>(r.width) * static_cast<size_t>(r.height);
  r.labels.resize(hw);
  r.histogram.assign(static_cast<size_t>(r.classes), 0);
  const int K = m.cfg.classes;
  for (size_t i = 0; i < hw; ++i) {
    int best = 0;
    float bv = logits[i];
    for (int k = 1; k < K; ++k) { const float v = logits[static_cast<size_t>(k) * hw + i]; if (v > bv) { bv = v; best = k; } }
    if (K == 1) best = bv > 0 ? 1 : 0;  // binary BCE head
    r.labels[i] = static_cast<uint8_t>(best);
    ++r.histogram[static_cast<size_t>(best)];
  }
  if (stats) stats->seconds = std::chrono::duration<double>(Clock::now() - t0).count();
  return r;
}

namespace {

void voc_color(int i, uint8_t* rgb) {  // the Pascal VOC colour map: class 0 black, 1 dark red, 2 dark green, ...
  int r = 0, g = 0, b = 0, c = i;
  for (int j = 0; j < 8; ++j) {
    r |= ((c >> 0) & 1) << (7 - j);
    g |= ((c >> 1) & 1) << (7 - j);
    b |= ((c >> 2) & 1) << (7 - j);
    c >>= 3;
  }
  rgb[0] = static_cast<uint8_t>(r); rgb[1] = static_cast<uint8_t>(g); rgb[2] = static_cast<uint8_t>(b);
}

}  // namespace

io::Image colorize_labels(const SegResult& r) {
  io::Image img;
  img.width = r.width; img.height = r.height; img.channels = 3;
  img.pixels.resize(r.labels.size() * 3);
  uint8_t pal[256][3];
  for (int i = 0; i < 256; ++i) voc_color(i, pal[i]);
  for (size_t i = 0; i < r.labels.size(); ++i) std::copy_n(pal[r.labels[i]], 3, img.pixels.data() + 3 * i);
  return img;
}

io::Image overlay_labels(const io::Image& photo, const SegResult& r, float alpha) {
  need(photo.width == r.width && photo.height == r.height, "overlay: the photo and the label map differ in size");
  io::Image base = to_channels(photo, 3);
  const io::Image col = colorize_labels(r);
  for (size_t i = 0; i < r.labels.size(); ++i) {
    if (r.labels[i] == 0) continue;
    for (size_t c = 0; c < 3; ++c) base.pixels[3 * i + c] = clamp8((1.0f - alpha) * base.pixels[3 * i + c] + alpha * col.pixels[3 * i + c]);
  }
  return base;
}

io::Image labels_to_gray(const SegResult& r) {
  io::Image img;
  img.width = r.width; img.height = r.height; img.channels = 1;
  img.pixels = r.labels;
  return img;
}

}  // namespace aic::engine
