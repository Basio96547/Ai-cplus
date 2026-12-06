// aic:cpu-only
#include "engine/imgnet_data.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "io/image_decode.h"
#include "io/json.h"
#include "io/png_indexed.h"

namespace aic::engine {

namespace fs = std::filesystem;

double ImgRng::normal() {
  const double u1 = std::max(uniform(), 1e-300), u2 = uniform();
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

namespace {

void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

uint8_t luma(int r, int g, int b) { return static_cast<uint8_t>((19595 * r + 38470 * g + 7471 * b + 0x8000) >> 16); }  // Pillow convert("L")

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

void limit_dims(int w, int h, int max_side, int* nw, int* nh) {
  *nw = w; *nh = h;
  if (max_side <= 0 || std::max(w, h) <= max_side) return;
  const double s = static_cast<double>(max_side) / static_cast<double>(std::max(w, h));
  *nw = std::max(1, static_cast<int>(std::lround(w * s)));
  *nh = std::max(1, static_cast<int>(std::lround(h * s)));
}

}  // namespace

io::Image to_channels(const io::Image& in, int channels) {
  need(channels == 1 || channels == 3, "images are converted to 1 (luma) or 3 (RGB) channels");
  io::Image img = in.channels == 4 ? io::to_rgb(in) : in;
  if (img.channels == channels) return img;
  io::Image out;
  out.width = img.width; out.height = img.height; out.channels = channels;
  const size_t n = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  out.pixels.resize(n * static_cast<size_t>(channels));
  for (size_t i = 0; i < n; ++i) {
    if (channels == 1) out.pixels[i] = luma(img.pixels[3 * i], img.pixels[3 * i + 1], img.pixels[3 * i + 2]);
    else out.pixels[3 * i] = out.pixels[3 * i + 1] = out.pixels[3 * i + 2] = img.pixels[i];
  }
  return out;
}

io::Image limit_side(const io::Image& img, int max_side) {
  int nw, nh;
  limit_dims(img.width, img.height, max_side, &nw, &nh);
  return nw == img.width && nh == img.height ? img : io::resize(img, nw, nh, io::Filter::Bicubic);
}

std::vector<uint8_t> transform_plane(const std::vector<uint8_t>& p, int w, int h, bool flip, int quarter_turns) {
  return transform_image([&] { io::Image i; i.width = w; i.height = h; i.channels = 1; i.pixels = p; return i; }(), flip, quarter_turns).pixels;
}

io::Image transform_image(const io::Image& img, bool flip, int quarter_turns) {
  const int k = ((quarter_turns % 4) + 4) % 4;
  const int w = img.width, h = img.height, c = img.channels;
  io::Image out;
  out.channels = c;
  out.width = k % 2 ? h : w;
  out.height = k % 2 ? w : h;
  out.pixels.resize(img.pixels.size());
  for (int y = 0; y < h; ++y) {
    for (int x0 = 0; x0 < w; ++x0) {
      const int x = flip ? w - 1 - x0 : x0;  // source column after the mirror
      int ox = x, oy = y;                    // quarter turns clockwise: (x, y) -> (h-1-y, x)
      for (int t = 0; t < k; ++t) {
        const int nx = (t % 2 == 0 ? h : w) - 1 - oy, ny = ox;
        ox = nx; oy = ny;
      }
      const uint8_t* src = img.pixels.data() + (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x0)) * static_cast<size_t>(c);
      uint8_t* dst = out.pixels.data() + (static_cast<size_t>(oy) * static_cast<size_t>(out.width) + static_cast<size_t>(ox)) * static_cast<size_t>(c);
      for (int ch = 0; ch < c; ++ch) dst[ch] = src[ch];
    }
  }
  return out;
}

// ---- folders ----------------------------------------------------------------------------------------------------------------------

namespace {

bool image_ext(const fs::path& p) {
  const std::string e = lower(p.extension().string());
  return e == ".png" || e == ".jpg" || e == ".jpeg" || e == ".bmp" || e == ".ppm" || e == ".pgm" || e == ".pnm";
}

bool mask_suffix(const std::string& stem) {
  for (const char* s : {"_mask", "_label", "-mask", "-label", "_gt", "_seg"}) {
    const std::string x = s;
    if (stem.size() > x.size() && lower(stem).compare(stem.size() - x.size(), x.size(), x) == 0) return true;
  }
  return false;
}

std::vector<fs::path> list_images(const fs::path& dir) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->is_regular_file(ec) && image_ext(it->path())) files.push_back(it->path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// next_to_photos: the mask folder is the photo folder, so "<stem>.png" is the photo itself and only the suffixed names are masks
fs::path find_mask(const fs::path& mask_dir, const std::string& stem, bool next_to_photos) {
  for (const char* suffix : {"", "_mask", "_label", "-mask", "-label", "_gt", "_seg"}) {
    if (next_to_photos && suffix[0] == '\0') continue;
    for (const char* ext : {".png", ".bmp", ".pgm", ".PNG"}) {
      const fs::path p = mask_dir / (stem + suffix + ext);
      std::error_code ec;
      if (fs::is_regular_file(p, ec)) return p;
    }
  }
  return {};
}

}  // namespace

ImgDataset load_image_folder(const std::string& dir, const LoadOptions& opt) {
  std::error_code ec;
  need(fs::is_directory(dir, ec), "image folder " + dir + " does not exist");
  fs::path img_dir = dir;
  if (fs::is_directory(fs::path(dir) / opt.image_subdir, ec)) img_dir = fs::path(dir) / opt.image_subdir;
  fs::path mask_dir = opt.mask_dir.empty() ? fs::path(dir) / "masks" : fs::path(opt.mask_dir);
  if (opt.masks) {
    if (!opt.mask_dir.empty()) need(fs::is_directory(mask_dir, ec), "mask folder " + opt.mask_dir + " does not exist");
    else if (!fs::is_directory(mask_dir, ec)) mask_dir = img_dir;  // masks next to the photos (stem_mask.png)
  }
  ImgDataset ds;
  ds.has_masks = opt.masks;
  size_t bytes = 0;
  auto note = [&](const std::string& m) { ++ds.skipped; if (ds.notes.size() < 20) ds.notes.push_back(m); };
  for (const fs::path& f : list_images(img_dir)) {
    if (ds.images.size() >= opt.max_images) { if (ds.notes.size() < 20) ds.notes.push_back("stopped at " + std::to_string(opt.max_images) + " images"); break; }
    if (opt.masks && mask_dir == img_dir && mask_suffix(f.stem().string())) continue;  // that file is a mask, not a photo
    io::Image img;
    try {
      std::error_code sec;
      const uintmax_t sz = fs::file_size(f, sec);
      if (sec || sz > (uintmax_t{1} << 28)) { note(f.filename().string() + ": file too large or unreadable"); continue; }
      img = io::decode_image_file(f.string());
    } catch (const std::exception& e) { note(f.filename().string() + ": " + e.what()); continue; }
    std::vector<uint8_t> mask;
    if (opt.masks) {
      const fs::path mp = find_mask(mask_dir, f.stem().string(), mask_dir == img_dir);
      if (mp.empty()) { note(f.filename().string() + ": no mask file (" + f.stem().string() + ".png in " + mask_dir.string() + ")"); continue; }
      try {
        io::IndexedImage m = io::read_mask_file(mp.string());
        if (m.width != img.width || m.height != img.height) {
          note(f.filename().string() + ": the mask is " + std::to_string(m.width) + "x" + std::to_string(m.height) + " but the photo " + std::to_string(img.width) + "x" + std::to_string(img.height));
          continue;
        }
        mask = std::move(m.index);
      } catch (const std::exception& e) { note(mp.filename().string() + ": " + e.what()); continue; }
    }
    int nw, nh;
    limit_dims(img.width, img.height, opt.max_side, &nw, &nh);
    if (opt.masks && (nw != img.width || nh != img.height)) {
      io::Image mi; mi.width = img.width; mi.height = img.height; mi.channels = 1; mi.pixels = std::move(mask);
      mask = io::resize(mi, nw, nh, io::Filter::Nearest).pixels;  // class ids must not be interpolated
    }
    img = to_channels(nw == img.width && nh == img.height ? img : io::resize(img, nw, nh, io::Filter::Bicubic), opt.channels);
    bytes += img.pixels.size() + mask.size();
    if (bytes > opt.max_bytes) { if (ds.notes.size() < 20) ds.notes.push_back("memory limit " + std::to_string(opt.max_bytes >> 20) + " MB reached after " + std::to_string(ds.images.size()) + " images"); break; }
    if (opt.masks) {
      for (uint8_t v : mask) if (v != 255) ds.max_class = std::max(ds.max_class, static_cast<int>(v));
      ds.masks.push_back(std::move(mask));
    }
    ds.names.push_back(f.filename().string());
    ds.images.push_back(std::move(img));
  }
  need(!ds.images.empty(), "no usable image in " + img_dir.string() + (ds.notes.empty() ? " (png / jpg / bmp / pnm files are read)" : ": " + ds.notes[0]));
  return ds;
}

// ---- synthetic data ------------------------------------------------------------------------------------------------------------------

namespace {

struct Shape {
  int type;            // 0 ellipse, 1 rectangle, 2 triangle, 3 thick line
  double cx, cy, a, b, ang;
  int klass;
  double tone[3];
  int texture;
  double freq, phase, amp;
};

bool inside(const Shape& s, double x, double y) {
  const double ca = std::cos(s.ang), sa = std::sin(s.ang);
  const double dx = x - s.cx, dy = y - s.cy;
  const double u = dx * ca + dy * sa, v = -dx * sa + dy * ca;
  switch (s.type) {
    case 0: return (u * u) / (s.a * s.a) + (v * v) / (s.b * s.b) <= 1.0;
    case 1: return std::fabs(u) <= s.a && std::fabs(v) <= s.b;
    case 2: return v >= -s.b && v <= s.b && std::fabs(u) <= s.a * (1.0 - (v + s.b) / (2.0 * s.b));
    default: return std::fabs(u) <= s.a && std::fabs(v) <= 0.18 * s.b + 1.0;
  }
}

double texture_value(const Shape& s, double x, double y) {
  switch (s.texture) {
    case 1: return s.amp * (std::fmod(std::floor((x * std::cos(s.ang) + y * std::sin(s.ang)) / s.freq), 2.0) == 0.0 ? 1.0 : -1.0);  // hard stripes
    case 2: return s.amp * (((static_cast<int>(std::floor(x / s.freq)) + static_cast<int>(std::floor(y / s.freq))) & 1) ? 1.0 : -1.0);  // checker
    case 3: return s.amp * std::sin(2.0 * 3.141592653589793 * (x * std::cos(s.ang) + y * std::sin(s.ang)) / (s.freq * 2.0) + s.phase);
    default: return 0.0;
  }
}

}  // namespace

ImgDataset make_synthetic(const SyntheticSpec& sp) {
  need(sp.count >= 1 && sp.count <= 100000 && sp.size >= 16 && sp.size <= 4096 && sp.classes >= 2 && sp.classes <= 64 && (sp.channels == 1 || sp.channels == 3),
       "synthetic data: count 1..100000, size 16..4096, classes 2..64, channels 1 or 3");
  ImgDataset ds;
  ds.has_masks = sp.masks;
  const int N = sp.size;
  for (int i = 0; i < sp.count; ++i) {
    ImgRng r(sp.seed * 1000003ull + static_cast<uint64_t>(i) * 7919ull + 17);
    std::vector<float> rgb(static_cast<size_t>(N) * static_cast<size_t>(N) * 3);
    std::vector<uint8_t> mask(static_cast<size_t>(N) * static_cast<size_t>(N), 0);
    // background: linear gradient + low-frequency value noise + fine noise
    const double base[3] = {0.25 + 0.35 * r.uniform(), 0.25 + 0.35 * r.uniform(), 0.25 + 0.35 * r.uniform()};
    const double gx = (r.uniform() - 0.5) * 0.5, gy = (r.uniform() - 0.5) * 0.5;
    double grid[5][5];
    for (auto& row : grid) for (double& v : row) v = (r.uniform() - 0.5) * 0.18;
    std::vector<Shape> shapes;
    const int nshapes = 4 + r.below(7);
    for (int k = 0; k < nshapes; ++k) {
      Shape s{};
      s.type = r.below(4);
      s.klass = 1 + r.below(sp.classes - 1);
      s.cx = r.uniform() * N; s.cy = r.uniform() * N;
      s.a = N * (0.08 + 0.2 * r.uniform()); s.b = N * (0.06 + 0.16 * r.uniform());
      s.ang = r.uniform() * 3.141592653589793;
      const double L = 0.18 + 0.64 * static_cast<double>(s.klass - 1) / static_cast<double>(std::max(1, sp.classes - 2)) + (r.uniform() - 0.5) * 0.10;
      for (int c = 0; c < 3; ++c) s.tone[c] = std::min(1.0, std::max(0.0, L + 0.07 * std::sin(1.7 * s.klass + 2.1 * c) + (r.uniform() - 0.5) * 0.04));
      s.texture = s.klass % 4;
      s.freq = 2.0 + 4.0 * r.uniform();
      s.phase = r.uniform() * 6.28;
      s.amp = 0.05 + 0.07 * r.uniform();
      shapes.push_back(s);
    }
    for (int y = 0; y < N; ++y) {
      for (int x = 0; x < N; ++x) {
        const double fx = static_cast<double>(x) / (N - 1) * 4.0, fy = static_cast<double>(y) / (N - 1) * 4.0;
        const int x0 = std::min(3, static_cast<int>(fx)), y0 = std::min(3, static_cast<int>(fy));
        const double tx = fx - x0, ty = fy - y0;
        const double lf = (grid[y0][x0] * (1 - tx) + grid[y0][x0 + 1] * tx) * (1 - ty) + (grid[y0 + 1][x0] * (1 - tx) + grid[y0 + 1][x0 + 1] * tx) * ty;
        double col[3];
        for (int c = 0; c < 3; ++c) col[c] = base[c] + gx * (x - N / 2.0) / N + gy * (y - N / 2.0) / N + lf;
        uint8_t klass = 0;
        for (const Shape& s : shapes) {
          if (!inside(s, x + 0.5, y + 0.5)) continue;
          const double t = texture_value(s, x + 0.5, y + 0.5);
          for (int c = 0; c < 3; ++c) col[c] = s.tone[c] + t;
          klass = static_cast<uint8_t>(s.klass);
        }
        mask[static_cast<size_t>(y) * static_cast<size_t>(N) + static_cast<size_t>(x)] = klass;
        for (int c = 0; c < 3; ++c) rgb[(static_cast<size_t>(y) * static_cast<size_t>(N) + static_cast<size_t>(x)) * 3 + static_cast<size_t>(c)] = static_cast<float>(col[c]);
      }
    }
    // fine details that only a trained super-resolution net can restore: 1-pixel lines at random angles
    const int nlines = 6 + r.below(8);
    for (int l = 0; l < nlines; ++l) {
      const double x0 = r.uniform() * N, y0 = r.uniform() * N, ang = r.uniform() * 6.2831853, len = N * (0.15 + 0.4 * r.uniform());
      const float v = r.uniform() < 0.5 ? 0.05f : 0.95f;
      for (int t = 0; t < static_cast<int>(len); ++t) {
        const int x = static_cast<int>(x0 + t * std::cos(ang)), y = static_cast<int>(y0 + t * std::sin(ang));
        if (x < 0 || y < 0 || x >= N || y >= N) continue;
        for (int c = 0; c < 3; ++c) rgb[(static_cast<size_t>(y) * static_cast<size_t>(N) + static_cast<size_t>(x)) * 3 + static_cast<size_t>(c)] = v;
      }
    }
    io::Image img;
    img.width = img.height = N; img.channels = 3;
    img.pixels.resize(rgb.size());
    for (size_t p = 0; p < rgb.size(); ++p) {
      const double noise = 0.012 * r.normal();
      img.pixels[p] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::nearbyint((static_cast<double>(rgb[p]) + noise) * 255.0))));
    }
    ds.images.push_back(to_channels(img, sp.channels));
    ds.names.push_back("synthetic_" + std::to_string(i));
    if (sp.masks) {
      for (uint8_t v : mask) ds.max_class = std::max(ds.max_class, static_cast<int>(v));
      ds.masks.push_back(std::move(mask));
    }
  }
  return ds;
}

// ---- batches ------------------------------------------------------------------------------------------------------------------------------

int needed_side(const nn::ImgNetConfig& cfg) { return std::max(cfg.height, cfg.width) * cfg.out_scale(); }

namespace {

io::Image random_crop(const io::Image& img, int w, int h, ImgRng& rng, int* ox, int* oy) {
  need(img.width >= w && img.height >= h, "an image of " + std::to_string(img.width) + "x" + std::to_string(img.height) + " is smaller than the " + std::to_string(w) + "x" + std::to_string(h) + " training patch");
  *ox = rng.below(img.width - w + 1);
  *oy = rng.below(img.height - h + 1);
  return io::crop(img, *ox, *oy, w, h);
}

void pick_transform(ImgRng& rng, bool augment, bool square, bool* flip, int* turns) {
  *flip = augment && rng.below(2) == 1;
  *turns = augment && square ? rng.below(4) : 0;
}

void put_image(const io::Image& img, Tensor& t, int b) {  // [C,H,W] of sample b, divided by 255
  const size_t H = static_cast<size_t>(img.height), W = static_cast<size_t>(img.width), C = static_cast<size_t>(img.channels);
  float* dst = t.data() + static_cast<size_t>(b) * C * H * W;
  for (size_t y = 0; y < H; ++y) for (size_t x = 0; x < W; ++x) for (size_t c = 0; c < C; ++c) dst[(c * H + y) * W + x] = static_cast<float>(img.pixels[(y * W + x) * C + c]) * (1.0f / 255.0f);
}

const io::Image& pick(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, size_t* idx) {
  need(!pool.empty(), "no image to draw patches from");
  *idx = pool[static_cast<size_t>(rng.below(static_cast<int>(pool.size())))];
  const io::Image& im = ds.images.at(*idx);
  need(im.channels == cfg.channels, "the images have " + std::to_string(im.channels) + " channels but the network takes " + std::to_string(cfg.channels));
  return im;
}

}  // namespace

SrBatch make_sr_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment) {
  const int s = cfg.scale, ph = cfg.height, pw = cfg.width;
  SrBatch out;
  out.lr = Tensor({cfg.batch, cfg.channels, ph, pw});
  out.hr = Tensor({cfg.batch, cfg.channels, ph * s, pw * s});
  if (cfg.base_input) out.base = Tensor({cfg.batch, cfg.channels, ph * s, pw * s});
  for (int b = 0; b < cfg.batch; ++b) {
    size_t idx;
    const io::Image& im = pick(ds, pool, rng, cfg, &idx);
    int ox, oy;
    io::Image hr = random_crop(im, pw * s, ph * s, rng, &ox, &oy);
    bool flip; int turns;
    pick_transform(rng, augment, ph == pw, &flip, &turns);
    if (flip || turns) hr = transform_image(hr, flip, turns);
    const io::Image lr = io::resize(hr, pw, ph, io::Filter::Bicubic);
    put_image(lr, out.lr, b);
    put_image(hr, out.hr, b);
    if (cfg.base_input) put_image(io::resize(lr, pw * s, ph * s, io::Filter::Bicubic), out.base, b);
  }
  return out;
}

DenoiseBatch make_denoise_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment, double sigma, double sigma_max) {
  DenoiseBatch out;
  out.clean = Tensor({cfg.batch, cfg.channels, cfg.height, cfg.width});
  out.noisy = Tensor({cfg.batch, cfg.channels, cfg.height, cfg.width});
  const size_t per = static_cast<size_t>(cfg.channels) * static_cast<size_t>(cfg.height) * static_cast<size_t>(cfg.width);
  for (int b = 0; b < cfg.batch; ++b) {
    size_t idx;
    const io::Image& im = pick(ds, pool, rng, cfg, &idx);
    int ox, oy;
    io::Image p = random_crop(im, cfg.width, cfg.height, rng, &ox, &oy);
    bool flip; int turns;
    pick_transform(rng, augment, cfg.height == cfg.width, &flip, &turns);
    if (flip || turns) p = transform_image(p, flip, turns);
    put_image(p, out.clean, b);
    const double sg = (sigma_max > sigma ? sigma + (sigma_max - sigma) * rng.uniform() : sigma) / 255.0;
    for (size_t i = 0; i < per; ++i) out.noisy[static_cast<size_t>(b) * per + i] = out.clean[static_cast<size_t>(b) * per + i] + static_cast<float>(sg * rng.normal());
  }
  return out;
}

SegBatch make_seg_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment) {
  need(ds.has_masks, "segmentation needs masks");
  const int H = cfg.height, W = cfg.width, K = cfg.classes, L = cfg.mask_classes();
  SegBatch out;
  out.image = Tensor({cfg.batch, cfg.channels, H, W});
  const bool ce = cfg.loss == nn::ImgLoss::CrossEntropy;
  // CE: the class id, 255 = void. BCE: one-hot over the K channels (K == 1: the foreground indicator, id 1 -> 1, id 0 -> 0), and -1
  // in every channel of a void pixel, which the loss ignores (nn/imgnets.cpp). Void = 255 and every id >= L (the mask ids of the net).
  out.target = ce ? Tensor({static_cast<int64_t>(cfg.batch) * H * W}, 255.0f) : Tensor({cfg.batch, K, H, W}, -1.0f);
  for (int b = 0; b < cfg.batch; ++b) {
    size_t idx;
    const io::Image& im = pick(ds, pool, rng, cfg, &idx);
    int ox, oy;
    io::Image p = random_crop(im, W, H, rng, &ox, &oy);
    std::vector<uint8_t> m(static_cast<size_t>(W) * static_cast<size_t>(H));
    for (int y = 0; y < H; ++y) std::copy_n(ds.masks[idx].begin() + static_cast<std::ptrdiff_t>((static_cast<size_t>(oy + y) * static_cast<size_t>(im.width)) + static_cast<size_t>(ox)), W, m.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(y) * static_cast<size_t>(W)));
    bool flip; int turns;
    pick_transform(rng, augment, H == W, &flip, &turns);
    if (flip || turns) { p = transform_image(p, flip, turns); m = transform_plane(m, W, H, flip, turns); }
    put_image(p, out.image, b);
    for (size_t i = 0; i < m.size(); ++i) {
      const int v = m[i];
      if (ce) {
        out.target[static_cast<size_t>(b) * m.size() + i] = v < K ? static_cast<float>(v) : 255.0f;
      } else if (v < L) {
        for (int k = 0; k < K; ++k) out.target[(static_cast<size_t>(b) * static_cast<size_t>(K) + static_cast<size_t>(k)) * m.size() + i] = (K == 1 ? v == 1 : v == k) ? 1.0f : 0.0f;
      }
    }
  }
  return out;
}

// ---- metrics -------------------------------------------------------------------------------------------------------------------------------

double psnr_chw(const float* a, const float* b, int C, int H, int W, int shave) {
  need(shave >= 0 && 2 * shave < H && 2 * shave < W, "PSNR: the shaved border leaves nothing");
  double se = 0;
  size_t n = 0;
  for (int c = 0; c < C; ++c) {
    for (int y = shave; y < H - shave; ++y) {
      for (int x = shave; x < W - shave; ++x) {
        const size_t i = (static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(y)) * static_cast<size_t>(W) + static_cast<size_t>(x);
        const double d = static_cast<double>(a[i]) - b[i];
        se += d * d;
        ++n;
      }
    }
  }
  const double mse = se / static_cast<double>(n);
  return mse < 1e-10 ? 100.0 : 10.0 * std::log10(1.0 / mse);
}

double SegConfusion::pixel_accuracy() const {
  uint64_t ok = 0, all = 0;
  for (int t = 0; t < classes; ++t) for (int p = 0; p < classes; ++p) { const uint64_t v = m[static_cast<size_t>(t) * static_cast<size_t>(classes) + static_cast<size_t>(p)]; all += v; if (t == p) ok += v; }
  return all ? static_cast<double>(ok) / static_cast<double>(all) : 0.0;
}

std::vector<double> SegConfusion::iou() const {
  std::vector<double> r(static_cast<size_t>(classes), std::nan(""));
  for (int c = 0; c < classes; ++c) {
    uint64_t tp = m[static_cast<size_t>(c) * static_cast<size_t>(classes) + static_cast<size_t>(c)], row = 0, col = 0;
    for (int k = 0; k < classes; ++k) { row += m[static_cast<size_t>(c) * static_cast<size_t>(classes) + static_cast<size_t>(k)]; col += m[static_cast<size_t>(k) * static_cast<size_t>(classes) + static_cast<size_t>(c)]; }
    const uint64_t uni = row + col - tp;
    if (uni > 0) r[static_cast<size_t>(c)] = static_cast<double>(tp) / static_cast<double>(uni);
  }
  return r;
}

double SegConfusion::miou() const {
  double s = 0;
  int n = 0;
  for (double v : iou()) if (!std::isnan(v)) { s += v; ++n; }
  return n ? s / n : 0.0;
}

}  // namespace aic::engine
