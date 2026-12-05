#pragma once
// Synthetic photos and model folders for the image classifier tests (CPU test_mobilenetv3 and OpenCL test_mobilenetv3_gpu).
// Three classes of coloured shapes on a noisy, tinted background: a red disc, a green square, a blue triangle, random position, size,
// shade and photo size, so the classes differ in both colour and shape and a model has to ignore the position.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "io/image.h"
#include "io/json.h"
#include "nn/mobilenetv3.h"

namespace imgcls_synth {

namespace fs = std::filesystem;

struct Prng {
  uint64_t s;
  explicit Prng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { for (int i = 0; i < 3; ++i) next(); }
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  double uni() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }  // [0, 1)
  int range(int lo, int hi) { return lo + static_cast<int>(uni() * (hi - lo + 1)); }     // inclusive
};

inline const char* class_name(int c) { return c == 0 ? "disc" : c == 1 ? "square" : "triangle"; }

// One photo of class `cls` (0 disc / 1 square / 2 triangle), w x h RGB.
inline aic::io::Image make_image(int cls, uint64_t seed, int w, int h) {
  Prng r(seed * 7919 + static_cast<uint64_t>(cls) * 104729 + 17);
  aic::io::Image im;
  im.width = w; im.height = h; im.channels = 3;
  im.pixels.assign(static_cast<size_t>(w) * h * 3, 0);
  const int tint = r.range(30, 90);
  const double sz = std::min(w, h) * (0.22 + 0.16 * r.uni());
  const double cx = sz + (w - 2 * sz) * r.uni(), cy = sz + (h - 2 * sz) * r.uni();
  const int base[3][3] = {{220, 40, 40}, {40, 200, 50}, {45, 60, 225}};
  int col[3];
  for (int k = 0; k < 3; ++k) col[k] = std::clamp(base[cls][k] + r.range(-25, 25), 0, 255);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      bool in = false;
      const double dx = x - cx, dy = y - cy;
      if (cls == 0) in = dx * dx + dy * dy <= sz * sz;
      else if (cls == 1) in = std::fabs(dx) <= sz && std::fabs(dy) <= sz;
      else in = dy >= -sz && dy <= sz && std::fabs(dx) <= (dy + sz) * 0.5;  // apex up, base down
      uint8_t* p = &im.pixels[(static_cast<size_t>(y) * w + x) * 3];
      for (int k = 0; k < 3; ++k) {
        const int bg = tint + (k == 0 ? 10 : 0) + (x * 20) / std::max(1, w) + r.range(-12, 12);  // gentle gradient + noise
        p[k] = static_cast<uint8_t>(std::clamp(in ? col[k] + r.range(-10, 10) : bg, 0, 255));
      }
    }
  return im;
}

// Writes `per_class` PNG photos per class under `dir` (varying sizes and aspect ratios) and a TSV "path<TAB>label" (dir/data.tsv).
// `extra` lines (e.g. committed JPEGs) are appended to the TSV. folders = true also lays the same files out as dir/folders/<class>/*.png.
inline std::string write_dataset(const std::string& dir, int per_class, uint64_t seed, const std::vector<std::string>& extra = {}, bool folders = false) {
  fs::create_directories(dir);
  std::ofstream tsv(dir + "/data.tsv");
  Prng r(seed);
  int n = 0;
  for (int i = 0; i < per_class; ++i)
    for (int c = 0; c < 3; ++c) {
      const int w = r.range(56, 96), h = r.range(56, 96);
      const aic::io::Image im = make_image(c, seed * 1000 + static_cast<uint64_t>(n), w, h);
      const std::string name = "p" + std::to_string(n++) + ".png";
      const auto bytes = aic::io::encode_png(im);
      std::ofstream(dir + "/" + name, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      tsv << name << "\t" << class_name(c) << "\n";
      if (folders) {
        fs::create_directories(dir + "/folders/" + class_name(c));
        std::ofstream(dir + "/folders/" + class_name(c) + "/" + name, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      }
    }
  for (const std::string& line : extra) tsv << line << "\n";
  return dir + "/data.tsv";
}

// A timm-style hub folder (config.json written the way timm's push_to_hub does it, plus the width fields the reduced models need;
// model.safetensors with timm tensor names) holding a RANDOM-INIT MobileNetV3 (timm's initialisation, deterministic for the seed).
// There is no hub access in the tests: random features of a few hundred dimensions still separate three coloured shapes.
inline std::string make_model_dir(const std::string& dir, const std::string& arch, double width, int features, int classes, int image, uint64_t seed) {
  fs::create_directories(dir);
  aic::nn::MobileNetV3Config cfg;
  cfg.arch = arch; cfg.channel_multiplier = width; cfg.head_features = features; cfg.num_classes = classes; cfg.image = image;
  const aic::nn::MobileNetV3Model m = aic::nn::build_mobilenetv3(cfg);
  std::map<int, aic::Tensor> w;
  aic::nn::init_mobilenetv3_random(m, [&](int id, const aic::Tensor& t) { w[id] = t; }, seed);
  aic::nn::save_mobilenetv3(dir + "/model.safetensors", m, [&](int id) { return w.at(id); }, true);
  std::ofstream f(dir + "/config.json");
  f << "{\"architecture\":\"mobilenetv3_" << arch << "_100\",\"num_classes\":" << classes << ",\"num_features\":" << features << ",\"channel_multiplier\":" << width
    << ",\"pretrained_cfg\":{\"input_size\":[3," << image << "," << image << "],\"interpolation\":\"bicubic\",\"crop_pct\":0.875,"
    << "\"mean\":[0.485,0.456,0.406],\"std\":[0.229,0.224,0.225]}}\n";
  return dir;
}

}  // namespace imgcls_synth
