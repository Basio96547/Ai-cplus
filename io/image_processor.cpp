#include "io/image_processor.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "io/json.h"

namespace aic::io {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("preprocessor_config: " + m); }

constexpr int kMaxSide = 8192;         // any model input is far smaller; keeps a hostile config from asking for gigabytes
constexpr int64_t kMaxPixels = 1ll << 26;  // same cap as the decoders

int size_value(const Json& v, const char* what) {
  if (v.type != Json::Type::Num || !(v.n >= 1 && v.n <= kMaxSide) || v.n != std::floor(v.n)) fail(std::string(what) + " must be an integer in [1, " + std::to_string(kMaxSide) + "]");
  return static_cast<int>(v.n);
}

bool bool_value(const Json& v, const char* what) {
  if (v.type != Json::Type::Bool) fail(std::string(what) + " must be true or false");
  return v.b;
}

// PILImageResampling: NEAREST 0, LANCZOS 1, BILINEAR 2, BICUBIC 3, BOX 4, HAMMING 5.
Filter resample_value(const Json& v) {
  if (v.type == Json::Type::Num && v.n == std::floor(v.n) && v.n >= 0 && v.n <= 5) {
    static const Filter by_code[] = {Filter::Nearest, Filter::Lanczos, Filter::Bilinear, Filter::Bicubic, Filter::Box, Filter::Hamming};
    return by_code[static_cast<int>(v.n)];
  }
  if (v.type == Json::Type::Str) {
    static const std::pair<const char*, Filter> names[] = {{"nearest", Filter::Nearest}, {"lanczos", Filter::Lanczos}, {"bilinear", Filter::Bilinear},
                                                          {"bicubic", Filter::Bicubic}, {"box", Filter::Box}, {"hamming", Filter::Hamming}};
    for (const auto& [n, f] : names) if (v.s == n) return f;
  }
  fail("resample must be 0..5 (PIL: nearest, lanczos, bilinear, bicubic, box, hamming)");
}

std::array<float, 3> triple(const Json& v, const char* what) {
  std::array<float, 3> out{};
  if (v.type == Json::Type::Num) {
    out.fill(static_cast<float>(v.n));
  } else if (v.type == Json::Type::Arr && v.a.size() == 3) {
    for (size_t i = 0; i < 3; ++i) {
      if (v.a[i].type != Json::Type::Num) fail(std::string(what) + " must hold numbers");
      out[i] = static_cast<float>(v.a[i].n);
    }
  } else {
    fail(std::string(what) + " must be a number or three numbers");
  }
  for (float x : out) if (!std::isfinite(x)) fail(std::string(what) + " must be finite");
  return out;
}

void read_size(const Json& v, ProcessorFamily family, ImageProcessorConfig& c) {
  c.resize_shortest = c.resize_height = c.resize_width = 0;
  if (v.type == Json::Type::Num) {
    const int n = size_value(v, "size");
    if (family == ProcessorFamily::Clip) c.resize_shortest = n;
    else c.resize_height = c.resize_width = n;
    return;
  }
  if (v.type != Json::Type::Obj) fail("size must be a number or an object");
  const Json* se = v.get("shortest_edge");
  const Json* le = v.get("longest_edge");
  const Json* h = v.get("height");
  const Json* w = v.get("width");
  if (le) fail("size.longest_edge is not supported");
  if (se) {
    c.resize_shortest = size_value(*se, "size.shortest_edge");
  } else if (h && w) {
    c.resize_height = size_value(*h, "size.height");
    c.resize_width = size_value(*w, "size.width");
  } else {
    fail("size needs shortest_edge, or height and width");
  }
}

void read_crop(const Json& v, ImageProcessorConfig& c) {
  if (v.type == Json::Type::Num) {
    c.crop_height = c.crop_width = size_value(v, "crop_size");
    return;
  }
  if (v.type != Json::Type::Obj) fail("crop_size must be a number or an object");
  const Json* h = v.get("height");
  const Json* w = v.get("width");
  if (!h || !w) fail("crop_size needs height and width");
  c.crop_height = size_value(*h, "crop_size.height");
  c.crop_width = size_value(*w, "crop_size.width");
}

// SHIFTFORDIV255 of Pillow's AlphaComposite.c.
inline uint32_t div255_shift(uint32_t a) { return ((a >> 8) + a) >> 8; }

// One channel of PIL.Image.alpha_composite(opaque white, src): Pillow's integer arithmetic with 7 extra bits of precision.
inline uint8_t over_white(uint8_t fg, uint8_t alpha) {
  constexpr uint32_t kBits = 7;
  if (alpha == 0) return 255;
  const uint32_t a = alpha;
  const uint32_t blend = 255u * (255u - a);
  const uint32_t out_a255 = a * 255u + blend;
  const uint32_t coef1 = a * 255u * 255u * (1u << kBits) / out_a255;
  const uint32_t coef2 = 255u * (1u << kBits) - coef1;
  const uint32_t t = fg * coef1 + 255u * coef2;
  return static_cast<uint8_t>(div255_shift(t + (0x80u << kBits)) >> kBits);
}

}  // namespace

ImageProcessorConfig default_image_processor(ProcessorFamily family, int image_size) {
  if (image_size < 1 || image_size > kMaxSide) throw std::invalid_argument("default_image_processor: image_size out of range");
  ImageProcessorConfig c;
  if (family == ProcessorFamily::Clip) {
    c.resize_shortest = image_size;
    c.crop_height = c.crop_width = image_size;
  } else {
    c.resample = Filter::Bilinear;
    c.resize_height = c.resize_width = image_size;
    c.do_center_crop = false;
    c.mean = {0.5f, 0.5f, 0.5f};
    c.std = {0.5f, 0.5f, 0.5f};
  }
  return c;
}

ImageProcessorConfig parse_image_processor_config(const std::string& text, ProcessorFamily family, int image_size) {
  ImageProcessorConfig c = default_image_processor(family, image_size);
  const Json j = parse_json(text);
  if (j.type != Json::Type::Obj) fail("must be a JSON object");
  if (const Json* v = j.get("do_convert_rgb")) if (v->type != Json::Type::Null) c.do_convert_rgb = bool_value(*v, "do_convert_rgb");
  if (const Json* v = j.get("do_resize")) if (v->type != Json::Type::Null) c.do_resize = bool_value(*v, "do_resize");
  if (const Json* v = j.get("size")) if (v->type != Json::Type::Null) read_size(*v, family, c);
  if (const Json* v = j.get("resample")) if (v->type != Json::Type::Null) c.resample = resample_value(*v);
  if (const Json* v = j.get("do_center_crop")) if (v->type != Json::Type::Null) c.do_center_crop = bool_value(*v, "do_center_crop");
  if (const Json* v = j.get("crop_size")) if (v->type != Json::Type::Null) read_crop(*v, c);
  if (const Json* v = j.get("do_rescale")) if (v->type != Json::Type::Null) c.do_rescale = bool_value(*v, "do_rescale");
  if (const Json* v = j.get("rescale_factor")) {
    if (v->type != Json::Type::Null) {
      if (v->type != Json::Type::Num || !std::isfinite(v->n) || !(v->n > 0)) fail("rescale_factor must be a positive number");
      c.rescale_factor = v->n;
    }
  }
  if (const Json* v = j.get("do_normalize")) if (v->type != Json::Type::Null) c.do_normalize = bool_value(*v, "do_normalize");
  if (const Json* v = j.get("image_mean")) if (v->type != Json::Type::Null) c.mean = triple(*v, "image_mean");
  if (const Json* v = j.get("image_std")) if (v->type != Json::Type::Null) c.std = triple(*v, "image_std");
  if (const Json* v = j.get("do_pad")) if (v->type != Json::Type::Null && bool_value(*v, "do_pad")) fail("do_pad is not supported");
  for (float s : c.std) if (s == 0.0f) fail("image_std must not contain 0");
  if (c.do_resize && !c.resize_shortest && !(c.resize_height && c.resize_width)) fail("do_resize is on but size is not set");
  return c;
}

ImageProcessorConfig read_image_processor_config(const std::string& dir, ProcessorFamily family, int image_size, bool* found) {
  const std::string path = dir + "/preprocessor_config.json";
  std::ifstream probe(path, std::ios::binary);
  if (found) *found = probe.good();
  if (!probe.good()) return default_image_processor(family, image_size);
  probe.close();
  return parse_image_processor_config(read_file(path), family, image_size);
}

std::pair<int, int> processor_resized_size(int width, int height, const ImageProcessorConfig& c) {
  if (width < 1 || height < 1) throw std::invalid_argument("processor_resized_size: empty image");
  if (c.resize_shortest > 0) {
    const int64_t shortest = std::min(width, height), longest = std::max(width, height);
    const int64_t new_long = static_cast<int64_t>(static_cast<double>(static_cast<int64_t>(c.resize_shortest) * longest) / static_cast<double>(shortest));  // int(size * long / short)
    const int64_t nw = width <= height ? c.resize_shortest : new_long, nh = width <= height ? new_long : c.resize_shortest;
    // How many pixels that is does not matter here: with a centre crop only the crop's pixels are ever computed (resize_window).
    if (nw < 1 || nh < 1 || nw > 0x7fffffff || nh > 0x7fffffff)
      throw std::runtime_error("image: an extreme aspect ratio makes the resized image " + std::to_string(nw) + " x " + std::to_string(nh) + " pixels, more than 2147483647 on a side");
    return {static_cast<int>(nw), static_cast<int>(nh)};
  }
  return {c.resize_width, c.resize_height};
}

std::string describe_image_processor(const ImageProcessorConfig& c) {
  char b[512];
  std::snprintf(b, sizeof b, "rgb%d,resize%d:%d:%dx%d:f%d,crop%d:%dx%d,rescale%d:%.17g,norm%d:%.9g/%.9g/%.9g:%.9g/%.9g/%.9g", c.do_convert_rgb, c.do_resize, c.resize_shortest, c.resize_height,
                c.resize_width, static_cast<int>(c.resample), c.do_center_crop, c.crop_height, c.crop_width, c.do_rescale, c.rescale_factor, c.do_normalize, static_cast<double>(c.mean[0]),
                static_cast<double>(c.mean[1]), static_cast<double>(c.mean[2]), static_cast<double>(c.std[0]), static_cast<double>(c.std[1]), static_cast<double>(c.std[2]));
  return b;
}

std::pair<int, int> processor_output_size(int width, int height, const ImageProcessorConfig& c) {
  std::pair<int, int> wh = c.do_resize ? processor_resized_size(width, height, c) : std::pair<int, int>{width, height};
  if (c.do_center_crop) return {c.crop_height, c.crop_width};
  return {wh.second, wh.first};
}

Image convert_to_rgb_like_pillow(const Image& img) {
  if (img.width < 1 || img.height < 1 || (img.channels != 1 && img.channels != 3 && img.channels != 4) ||
      img.pixels.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * static_cast<size_t>(img.channels))
    throw std::invalid_argument("convert_to_rgb: invalid image");
  if (img.channels == 3) return img;
  Image out;
  out.width = img.width;
  out.height = img.height;
  out.channels = 3;
  const size_t n = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  out.pixels.resize(n * 3);
  const uint8_t* s = img.pixels.data();
  uint8_t* d = out.pixels.data();
  if (img.channels == 1) {
    for (size_t i = 0; i < n; ++i) d[3 * i] = d[3 * i + 1] = d[3 * i + 2] = s[i];
  } else {
    for (size_t i = 0; i < n; ++i)
      for (int k = 0; k < 3; ++k) d[3 * i + static_cast<size_t>(k)] = over_white(s[4 * i + static_cast<size_t>(k)], s[4 * i + 3]);
  }
  return out;
}

namespace {

// HF's center_crop on a W x H image: the crop rectangle [l, r) x [t, b) of a canvas that is the image with zero borders
// (left_pad, top_pad) when the image is smaller than the crop (the extra pixel of an odd difference goes to the bottom / right).
struct CropGeometry {
  int64_t left_pad = 0, top_pad = 0, canvas_w = 0, canvas_h = 0, l = 0, r = 0, t = 0, b = 0;
};

CropGeometry crop_geometry(int64_t W, int64_t H, int64_t cw, int64_t ch) {
  auto floor_half = [](int64_t d) { return d >= 0 ? d / 2 : -((-d + 1) / 2); };  // Python's d // 2
  CropGeometry g;
  int64_t top = floor_half(H - ch), left = floor_half(W - cw);
  g.canvas_h = std::max(ch, H);
  g.canvas_w = std::max(cw, W);
  g.top_pad = (g.canvas_h - H + 1) / 2;  // 0 when the image is not smaller than the crop
  g.left_pad = (g.canvas_w - W + 1) / 2;
  top += g.top_pad; left += g.left_pad;
  g.t = std::max<int64_t>(0, top); g.b = std::min(g.canvas_h, top + ch);
  g.l = std::max<int64_t>(0, left); g.r = std::min(g.canvas_w, left + cw);
  return g;
}

}  // namespace

Image hf_center_crop(const Image& img, int ch, int cw) {
  if (img.width < 1 || img.height < 1 || ch < 1 || cw < 1 || ch > kMaxSide || cw > kMaxSide) throw std::invalid_argument("hf_center_crop: invalid size");
  const CropGeometry g = crop_geometry(img.width, img.height, cw, ch);
  if (g.canvas_w == img.width && g.canvas_h == img.height) return crop(img, static_cast<int>(g.l), static_cast<int>(g.t), static_cast<int>(g.r - g.l), static_cast<int>(g.b - g.t));
  // Too small: pad with zeros and crop again.
  Image canvas;
  canvas.width = static_cast<int>(g.canvas_w);
  canvas.height = static_cast<int>(g.canvas_h);
  canvas.channels = img.channels;
  canvas.pixels.assign(static_cast<size_t>(g.canvas_w) * static_cast<size_t>(g.canvas_h) * static_cast<size_t>(img.channels), 0);
  for (int64_t y = 0; y < img.height; ++y)
    std::memcpy(canvas.row(static_cast<int>(y + g.top_pad)) + static_cast<size_t>(g.left_pad) * static_cast<size_t>(img.channels), img.row(static_cast<int>(y)), img.stride());
  return crop(canvas, static_cast<int>(g.l), static_cast<int>(g.t), static_cast<int>(g.r - g.l), static_cast<int>(g.b - g.t));
}

namespace {

// hf_center_crop(resize(img, nw, nh)) without building the resized image: only the pixels the crop keeps are filtered, so the
// memory is the crop, however thin the photo is (a 1 x 2500 banner resizes to 224 x 560000 for CLIP).
Image resize_then_center_crop(const Image& img, int nw, int nh, const ImageProcessorConfig& c) {
  if (c.crop_height < 1 || c.crop_width < 1 || c.crop_height > kMaxSide || c.crop_width > kMaxSide) throw std::invalid_argument("hf_center_crop: invalid size");
  const CropGeometry g = crop_geometry(nw, nh, c.crop_width, c.crop_height);
  // the part of the resized image inside the crop rectangle, in resized-image coordinates
  const int64_t x0 = std::max(g.l, g.left_pad) - g.left_pad, x1 = std::min(g.r, g.left_pad + nw) - g.left_pad;
  const int64_t y0 = std::max(g.t, g.top_pad) - g.top_pad, y1 = std::min(g.b, g.top_pad + nh) - g.top_pad;
  if (x1 <= x0 || y1 <= y0) throw std::logic_error("image processor: the crop window misses the image");
  Image win = resize_window(img, nw, nh, c.resample, static_cast<int>(x0), static_cast<int>(y0), static_cast<int>(x1 - x0), static_cast<int>(y1 - y0));
  if (win.width == g.r - g.l && win.height == g.b - g.t) return win;
  Image out;  // the window sits inside zero borders
  out.width = static_cast<int>(g.r - g.l);
  out.height = static_cast<int>(g.b - g.t);
  out.channels = win.channels;
  out.pixels.assign(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * static_cast<size_t>(out.channels), 0);
  const int64_t at_x = x0 + g.left_pad - g.l, at_y = y0 + g.top_pad - g.t;
  for (int y = 0; y < win.height; ++y)
    std::memcpy(out.row(static_cast<int>(y + at_y)) + static_cast<size_t>(at_x) * static_cast<size_t>(out.channels), win.row(y), win.stride());
  return out;
}

}  // namespace

Tensor process_image(const Image& input, const ImageProcessorConfig& c) {
  Image img = c.do_convert_rgb || input.channels != 3 ? convert_to_rgb_like_pillow(input) : input;
  if (c.do_resize) {
    const auto [nw, nh] = processor_resized_size(img.width, img.height, c);
    if (c.do_center_crop) {
      img = resize_then_center_crop(img, nw, nh, c);
    } else {
      // the whole resized image is the result here: it has to fit (a model that takes it has a far smaller input)
      if (static_cast<int64_t>(nw) * nh > kMaxPixels) throw std::runtime_error("image: an extreme aspect ratio makes the resized image larger than " + std::to_string(kMaxPixels) + " pixels");
      if (nw != img.width || nh != img.height) img = resize(img, nw, nh, c.resample);
    }
  } else if (c.do_center_crop) {
    img = hf_center_crop(img, c.crop_height, c.crop_width);
  }
  Tensor out({3, img.height, img.width});
  const size_t plane = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  for (int y = 0; y < img.height; ++y) {
    const uint8_t* row = img.row(y);
    for (int x = 0; x < img.width; ++x) {
      const size_t at = static_cast<size_t>(y) * static_cast<size_t>(img.width) + static_cast<size_t>(x);
      for (size_t k = 0; k < 3; ++k) {
        const uint8_t px = row[static_cast<size_t>(x) * 3 + k];
        // transformers: float64 multiply by rescale_factor, then float32; normalise in float32.
        float v = c.do_rescale ? static_cast<float>(static_cast<double>(px) * c.rescale_factor) : static_cast<float>(px);
        if (c.do_normalize) v = (v - c.mean[k]) / c.std[k];
        out[k * plane + at] = v;
      }
    }
  }
  return out;
}

}  // namespace aic::io
