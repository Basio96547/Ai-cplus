#include "io/image_processor.h"

#include <algorithm>
#include <cmath>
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
    if (nw < 1 || nh < 1 || nw * nh > kMaxPixels) throw std::runtime_error("image: an extreme aspect ratio makes the resized image larger than " + std::to_string(kMaxPixels) + " pixels");
    return {static_cast<int>(nw), static_cast<int>(nh)};
  }
  return {c.resize_width, c.resize_height};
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

Image hf_center_crop(const Image& img, int ch, int cw) {
  if (img.width < 1 || img.height < 1 || ch < 1 || cw < 1 || ch > kMaxSide || cw > kMaxSide) throw std::invalid_argument("hf_center_crop: invalid size");
  auto floor_half = [](int64_t d) { return d >= 0 ? d / 2 : -((-d + 1) / 2); };  // Python's d // 2
  const int64_t H = img.height, W = img.width;
  int64_t top = floor_half(H - ch), left = floor_half(W - cw);
  int64_t bottom = top + ch, right = left + cw;
  if (top >= 0 && bottom <= H && left >= 0 && right <= W) return crop(img, static_cast<int>(left), static_cast<int>(top), cw, ch);
  // Too small: HF pads with zeros (the extra pixel of an odd difference goes to the bottom / right) and crops again.
  const int64_t nh = std::max<int64_t>(ch, H), nw = std::max<int64_t>(cw, W);
  const int64_t top_pad = (nh - H + 1) / 2, left_pad = (nw - W + 1) / 2;
  Image canvas;
  canvas.width = static_cast<int>(nw);
  canvas.height = static_cast<int>(nh);
  canvas.channels = img.channels;
  canvas.pixels.assign(static_cast<size_t>(nw) * static_cast<size_t>(nh) * static_cast<size_t>(img.channels), 0);
  for (int64_t y = 0; y < H; ++y)
    std::memcpy(canvas.row(static_cast<int>(y + top_pad)) + static_cast<size_t>(left_pad) * static_cast<size_t>(img.channels), img.row(static_cast<int>(y)), img.stride());
  top += top_pad; bottom += top_pad; left += left_pad; right += left_pad;
  const int64_t t = std::max<int64_t>(0, top), b = std::min(nh, bottom), l = std::max<int64_t>(0, left), r = std::min(nw, right);
  return crop(canvas, static_cast<int>(l), static_cast<int>(t), static_cast<int>(r - l), static_cast<int>(b - t));
}

Tensor process_image(const Image& input, const ImageProcessorConfig& c) {
  Image img = c.do_convert_rgb || input.channels != 3 ? convert_to_rgb_like_pillow(input) : input;
  if (c.do_resize) {
    const auto [nw, nh] = processor_resized_size(img.width, img.height, c);
    if (nw != img.width || nh != img.height) img = resize(img, nw, nh, c.resample);
  }
  if (c.do_center_crop) img = hf_center_crop(img, c.crop_height, c.crop_width);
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
