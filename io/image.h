#pragma once
// Image input pipeline, part 1: PNG / BMP / PNM decoding (no third-party code, own inflate) and the preprocessing that
// turns a phone photo or screenshot into the float tensor a conv net or a ViT / CLIP model expects.
// JPEG is only *detected* here (detect_format); its decoder is io/jpeg.h, and io/image_decode.h is the single
// decode_image() entry point for all four formats.
//
// Pixels are interleaved 8-bit HWC. channels is 1 (gray), 3 (RGB) or 4 (RGBA); 16-bit sources keep their high byte
// (that is what Pillow does for 16-bit RGB, and what makes sense for 16-bit gray, where Pillow's convert("L") would
// clip everything above 255 to 255).
//
// Ground truth is Pillow: decoded pixels equal np.array(Image.open(...)) exactly, resize() is bit-exact with
// Image.resize(..., resample=...) for 8-bit L / RGB / RGBA, and the presets reproduce the torchvision pipelines.
//
// Everything that parses a file treats it as untrusted: every length is checked before use, the pixel count is capped
// by DecodeOptions::max_pixels *before* anything is allocated, inflate output is capped by the size the header
// promises (zip bombs), and bad input throws std::runtime_error.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"

namespace aic::io {

struct Image {
  int width = 0, height = 0, channels = 0;  // channels: 1, 3 or 4
  std::vector<uint8_t> pixels;              // height * width * channels bytes, row-major, interleaved

  size_t stride() const { return static_cast<size_t>(width) * static_cast<size_t>(channels); }
  bool empty() const { return pixels.empty(); }
  const uint8_t* row(int y) const { return pixels.data() + static_cast<size_t>(y) * stride(); }
  uint8_t* row(int y) { return pixels.data() + static_cast<size_t>(y) * stride(); }
};

struct DecodeOptions {
  // width * height above this is rejected before any pixel buffer exists (default 64 Mpx = 8192 x 8192).
  uint64_t max_pixels = 1ull << 26;
};

enum class Format { Png, Bmp, Pnm, Jpeg, Unknown };
Format detect_format(const uint8_t* data, size_t size);  // magic bytes only, never throws
inline Format detect_format(const std::vector<uint8_t>& d) { return detect_format(d.data(), d.size()); }
const char* format_name(Format f);  // "png" | "bmp" | "pnm" | "jpeg" | "unknown"

// PNG: every colour type and bit depth (1/2/4/8/16), palette, tRNS, Adam7, all five filters.
// Output channels: gray -> 1; gray+alpha, RGBA, and gray / RGB / palette with tRNS -> 4; RGB and palette -> 3.
// Sub-byte gray is scaled to the full range (0..3 -> 0,85,170,255). 16-bit samples keep the high byte; a 16-bit tRNS
// key is compared at full 16-bit precision (Pillow compares it against the 8-bit value and never matches).
// A critical chunk with a bad CRC, a bad zlib header / Adler-32, an unknown filter type, truncation: all throw.
Image decode_png(const uint8_t* data, size_t size, const DecodeOptions& opt = DecodeOptions());
// BMP: 1/4/8 bit palette, 16/24/32 bit, BI_RGB / RLE8 / RLE4 / BITFIELDS, bottom-up and top-down, OS/2 12-byte header.
// Output: palette and 24-bit -> 3 channels; 16/32 bit with an alpha bit mask -> 4; 32-bit BI_RGB ignores the 4th byte
// (it is "unused" in that format). Channels with n-bit masks are scaled as v*255/(2^n-1) like Pillow.
// Pixels an RLE stream skips take palette entry 0 (as Pillow does).
Image decode_bmp(const uint8_t* data, size_t size, const DecodeOptions& opt = DecodeOptions());
// PNM: P1..P6 (ascii and binary), comments, maxval 1..65535 scaled as round(v / maxval * 255) (Pillow's formula,
// round-half-even). P1/P2/P4/P5 -> 1 channel, P3/P6 -> 3.
Image decode_pnm(const uint8_t* data, size_t size, const DecodeOptions& opt = DecodeOptions());
inline Image decode_png(const std::vector<uint8_t>& d, const DecodeOptions& o = DecodeOptions()) { return decode_png(d.data(), d.size(), o); }
inline Image decode_bmp(const std::vector<uint8_t>& d, const DecodeOptions& o = DecodeOptions()) { return decode_bmp(d.data(), d.size(), o); }
inline Image decode_pnm(const std::vector<uint8_t>& d, const DecodeOptions& o = DecodeOptions()) { return decode_pnm(d.data(), d.size(), o); }

// zlib stream (RFC 1950 + 1951: stored, fixed and dynamic Huffman blocks, Adler-32 checked). Throws when the output
// would exceed max_out bytes, so a few hundred bytes cannot expand to gigabytes. Exposed for tests and other readers.
std::vector<uint8_t> zlib_decompress(const uint8_t* data, size_t size, size_t max_out);

struct PngEncodeOptions {
  enum class Deflate { Stored, Fixed } deflate = Deflate::Fixed;  // Fixed = LZ77 matches + the fixed Huffman code
  int filter = -1;                                                // 0 None, 1 Sub, 2 Up, 3 Average, 4 Paeth, -1 per row, adaptive
  size_t idat_chunk = 1 << 16;                                    // payload bytes per IDAT chunk
};
std::vector<uint8_t> encode_png(const Image& img, const PngEncodeOptions& opt = PngEncodeOptions());
std::vector<uint8_t> encode_ppm(const Image& img);  // P5 for 1 channel, P6 otherwise (alpha is dropped): for previews

// ---- preprocessing -------------------------------------------------------------------------------------------------

// EXIF orientation 1..8 (the value in the file): returns the upright image. Throws for other values.
Image apply_orientation(const Image& img, int exif_orientation);
// Gray -> RGB by replication; RGBA -> RGB composited over `background` like Pillow's paste(mask=alpha); RGB unchanged.
Image to_rgb(const Image& img, std::array<uint8_t, 3> background = {255, 255, 255});

enum class Filter { Nearest, Box, Bilinear, Hamming, Bicubic, Lanczos };  // Pillow's NEAREST..LANCZOS
// Pillow's algorithm: separable convolution whose support grows with the downscale factor, coefficients in 22-bit
// fixed point, horizontal pass first with an 8-bit intermediate. RGBA (not Nearest) is premultiplied like Pillow's
// RGBa mode. Bit-exact with Image.resize((w, h), resample=...).
Image resize(const Image& img, int new_w, int new_h, Filter filter);
// The rectangle [x0, x0 + w) x [y0, y0 + h) of resize(img, new_w, new_h, filter), computed without the rest: bit-exact with cutting
// it out of the full result, but only the window's rows and columns are ever filtered or stored. A 1 x 2500 photo resized to
// 224 x 560000 and cut to 224 x 224 (CLIP's resize + centre crop) needs 224 x 224 pixels of memory, not 125 million.
Image resize_window(const Image& img, int new_w, int new_h, Filter filter, int x0, int y0, int w, int h);
// torchvision Resize(size): shorter side -> size, the longer one int(size * long / short).
Image resize_shorter_side(const Image& img, int size, Filter filter);
Image crop(const Image& img, int x, int y, int w, int h);  // the rectangle must lie inside the image
// torchvision CenterCrop: offset = round-half-even((dim - crop) / 2); a crop larger than the image is first padded
// with `fill` (left (d)//2, right (d+1)//2) like torchvision does.
Image center_crop(const Image& img, int crop_w, int crop_h, uint8_t fill = 0);
inline Image center_crop(const Image& img, int size, uint8_t fill = 0) { return center_crop(img, size, size, fill); }
// Adds borders (fill gives one value per channel; gray uses fill[0]). Negative amounts throw.
Image pad(const Image& img, int left, int top, int right, int bottom, std::array<uint8_t, 4> fill = {0, 0, 0, 255});

// A square canvas with the image (optionally resized) centred on it; keeps what is needed to map boxes back.
struct Letterbox {
  Image image;              // size x size
  double scale = 1.0;       // content pixels per source pixel
  int offset_x = 0, offset_y = 0;  // top-left of the content inside the canvas
  int content_w = 0, content_h = 0;
  // Canvas coordinates -> source coordinates (a detector's box corner back on the original photo).
  double to_source_x(double x) const { return (x - offset_x) / scale; }
  double to_source_y(double y) const { return (y - offset_y) / scale; }
};
// Longer side -> size (aspect ratio kept, never exceeds size), the rest filled with `fill` (YOLO style, default grey 114).
Letterbox letterbox(const Image& img, int size, Filter filter = Filter::Bilinear, std::array<uint8_t, 4> fill = {114, 114, 114, 255});
// No resize: pads the shorter side up to a square (scale 1).
Letterbox pad_to_square(const Image& img, std::array<uint8_t, 4> fill = {0, 0, 0, 255});

enum class Layout { CHW, HWC };
// float32 ((x/255 - mean) / std), computed in float32 in that order like torchvision's ToTensor + Normalize, so the
// result equals the PyTorch tensor bit for bit. 1 or 3 channels (RGBA must go through to_rgb first); a gray image
// uses mean[0] / std[0]. Shape {C, H, W} or {H, W, C}.
Tensor to_tensor(const Image& img, std::array<float, 3> mean, std::array<float, 3> std, Layout layout = Layout::CHW);

// Presets: RGB conversion (white background), the geometry below, then to_tensor. `size` is the crop / output side.
//   imagenet  resize shorter side to int(size / 0.875) (256 for 224) bilinear, center crop size, ImageNet mean / std
//   clip      resize shorter side to size bicubic, center crop size, CLIP mean / std
//   half      squash to size x size bilinear (ViT, SigLIP style: no crop), mean 0.5 std 0.5  -> [-1, 1]
//   raw01     squash to size x size bilinear, just x / 255                                   -> [0, 1]
enum class Preset { ImageNet, Clip, Half, Raw01 };
bool parse_preset(const std::string& name, Preset* out);  // "imagenet" | "clip" | "half" | "raw01"
Tensor preprocess(const Image& img, Preset preset, int size = 224, Layout layout = Layout::CHW);
inline Tensor preprocess_imagenet(const Image& img, int size = 224) { return preprocess(img, Preset::ImageNet, size); }
inline Tensor preprocess_clip(const Image& img, int size = 224) { return preprocess(img, Preset::Clip, size); }
inline Tensor preprocess_half(const Image& img, int size = 224) { return preprocess(img, Preset::Half, size); }
inline Tensor preprocess_raw01(const Image& img, int size = 224) { return preprocess(img, Preset::Raw01, size); }

}  // namespace aic::io
