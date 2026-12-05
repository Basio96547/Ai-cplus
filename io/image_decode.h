#pragma once
// One entry point for every photo format the engine reads: PNG, BMP, PNM (io/image.h) and JPEG (io/jpeg.h).
// The format is recognised from the magic bytes, not from a file name.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "io/image.h"

namespace aic::io {

struct DecodeImageOptions {
  uint64_t max_pixels = 1ull << 26;  // width * height above this is refused before any pixel buffer exists (64 Mpx)
  bool apply_exif_orientation = true;  // JPEG photos from a phone are stored sideways: rotate / flip them upright
  int jpeg_scale_denom = 1;            // 1, 2, 4 or 8: decode a JPEG at 1/N size (a 12 MP photo for a 224 px model needs only 1/8 .. 1/4)
};

// Throws std::runtime_error for an unrecognised format, corrupt data or an image over the pixel limit.
// JPEG: gray -> 1 channel, everything else (YCbCr, CMYK) -> 3 channels, exactly as Pillow's convert("RGB") would give.
Image decode_image(const uint8_t* data, size_t size, const DecodeImageOptions& opt = DecodeImageOptions());
inline Image decode_image(const std::vector<uint8_t>& d, const DecodeImageOptions& o = DecodeImageOptions()) { return decode_image(d.data(), d.size(), o); }
Image decode_image_file(const std::string& path, const DecodeImageOptions& opt = DecodeImageOptions());

}  // namespace aic::io
