#pragma once
// Segmentation masks are stored as PNGs whose pixel VALUE is the class id: palette PNGs (Pascal VOC, Cityscapes train ids,
// most annotation tools) or 8-bit / sub-byte grayscale PNGs. io::decode_png turns a palette into RGB and rescales sub-byte
// gray, which destroys the ids, so this reader returns the raw sample of every pixel.
//
// Supported: colour type 3 (palette) and 0 (grayscale), bit depth 1, 2, 4, 8 (grayscale also 16 when every value is <= 255),
// not interlaced. Everything else (RGB masks, interlaced files) throws a readable std::runtime_error. Untrusted input: every
// chunk length is checked against the file, critical chunks need a valid CRC, the pixel count is capped before anything is
// allocated and the inflated size is capped by what the header promises.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aic::io {

struct IndexedImage {
  int width = 0, height = 0;
  std::vector<uint8_t> index;          // height * width raw samples (palette index or gray value), row-major
  bool palette = false;                // colour type 3
  std::vector<uint8_t> palette_rgb;    // 3 bytes per palette entry (palette PNGs)
};

IndexedImage decode_png_indices(const uint8_t* data, size_t size, uint64_t max_pixels = 1ull << 26);
IndexedImage decode_png_indices_file(const std::string& path, uint64_t max_pixels = 1ull << 26);

// A class-id mask from any file: indexed / gray PNGs through decode_png_indices; other formats (BMP, PNM, JPEG, RGB PNG) are
// accepted only when they decode to one channel (the gray value is the id).
IndexedImage read_mask_file(const std::string& path, uint64_t max_pixels = 1ull << 26);

}  // namespace aic::io
