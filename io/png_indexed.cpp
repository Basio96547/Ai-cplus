#include "io/png_indexed.h"

#include <cstring>
#include <stdexcept>

#include "io/image.h"
#include "io/image_decode.h"
#include "io/json.h"  // read_file

namespace aic::io {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("mask PNG: " + m); }

uint32_t be32(const uint8_t* p) { return (uint32_t{p[0]} << 24) | (uint32_t{p[1]} << 16) | (uint32_t{p[2]} << 8) | p[3]; }

uint32_t crc32(const uint8_t* p, size_t n) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    ready = true;
  }
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
  return ~crc;
}

int paeth(int a, int b, int c) {
  const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

}  // namespace

IndexedImage decode_png_indices(const uint8_t* d, size_t n, uint64_t max_pixels) {
  static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (n < 8 || std::memcmp(d, sig, 8) != 0) fail("not a PNG file");
  size_t pos = 8;
  int w = 0, h = 0, depth = 0, ctype = -1, interlace = 0;
  bool have_ihdr = false, have_iend = false;
  std::vector<uint8_t> plte, idat;
  while (pos + 12 <= n && !have_iend) {
    const uint32_t len = be32(d + pos);
    if (len > 0x7fffffffu || pos + 12 + static_cast<size_t>(len) > n) fail("a chunk runs past the end of the file (truncated)");
    const uint8_t* type = d + pos + 4;
    const uint8_t* body = d + pos + 8;
    const bool critical = (type[0] & 0x20) == 0;
    if (critical && be32(body + len) != crc32(type, 4 + static_cast<size_t>(len))) fail("bad CRC in a critical chunk");
    const std::string t(reinterpret_cast<const char*>(type), 4);
    if (t == "IHDR") {
      if (len != 13 || have_ihdr) fail("bad IHDR");
      have_ihdr = true;
      const uint32_t uw = be32(body), uh = be32(body + 4);
      if (uw == 0 || uh == 0 || uw > 0x7fffffffu || uh > 0x7fffffffu) fail("bad image size");
      if (static_cast<uint64_t>(uw) * uh > max_pixels) fail("image has more than " + std::to_string(max_pixels) + " pixels");
      w = static_cast<int>(uw); h = static_cast<int>(uh);
      depth = body[8]; ctype = body[9]; interlace = body[12];
      if (body[10] != 0 || body[11] != 0) fail("unknown compression / filter method");
    } else if (t == "PLTE") {
      if (len % 3 != 0 || len > 768) fail("bad palette");
      plte.assign(body, body + len);
    } else if (t == "IDAT") {
      if (!have_ihdr) fail("IDAT before IHDR");
      if (idat.size() + len > (size_t{1} << 31)) fail("too much image data");
      idat.insert(idat.end(), body, body + len);
    } else if (t == "IEND") {
      have_iend = true;
    }
    pos += 12 + static_cast<size_t>(len);
  }
  if (!have_ihdr) fail("no IHDR chunk");
  if (!have_iend) fail("no IEND chunk (truncated file)");
  if (idat.empty()) fail("no image data");
  if (ctype != 0 && ctype != 3) fail("colour type " + std::to_string(ctype) + " is not a class-id mask: save the mask as a palette (indexed) or grayscale PNG where the value is the class id");
  if (interlace != 0) fail("interlaced PNG masks are not supported: re-save the mask without interlacing");
  const bool ok_depth = depth == 1 || depth == 2 || depth == 4 || depth == 8 || (ctype == 0 && depth == 16);
  if (!ok_depth) fail("unsupported bit depth " + std::to_string(depth));
  if (ctype == 3 && plte.empty()) fail("palette PNG without a PLTE chunk");

  const size_t bits = static_cast<size_t>(depth);
  const size_t stride = (static_cast<size_t>(w) * bits + 7) / 8;       // bytes per scanline without the filter byte
  const size_t bpp = std::max<size_t>(1, bits / 8);                    // filter distance in bytes
  const size_t raw_size = (stride + 1) * static_cast<size_t>(h);
  const std::vector<uint8_t> raw = zlib_decompress(idat.data(), idat.size(), raw_size);
  if (raw.size() != raw_size) fail("the image data is shorter than the header promises");

  IndexedImage img;
  img.width = w; img.height = h;
  img.palette = ctype == 3;
  img.palette_rgb = plte;
  img.index.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  std::vector<uint8_t> prev(stride, 0), cur(stride);
  for (int y = 0; y < h; ++y) {
    const uint8_t* line = raw.data() + static_cast<size_t>(y) * (stride + 1);
    const int filter = line[0];
    if (filter > 4) fail("unknown filter type " + std::to_string(filter));
    for (size_t i = 0; i < stride; ++i) {
      const int a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      int v = line[1 + i];
      switch (filter) {
        case 1: v += a; break;
        case 2: v += b; break;
        case 3: v += (a + b) / 2; break;
        case 4: v += paeth(a, b, c); break;
        default: break;
      }
      cur[i] = static_cast<uint8_t>(v);
    }
    uint8_t* out = img.index.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
    for (int x = 0; x < w; ++x) {
      uint32_t v;
      if (depth == 8) v = cur[static_cast<size_t>(x)];
      else if (depth == 16) {
        v = (uint32_t{cur[2 * static_cast<size_t>(x)]} << 8) | cur[2 * static_cast<size_t>(x) + 1];
        if (v > 255) fail("16-bit gray mask with a value above 255 (class ids must fit in a byte)");
      } else {
        const size_t bit = static_cast<size_t>(x) * bits;
        v = (cur[bit / 8] >> (8 - bits - (bit % 8))) & ((1u << bits) - 1u);
      }
      out[x] = static_cast<uint8_t>(v);
    }
    std::swap(prev, cur);
  }
  if (img.palette) {
    const size_t entries = plte.size() / 3;
    for (uint8_t v : img.index) if (v >= entries) fail("a pixel refers to palette entry " + std::to_string(v) + " but the palette has " + std::to_string(entries));
  }
  return img;
}

IndexedImage decode_png_indices_file(const std::string& path, uint64_t max_pixels) {
  const std::string bytes = read_file(path);
  return decode_png_indices(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), max_pixels);
}

IndexedImage read_mask_file(const std::string& path, uint64_t max_pixels) {
  const std::string bytes = read_file(path);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes.data());
  if (detect_format(p, bytes.size()) == Format::Png) {
    // gray / palette PNGs keep their raw samples; anything else (RGB) falls through to the generic decoder below
    try { return decode_png_indices(p, bytes.size(), max_pixels); }
    catch (const std::runtime_error& e) {
      if (std::string(e.what()).find("colour type") == std::string::npos) throw;
    }
  }
  DecodeImageOptions o;
  o.max_pixels = max_pixels;
  o.apply_exif_orientation = false;
  const Image im = decode_image(p, bytes.size(), o);
  if (im.channels != 1) fail("the mask has " + std::to_string(im.channels) + " colour channels: save it as a palette (indexed) or grayscale image where the value is the class id");
  IndexedImage r;
  r.width = im.width; r.height = im.height;
  r.index = im.pixels;
  return r;
}

}  // namespace aic::io
