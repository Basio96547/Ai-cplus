// Image input pipeline, part 1. See io/image.h for the contract. Layout of this file:
//   checksums, inflate (own implementation), PNG / BMP / PNM decoders, PNG / PPM encoders,
//   orientation / colour conversion / Pillow-exact resize / crop / pad / letterbox / tensor conversion / presets.
#include "io/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

// Pillow builds its filter weights without fused multiply-add; keep ours identical on ARM, where compilers fuse by default.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace aic::io {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("image: " + what); }

uint32_t le16(const uint8_t* p) { return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8); }
uint32_t le32(const uint8_t* p) { return le16(p) | (le16(p + 2) << 16); }
uint32_t be32(const uint8_t* p) { return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) | (static_cast<uint32_t>(p[2]) << 8) | p[3]; }
void put_be32(std::vector<uint8_t>& o, uint32_t v) { for (int s = 24; s >= 0; s -= 8) o.push_back(static_cast<uint8_t>(v >> s)); }

void check_image(const Image& img, const char* who) {
  if (img.width <= 0 || img.height <= 0) fail(std::string(who) + ": empty image");
  if (img.channels != 1 && img.channels != 3 && img.channels != 4) fail(std::string(who) + ": channels must be 1, 3 or 4");
  if (static_cast<int64_t>(img.width) * img.channels > 0x7fffffff) fail(std::string(who) + ": image too wide");
  if (img.pixels.size() != static_cast<size_t>(img.width) * static_cast<size_t>(img.height) * static_cast<size_t>(img.channels))
    fail(std::string(who) + ": pixel buffer does not match width * height * channels");
}

void check_dims(int64_t w, int64_t h, const DecodeOptions& opt, const char* what) {
  if (w <= 0 || h <= 0) fail(std::string(what) + ": empty image");
  if (w > 0x7fffffff || h > 0x7fffffff) fail(std::string(what) + ": dimensions out of range");
  if (static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > opt.max_pixels)
    fail(std::string(what) + ": " + std::to_string(w) + "x" + std::to_string(h) + " exceeds the pixel limit of " + std::to_string(opt.max_pixels));
}

// ---- checksums ---------------------------------------------------------------------------------------------------

uint32_t crc32(const uint8_t* p, size_t n, uint32_t crc = 0) {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  crc = ~crc;
  for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
  return ~crc;
}

uint32_t adler32(const uint8_t* p, size_t n) {
  uint32_t a = 1, b = 0;
  while (n > 0) {
    const size_t chunk = std::min<size_t>(n, 5552);  // the most bytes that cannot overflow 32 bits before the modulo
    for (size_t i = 0; i < chunk; ++i) { a += p[i]; b += a; }
    a %= 65521; b %= 65521;
    p += chunk; n -= chunk;
  }
  return (b << 16) | a;
}

// ---- inflate (RFC 1951) ------------------------------------------------------------------------------------------

constexpr int kFastBits = 10;

struct Huffman {
  uint16_t fast[1 << kFastBits];  // (symbol << 4) | length for codes up to kFastBits long, 0 = take the slow path
  uint16_t count[16];             // codes per length
  uint16_t symbol[288];           // symbols ordered by (length, value)

  // False for an over-subscribed code, or an incomplete one (zlib accepts those only as a single code of length 1,
  // or no code at all for distances).
  bool build(const uint8_t* lens, int n, bool allow_incomplete) {
    std::memset(count, 0, sizeof count);
    std::memset(fast, 0, sizeof fast);
    for (int i = 0; i < n; ++i) count[lens[i]]++;
    const int total = n - count[0];
    count[0] = 0;
    int left = 1;
    for (int len = 1; len <= 15; ++len) {
      left <<= 1;
      left -= count[len];
      if (left < 0) return false;
    }
    if (left > 0 && !(allow_incomplete && (total == 0 || (total == 1 && count[1] == 1)))) return false;
    uint16_t offs[17] = {0}, next[17] = {0};
    uint32_t code = 0;
    for (int len = 1; len <= 15; ++len) {
      offs[len + 1] = static_cast<uint16_t>(offs[len] + count[len]);
      code = (code + count[len - 1]) << 1;
      next[len] = static_cast<uint16_t>(code);
    }
    for (int sym = 0; sym < n; ++sym) {
      const int len = lens[sym];
      if (!len) continue;
      symbol[offs[len]++] = static_cast<uint16_t>(sym);
      if (len <= kFastBits) {
        uint32_t c = next[len]++, rev = 0;  // the stream carries Huffman codes most significant bit first
        for (int b = 0; b < len; ++b) rev |= ((c >> b) & 1u) << (len - 1 - b);
        for (uint32_t j = rev; j < (1u << kFastBits); j += 1u << len) fast[j] = static_cast<uint16_t>((sym << 4) | len);
      } else {
        next[len]++;
      }
    }
    return true;
  }
};

const uint16_t kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

struct FixedTables {
  Huffman lit, dist;
  FixedTables() {
    uint8_t l[288];
    for (int i = 0; i < 144; ++i) l[i] = 8;
    for (int i = 144; i < 256; ++i) l[i] = 9;
    for (int i = 256; i < 280; ++i) l[i] = 7;
    for (int i = 280; i < 288; ++i) l[i] = 8;
    lit.build(l, 288, false);
    uint8_t d[32];  // all 32 five-bit codes: the code space is complete, symbols 30 / 31 are rejected when decoded
    for (int i = 0; i < 32; ++i) d[i] = 5;
    dist.build(d, 32, true);
  }
};

class Inflater {
 public:
  // lenient: output reaching max_out ends the stream quietly (PNG: surplus data after the image is ignored);
  // otherwise exceeding max_out throws. Either way no more than max_out bytes are ever allocated.
  Inflater(const uint8_t* in, size_t n, size_t max_out, bool lenient) : in_(in), n_(n), max_out_(max_out), lenient_(lenient) {}

  // Decodes the whole zlib stream; returns the output (shorter than max_out only if the stream is complete).
  std::vector<uint8_t> run() {
    if (n_ < 2) fail("zlib stream is truncated");
    const unsigned cmf = in_[0], flg = in_[1];
    if ((cmf & 15) != 8 || (cmf >> 4) > 7) fail("zlib header: unsupported compression method");
    if (((cmf << 8) | flg) % 31 != 0) fail("zlib header: bad check bits");
    if (flg & 32) fail("zlib header: preset dictionaries are not supported");
    ip_ = 2;
    buf_.resize(std::min<size_t>(max_out_, std::max<size_t>(4096, n_ * 4)));
    bool final_block = false;
    while (!final_block && !full_) {
      final_block = bits(1) != 0;
      switch (bits(2)) {
        case 0: stored(); break;
        case 1: { static const FixedTables fixed; codes(fixed.lit, fixed.dist); break; }
        case 2: dynamic(); break;
        default: fail("deflate: invalid block type");
      }
    }
    buf_.resize(op_);
    if (full_) return std::move(buf_);  // output limit reached in lenient mode: the checksum is not reachable
    // Back to a byte boundary, then the big-endian Adler-32 of the whole output.
    bb_ >>= bc_ & 7; bc_ -= bc_ & 7;
    ip_ -= static_cast<size_t>(bc_ / 8); bb_ = 0; bc_ = 0;
    if (n_ - ip_ < 4) fail("zlib stream is truncated (no Adler-32)");
    if (be32(in_ + ip_) != adler32(buf_.data(), buf_.size())) fail("zlib stream: Adler-32 mismatch");
    return std::move(buf_);
  }

 private:
  void refill() {
    while (bc_ <= 56 && ip_ < n_) { bb_ |= static_cast<uint64_t>(in_[ip_++]) << bc_; bc_ += 8; }
  }
  uint32_t bits(int k) {
    if (bc_ < k) { refill(); if (bc_ < k) fail("deflate stream is truncated"); }
    const uint32_t v = static_cast<uint32_t>(bb_ & ((1ull << k) - 1));
    bb_ >>= k; bc_ -= k;
    return v;
  }
  int decode(const Huffman& h) {
    if (bc_ < 15) refill();
    const uint16_t e = h.fast[bb_ & ((1u << kFastBits) - 1)];
    if (e) {
      const int len = e & 15;
      if (len > bc_) fail("deflate stream is truncated");
      bb_ >>= len; bc_ -= len;
      return e >> 4;
    }
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; ++len) {
      if (len > bc_) fail("deflate stream is truncated");
      code |= static_cast<int>((bb_ >> (len - 1)) & 1);
      const int cnt = h.count[len];
      if (code - cnt < first) {
        bb_ >>= len; bc_ -= len;
        return h.symbol[index + (code - first)];
      }
      index += cnt; first += cnt; first <<= 1; code <<= 1;
    }
    fail("deflate: invalid Huffman code");
  }
  // Room for `want` more bytes, clipped by the limit; returns how many fit (0 = limit reached).
  size_t room(size_t want) {
    if (op_ + want > max_out_) {
      if (!lenient_) fail("decompressed data exceeds the allowed size");
      want = max_out_ - op_;
      full_ = true;
    }
    if (op_ + want > buf_.size()) buf_.resize(std::min(max_out_, std::max(buf_.size() * 2, op_ + want + 4096)));
    return want;
  }

  void stored() {
    bb_ >>= bc_ & 7; bc_ -= bc_ & 7;
    ip_ -= static_cast<size_t>(bc_ / 8); bb_ = 0; bc_ = 0;  // give the whole bytes held in the bit buffer back
    if (n_ - ip_ < 4) fail("deflate stream is truncated");
    const uint32_t len = le16(in_ + ip_), nlen = le16(in_ + ip_ + 2);
    if ((len ^ 0xffff) != nlen) fail("deflate: stored block length check failed");
    ip_ += 4;
    if (n_ - ip_ < len) fail("deflate stream is truncated");
    const size_t take = room(len);
    if (take) std::memcpy(buf_.data() + op_, in_ + ip_, take);
    op_ += take; ip_ += len;
  }

  void dynamic() {
    const int hlit = static_cast<int>(bits(5)) + 257, hdist = static_cast<int>(bits(5)) + 1, hclen = static_cast<int>(bits(4)) + 4;
    if (hlit > 286 || hdist > 30) fail("deflate: too many length or distance codes");
    static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    uint8_t cl[19] = {0};
    for (int i = 0; i < hclen; ++i) cl[order[i]] = static_cast<uint8_t>(bits(3));
    Huffman clh;
    if (!clh.build(cl, 19, false)) fail("deflate: invalid code length code");
    uint8_t lens[286 + 30] = {0};
    int i = 0;
    while (i < hlit + hdist) {
      const int sym = decode(clh);
      if (sym < 16) { lens[i++] = static_cast<uint8_t>(sym); continue; }
      int rep, val = 0;
      if (sym == 16) {
        if (i == 0) fail("deflate: length repeat with no previous length");
        val = lens[i - 1]; rep = 3 + static_cast<int>(bits(2));
      } else if (sym == 17) {
        rep = 3 + static_cast<int>(bits(3));
      } else {
        rep = 11 + static_cast<int>(bits(7));
      }
      if (i + rep > hlit + hdist) fail("deflate: code length repeat overruns the table");
      while (rep--) lens[i++] = static_cast<uint8_t>(val);
    }
    if (lens[256] == 0) fail("deflate: block has no end-of-block code");
    Huffman lit, dist;
    if (!lit.build(lens, hlit, true) || !dist.build(lens + hlit, hdist, true)) fail("deflate: invalid Huffman code set");
    codes(lit, dist);
  }

  void codes(const Huffman& lit, const Huffman& dist) {
    for (;;) {
      if (bc_ < 48) refill();
      const int sym = decode(lit);
      if (sym < 256) {
        if (room(1) == 0) return;
        buf_[op_++] = static_cast<uint8_t>(sym);
        continue;
      }
      if (sym == 256) return;
      if (sym > 285) fail("deflate: invalid length symbol");
      size_t len = kLenBase[sym - 257] + bits(kLenExtra[sym - 257]);
      const int dsym = decode(dist);
      if (dsym > 29) fail("deflate: invalid distance symbol");
      const size_t d = kDistBase[dsym] + bits(kDistExtra[dsym]);
      if (d > op_) fail("deflate: distance reaches before the start of the data");
      const size_t take = room(len);
      if (take == 0) return;  // output limit reached (lenient mode)
      uint8_t* dst = buf_.data() + op_;
      const uint8_t* src = dst - d;
      if (d >= take) std::memcpy(dst, src, take);
      else for (size_t k = 0; k < take; ++k) dst[k] = src[k];  // overlapping copy repeats the pattern
      op_ += take;
      if (take < len) return;
    }
  }

  const uint8_t* in_;
  size_t n_, ip_ = 0;
  uint64_t bb_ = 0;
  int bc_ = 0;
  std::vector<uint8_t> buf_;
  size_t op_ = 0, max_out_;
  bool lenient_, full_ = false;
};

// ---- PNG ---------------------------------------------------------------------------------------------------------

const uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};

int png_paeth(int a, int b, int c) {
  const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
  return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
}

// Reverses filter `ft` in place; prev is the previous (already reconstructed) row or zeros.
void png_unfilter(int ft, uint8_t* row, const uint8_t* prev, size_t len, size_t bpp) {
  switch (ft) {
    case 0: break;
    case 1: for (size_t i = bpp; i < len; ++i) row[i] = static_cast<uint8_t>(row[i] + row[i - bpp]); break;
    case 2: for (size_t i = 0; i < len; ++i) row[i] = static_cast<uint8_t>(row[i] + prev[i]); break;
    case 3:
      for (size_t i = 0; i < std::min(bpp, len); ++i) row[i] = static_cast<uint8_t>(row[i] + (prev[i] >> 1));
      for (size_t i = bpp; i < len; ++i) row[i] = static_cast<uint8_t>(row[i] + ((row[i - bpp] + prev[i]) >> 1));
      break;
    case 4:
      for (size_t i = 0; i < std::min(bpp, len); ++i) row[i] = static_cast<uint8_t>(row[i] + prev[i]);
      for (size_t i = bpp; i < len; ++i) row[i] = static_cast<uint8_t>(row[i] + png_paeth(row[i - bpp], prev[i], prev[i - bpp]));
      break;
    default: fail("PNG: unknown scanline filter type " + std::to_string(ft));
  }
}

struct PngPass { int x0, y0, dx, dy; };
const PngPass kAdam7[7] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};

struct PngInfo {
  int w = 0, h = 0, bit_depth = 0, color_type = 0, interlace = 0;
  int samples() const { return color_type == 0 ? 1 : color_type == 2 ? 3 : color_type == 3 ? 1 : color_type == 4 ? 2 : 4; }
  int bits_per_pixel() const { return bit_depth * samples(); }
  uint64_t row_bytes(int width) const { return (static_cast<uint64_t>(width) * static_cast<uint64_t>(bits_per_pixel()) + 7) / 8; }
};

}  // namespace

std::vector<uint8_t> zlib_decompress(const uint8_t* data, size_t size, size_t max_out) {
  return Inflater(data, size, max_out, false).run();
}

Format detect_format(const uint8_t* d, size_t n) {
  if (n >= 8 && std::memcmp(d, kPngSig, 8) == 0) return Format::Png;
  if (n >= 3 && d[0] == 0xFF && d[1] == 0xD8 && d[2] == 0xFF) return Format::Jpeg;
  if (n >= 26 && d[0] == 'B' && d[1] == 'M') {
    const uint32_t hdr = le32(d + 14);  // a real DIB header size, not just two letters
    if (hdr == 12 || hdr == 40 || hdr == 52 || hdr == 56 || hdr == 108 || hdr == 124) return Format::Bmp;
  }
  if (n >= 3 && d[0] == 'P' && d[1] >= '1' && d[1] <= '6' && (d[2] == ' ' || d[2] == '\t' || d[2] == '\n' || d[2] == '\r' || d[2] == '#')) return Format::Pnm;
  return Format::Unknown;
}

const char* format_name(Format f) {
  switch (f) {
    case Format::Png: return "png";
    case Format::Bmp: return "bmp";
    case Format::Pnm: return "pnm";
    case Format::Jpeg: return "jpeg";
    default: return "unknown";
  }
}

Image decode_png(const uint8_t* d, size_t n, const DecodeOptions& opt) {
  if (n < 8 || std::memcmp(d, kPngSig, 8) != 0) fail("PNG: bad signature");
  PngInfo info;
  std::vector<uint8_t> plte, trns, idat;
  bool have_ihdr = false, have_iend = false, in_idat = false, idat_done = false;
  size_t pos = 8;
  while (pos < n && !have_iend) {
    if (n - pos < 12) fail("PNG: truncated chunk header");
    const uint32_t len = be32(d + pos);
    const uint8_t* type = d + pos + 4;
    if (len > 0x7fffffffu || len > n - pos - 12) fail("PNG: chunk extends past the end of the file");
    const uint8_t* body = d + pos + 8;
    const bool critical = (type[0] & 0x20) == 0;
    const bool crc_ok = be32(body + len) == crc32(type, 4 + static_cast<size_t>(len));  // covers type and body
    pos += 12 + static_cast<size_t>(len);
    if (!crc_ok) {
      if (critical) fail("PNG: bad CRC in critical chunk " + std::string(reinterpret_cast<const char*>(type), 4));
      continue;  // a damaged ancillary chunk is dropped, like libpng does
    }
    auto is = [&](const char* t) { return std::memcmp(type, t, 4) == 0; };
    if (!have_ihdr && !is("IHDR")) fail("PNG: first chunk is not IHDR");
    if (is("IDAT")) {
      if (idat_done) fail("PNG: IDAT chunks are not consecutive");
      if (info.color_type == 3 && plte.empty()) fail("PNG: palette image without PLTE");
      in_idat = true;
      idat.insert(idat.end(), body, body + len);
      continue;
    }
    if (in_idat) { in_idat = false; idat_done = true; }
    if (is("IHDR")) {
      if (have_ihdr || len != 13) fail("PNG: bad IHDR");
      info.w = static_cast<int>(std::min<uint32_t>(be32(body), 0x7fffffffu));
      info.h = static_cast<int>(std::min<uint32_t>(be32(body + 4), 0x7fffffffu));
      info.bit_depth = body[8]; info.color_type = body[9];
      if (body[10] != 0 || body[11] != 0) fail("PNG: unknown compression or filter method");
      if (body[12] > 1) fail("PNG: unknown interlace method");
      info.interlace = body[12];
      const int bd = info.bit_depth, ct = info.color_type;
      const bool ok = (ct == 0 && (bd == 1 || bd == 2 || bd == 4 || bd == 8 || bd == 16)) || (ct == 3 && (bd == 1 || bd == 2 || bd == 4 || bd == 8)) ||
                      ((ct == 2 || ct == 4 || ct == 6) && (bd == 8 || bd == 16));
      if (!ok) fail("PNG: invalid colour type / bit depth combination");
      check_dims(be32(body), be32(body + 4), opt, "PNG");
      have_ihdr = true;
    } else if (is("PLTE")) {
      if (len == 0 || len % 3 != 0 || len > 768) fail("PNG: bad PLTE length");
      if (!idat.empty()) fail("PNG: PLTE after IDAT");
      plte.assign(body, body + len);
    } else if (is("tRNS")) {
      if (!idat.empty()) fail("PNG: tRNS after IDAT");
      trns.assign(body, body + len);
    } else if (is("IEND")) {
      have_iend = true;
    }
  }
  if (!have_ihdr) fail("PNG: no IHDR");
  if (!have_iend) fail("PNG: truncated file (no IEND)");
  if (idat.empty()) fail("PNG: no image data");

  const int ct = info.color_type, bd = info.bit_depth;
  // The tRNS payload must have the size its colour type dictates (palette: up to one byte per entry).
  bool has_key = false;
  uint32_t key[3] = {0, 0, 0};
  uint8_t pal_alpha[256];
  std::memset(pal_alpha, 255, sizeof pal_alpha);
  bool has_alpha_out = (ct == 4 || ct == 6);
  if (!trns.empty()) {
    if (ct == 0 && trns.size() >= 2) { has_key = true; key[0] = (trns[0] << 8) | trns[1]; }
    else if (ct == 2 && trns.size() >= 6) { has_key = true; for (int i = 0; i < 3; ++i) key[i] = (trns[2 * i] << 8) | trns[2 * i + 1]; }
    else if (ct == 3) { for (size_t i = 0; i < std::min<size_t>(trns.size(), 256); ++i) pal_alpha[i] = trns[i]; has_alpha_out = true; }
    if (has_key) has_alpha_out = true;
  }
  const int oc = (ct == 0 && !has_alpha_out) ? 1 : (ct == 2 && !has_alpha_out) || (ct == 3 && !has_alpha_out) ? 3 : 4;

  // Raw (still filtered) size of all passes, from the header only: this is also the inflate output limit.
  struct PassDim { int w, h; };
  std::vector<PassDim> passes;
  uint64_t raw_total = 0;
  if (info.interlace == 0) passes.push_back({info.w, info.h});
  else for (const PngPass& p : kAdam7) {
    passes.push_back({info.w > p.x0 ? (info.w - p.x0 + p.dx - 1) / p.dx : 0, info.h > p.y0 ? (info.h - p.y0 + p.dy - 1) / p.dy : 0});
  }
  for (const PassDim& p : passes) if (p.w > 0 && p.h > 0) raw_total += static_cast<uint64_t>(p.h) * (1 + info.row_bytes(p.w));
  if (raw_total > static_cast<uint64_t>(SIZE_MAX / 2)) fail("PNG: image too large");

  std::vector<uint8_t> raw = Inflater(idat.data(), idat.size(), static_cast<size_t>(raw_total), true).run();
  std::vector<uint8_t>().swap(idat);
  if (raw.size() < raw_total) fail("PNG: not enough image data");

  Image img;
  img.width = info.w; img.height = info.h; img.channels = oc;
  img.pixels.resize(static_cast<size_t>(info.w) * static_cast<size_t>(info.h) * static_cast<size_t>(oc));
  const size_t bpp = std::max(1, info.bits_per_pixel() / 8);
  const int maxv = (1 << std::min(bd, 8)) - 1;
  const size_t pal_n = plte.size() / 3;

  // One unfiltered row of `pw` pixels -> 8-bit output pixels, `step` bytes apart (Adam7 spreads them out).
  auto emit = [&](const uint8_t* src, int pw, uint8_t* dst, size_t step) {
    for (int i = 0; i < pw; ++i, dst += step) {
      switch (ct) {
        case 0: {
          uint32_t v;
          uint8_t g;
          if (bd == 8) { v = src[i]; g = src[i]; }
          else if (bd == 16) { v = (src[2 * i] << 8) | src[2 * i + 1]; g = src[2 * i]; }
          else {
            const int bit = i * bd;
            v = (src[bit >> 3] >> (8 - bd - (bit & 7))) & maxv;
            g = static_cast<uint8_t>(v * 255 / maxv);
          }
          if (oc == 1) dst[0] = g;
          else { dst[0] = dst[1] = dst[2] = g; dst[3] = (has_key && v == key[0]) ? 0 : 255; }
          break;
        }
        case 2: {
          uint32_t v[3];
          uint8_t c[3];
          for (int k = 0; k < 3; ++k) {
            if (bd == 8) { v[k] = src[3 * i + k]; c[k] = src[3 * i + k]; }
            else { v[k] = (src[6 * i + 2 * k] << 8) | src[6 * i + 2 * k + 1]; c[k] = src[6 * i + 2 * k]; }
            dst[k] = c[k];
          }
          if (oc == 4) dst[3] = (has_key && v[0] == key[0] && v[1] == key[1] && v[2] == key[2]) ? 0 : 255;
          break;
        }
        case 3: {
          const int bit = i * bd;
          const size_t idx = bd == 8 ? src[i] : (src[bit >> 3] >> (8 - bd - (bit & 7))) & maxv;
          if (idx >= pal_n) fail("PNG: palette index out of range");
          dst[0] = plte[3 * idx]; dst[1] = plte[3 * idx + 1]; dst[2] = plte[3 * idx + 2];
          if (oc == 4) dst[3] = pal_alpha[idx];
          break;
        }
        case 4: {
          const size_t s = bd == 8 ? 2 : 4;  // bytes per pixel; the high byte of each 16-bit sample comes first
          dst[0] = dst[1] = dst[2] = src[s * i];
          dst[3] = src[s * i + (bd == 8 ? 1 : 2)];
          break;
        }
        default: {  // 6
          const size_t s = bd == 8 ? 1 : 2;
          for (int k = 0; k < 4; ++k) dst[k] = src[s * (4 * static_cast<size_t>(i) + k)];
          break;
        }
      }
    }
  };

  size_t off = 0;
  std::vector<uint8_t> zero_row;
  for (size_t pi = 0; pi < passes.size(); ++pi) {
    const PassDim pd = passes[pi];
    if (pd.w <= 0 || pd.h <= 0) continue;  // an empty pass has no rows and no filter bytes
    const size_t rb = info.row_bytes(pd.w);
    zero_row.assign(rb, 0);
    const uint8_t* prev = zero_row.data();
    const PngPass geo = info.interlace ? kAdam7[pi] : PngPass{0, 0, 1, 1};
    for (int j = 0; j < pd.h; ++j) {
      uint8_t* row = raw.data() + off + 1;
      png_unfilter(raw[off], row, prev, rb, bpp);
      emit(row, pd.w, img.row(geo.y0 + j * geo.dy) + static_cast<size_t>(geo.x0) * static_cast<size_t>(oc), static_cast<size_t>(geo.dx) * static_cast<size_t>(oc));
      prev = row;
      off += 1 + rb;
    }
  }
  return img;
}

// ---- BMP ---------------------------------------------------------------------------------------------------------

namespace {

struct ChannelMask {
  uint32_t mask = 0;
  int shift = 0, bits = 0;
  explicit ChannelMask(uint32_t m = 0) : mask(m) {
    if (m) {
      while (!((m >> shift) & 1)) ++shift;
      bits = 0;
      for (uint32_t t = m >> shift; t; t >>= 1) ++bits;
    }
  }
  // n-bit value -> 0..255 as v*255/(2^n-1), Pillow's scaling for 15 / 16 bit pixels
  uint8_t get(uint32_t px) const {
    if (!mask) return 0;
    const uint64_t v = (px & mask) >> shift;
    if (bits >= 8) return static_cast<uint8_t>(std::min<uint64_t>(255, v >> (bits - 8)));
    return static_cast<uint8_t>(v * 255 / ((1u << bits) - 1));
  }
};

}  // namespace

Image decode_bmp(const uint8_t* d, size_t n, const DecodeOptions& opt) {
  if (n < 26 || d[0] != 'B' || d[1] != 'M') fail("BMP: bad signature");
  const uint32_t data_off = le32(d + 10), hdr = le32(d + 14);
  if (!(hdr == 12 || hdr == 40 || hdr == 52 || hdr == 56 || hdr == 108 || hdr == 124)) fail("BMP: unsupported header size " + std::to_string(hdr));
  if (n < 14 + static_cast<size_t>(hdr)) fail("BMP: truncated header");
  int64_t w, h;
  int bpp;
  uint32_t comp = 0, clr_used = 0;
  size_t pal_entry = 4;
  if (hdr == 12) {
    w = le16(d + 18); h = le16(d + 20); bpp = static_cast<int>(le16(d + 24)); pal_entry = 3;
    if (le16(d + 22) != 1) fail("BMP: planes must be 1");
  } else {
    w = static_cast<int32_t>(le32(d + 18)); h = static_cast<int32_t>(le32(d + 22)); bpp = static_cast<int>(le16(d + 28));
    if (le16(d + 26) != 1) fail("BMP: planes must be 1");
    if (hdr >= 40) { comp = le32(d + 30); clr_used = le32(d + 46); }
  }
  const bool top_down = h < 0;
  if (h < 0) h = -h;
  check_dims(w, h, opt, "BMP");
  if (!(bpp == 1 || bpp == 4 || bpp == 8 || bpp == 16 || bpp == 24 || bpp == 32)) fail("BMP: unsupported bit depth " + std::to_string(bpp));
  if (comp != 0 && comp != 1 && comp != 2 && comp != 3 && comp != 6) fail("BMP: unsupported compression " + std::to_string(comp));
  if ((comp == 1 && bpp != 8) || (comp == 2 && bpp != 4) || ((comp == 3 || comp == 6) && bpp != 16 && bpp != 32)) fail("BMP: compression does not match the bit depth");
  if (data_off < 14 + static_cast<size_t>(hdr) || data_off >= n) fail("BMP: bad pixel data offset");

  // Palette (entries of 4 bytes B G R X; 3 bytes for the OS/2 header)
  std::vector<uint8_t> pal;  // RGB triples
  if (bpp <= 8) {
    const size_t pal_off = 14 + static_cast<size_t>(hdr);
    size_t entries = clr_used ? clr_used : (static_cast<size_t>(1) << bpp);
    entries = std::min(entries, static_cast<size_t>(1) << bpp);
    entries = std::min(entries, (static_cast<size_t>(data_off) - pal_off) / pal_entry);
    pal.assign((static_cast<size_t>(1) << bpp) * 3, 0);  // unlisted entries stay black
    for (size_t i = 0; i < entries; ++i) {
      const uint8_t* e = d + pal_off + i * pal_entry;
      pal[3 * i] = e[2]; pal[3 * i + 1] = e[1]; pal[3 * i + 2] = e[0];
    }
  }

  // Channel masks for 16 / 32 bit
  ChannelMask mr, mg, mb, ma;
  if (bpp == 16 || bpp == 32) {
    if (comp == 3 || comp == 6) {
      const uint8_t* m = nullptr;
      if (hdr == 40) { if (n < 14 + static_cast<size_t>(hdr) + (comp == 6 ? 16u : 12u)) fail("BMP: truncated bit masks"); m = d + 14 + hdr; }
      else m = d + 54;
      mr = ChannelMask(le32(m)); mg = ChannelMask(le32(m + 4)); mb = ChannelMask(le32(m + 8));
      if (hdr >= 56) ma = ChannelMask(le32(d + 66));
      else if (comp == 6) ma = ChannelMask(le32(m + 12));
    } else if (bpp == 16) {
      mr = ChannelMask(0x7C00); mg = ChannelMask(0x03E0); mb = ChannelMask(0x001F);  // 5-5-5
    } else {
      mr = ChannelMask(0x00FF0000); mg = ChannelMask(0x0000FF00); mb = ChannelMask(0x000000FF);  // the 4th byte is "unused" in BI_RGB
    }
  }
  const int oc = (bpp <= 8 || bpp == 24 || !ma.mask) ? 3 : 4;

  Image img;
  img.width = static_cast<int>(w); img.height = static_cast<int>(h); img.channels = oc;
  auto out_row = [&](int file_row) { return top_down ? file_row : img.height - 1 - file_row; };

  if (comp == 1 || comp == 2) {
    // Run-length data: expand to palette indices first. Rows come bottom-up; skipped pixels stay index 0.
    // The index buffer grows with the rows actually written, so a tiny file that claims a huge image costs little.
    std::vector<uint8_t> idx;
    int64_t x = 0, y = 0;
    size_t p = data_off;
    bool done = false;
    auto put = [&](uint8_t v) {
      if (x >= 0 && x < w && y >= 0 && y < h) {
        const size_t need = (static_cast<size_t>(y) + 1) * static_cast<size_t>(w);
        if (idx.size() < need) idx.resize(std::max(need, std::min(idx.size() * 2, static_cast<size_t>(w) * static_cast<size_t>(h))), 0);
        idx[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = v;
      }
      ++x;
    };
    while (!done) {
      if (n - p < 2) fail("BMP: truncated RLE data");
      const int c = d[p], v = d[p + 1];
      p += 2;
      if (c > 0) {
        for (int i = 0; i < c; ++i) put(comp == 1 ? static_cast<uint8_t>(v) : static_cast<uint8_t>((i & 1) ? (v & 15) : (v >> 4)));
      } else if (v == 0) {
        x = 0; ++y;
      } else if (v == 1) {
        done = true;
      } else if (v == 2) {
        if (n - p < 2) fail("BMP: truncated RLE data");
        x += d[p]; y += d[p + 1]; p += 2;
      } else {
        const size_t bytes = comp == 1 ? static_cast<size_t>(v) : (static_cast<size_t>(v) + 1) / 2;
        if (n - p < bytes) fail("BMP: truncated RLE data");
        for (int i = 0; i < v; ++i) put(comp == 1 ? d[p + i] : static_cast<uint8_t>((i & 1) ? (d[p + i / 2] & 15) : (d[p + i / 2] >> 4)));
        p += bytes + (bytes & 1);  // absolute runs are padded to a 16-bit boundary
        if (p > n) p = n;
      }
      if (y >= h || (y == h - 1 && x >= w)) done = true;  // every row written: whatever follows is ignored
    }
    idx.resize(static_cast<size_t>(w) * static_cast<size_t>(h), 0);
    img.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (int r = 0; r < img.height; ++r) {
      uint8_t* dst = img.row(out_row(r));
      const uint8_t* src = idx.data() + static_cast<size_t>(r) * static_cast<size_t>(w);
      for (int i = 0; i < img.width; ++i) std::memcpy(dst + 3 * i, &pal[3 * static_cast<size_t>(src[i])], 3);
    }
    return img;
  }

  const uint64_t stride = ((static_cast<uint64_t>(w) * static_cast<uint64_t>(bpp) + 31) / 32) * 4;
  if (stride * static_cast<uint64_t>(h) > n - data_off) fail("BMP: truncated pixel data");
  img.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(oc));
  for (int r = 0; r < img.height; ++r) {
    const uint8_t* src = d + data_off + static_cast<size_t>(r) * stride;
    uint8_t* dst = img.row(out_row(r));
    for (int i = 0; i < img.width; ++i, dst += oc) {
      if (bpp <= 8) {
        const int bit = i * bpp;
        const size_t k = bpp == 8 ? src[i] : static_cast<size_t>((src[bit >> 3] >> (8 - bpp - (bit & 7))) & ((1 << bpp) - 1));
        std::memcpy(dst, &pal[3 * k], 3);
      } else if (bpp == 24) {
        dst[0] = src[3 * i + 2]; dst[1] = src[3 * i + 1]; dst[2] = src[3 * i];
      } else {
        const uint32_t px = bpp == 16 ? le16(src + 2 * i) : le32(src + 4 * i);
        dst[0] = mr.get(px); dst[1] = mg.get(px); dst[2] = mb.get(px);
        if (oc == 4) dst[3] = ma.get(px);
      }
    }
  }
  return img;
}

// ---- PNM ---------------------------------------------------------------------------------------------------------

namespace {

struct PnmCursor {
  const uint8_t* d;
  size_t n, pos;
  static bool is_space(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
  void skip() {  // whitespace and '#' comments (to the end of the line)
    while (pos < n) {
      if (is_space(d[pos])) ++pos;
      else if (d[pos] == '#') { while (pos < n && d[pos] != '\n' && d[pos] != '\r') ++pos; }
      else break;
    }
  }
  uint32_t uint_token(const char* what) {
    skip();
    if (pos >= n || d[pos] < '0' || d[pos] > '9') fail(std::string("PNM: expected a number for ") + what);
    uint64_t v = 0;
    while (pos < n && d[pos] >= '0' && d[pos] <= '9') {
      v = v * 10 + (d[pos++] - '0');
      if (v > 0xffffffffull) fail(std::string("PNM: number too large for ") + what);
    }
    return static_cast<uint32_t>(v);
  }
};

}  // namespace

Image decode_pnm(const uint8_t* d, size_t n, const DecodeOptions& opt) {
  if (n < 3 || d[0] != 'P' || d[1] < '1' || d[1] > '6') fail("PNM: bad magic");
  const int kind = d[1] - '0';  // 1,2,3 ascii; 4,5,6 binary; 1,4 bitmap; 2,5 gray; 3,6 colour
  PnmCursor c{d, n, 2};
  const uint32_t w = c.uint_token("width"), h = c.uint_token("height");
  check_dims(w, h, opt, "PNM");
  const bool bitmap = kind == 1 || kind == 4, ascii = kind <= 3;
  const int ch = (kind == 3 || kind == 6) ? 3 : 1;
  uint32_t maxval = 1;
  if (!bitmap) {
    maxval = c.uint_token("maxval");
    if (maxval < 1 || maxval > 65535) fail("PNM: maxval must be 1..65535");
  }
  const size_t samples = static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(ch);
  Image img;
  img.width = static_cast<int>(w); img.height = static_cast<int>(h); img.channels = ch;

  std::vector<uint8_t> lut;  // sample -> 8 bit, Pillow's round(v / maxval * 255) with Python's round-half-even
  if (maxval != 255) {
    lut.resize(static_cast<size_t>(maxval) + 1);
    for (uint32_t v = 0; v <= maxval; ++v) lut[v] = static_cast<uint8_t>(std::min(255.0, std::nearbyint(static_cast<double>(v) / maxval * 255.0)));
  }
  auto scale = [&](uint32_t v) -> uint8_t { return maxval == 255 ? static_cast<uint8_t>(v) : lut[v]; };

  if (ascii) {
    // Every sample takes at least one byte (P1) or two with its separator, so a short file cannot claim a huge image.
    if (n - std::min(n, c.pos) < (bitmap ? samples : (samples * 2 - 1))) fail("PNM: truncated data");
    img.pixels.resize(samples);
    for (size_t i = 0; i < samples; ++i) {
      if (bitmap) {
        c.skip();
        if (c.pos >= n || (d[c.pos] != '0' && d[c.pos] != '1')) fail("PNM: bad bitmap sample");
        img.pixels[i] = d[c.pos++] == '1' ? 0 : 255;  // 1 is black
      } else {
        const uint32_t v = c.uint_token("sample");
        if (v > maxval) fail("PNM: sample above maxval");
        img.pixels[i] = scale(v);
      }
    }
    return img;
  }
  // Binary: exactly one whitespace byte separates the header from the data.
  if (c.pos >= n || !PnmCursor::is_space(d[c.pos])) fail("PNM: header not followed by data");
  const uint8_t* body = d + c.pos + 1;
  const size_t avail = n - (c.pos + 1);
  if (bitmap) {
    const size_t rb = (static_cast<size_t>(w) + 7) / 8;
    if (rb * h > avail) fail("PNM: truncated data");
    img.pixels.resize(samples);
    for (uint32_t y = 0; y < h; ++y)
      for (uint32_t x = 0; x < w; ++x) img.pixels[static_cast<size_t>(y) * w + x] = ((body[y * rb + x / 8] >> (7 - (x & 7))) & 1) ? 0 : 255;
    return img;
  }
  const size_t bytes = maxval < 256 ? 1 : 2;
  if (samples > avail / bytes) fail("PNM: truncated data");
  img.pixels.resize(samples);
  for (size_t i = 0; i < samples; ++i) {
    const uint32_t v = bytes == 1 ? body[i] : (static_cast<uint32_t>(body[2 * i]) << 8) | body[2 * i + 1];
    if (v > maxval) fail("PNM: sample above maxval");
    img.pixels[i] = scale(v);
  }
  return img;
}

// ---- encoders ----------------------------------------------------------------------------------------------------

namespace {

class BitWriter {
 public:
  explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
  void put(uint32_t v, int n) {  // least significant bit first
    acc_ |= static_cast<uint64_t>(v) << cnt_;
    cnt_ += n;
    while (cnt_ >= 8) { out_.push_back(static_cast<uint8_t>(acc_)); acc_ >>= 8; cnt_ -= 8; }
  }
  void put_code(uint32_t code, int len) {  // Huffman codes go out most significant bit first
    uint32_t r = 0;
    for (int i = 0; i < len; ++i) r |= ((code >> i) & 1u) << (len - 1 - i);
    put(r, len);
  }
  void flush() { if (cnt_ > 0) { out_.push_back(static_cast<uint8_t>(acc_)); acc_ = 0; cnt_ = 0; } }

 private:
  std::vector<uint8_t>& out_;
  uint64_t acc_ = 0;
  int cnt_ = 0;
};

void fixed_litlen(BitWriter& bw, int sym) {
  if (sym < 144) bw.put_code(0x30 + sym, 8);
  else if (sym < 256) bw.put_code(0x190 + (sym - 144), 9);
  else if (sym < 280) bw.put_code(sym - 256, 7);
  else bw.put_code(0xC0 + (sym - 280), 8);
}

// zlib stream of `in` in one fixed-Huffman block with greedy LZ77 matches (hash chains over a 32 KiB window).
void deflate_fixed(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
  BitWriter bw(out);
  bw.put(1, 1);  // final block
  bw.put(1, 2);  // fixed Huffman
  const size_t n = in.size();
  std::vector<int64_t> head(1 << 15, -1), prev(1 << 15, -1);
  auto hash = [&](size_t i) { return ((in[i] << 10) ^ (in[i + 1] << 5) ^ in[i + 2]) & 0x7fff; };
  auto insert = [&](size_t i) { if (i + 2 < n) { const int h = hash(i); prev[i & 0x7fff] = head[h]; head[h] = static_cast<int64_t>(i); } };
  size_t i = 0;
  while (i < n) {
    size_t best_len = 0, best_dist = 0;
    if (i + 2 < n) {
      int64_t cand = head[hash(i)];
      for (int chain = 0; chain < 32 && cand >= 0 && i - static_cast<size_t>(cand) <= 32768; ++chain) {
        size_t l = 0;
        const size_t maxl = std::min<size_t>(258, n - i);
        while (l < maxl && in[static_cast<size_t>(cand) + l] == in[i + l]) ++l;
        if (l > best_len) { best_len = l; best_dist = i - static_cast<size_t>(cand); if (l == maxl) break; }
        const int64_t nx = prev[static_cast<size_t>(cand) & 0x7fff];
        if (nx >= cand) break;
        cand = nx;
      }
    }
    if (best_len >= 3) {
      int lc = 28;
      while (kLenBase[lc] > best_len) --lc;
      fixed_litlen(bw, 257 + lc);
      bw.put(static_cast<uint32_t>(best_len - kLenBase[lc]), kLenExtra[lc]);
      int dc = 29;
      while (kDistBase[dc] > best_dist) --dc;
      bw.put_code(static_cast<uint32_t>(dc), 5);
      bw.put(static_cast<uint32_t>(best_dist - kDistBase[dc]), kDistExtra[dc]);
      for (size_t k = 0; k < best_len; ++k) insert(i + k);
      i += best_len;
    } else {
      fixed_litlen(bw, in[i]);
      insert(i);
      ++i;
    }
  }
  fixed_litlen(bw, 256);
  bw.flush();
}

void deflate_stored(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
  size_t pos = 0;
  do {
    const size_t len = std::min<size_t>(65535, in.size() - pos);
    const bool last = pos + len >= in.size();
    out.push_back(last ? 1 : 0);
    out.push_back(static_cast<uint8_t>(len)); out.push_back(static_cast<uint8_t>(len >> 8));
    out.push_back(static_cast<uint8_t>(~len)); out.push_back(static_cast<uint8_t>((~len) >> 8));
    out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(pos), in.begin() + static_cast<std::ptrdiff_t>(pos + len));
    pos += len;
  } while (pos < in.size());
}

void png_chunk(std::vector<uint8_t>& out, const char* type, const uint8_t* body, size_t len) {
  put_be32(out, static_cast<uint32_t>(len));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), body, body + len);
  put_be32(out, crc32(out.data() + start, out.size() - start));
}

}  // namespace

std::vector<uint8_t> encode_png(const Image& img, const PngEncodeOptions& opt) {
  check_image(img, "encode_png");
  if (opt.filter < -1 || opt.filter > 4) fail("encode_png: filter must be -1 or 0..4");
  const size_t rb = img.stride(), bpp = static_cast<size_t>(img.channels);
  std::vector<uint8_t> raw;
  raw.reserve((rb + 1) * static_cast<size_t>(img.height));
  std::vector<uint8_t> zero(rb, 0), cand[5];
  for (auto& c : cand) c.resize(rb);
  for (int y = 0; y < img.height; ++y) {
    const uint8_t* row = img.row(y);
    const uint8_t* prev = y ? img.row(y - 1) : zero.data();
    for (int f = 0; f < 5; ++f) {
      if (opt.filter >= 0 && f != opt.filter) continue;
      for (size_t i = 0; i < rb; ++i) {
        const int a = i >= bpp ? row[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
        const int pred = f == 0 ? 0 : f == 1 ? a : f == 2 ? b : f == 3 ? (a + b) / 2 : png_paeth(a, b, c);
        cand[f][i] = static_cast<uint8_t>(row[i] - pred);
      }
    }
    int pick = opt.filter;
    if (pick < 0) {  // the usual heuristic: smallest sum of absolute (signed) residuals
      uint64_t best = UINT64_MAX;
      for (int f = 0; f < 5; ++f) {
        uint64_t s = 0;
        for (size_t i = 0; i < rb; ++i) s += static_cast<uint64_t>(std::abs(static_cast<int8_t>(cand[f][i])));
        if (s < best) { best = s; pick = f; }
      }
    }
    raw.push_back(static_cast<uint8_t>(pick));
    raw.insert(raw.end(), cand[pick].begin(), cand[pick].end());
  }
  std::vector<uint8_t> z = {0x78, 0x01};
  if (opt.deflate == PngEncodeOptions::Deflate::Stored) deflate_stored(raw, z); else deflate_fixed(raw, z);
  put_be32(z, adler32(raw.data(), raw.size()));

  std::vector<uint8_t> out(kPngSig, kPngSig + 8);
  std::vector<uint8_t> ihdr;
  put_be32(ihdr, static_cast<uint32_t>(img.width)); put_be32(ihdr, static_cast<uint32_t>(img.height));
  ihdr.push_back(8); ihdr.push_back(img.channels == 1 ? 0 : img.channels == 3 ? 2 : 6); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
  png_chunk(out, "IHDR", ihdr.data(), ihdr.size());
  const size_t piece = std::max<size_t>(1, opt.idat_chunk);
  for (size_t p = 0; p < z.size(); p += piece) png_chunk(out, "IDAT", z.data() + p, std::min(piece, z.size() - p));
  png_chunk(out, "IEND", nullptr, 0);
  return out;
}

std::vector<uint8_t> encode_ppm(const Image& img) {
  check_image(img, "encode_ppm");
  const bool gray = img.channels == 1;
  const std::string head = std::string(gray ? "P5\n" : "P6\n") + std::to_string(img.width) + " " + std::to_string(img.height) + "\n255\n";
  std::vector<uint8_t> out(head.begin(), head.end());
  const size_t npx = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  if (img.channels == 1 || img.channels == 3) { out.insert(out.end(), img.pixels.begin(), img.pixels.end()); return out; }
  out.reserve(out.size() + npx * 3);
  for (size_t i = 0; i < npx; ++i) out.insert(out.end(), img.pixels.begin() + static_cast<std::ptrdiff_t>(4 * i), img.pixels.begin() + static_cast<std::ptrdiff_t>(4 * i + 3));
  return out;
}

// ---- geometry and colour -----------------------------------------------------------------------------------------

Image apply_orientation(const Image& img, int o) {
  check_image(img, "apply_orientation");
  if (o < 1 || o > 8) fail("apply_orientation: EXIF orientation must be 1..8");
  if (o == 1) return img;
  const int w = img.width, h = img.height, c = img.channels;
  const bool swap = o >= 5;  // 5..8 are the 90 degree variants
  Image out;
  out.width = swap ? h : w; out.height = swap ? w : h; out.channels = c;
  out.pixels.resize(img.pixels.size());
  for (int y = 0; y < out.height; ++y) {
    for (int x = 0; x < out.width; ++x) {
      int sx, sy;
      switch (o) {
        case 2: sx = w - 1 - x; sy = y; break;          // mirror
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;  // 180
        case 4: sx = x; sy = h - 1 - y; break;          // flip vertical
        case 5: sx = y; sy = x; break;                  // transpose
        case 6: sx = y; sy = h - 1 - x; break;          // 90 clockwise (what a phone held in portrait stores)
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;  // transverse
        default: sx = w - 1 - y; sy = x; break;         // 8: 90 counter-clockwise
      }
      std::memcpy(out.row(y) + static_cast<size_t>(x) * c, img.row(sy) + static_cast<size_t>(sx) * c, static_cast<size_t>(c));
    }
  }
  return out;
}

Image to_rgb(const Image& img, std::array<uint8_t, 3> bg) {
  check_image(img, "to_rgb");
  if (img.channels == 3) return img;
  Image out;
  out.width = img.width; out.height = img.height; out.channels = 3;
  const size_t npx = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  out.pixels.resize(npx * 3);
  if (img.channels == 1) {
    for (size_t i = 0; i < npx; ++i) out.pixels[3 * i] = out.pixels[3 * i + 1] = out.pixels[3 * i + 2] = img.pixels[i];
    return out;
  }
  // Pillow's paste-with-mask blend: (bg * (255 - a) + fg * a) / 255, rounded the way its DIV255 macro does
  for (size_t i = 0; i < npx; ++i) {
    const unsigned a = img.pixels[4 * i + 3];
    for (int k = 0; k < 3; ++k) {
      const unsigned t = bg[k] * (255 - a) + img.pixels[4 * i + k] * a + 128;
      out.pixels[3 * i + k] = static_cast<uint8_t>(((t >> 8) + t) >> 8);
    }
  }
  return out;
}

// ---- resize (Pillow's Resample.c) ----------------------------------------------------------------------------------

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kPrecisionBits = 32 - 8 - 2;  // 8 bits of result + 2 for coefficients that sum to more than 1 or are negative

double sinc_filter(double x) {
  if (x == 0.0) return 1.0;
  x = x * kPi;
  return std::sin(x) / x;
}

double filter_value(Filter f, double x) {
  switch (f) {
    case Filter::Box: return (x > -0.5 && x <= 0.5) ? 1.0 : 0.0;
    case Filter::Bilinear:
      if (x < 0.0) x = -x;
      return x < 1.0 ? 1.0 - x : 0.0;
    case Filter::Hamming:
      if (x < 0.0) x = -x;
      if (x == 0.0) return 1.0;
      if (x >= 1.0) return 0.0;
      x = x * kPi;
      return std::sin(x) / x * (0.54f + 0.46f * std::cos(x));  // float literals on purpose: same constants as Pillow
    case Filter::Bicubic: {
      const double a = -0.5;
      if (x < 0.0) x = -x;
      if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
      if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
      return 0.0;
    }
    case Filter::Lanczos:
      if (-3.0 <= x && x < 3.0) return sinc_filter(x) * sinc_filter(x / 3);
      return 0.0;
    default: return 0.0;
  }
}

double filter_support(Filter f) {
  switch (f) {
    case Filter::Box: return 0.5;
    case Filter::Bilinear: case Filter::Hamming: return 1.0;
    case Filter::Bicubic: return 2.0;
    default: return 3.0;
  }
}

struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;   // per output pixel: first input index, tap count
  std::vector<int32_t> k;    // out * ksize fixed-point weights
};

// The taps of the output pixels [first, first + count) (all of them by default). Every output pixel's taps depend on its own
// index only, so a window gets exactly the numbers the full set holds for those pixels.
Coeffs precompute_coeffs(int in_size, int out_size, Filter f, int first = 0, int count = -1) {
  if (count < 0) count = out_size - first;
  const double scale = static_cast<double>(static_cast<float>(in_size) - 0.0f) / out_size;
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = filter_support(f) * filterscale;
  Coeffs c;
  // Pillow allocates ceil(support)*2+1 taps; no window is ever wider than the input, so cap it there.
  c.ksize = static_cast<int>(std::min<double>(std::ceil(support) * 2 + 1, static_cast<double>(in_size)));
  c.bounds.resize(static_cast<size_t>(count) * 2);
  c.k.assign(static_cast<size_t>(count) * static_cast<size_t>(c.ksize), 0);
  std::vector<double> w(static_cast<size_t>(c.ksize));
  for (int i = 0; i < count; ++i) {
    const int xx = first + i;
    const double center = 0.0 + (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    if (xmax > c.ksize) xmax = c.ksize;
    if (xmax < 0) xmax = 0;
    double sum = 0.0;
    for (int x = 0; x < xmax; ++x) {
      w[static_cast<size_t>(x)] = filter_value(f, (x + xmin - center + 0.5) * ss);
      sum += w[static_cast<size_t>(x)];
    }
    int32_t* k = &c.k[static_cast<size_t>(i) * static_cast<size_t>(c.ksize)];
    for (int x = 0; x < xmax; ++x) {
      double v = w[static_cast<size_t>(x)];
      if (sum != 0.0) v /= sum;
      k[x] = v < 0 ? static_cast<int>(-0.5 + v * (1 << kPrecisionBits)) : static_cast<int>(0.5 + v * (1 << kPrecisionBits));
    }
    c.bounds[static_cast<size_t>(i) * 2] = xmin;
    c.bounds[static_cast<size_t>(i) * 2 + 1] = xmax;
  }
  return c;
}

inline uint8_t clip8(int32_t v) {
  const int32_t s = v >> kPrecisionBits;
  return static_cast<uint8_t>(s < 0 ? 0 : s > 255 ? 255 : s);
}

template <int C>
void resample_horizontal(const uint8_t* src, int src_w, int row_first, int rows, uint8_t* dst, int dst_w, const Coeffs& co) {
  for (int y = 0; y < rows; ++y) {
    const uint8_t* srow = src + static_cast<size_t>(y + row_first) * static_cast<size_t>(src_w) * C;
    uint8_t* drow = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * C;
    for (int xx = 0; xx < dst_w; ++xx) {
      const int xmin = co.bounds[static_cast<size_t>(xx) * 2], xcnt = co.bounds[static_cast<size_t>(xx) * 2 + 1];
      const int32_t* k = &co.k[static_cast<size_t>(xx) * static_cast<size_t>(co.ksize)];
      int32_t ss[C];
      for (int c = 0; c < C; ++c) ss[c] = 1 << (kPrecisionBits - 1);
      const uint8_t* s = srow + static_cast<size_t>(xmin) * C;
      for (int x = 0; x < xcnt; ++x)
        for (int c = 0; c < C; ++c) ss[c] += s[x * C + c] * k[x];
      for (int c = 0; c < C; ++c) drow[xx * C + c] = clip8(ss[c]);
    }
  }
}

void resample_vertical(const uint8_t* src, int width_c, uint8_t* dst, int dst_h, const Coeffs& co) {
  std::vector<int32_t> acc(static_cast<size_t>(width_c));
  for (int yy = 0; yy < dst_h; ++yy) {
    const int ymin = co.bounds[static_cast<size_t>(yy) * 2], ycnt = co.bounds[static_cast<size_t>(yy) * 2 + 1];
    const int32_t* k = &co.k[static_cast<size_t>(yy) * static_cast<size_t>(co.ksize)];
    std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
    for (int y = 0; y < ycnt; ++y) {
      const uint8_t* s = src + static_cast<size_t>(ymin + y) * static_cast<size_t>(width_c);
      const int32_t kv = k[y];
      for (int i = 0; i < width_c; ++i) acc[static_cast<size_t>(i)] += s[i] * kv;
    }
    uint8_t* d = dst + static_cast<size_t>(yy) * static_cast<size_t>(width_c);
    for (int i = 0; i < width_c; ++i) d[i] = clip8(acc[static_cast<size_t>(i)]);
  }
}

// Pillow's nearest-neighbour resize is an affine transform that samples at the pixel centre; the source position is
// accumulated in double (xo += scale), which can differ from a multiplication in the last bit, so it is reproduced.
std::vector<int> nearest_table(int in_size, int out_size, int first = 0, int count = -1) {
  if (count < 0) count = out_size - first;
  const double scale = static_cast<double>(static_cast<float>(in_size)) / out_size;
  std::vector<int> t(static_cast<size_t>(count));
  double o = 0.0 + scale * 0.5;
  for (int i = 0; i < first + count; ++i) {
    if (i >= first) t[static_cast<size_t>(i - first)] = std::min(in_size - 1, static_cast<int>(o));
    o += scale;
  }
  return t;
}

uint8_t muldiv255(unsigned a, unsigned b) {
  const unsigned t = a * b + 128;
  return static_cast<uint8_t>(((t >> 8) + t) >> 8);
}

// The window [x0, x0 + wn) x [y0, y0 + hn) of the image resized to ow x oh. Every output pixel is computed from its own taps (and,
// after the first pass, its own 8-bit intermediates), so the window equals the same rectangle cut out of the whole result; only
// the rows and columns it needs are ever computed or stored.
Image resize_plain(const Image& img, int ow, int oh, Filter f, int x0, int y0, int wn, int hn) {
  Image out;
  out.width = wn; out.height = hn; out.channels = img.channels;
  const size_t c = static_cast<size_t>(img.channels);
  out.pixels.resize(static_cast<size_t>(wn) * static_cast<size_t>(hn) * c);
  if (f == Filter::Nearest) {
    const std::vector<int> tx = nearest_table(img.width, ow, x0, wn), ty = nearest_table(img.height, oh, y0, hn);
    for (int y = 0; y < hn; ++y) {
      const uint8_t* srow = img.row(ty[static_cast<size_t>(y)]);
      uint8_t* drow = out.row(y);
      for (int x = 0; x < wn; ++x) std::memcpy(drow + static_cast<size_t>(x) * c, srow + static_cast<size_t>(tx[static_cast<size_t>(x)]) * c, c);
    }
    return out;
  }
  const bool need_h = ow != img.width, need_v = oh != img.height;
  // Pillow runs the vertical pass first when the height shrinks by more than twice as much as the width (the second
  // pass then works on fewer pixels). The two orders round differently, so the choice has to be the same.
  const bool horizontal_first = !((static_cast<int64_t>(img.height) - oh) > 0 && (static_cast<int64_t>(img.height) - oh) > (static_cast<int64_t>(img.width) - ow) * 2);  // 64 bit: ow can be huge
  Coeffs ch, cv;
  if (need_h) ch = precompute_coeffs(img.width, ow, f, x0, wn);
  if (need_v) cv = precompute_coeffs(img.height, oh, f, y0, hn);
  auto horizontal = [&](const uint8_t* src, int rows_first, int rows, uint8_t* dst) {
    switch (img.channels) {
      case 1: resample_horizontal<1>(src, img.width, rows_first, rows, dst, wn, ch); break;
      case 3: resample_horizontal<3>(src, img.width, rows_first, rows, dst, wn, ch); break;
      default: resample_horizontal<4>(src, img.width, rows_first, rows, dst, wn, ch); break;
    }
  };
  // Rows of `rows` (img.width pixels wide, hn rows) cut down to the columns of the window (no horizontal pass: ow == img.width).
  auto copy_columns = [&](const uint8_t* rows, uint8_t* dst) {
    for (int y = 0; y < hn; ++y)
      std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(wn) * c, rows + (static_cast<size_t>(y) * static_cast<size_t>(img.width) + static_cast<size_t>(x0)) * c, static_cast<size_t>(wn) * c);
  };
  std::vector<uint8_t> tmp;
  if (horizontal_first) {
    if (need_h) {
      // Only the source rows the vertical pass reads are filtered; its row bounds move to the temporary image.
      int first = y0, last = y0 + hn;
      if (need_v) {
        first = cv.bounds[0];
        last = cv.bounds[static_cast<size_t>(hn) * 2 - 2] + cv.bounds[static_cast<size_t>(hn) * 2 - 1];
        for (int i = 0; i < hn; ++i) cv.bounds[static_cast<size_t>(i) * 2] -= first;
      }
      tmp.resize(static_cast<size_t>(wn) * static_cast<size_t>(last - first) * c);
      horizontal(img.pixels.data(), first, last - first, tmp.data());
      if (need_v) resample_vertical(tmp.data(), wn * img.channels, out.pixels.data(), hn, cv);
      else std::memcpy(out.pixels.data(), tmp.data(), out.pixels.size());
    } else if (x0 == 0 && wn == img.width) {
      resample_vertical(img.pixels.data(), img.width * img.channels, out.pixels.data(), hn, cv);  // need_v is certain here
    } else {
      tmp.resize(static_cast<size_t>(img.width) * static_cast<size_t>(hn) * c);
      resample_vertical(img.pixels.data(), img.width * img.channels, tmp.data(), hn, cv);
      copy_columns(tmp.data(), out.pixels.data());
    }
  } else {
    // vertical first (need_v is certain here: the height shrinks), then the horizontal pass over the rows of the window
    tmp.resize(static_cast<size_t>(img.width) * static_cast<size_t>(hn) * c);
    resample_vertical(img.pixels.data(), img.width * img.channels, tmp.data(), hn, cv);
    if (need_h) horizontal(tmp.data(), 0, hn, out.pixels.data());
    else copy_columns(tmp.data(), out.pixels.data());
  }
  return out;
}

}  // namespace

Image resize_window(const Image& img, int ow, int oh, Filter f, int x0, int y0, int wn, int hn) {
  check_image(img, "resize");
  if (ow <= 0 || oh <= 0) fail("resize: target size must be positive");
  if (x0 < 0 || y0 < 0 || wn <= 0 || hn <= 0 || static_cast<int64_t>(x0) + wn > ow || static_cast<int64_t>(y0) + hn > oh) fail("resize: the window lies outside the resized image");
  if (static_cast<uint64_t>(wn) * static_cast<uint64_t>(hn) > (1ull << 28)) fail("resize: target size too large");
  if (ow == img.width && oh == img.height) return crop(img, x0, y0, wn, hn);
  if (img.channels != 4 || f == Filter::Nearest) return resize_plain(img, ow, oh, f, x0, y0, wn, hn);
  // RGBA: Pillow converts to premultiplied RGBa, resizes, and converts back.
  Image pm = img;
  const size_t npx = static_cast<size_t>(img.width) * static_cast<size_t>(img.height);
  for (size_t i = 0; i < npx; ++i) {
    const unsigned a = pm.pixels[4 * i + 3];
    for (int k = 0; k < 3; ++k) pm.pixels[4 * i + k] = muldiv255(pm.pixels[4 * i + k], a);
  }
  Image out = resize_plain(pm, ow, oh, f, x0, y0, wn, hn);
  const size_t onpx = static_cast<size_t>(wn) * static_cast<size_t>(hn);
  for (size_t i = 0; i < onpx; ++i) {
    const unsigned a = out.pixels[4 * i + 3];
    if (a == 0 || a == 255) continue;
    for (int k = 0; k < 3; ++k) out.pixels[4 * i + k] = static_cast<uint8_t>(std::min<unsigned>(255, 255u * out.pixels[4 * i + k] / a));
  }
  return out;
}

Image resize(const Image& img, int ow, int oh, Filter f) {
  check_image(img, "resize");
  if (ow <= 0 || oh <= 0) fail("resize: target size must be positive");
  if (static_cast<uint64_t>(ow) * static_cast<uint64_t>(oh) > (1ull << 28)) fail("resize: target size too large");
  if (ow == img.width && oh == img.height) return img;
  return resize_window(img, ow, oh, f, 0, 0, ow, oh);
}

Image resize_shorter_side(const Image& img, int size, Filter f) {
  check_image(img, "resize_shorter_side");
  if (size <= 0) fail("resize_shorter_side: size must be positive");
  const int64_t w = img.width, h = img.height;
  if ((w <= h && w == size) || (h <= w && h == size)) return img;
  const int64_t lng = static_cast<int64_t>(static_cast<double>(static_cast<int64_t>(size) * std::max(w, h)) / static_cast<double>(std::min(w, h)));  // int(size * long / short)
  const int64_t nw = w <= h ? size : lng, nh = w <= h ? lng : size;
  if (nw > 0x7fffffff || nh > 0x7fffffff) fail("resize_shorter_side: result too large");
  return resize(img, static_cast<int>(nw), static_cast<int>(nh), f);
}

Image crop(const Image& img, int x, int y, int w, int h) {
  check_image(img, "crop");
  if (w <= 0 || h <= 0 || x < 0 || y < 0 || static_cast<int64_t>(x) + w > img.width || static_cast<int64_t>(y) + h > img.height) fail("crop: rectangle outside the image");
  Image out;
  out.width = w; out.height = h; out.channels = img.channels;
  out.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(img.channels));
  for (int r = 0; r < h; ++r) std::memcpy(out.row(r), img.row(y + r) + static_cast<size_t>(x) * static_cast<size_t>(img.channels), out.stride());
  return out;
}

Image pad(const Image& img, int left, int top, int right, int bottom, std::array<uint8_t, 4> fill) {
  check_image(img, "pad");
  if (left < 0 || top < 0 || right < 0 || bottom < 0) fail("pad: negative border");
  const int64_t nw = static_cast<int64_t>(img.width) + left + right, nh = static_cast<int64_t>(img.height) + top + bottom;
  if (nw * nh > (1ll << 28)) fail("pad: result too large");
  Image out;
  out.width = static_cast<int>(nw); out.height = static_cast<int>(nh); out.channels = img.channels;
  const size_t c = static_cast<size_t>(img.channels);
  out.pixels.resize(static_cast<size_t>(nw) * static_cast<size_t>(nh) * c);
  for (size_t i = 0; i < out.pixels.size(); ++i) out.pixels[i] = fill[i % c];
  for (int r = 0; r < img.height; ++r) std::memcpy(out.row(r + top) + static_cast<size_t>(left) * c, img.row(r), img.stride());
  return out;
}

Image center_crop(const Image& img, int cw, int ch, uint8_t fill) {
  check_image(img, "center_crop");
  if (cw <= 0 || ch <= 0) fail("center_crop: size must be positive");
  Image src = img;
  if (cw > src.width || ch > src.height) {
    const int dw = std::max(0, cw - src.width), dh = std::max(0, ch - src.height);
    src = pad(src, dw / 2, dh / 2, (dw + 1) / 2, (dh + 1) / 2, {fill, fill, fill, fill});
  }
  auto offset = [](int dim, int crop_dim) {  // Python's round((dim - crop) / 2.0): halves go to the even neighbour
    const int diff = dim - crop_dim, q = diff / 2;
    return (diff & 1) ? q + (q & 1) : q;
  };
  return crop(src, offset(src.width, cw), offset(src.height, ch), cw, ch);
}

Letterbox letterbox(const Image& img, int size, Filter filter, std::array<uint8_t, 4> fill) {
  check_image(img, "letterbox");
  if (size <= 0) fail("letterbox: size must be positive");
  Letterbox lb;
  lb.scale = static_cast<double>(size) / std::max(img.width, img.height);
  lb.content_w = img.width >= img.height ? size : std::max(1, static_cast<int>(std::lround(img.width * lb.scale)));
  lb.content_h = img.height >= img.width ? size : std::max(1, static_cast<int>(std::lround(img.height * lb.scale)));
  const Image r = resize(img, lb.content_w, lb.content_h, filter);
  lb.offset_x = (size - lb.content_w) / 2;
  lb.offset_y = (size - lb.content_h) / 2;
  lb.image = pad(r, lb.offset_x, lb.offset_y, size - lb.content_w - lb.offset_x, size - lb.content_h - lb.offset_y, fill);
  return lb;
}

Letterbox pad_to_square(const Image& img, std::array<uint8_t, 4> fill) {
  check_image(img, "pad_to_square");
  Letterbox lb;
  const int side = std::max(img.width, img.height);
  lb.content_w = img.width; lb.content_h = img.height;
  lb.offset_x = (side - img.width) / 2; lb.offset_y = (side - img.height) / 2;
  lb.image = pad(img, lb.offset_x, lb.offset_y, side - img.width - lb.offset_x, side - img.height - lb.offset_y, fill);
  return lb;
}

Tensor to_tensor(const Image& img, std::array<float, 3> mean, std::array<float, 3> stdev, Layout layout) {
  check_image(img, "to_tensor");
  if (img.channels == 4) fail("to_tensor: convert RGBA with to_rgb first");
  const int64_t h = img.height, w = img.width, c = img.channels;
  Tensor t(layout == Layout::CHW ? std::vector<int64_t>{c, h, w} : std::vector<int64_t>{h, w, c});
  float* o = t.data();
  for (int64_t y = 0; y < h; ++y)
    for (int64_t x = 0; x < w; ++x)
      for (int64_t k = 0; k < c; ++k) {
        // same operation order as torchvision (ToTensor: float32 / 255, Normalize: (x - mean) / std)
        const float v = static_cast<float>(img.pixels[static_cast<size_t>((y * w + x) * c + k)]) / 255.0f;
        const float r = (v - mean[static_cast<size_t>(k)]) / stdev[static_cast<size_t>(k)];
        o[layout == Layout::CHW ? (k * h + y) * w + x : (y * w + x) * c + k] = r;
      }
  return t;
}

bool parse_preset(const std::string& name, Preset* out) {
  static const struct { const char* n; Preset p; } table[] = {{"imagenet", Preset::ImageNet}, {"clip", Preset::Clip}, {"half", Preset::Half}, {"raw01", Preset::Raw01}};
  for (const auto& e : table) if (name == e.n) { *out = e.p; return true; }
  return false;
}

Tensor preprocess(const Image& img, Preset preset, int size, Layout layout) {
  if (size <= 0) fail("preprocess: size must be positive");
  const Image rgb = to_rgb(img);
  switch (preset) {
    case Preset::ImageNet:
      return to_tensor(center_crop(resize_shorter_side(rgb, static_cast<int>(static_cast<int64_t>(size) * 8 / 7), Filter::Bilinear), size),
                       {0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f}, layout);
    case Preset::Clip:
      return to_tensor(center_crop(resize_shorter_side(rgb, size, Filter::Bicubic), size),
                       {0.48145466f, 0.4578275f, 0.40821073f}, {0.26862954f, 0.26130258f, 0.27577711f}, layout);
    case Preset::Half: return to_tensor(resize(rgb, size, size, Filter::Bilinear), {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, layout);
    default: return to_tensor(resize(rgb, size, size, Filter::Bilinear), {0, 0, 0}, {1, 1, 1}, layout);
  }
}

}  // namespace aic::io
