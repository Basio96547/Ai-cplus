// JPEG decoder, see jpeg.h. The numerical parts (IDCTs, upsampling, colour conversion) follow libjpeg-turbo's C code
// (jidctint.c, jidctred.c, jdsample.c, jdcolor.c) operation by operation, because the goal is bit-identical pixels.
// Where libjpeg tolerates corruption with a warning (bad Huffman codes, runs past the block, missing restart markers,
// short entropy data) this decoder throws: for training data a loud failure beats a silently damaged picture.
#include "io/jpeg.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace aic::io {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("jpeg: " + msg); }

constexpr int kFastBits = 10;      // Huffman lookahead table size (codes up to this length decode with one lookup)
constexpr int kMaxScans = 256;     // a legitimate progressive file has 10..40; the cap bounds the work of hostile files
constexpr int kMaxBlocksInMcu = 10;  // T.81 limit for interleaved scans (libjpeg: D_MAX_BLOCKS_IN_MCU)

// zigzag index -> position in the natural (row-major) 8x8 block
constexpr uint8_t kNatural[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
                                  41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
                                  30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

inline int ceil_div(int64_t a, int64_t b) { return static_cast<int>((a + b - 1) / b); }

// ---------------------------------------------------------------------------------------------------------------------
// Sample range limiting exactly like libjpeg's post-IDCT table: the index is the IDCT result masked to 10 bits, so values
// far out of range wrap the way libjpeg's do (they can only come from corrupt coefficients).
struct RangeTable {
  uint8_t t[1024];
  RangeTable() {
    for (int x = 0; x < 128; ++x) t[x] = static_cast<uint8_t>(x + 128);
    for (int x = 128; x < 512; ++x) t[x] = 255;
    for (int x = 512; x < 896; ++x) t[x] = 0;
    for (int x = 896; x < 1024; ++x) t[x] = static_cast<uint8_t>(x - 896);
  }
};
const RangeTable& range_table() {
  static const RangeTable r;
  return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// Inverse DCTs. All arithmetic is 64-bit so corrupt coefficients can never overflow (undefined behaviour); for every
// valid stream the values are the same as libjpeg's 32-bit ones.
constexpr int CONST_BITS = 13, PASS1_BITS = 2;
constexpr int64_t fix(double x) { return static_cast<int64_t>(x * (1 << CONST_BITS) + 0.5); }
constexpr int64_t F_0_211 = fix(0.211164243), F_0_298 = fix(0.298631336), F_0_390 = fix(0.390180644),
                  F_0_509 = fix(0.509795579), F_0_541 = fix(0.541196100), F_0_601 = fix(0.601344887),
                  F_0_720 = fix(0.720959822), F_0_765 = fix(0.765366865), F_0_850 = fix(0.850430095),
                  F_0_899 = fix(0.899976223), F_1_061 = fix(1.061594337), F_1_175 = fix(1.175875602),
                  F_1_272 = fix(1.272758580), F_1_451 = fix(1.451774981), F_1_501 = fix(1.501321110),
                  F_1_847 = fix(1.847759065), F_1_961 = fix(1.961570560), F_2_053 = fix(2.053119869),
                  F_2_172 = fix(2.172734803), F_2_562 = fix(2.562915447), F_3_072 = fix(3.072711026),
                  F_3_624 = fix(3.624509785);
static_assert(F_0_298 == 2446 && F_1_175 == 9633 && F_3_072 == 25172 && F_3_624 == 29692 && F_0_720 == 5906 &&
                  F_1_272 == 10426,
              "fixed-point constants must equal the ones in libjpeg");

inline int64_t descale(int64_t x, int n) { return (x + (int64_t{1} << (n - 1))) >> n; }

// one 8-point pass of jidctint.c: eight inputs, eight not yet descaled outputs
inline void islow_1d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d4, int64_t d5, int64_t d6, int64_t d7,
                     int64_t o[8]) {
  int64_t z1 = (d2 + d6) * F_0_541;
  int64_t tmp2 = z1 + d6 * -F_1_847;
  int64_t tmp3 = z1 + d2 * F_0_765;
  int64_t tmp0 = (d0 + d4) << CONST_BITS;
  int64_t tmp1 = (d0 - d4) << CONST_BITS;
  const int64_t t10 = tmp0 + tmp3, t13 = tmp0 - tmp3, t11 = tmp1 + tmp2, t12 = tmp1 - tmp2;
  tmp0 = d7;
  tmp1 = d5;
  tmp2 = d3;
  tmp3 = d1;
  z1 = tmp0 + tmp3;
  int64_t z2 = tmp1 + tmp2, z3 = tmp0 + tmp2, z4 = tmp1 + tmp3;
  const int64_t z5 = (z3 + z4) * F_1_175;
  tmp0 *= F_0_298;
  tmp1 *= F_2_053;
  tmp2 *= F_3_072;
  tmp3 *= F_1_501;
  z1 *= -F_0_899;
  z2 *= -F_2_562;
  z3 *= -F_1_961;
  z4 *= -F_0_390;
  z3 += z5;
  z4 += z5;
  tmp0 += z1 + z3;
  tmp1 += z2 + z4;
  tmp2 += z2 + z3;
  tmp3 += z1 + z4;
  o[0] = t10 + tmp3;
  o[7] = t10 - tmp3;
  o[1] = t11 + tmp2;
  o[6] = t11 - tmp2;
  o[2] = t12 + tmp1;
  o[5] = t12 - tmp1;
  o[3] = t13 + tmp0;
  o[4] = t13 - tmp0;
}

// 8x8 -> 8x8 (jpeg_idct_islow). in: natural order coefficients, q: natural order quantisation table.
void idct8(const int16_t* in, const uint16_t* q, uint8_t* out, int stride) {
  const uint8_t* lim = range_table().t;
  int64_t ws[64];
  int64_t o[8];
  for (int c = 0; c < 8; ++c) {
    const int16_t* ip = in + c;
    const uint16_t* qp = q + c;
    int64_t* wp = ws + c;
    if ((ip[8] | ip[16] | ip[24] | ip[32] | ip[40] | ip[48] | ip[56]) == 0) {  // only DC: same result as the full path
      const int64_t dc = (int64_t{ip[0]} * qp[0]) * (1 << PASS1_BITS);
      for (int r = 0; r < 8; ++r) wp[8 * r] = dc;
      continue;
    }
    islow_1d(int64_t{ip[0]} * qp[0], int64_t{ip[8]} * qp[8], int64_t{ip[16]} * qp[16], int64_t{ip[24]} * qp[24],
             int64_t{ip[32]} * qp[32], int64_t{ip[40]} * qp[40], int64_t{ip[48]} * qp[48], int64_t{ip[56]} * qp[56], o);
    for (int r = 0; r < 8; ++r) wp[8 * r] = descale(o[r], CONST_BITS - PASS1_BITS);
  }
  for (int r = 0; r < 8; ++r) {
    const int64_t* w = ws + 8 * r;
    uint8_t* op = out + static_cast<ptrdiff_t>(r) * stride;
    if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0) {
      const uint8_t v = lim[descale(w[0], PASS1_BITS + 3) & 1023];
      std::memset(op, v, 8);
      continue;
    }
    islow_1d(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], o);
    for (int x = 0; x < 8; ++x) op[x] = lim[descale(o[x], CONST_BITS + PASS1_BITS + 3) & 1023];
  }
}

// 8x8 -> 4x4 (jpeg_idct_4x4 from jidctred.c). Row 4 / column 4 of the input are not used.
inline void red4_1d(int64_t d0, int64_t d1, int64_t d2, int64_t d3, int64_t d5, int64_t d6, int64_t d7, int64_t o[4]) {
  const int64_t tmp0e = d0 << (CONST_BITS + 1);
  const int64_t tmp2e = d2 * F_1_847 + d6 * -F_0_765;
  const int64_t t10 = tmp0e + tmp2e, t12 = tmp0e - tmp2e;
  const int64_t tmp0 = d7 * -F_0_211 + d5 * F_1_451 + d3 * -F_2_172 + d1 * F_1_061;
  const int64_t tmp2 = d7 * -F_0_509 + d5 * -F_0_601 + d3 * F_0_899 + d1 * F_2_562;
  o[0] = t10 + tmp2;
  o[3] = t10 - tmp2;
  o[1] = t12 + tmp0;
  o[2] = t12 - tmp0;
}
void idct4(const int16_t* in, const uint16_t* q, uint8_t* out, int stride) {
  const uint8_t* lim = range_table().t;
  int64_t ws[32];  // 4 rows x 8 columns
  int64_t o[4];
  for (int c = 0; c < 8; ++c) {
    if (c == 4) continue;
    const int16_t* ip = in + c;
    const uint16_t* qp = q + c;
    if ((ip[8] | ip[16] | ip[24] | ip[40] | ip[48] | ip[56]) == 0) {
      const int64_t dc = (int64_t{ip[0]} * qp[0]) * (1 << PASS1_BITS);
      for (int r = 0; r < 4; ++r) ws[8 * r + c] = dc;
      continue;
    }
    red4_1d(int64_t{ip[0]} * qp[0], int64_t{ip[8]} * qp[8], int64_t{ip[16]} * qp[16], int64_t{ip[24]} * qp[24],
            int64_t{ip[40]} * qp[40], int64_t{ip[48]} * qp[48], int64_t{ip[56]} * qp[56], o);
    for (int r = 0; r < 4; ++r) ws[8 * r + c] = descale(o[r], CONST_BITS - PASS1_BITS + 1);
  }
  for (int r = 0; r < 4; ++r) {
    const int64_t* w = ws + 8 * r;
    uint8_t* op = out + static_cast<ptrdiff_t>(r) * stride;
    if ((w[1] | w[2] | w[3] | w[5] | w[6] | w[7]) == 0) {
      std::memset(op, lim[descale(w[0], PASS1_BITS + 3) & 1023], 4);
      continue;
    }
    red4_1d(w[0], w[1], w[2], w[3], w[5], w[6], w[7], o);
    for (int x = 0; x < 4; ++x) op[x] = lim[descale(o[x], CONST_BITS + PASS1_BITS + 3 + 1) & 1023];
  }
}

// 8x8 -> 2x2 (jpeg_idct_2x2). Only rows / columns 0, 1, 3, 5, 7 are used.
inline void red2_1d(int64_t d0, int64_t d1, int64_t d3, int64_t d5, int64_t d7, int64_t o[2]) {
  const int64_t t10 = d0 << (CONST_BITS + 2);
  const int64_t tmp0 = d7 * -F_0_720 + d5 * F_0_850 + d3 * -F_1_272 + d1 * F_3_624;
  o[0] = t10 + tmp0;
  o[1] = t10 - tmp0;
}
void idct2(const int16_t* in, const uint16_t* q, uint8_t* out, int stride) {
  const uint8_t* lim = range_table().t;
  int64_t ws[16];  // 2 rows x 8 columns
  int64_t o[2];
  for (int c = 0; c < 8; ++c) {
    if (c == 2 || c == 4 || c == 6) continue;
    const int16_t* ip = in + c;
    const uint16_t* qp = q + c;
    if ((ip[8] | ip[24] | ip[40] | ip[56]) == 0) {
      const int64_t dc = (int64_t{ip[0]} * qp[0]) * (1 << PASS1_BITS);
      ws[c] = dc;
      ws[8 + c] = dc;
      continue;
    }
    red2_1d(int64_t{ip[0]} * qp[0], int64_t{ip[8]} * qp[8], int64_t{ip[24]} * qp[24], int64_t{ip[40]} * qp[40],
            int64_t{ip[56]} * qp[56], o);
    ws[c] = descale(o[0], CONST_BITS - PASS1_BITS + 2);
    ws[8 + c] = descale(o[1], CONST_BITS - PASS1_BITS + 2);
  }
  for (int r = 0; r < 2; ++r) {
    const int64_t* w = ws + 8 * r;
    uint8_t* op = out + static_cast<ptrdiff_t>(r) * stride;
    if ((w[1] | w[3] | w[5] | w[7]) == 0) {
      std::memset(op, lim[descale(w[0], PASS1_BITS + 3) & 1023], 2);
      continue;
    }
    red2_1d(w[0], w[1], w[3], w[5], w[7], o);
    op[0] = lim[descale(o[0], CONST_BITS + PASS1_BITS + 3 + 2) & 1023];
    op[1] = lim[descale(o[1], CONST_BITS + PASS1_BITS + 3 + 2) & 1023];
  }
}

// 8x8 -> 1x1: the DC term only (jpeg_idct_1x1)
inline uint8_t idct_dc_value(int64_t dc_dequantised) { return range_table().t[descale(dc_dequantised, 3) & 1023]; }

// ---------------------------------------------------------------------------------------------------------------------
// Huffman tables
struct HuffSpec {
  bool present = false;
  uint8_t counts[17] = {};  // counts[1..16]
  uint8_t symbols[256] = {};
  int nsym = 0;
};

struct HuffDecode {
  bool present = false;
  uint16_t fast[1 << kFastBits];  // (code length << 8) | symbol, 0 when the code is longer than kFastBits
  int32_t maxcode[18];            // largest code of each length, -1 when there is none
  int32_t valoff[17];             // symbol index = code + valoff[length]
  uint8_t symbols[256];

  void build(const HuffSpec& s, bool is_dc) {
    std::memset(fast, 0, sizeof(fast));
    std::memset(symbols, 0, sizeof(symbols));
    std::memcpy(symbols, s.symbols, static_cast<size_t>(s.nsym));
    if (is_dc)
      for (int i = 0; i < s.nsym; ++i)
        if (s.symbols[i] > 15) fail("bad DC Huffman table (symbol above 15)");
    int32_t code = 0;
    int k = 0;
    maxcode[0] = -1;
    for (int len = 1; len <= 16; ++len) {
      const int n = s.counts[len];
      valoff[len] = k - code;
      if (n == 0) {
        maxcode[len] = -1;
      } else {
        for (int i = 0; i < n; ++i, ++code, ++k) {
          if (code >= (int32_t{1} << len)) fail("bad Huffman table (code space overflow)");
          if (len <= kFastBits) {
            const int shift = kFastBits - len;
            const int base = code << shift;
            const uint16_t e = static_cast<uint16_t>((len << 8) | s.symbols[k]);
            for (int j = 0; j < (1 << shift); ++j) fast[base + j] = e;
          }
        }
        maxcode[len] = code - 1;
      }
      code <<= 1;
    }
    maxcode[17] = 0x7fffffff;
    present = true;
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Entropy-coded data reader. Bits sit right-aligned in a 64-bit accumulator. Reaching a marker or the end of the data
// appends zero bits (counted in virt) so the hot loops never need a bounds check; the caller tests starved() once per
// MCU and throws when more bits were consumed than the file really held.
struct BitReader {
  const uint8_t* p = nullptr;
  const uint8_t* end = nullptr;
  uint64_t acc = 0;
  int nbits = 0;
  int virt = 0;
  bool done = false;

  void start(const uint8_t* b, const uint8_t* e) {
    p = b;
    end = e;
    acc = 0;
    nbits = 0;
    virt = 0;
    done = false;
  }
  bool starved() const { return nbits < virt; }

  // makes nbits >= 32 (call when nbits < 32)
  void fill() {
    if (!done) {
      if (end - p >= 8) {
        uint64_t w = 0;
        for (int i = 0; i < 8; ++i) w = (w << 8) | p[i];  // compiles to one load + bswap
        const uint64_t x = ~w;
        if (((x - 0x0101010101010101ull) & ~x & 0x8080808080808080ull) == 0) {  // no 0xFF byte among the eight
          int nb = (64 - nbits) >> 3;
          if (nb > 7) nb = 7;
          if (nb > 0) {
            acc = (acc << (8 * nb)) | (w >> (64 - 8 * nb));
            p += nb;
            nbits += 8 * nb;
          }
          return;
        }
      }
      while (nbits <= 56) {
        if (p >= end) {
          done = true;
          break;
        }
        const uint8_t b = *p;
        if (b != 0xFF) {
          acc = (acc << 8) | b;
          nbits += 8;
          ++p;
          continue;
        }
        const uint8_t* q = p + 1;
        while (q < end && *q == 0xFF) ++q;  // fill bytes
        if (q >= end) {                     // lone 0xFF at the very end
          done = true;
          break;
        }
        if (*q == 0) {  // stuffed 0xFF data byte
          acc = (acc << 8) | 0xFF;
          nbits += 8;
          p = q + 1;
          continue;
        }
        p = q - 1;  // a marker: leave p on its 0xFF
        done = true;
        break;
      }
    }
    while (nbits < 32) {
      acc <<= 8;
      nbits += 8;
      virt += 8;
    }
  }
  inline void ensure(int n) {
    if (nbits < n) fill();
  }
  // n in 0..16, after ensure(n)
  inline uint32_t bits(int n) {
    nbits -= n;
    return static_cast<uint32_t>((acc >> nbits) & ((uint64_t{1} << n) - 1));
  }
  inline uint32_t bit() {
    ensure(1);
    return bits(1);
  }
  // s in 1..15: s raw bits as a signed value (T.81 F.2.2.1 EXTEND)
  inline int receive_extend(int s) {
    const int v = static_cast<int>(bits(s));
    return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v;
  }
  // needs nbits >= 16 on entry
  inline int decode(const HuffDecode& t) {
    const uint32_t look = static_cast<uint32_t>((acc >> (nbits - 16)) & 0xFFFF);
    const uint16_t e = t.fast[look >> (16 - kFastBits)];
    if (e) {
      nbits -= e >> 8;
      return e & 0xFF;
    }
    for (int len = kFastBits + 1; len <= 16; ++len) {  // codes longer than the lookahead
      const int32_t code = static_cast<int32_t>(look >> (16 - len));
      if (code <= t.maxcode[len]) {
        nbits -= len;
        return t.symbols[static_cast<unsigned>(code + t.valoff[len]) & 255];
      }
    }
    fail("invalid Huffman code in entropy-coded data");
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Colour conversion tables of jdcolor.c
struct YccTables {
  int32_t cr_r[256], cb_b[256], cr_g[256], cb_g[256];
  YccTables() {
    constexpr int SCALEBITS = 16;
    constexpr int32_t ONE_HALF = 1 << (SCALEBITS - 1);
    auto FIX = [](double x) { return static_cast<int32_t>(x * (1 << SCALEBITS) + 0.5); };
    for (int i = 0, x = -128; i < 256; ++i, ++x) {
      cr_r[i] = (FIX(1.40200) * x + ONE_HALF) >> SCALEBITS;
      cb_b[i] = (FIX(1.77200) * x + ONE_HALF) >> SCALEBITS;
      cr_g[i] = -FIX(0.71414) * x;
      cb_g[i] = -FIX(0.34414) * x + ONE_HALF;
    }
  }
};
const YccTables& ycc_tables() {
  static const YccTables t;
  return t;
}
inline uint8_t clamp8(int v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

// Pillow's MULDIV255
inline int muldiv255(int a, int b) {
  const int tmp = a * b + 128;
  return ((tmp >> 8) + tmp) >> 8;
}
// Pillow's cmyk2rgb for ink amounts (c, m, y, k all "amount of ink", 255 = full)
inline void ink_to_rgb(int c, int m, int y, int k, uint8_t* out) {
  const int nk = 255 - k;
  out[0] = clamp8(nk - muldiv255(c, nk));
  out[1] = clamp8(nk - muldiv255(m, nk));
  out[2] = clamp8(nk - muldiv255(y, nk));
}

// ---------------------------------------------------------------------------------------------------------------------
// EXIF: returns the orientation (1..8) or 0 when the data holds none. d points just behind "Exif\0\0".
int exif_orientation(const uint8_t* d, size_t n) {
  if (n < 8) return 0;
  bool le;
  if (d[0] == 'I' && d[1] == 'I')
    le = true;
  else if (d[0] == 'M' && d[1] == 'M')
    le = false;
  else
    return 0;
  auto r16 = [&](size_t o) -> uint32_t { return le ? (d[o] | (d[o + 1] << 8)) : ((d[o] << 8) | d[o + 1]); };
  auto r32 = [&](size_t o) -> uint32_t {
    return le ? (static_cast<uint32_t>(d[o]) | (static_cast<uint32_t>(d[o + 1]) << 8) |
                 (static_cast<uint32_t>(d[o + 2]) << 16) | (static_cast<uint32_t>(d[o + 3]) << 24))
              : ((static_cast<uint32_t>(d[o]) << 24) | (static_cast<uint32_t>(d[o + 1]) << 16) |
                 (static_cast<uint32_t>(d[o + 2]) << 8) | d[o + 3]);
  };
  if (r16(2) != 42) return 0;
  const size_t off = r32(4);
  if (off > n - 2) return 0;
  size_t count = r16(off);
  count = std::min(count, (n - off - 2) / 12);
  for (size_t i = 0; i < count; ++i) {
    const size_t e = off + 2 + 12 * i;
    if (r16(e) != 0x0112) continue;
    const uint32_t type = r16(e + 2);
    uint32_t v = 0;
    if (type == 3 || type == 8)
      v = r16(e + 8);
    else if (type == 4 || type == 9)
      v = r32(e + 8);
    else if (type == 1 || type == 7)
      v = d[e + 8];
    return (v >= 1 && v <= 8) ? static_cast<int>(v) : 0;
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------------
enum class Up { Full, H2V1Fancy, H2V2Fancy, H1V2Fancy, Replicate };
enum class Space { Gray, YCbCr, RGB, CMYK, YCCK };

struct Comp {
  int id = 0, h = 1, v = 1, tq = 0;
  int wb = 0, hb = 0;      // blocks that hold real samples (full size grid)
  int ds = 8;              // IDCT output size: 8, 4, 2 or 1
  int dsw = 0, dsh = 0;    // real samples per row / column at this scale
  int stride = 0;          // plane row length (wb * ds)
  Up up = Up::Full;
  int hexp = 1, vexp = 1;  // replication factors for Up::Replicate
  std::vector<uint8_t> plane;
  std::vector<int16_t> coef;  // progressive only: wb * hb blocks in natural order
  uint16_t quant[64] = {};
  bool latched = false;
  bool seen = false;       // sequential: a scan has delivered this component
  int8_t bits[64];         // progressive: Al of the last scan that delivered each coefficient, -1 = none yet
};

struct ScanComp {
  int ci = 0;
  const HuffDecode* dc = nullptr;
  const HuffDecode* ac = nullptr;
  int H = 1, V = 1;
};
struct Scan {
  int ns = 0;
  ScanComp c[4];
  int ss = 0, se = 63, ah = 0, al = 0;
  int mcus_x = 0, mcus_y = 0;
};

class Decoder {
 public:
  Decoder(const uint8_t* data, size_t size, int scale_denom, size_t max_pixels)
      : d_(data), n_(size), denom_(scale_denom), max_pixels_(max_pixels) {}

  // Parses everything before the first SOS; pos_ ends up just behind the SOS marker.
  void read_headers() {
    if (n_ < 4 || d_[0] != 0xFF || d_[1] != 0xD8) fail("not a JPEG file (no SOI marker)");
    pos_ = 2;
    for (;;) {
      if (pos_ >= n_) fail("truncated file: no scan found");
      if (d_[pos_] != 0xFF) fail("bad marker: expected 0xFF at offset " + std::to_string(pos_));
      while (pos_ < n_ && d_[pos_] == 0xFF) ++pos_;
      if (pos_ >= n_) fail("truncated file: no scan found");
      const uint8_t m = d_[pos_++];
      if (m == 0xDA) {
        if (!have_frame_) fail("scan before frame header (SOF)");
        return;
      }
      if (m == 0xD9) fail("no image data (EOI before the first scan)");
      handle_marker(m);
    }
  }

  JpegInfo info() const {
    JpegInfo i;
    i.width = width_;
    i.height = height_;
    i.components = static_cast<int>(comps_.size());
    i.channels = i.components == 1 ? 1 : 3;
    i.progressive = progressive_;
    i.exif_orientation = orientation_;
    return i;
  }

  JpegImage decode() {
    read_headers();
    setup_geometry();
    plausibility_check();
    allocate();
    int nscans = 0;
    for (;;) {
      if (++nscans > kMaxScans) fail("too many scans");
      Scan sc = read_sos();
      decode_scan(sc);
      if (image_complete()) break;
      if (!next_scan()) break;
    }
    if (!image_complete()) fail(progressive_ ? "incomplete progressive image (the scans do not refine every coefficient fully)"
                                             : "missing scan data for some component");
    if (progressive_) idct_progressive();
    return emit();
  }

 private:
  const uint8_t* d_;
  size_t n_;
  int denom_;
  size_t max_pixels_;
  size_t pos_ = 0;

  // frame
  bool have_frame_ = false;
  bool progressive_ = false;
  int width_ = 0, height_ = 0;
  std::vector<Comp> comps_;
  int hmax_ = 1, vmax_ = 1, mcus_x_ = 0, mcus_y_ = 0;
  int min_ds_ = 8, out_w_ = 0, out_h_ = 0;
  // tables
  uint16_t qtab_[4][64] = {};
  bool qpresent_[4] = {};
  HuffDecode dc_[4], ac_[4];
  int restart_interval_ = 0;
  // markers
  bool saw_jfif_ = false, saw_adobe_ = false;
  int adobe_transform_ = 0;
  int orientation_ = 1;
  bool have_orientation_ = false;
  // scan state
  int pred_[4] = {};
  uint32_t eobrun_ = 0;
  Space space_ = Space::Gray;
  size_t sos_data_ = 0;  // start of the entropy-coded data of the current scan
  const uint8_t* scan_end_ = nullptr;

  // ------------------------------------------------------------------------------------------------ marker segments
  void handle_marker(uint8_t m) {
    switch (m) {
      case 0x01:
      case 0xD0: case 0xD1: case 0xD2: case 0xD3: case 0xD4: case 0xD5: case 0xD6: case 0xD7:
        return;  // markers without a length field
      case 0xD8:
        fail("unexpected SOI marker inside the file");
      case 0xC3: case 0xC7: case 0xCB: case 0xCF:
        fail("lossless JPEG is not supported");
      case 0xC5: case 0xC6: case 0xCD: case 0xCE:
        fail("differential / hierarchical JPEG is not supported");
      case 0xC9: case 0xCA: case 0xCC:
        fail("arithmetic-coded JPEG is not supported");
      case 0xDE: case 0xDF:
        fail("hierarchical JPEG is not supported");
      case 0xC0: case 0xC1: case 0xC2: case 0xC4: case 0xDB: case 0xDC: case 0xDD: case 0xFE:
        break;
      default:
        if (m >= 0xE0 && m <= 0xEF) break;
        fail("bad or unsupported marker 0xFF" + hex(m));  // reserved codes (RES, JPGn) and stray SOS
    }
    // the remaining markers carry a length
    if (pos_ + 2 > n_) fail("truncated segment (marker 0x" + hex(m) + ")");
    const size_t len = (static_cast<size_t>(d_[pos_]) << 8) | d_[pos_ + 1];
    if (len < 2 || pos_ + len > n_) fail("truncated or malformed segment (marker 0x" + hex(m) + ")");
    const uint8_t* s = d_ + pos_ + 2;
    const size_t sl = len - 2;
    pos_ += len;
    if (m >= 0xE0 && m <= 0xEF) return app(m, s, sl);
    switch (m) {
      case 0xFE: case 0xDC:  // COM, DNL
        return;
      case 0xDB:
        return dqt(s, sl);
      case 0xC4:
        return dht(s, sl);
      case 0xDD:
        if (sl != 2) fail("bad DRI segment");
        restart_interval_ = (s[0] << 8) | s[1];
        return;
      case 0xC0: case 0xC1: case 0xC2:
        return sof(m, s, sl);
      case 0xDA:
        fail("internal: SOS handled by the caller");
      default:
        fail("bad or unsupported marker 0xFF" + hex(m));
    }
  }
  static std::string hex(unsigned v) {
    static const char* digits = "0123456789ABCDEF";
    std::string r;
    r += digits[(v >> 4) & 15];
    r += digits[v & 15];
    return r;
  }

  void app(uint8_t m, const uint8_t* s, size_t sl) {
    if (m == 0xE0 && sl >= 5 && std::memcmp(s, "JFIF\0", 5) == 0) saw_jfif_ = true;
    if (m == 0xEE && sl >= 12 && std::memcmp(s, "Adobe", 5) == 0) {
      saw_adobe_ = true;
      adobe_transform_ = s[11];
    }
    if (m == 0xE1 && !have_orientation_ && sl > 6 && std::memcmp(s, "Exif\0\0", 6) == 0) {
      const int o = exif_orientation(s + 6, sl - 6);
      if (o != 0) {
        orientation_ = o;
        have_orientation_ = true;
      }
    }
  }

  void dqt(const uint8_t* s, size_t sl) {
    while (sl > 0) {
      const int pq = s[0] >> 4, tq = s[0] & 15;
      ++s;
      --sl;
      if (pq > 1 || tq > 3) fail("bad DQT segment");
      const size_t need = pq ? 128 : 64;
      if (sl < need) fail("truncated DQT segment");
      for (int i = 0; i < 64; ++i) qtab_[tq][kNatural[i]] = pq ? static_cast<uint16_t>((s[2 * i] << 8) | s[2 * i + 1]) : s[i];
      qpresent_[tq] = true;
      s += need;
      sl -= need;
    }
  }

  void dht(const uint8_t* s, size_t sl) {
    while (sl >= 17) {
      const int tc = s[0] >> 4, th = s[0] & 15;
      if (tc > 1 || th > 3) fail("bad DHT segment (table class or id)");
      HuffSpec spec;
      int total = 0;
      for (int i = 1; i <= 16; ++i) {
        spec.counts[i] = s[i];
        total += s[i];
      }
      if (total > 256 || static_cast<size_t>(total) > sl - 17) fail("bad DHT segment (symbol count)");
      std::memcpy(spec.symbols, s + 17, static_cast<size_t>(total));
      spec.nsym = total;
      (tc ? ac_[th] : dc_[th]).build(spec, tc == 0);
      s += 17 + total;
      sl -= 17 + static_cast<size_t>(total);
    }
    if (sl != 0) fail("bad DHT segment length");
  }

  void sof(uint8_t m, const uint8_t* s, size_t sl) {
    if (have_frame_) fail("more than one frame header (SOF)");
    if (sl < 6) fail("truncated SOF segment");
    if (s[0] != 8) fail(s[0] == 12 ? "12-bit JPEG is not supported" : "unsupported sample precision " + std::to_string(s[0]));
    height_ = (s[1] << 8) | s[2];
    width_ = (s[3] << 8) | s[4];
    const int nf = s[5];
    if (width_ == 0 || height_ == 0) fail("zero image width or height (DNL-defined heights are not supported)");
    if (nf != 1 && nf != 3 && nf != 4) fail("unsupported number of components: " + std::to_string(nf));
    if (sl != 6 + 3 * static_cast<size_t>(nf)) fail("bad SOF segment length");
    if (static_cast<uint64_t>(width_) * static_cast<uint64_t>(height_) > max_pixels_)
      fail("image too large: " + std::to_string(width_) + "x" + std::to_string(height_) + " exceeds max_pixels " +
           std::to_string(max_pixels_));
    comps_.assign(static_cast<size_t>(nf), Comp());
    for (int i = 0; i < nf; ++i) {
      Comp& c = comps_[static_cast<size_t>(i)];
      c.id = s[6 + 3 * i];
      c.h = s[7 + 3 * i] >> 4;
      c.v = s[7 + 3 * i] & 15;
      c.tq = s[8 + 3 * i];
      if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4) fail("bad sampling factors");
      if (c.tq > 3) fail("bad quantisation table selector");
      for (int j = 0; j < i; ++j)
        if (comps_[static_cast<size_t>(j)].id == c.id) fail("duplicate component id");
      std::memset(c.bits, -1, sizeof(c.bits));
    }
    progressive_ = (m == 0xC2);
    have_frame_ = true;
    hmax_ = vmax_ = 1;
    for (const Comp& c : comps_) {
      hmax_ = std::max(hmax_, c.h);
      vmax_ = std::max(vmax_, c.v);
    }
    for (const Comp& c : comps_)
      if (hmax_ % c.h != 0 || vmax_ % c.v != 0)
        fail("fractional sampling ratios are not supported (libjpeg rejects them as well)");
  }

  // ------------------------------------------------------------------------------------------------------ geometry
  void setup_geometry() {
    if (denom_ != 1 && denom_ != 2 && denom_ != 4 && denom_ != 8) fail("scale_denom must be 1, 2, 4 or 8");
    min_ds_ = 8 / denom_;
    mcus_x_ = ceil_div(width_, 8 * hmax_);
    mcus_y_ = ceil_div(height_, 8 * vmax_);
    out_w_ = ceil_div(int64_t{width_} * min_ds_, 8);
    out_h_ = ceil_div(int64_t{height_} * min_ds_, 8);
    const bool fancy = min_ds_ > 1;
    for (Comp& c : comps_) {
      c.wb = ceil_div(int64_t{width_} * c.h, int64_t{hmax_} * 8);
      c.hb = ceil_div(int64_t{height_} * c.v, int64_t{vmax_} * 8);
      // libjpeg gives subsampled components a larger IDCT at reduced scale so that they need no upsampling
      int ssize = min_ds_;
      while (ssize < 8 && (hmax_ * min_ds_) % (c.h * ssize * 2) == 0 && (vmax_ * min_ds_) % (c.v * ssize * 2) == 0) ssize *= 2;
      c.ds = ssize;
      c.dsw = ceil_div(int64_t{width_} * c.h * c.ds, int64_t{hmax_} * 8);
      c.dsh = ceil_div(int64_t{height_} * c.v * c.ds, int64_t{vmax_} * 8);
      c.stride = c.wb * c.ds;
      const int h_in = c.h * c.ds / min_ds_, v_in = c.v * c.ds / min_ds_;
      c.hexp = c.vexp = 1;
      if (h_in == hmax_ && v_in == vmax_) {
        c.up = Up::Full;
      } else if (h_in * 2 == hmax_ && v_in == vmax_) {
        if (fancy && c.dsw > 2) {
          c.up = Up::H2V1Fancy;
        } else {
          c.up = Up::Replicate;
          c.hexp = 2;
        }
      } else if (h_in == hmax_ && v_in * 2 == vmax_) {
        if (fancy) {
          c.up = Up::H1V2Fancy;
        } else {
          c.up = Up::Replicate;
          c.vexp = 2;
        }
      } else if (h_in * 2 == hmax_ && v_in * 2 == vmax_) {
        if (fancy && c.dsw > 2) {
          c.up = Up::H2V2Fancy;
        } else {
          c.up = Up::Replicate;
          c.hexp = c.vexp = 2;
        }
      } else if (h_in > 0 && v_in > 0 && hmax_ % h_in == 0 && vmax_ % v_in == 0) {
        c.up = Up::Replicate;
        c.hexp = hmax_ / h_in;
        c.vexp = vmax_ / v_in;
      } else {
        fail("fractional sampling ratios are not supported (libjpeg rejects them as well)");
      }
    }
    // colour space, decided like libjpeg's default_decompress_parms
    const size_t nc = comps_.size();
    if (nc == 1) {
      space_ = Space::Gray;
    } else if (nc == 3) {
      if (saw_jfif_) {
        space_ = Space::YCbCr;
      } else if (saw_adobe_) {
        space_ = adobe_transform_ == 0 ? Space::RGB : Space::YCbCr;
      } else if (comps_[0].id == 'R' && comps_[1].id == 'G' && comps_[2].id == 'B') {
        space_ = Space::RGB;
      } else {
        space_ = Space::YCbCr;
      }
    } else {
      space_ = (saw_adobe_ && adobe_transform_ == 0) || !saw_adobe_ ? Space::CMYK : Space::YCCK;
    }
  }

  // A scan costs at least one bit per block (two for sequential): a file too short for that cannot hold the image it
  // announces, so reject it before the (possibly huge) planes and coefficient buffers are allocated.
  void plausibility_check() {
    uint64_t blocks = 0;
    for (const Comp& c : comps_) blocks += static_cast<uint64_t>(c.wb) * static_cast<uint64_t>(c.hb);
    const uint64_t bits = (n_ > pos_ ? n_ - pos_ : 0) * uint64_t{8};
    if (bits < blocks * (progressive_ ? 1 : 2)) fail("file is too short for the image size it announces (truncated?)");
  }

  void allocate() {
    for (Comp& c : comps_) {
      c.plane.assign(static_cast<size_t>(c.stride) * static_cast<size_t>(c.hb) * static_cast<size_t>(c.ds), 0);
      if (progressive_) c.coef.assign(static_cast<size_t>(c.wb) * static_cast<size_t>(c.hb) * 64, 0);
    }
  }

  // ------------------------------------------------------------------------------------------------------- scans
  Scan read_sos() {
    // pos_ is just behind the SOS marker
    if (pos_ + 2 > n_) fail("truncated SOS segment");
    const size_t len = (static_cast<size_t>(d_[pos_]) << 8) | d_[pos_ + 1];
    if (len < 8 || pos_ + len > n_) fail("truncated or malformed SOS segment");
    const uint8_t* s = d_ + pos_ + 2;
    const size_t sl = len - 2;
    const int ns = s[0];
    if (ns < 1 || ns > 4 || sl != 4 + 2 * static_cast<size_t>(ns)) fail("bad SOS segment");
    Scan sc;
    sc.ns = ns;
    sc.ss = s[1 + 2 * ns];
    sc.se = s[2 + 2 * ns];
    sc.ah = s[3 + 2 * ns] >> 4;
    sc.al = s[3 + 2 * ns] & 15;
    for (int i = 0; i < ns; ++i) {
      const int id = s[1 + 2 * i], tables = s[2 + 2 * i];
      int ci = -1;
      for (size_t j = 0; j < comps_.size(); ++j)
        if (comps_[j].id == id) ci = static_cast<int>(j);
      if (ci < 0) fail("scan refers to an unknown component");
      for (int j = 0; j < i; ++j)
        if (sc.c[j].ci == ci) fail("component repeated within a scan");
      const int td = tables >> 4, ta = tables & 15;
      if (td > 3 || ta > 3) fail("bad Huffman table selector in SOS");
      ScanComp& k = sc.c[i];
      k.ci = ci;
      k.H = comps_[static_cast<size_t>(ci)].h;
      k.V = comps_[static_cast<size_t>(ci)].v;
      if (progressive_) {
        const bool dc_scan = sc.ss == 0;
        if (dc_scan && sc.ah == 0) {
          if (!dc_[td].present) fail("scan uses a Huffman table that was never defined");
          k.dc = &dc_[td];
        } else if (!dc_scan) {
          if (!ac_[ta].present) fail("scan uses a Huffman table that was never defined");
          k.ac = &ac_[ta];
        }
      } else {
        if (!dc_[td].present || !ac_[ta].present) fail("scan uses a Huffman table that was never defined");
        k.dc = &dc_[td];
        k.ac = &ac_[ta];
      }
      Comp& cm = comps_[static_cast<size_t>(ci)];
      if (!cm.latched) {
        if (!qpresent_[cm.tq]) fail("missing quantisation table");
        std::memcpy(cm.quant, qtab_[cm.tq], sizeof(cm.quant));
        cm.latched = true;
      }
    }
    if (progressive_) {
      if (sc.ss == 0) {
        if (sc.se != 0) fail("bad progressive scan parameters");
      } else if (sc.ss > sc.se || sc.se > 63 || sc.ns != 1) {
        fail("bad progressive scan parameters");
      }
      if ((sc.ah != 0 && sc.al != sc.ah - 1) || sc.al > 13) fail("bad progressive scan parameters");
    }
    if (ns == 1) {
      const Comp& cm = comps_[static_cast<size_t>(sc.c[0].ci)];
      sc.c[0].H = sc.c[0].V = 1;
      sc.mcus_x = cm.wb;
      sc.mcus_y = cm.hb;
    } else {
      int blocks = 0;
      for (int i = 0; i < ns; ++i) blocks += sc.c[i].H * sc.c[i].V;
      if (blocks > kMaxBlocksInMcu) fail("too many blocks per MCU for an interleaved scan");
      sc.mcus_x = mcus_x_;
      sc.mcus_y = mcus_y_;
    }
    pos_ += len;
    sos_data_ = pos_;
    return sc;
  }

  // Finds the RSTn marker after the entropy data of the finished interval and re-synchronises the reader.
  void restart(BitReader& br, int expected) {
    const uint8_t* q = br.p;
    const uint8_t* end = br.end;
    for (;;) {
      while (q < end && *q != 0xFF) ++q;  // leftover padding bytes
      if (end - q < 2) fail("truncated entropy-coded data (missing restart marker)");
      const uint8_t m = q[1];
      if (m == 0xFF) {
        ++q;
        continue;
      }
      if (m == 0) {
        q += 2;
        continue;
      }
      if (m != 0xD0 + (expected & 7)) fail("bad restart marker in entropy-coded data");
      break;
    }
    br.start(q + 2, end);
    for (int& p : pred_) p = 0;
    eobrun_ = 0;
  }

  template <class F>
  void for_each_mcu(const Scan& sc, BitReader& br, F&& block) {
    int to_restart = restart_interval_;
    int rst = 0;
    for (int my = 0; my < sc.mcus_y; ++my) {
      for (int mx = 0; mx < sc.mcus_x; ++mx) {
        if (restart_interval_) {
          if (to_restart == 0) {
            if (br.starved()) fail("truncated entropy-coded data");
            restart(br, rst++);
            to_restart = restart_interval_;
          }
          --to_restart;
        }
        for (int k = 0; k < sc.ns; ++k) {
          const int H = sc.c[k].H, V = sc.c[k].V;
          for (int v = 0; v < V; ++v)
            for (int h = 0; h < H; ++h) block(k, mx * H + h, my * V + v);
        }
        if (br.starved()) fail("truncated or corrupt entropy-coded data");
      }
    }
  }

  void put_block(Comp& cm, int bx, int by, const int16_t* blk, bool has_ac) {
    uint8_t* out = cm.plane.data() + static_cast<size_t>(by) * cm.ds * cm.stride + static_cast<size_t>(bx) * cm.ds;
    if (!has_ac) {
      const uint8_t v = idct_dc_value(int64_t{blk[0]} * cm.quant[0]);
      for (int r = 0; r < cm.ds; ++r) std::memset(out + static_cast<ptrdiff_t>(r) * cm.stride, v, static_cast<size_t>(cm.ds));
      return;
    }
    switch (cm.ds) {
      case 8: idct8(blk, cm.quant, out, cm.stride); break;
      case 4: idct4(blk, cm.quant, out, cm.stride); break;
      case 2: idct2(blk, cm.quant, out, cm.stride); break;
      default: out[0] = idct_dc_value(int64_t{blk[0]} * cm.quant[0]); break;
    }
  }

  void decode_scan(const Scan& sc) {
    BitReader br;
    scan_end_ = d_ + n_;
    br.start(d_ + sos_data_, scan_end_);
    for (int& p : pred_) p = 0;
    eobrun_ = 0;
    if (!progressive_) {
      scan_sequential(sc, br);
    } else if (sc.ss == 0) {
      if (sc.ah == 0) scan_dc_first(sc, br); else scan_dc_refine(sc, br);
    } else {
      if (sc.ah == 0) scan_ac_first(sc, br); else scan_ac_refine(sc, br);
    }
    if (br.starved()) fail("truncated or corrupt entropy-coded data");
    pos_ = static_cast<size_t>(br.p - d_);
    // bookkeeping
    for (int i = 0; i < sc.ns; ++i) {
      Comp& cm = comps_[static_cast<size_t>(sc.c[i].ci)];
      cm.seen = true;
      if (progressive_) {
        for (int k = sc.ss; k <= sc.se; ++k) cm.bits[k] = static_cast<int8_t>(sc.al);
      }
    }
  }

  void scan_sequential(const Scan& sc, BitReader& br) {
    for_each_mcu(sc, br, [&](int k, int bx, int by) {
      Comp& cm = comps_[static_cast<size_t>(sc.c[k].ci)];
      alignas(16) int16_t blk[64];
      std::memset(blk, 0, sizeof(blk));
      br.ensure(32);
      const int s = br.decode(*sc.c[k].dc);
      if (s) pred_[k] = static_cast<int16_t>(pred_[k] + br.receive_extend(s));
      blk[0] = static_cast<int16_t>(pred_[k]);
      const HuffDecode& act = *sc.c[k].ac;
      bool has_ac = false;
      int kk = 1;
      while (kk < 64) {
        br.ensure(32);
        const int rs = br.decode(act);
        const int r = rs >> 4, sz = rs & 15;
        if (sz) {
          kk += r;
          if (kk > 63) fail("corrupt entropy-coded data (coefficient run past the end of the block)");
          blk[kNatural[kk]] = static_cast<int16_t>(br.receive_extend(sz));
          has_ac = true;
          ++kk;
        } else {
          if (r != 15) break;
          kk += 16;
        }
      }
      if (bx < cm.wb && by < cm.hb) put_block(cm, bx, by, blk, has_ac);
    });
  }

  void scan_dc_first(const Scan& sc, BitReader& br) {
    for_each_mcu(sc, br, [&](int k, int bx, int by) {
      Comp& cm = comps_[static_cast<size_t>(sc.c[k].ci)];
      br.ensure(32);
      const int s = br.decode(*sc.c[k].dc);
      if (s) pred_[k] = static_cast<int16_t>(pred_[k] + br.receive_extend(s));
      if (bx < cm.wb && by < cm.hb)
        cm.coef[(static_cast<size_t>(by) * cm.wb + bx) * 64] = static_cast<int16_t>(pred_[k] * (1 << sc.al));
    });
  }

  void scan_dc_refine(const Scan& sc, BitReader& br) {
    const int p1 = 1 << sc.al;
    for_each_mcu(sc, br, [&](int k, int bx, int by) {
      Comp& cm = comps_[static_cast<size_t>(sc.c[k].ci)];
      const uint32_t b = br.bit();
      if (b && bx < cm.wb && by < cm.hb) {
        int16_t& dc = cm.coef[(static_cast<size_t>(by) * cm.wb + bx) * 64];
        dc = static_cast<int16_t>(dc | p1);
      }
    });
  }

  void scan_ac_first(const Scan& sc, BitReader& br) {
    Comp& cm = comps_[static_cast<size_t>(sc.c[0].ci)];
    const HuffDecode& act = *sc.c[0].ac;
    const int ss = sc.ss, se = sc.se, al = sc.al;
    for_each_mcu(sc, br, [&](int, int bx, int by) {
      if (eobrun_ > 0) {
        --eobrun_;
        return;
      }
      int16_t* blk = cm.coef.data() + (static_cast<size_t>(by) * cm.wb + bx) * 64;
      for (int k = ss; k <= se; ++k) {
        br.ensure(32);
        const int rs = br.decode(act);
        int r = rs >> 4;
        const int s = rs & 15;
        if (s) {
          k += r;
          if (k > se) fail("corrupt entropy-coded data (coefficient run past the end of the band)");
          blk[kNatural[k]] = static_cast<int16_t>(br.receive_extend(s) * (1 << al));
        } else if (r == 15) {
          k += 15;
        } else {
          eobrun_ = 1u << r;
          if (r) eobrun_ += br.bits(r);
          --eobrun_;
          break;
        }
      }
    });
  }

  void scan_ac_refine(const Scan& sc, BitReader& br) {
    Comp& cm = comps_[static_cast<size_t>(sc.c[0].ci)];
    const HuffDecode& act = *sc.c[0].ac;
    const int ss = sc.ss, se = sc.se;
    const int p1 = 1 << sc.al, m1 = -(1 << sc.al);
    // one correction bit for an already non-zero coefficient (jdphuff.c)
    auto correct = [&](int16_t& c) {
      if (br.bit() && (c & p1) == 0) c = static_cast<int16_t>(c >= 0 ? c + p1 : c + m1);
    };
    for_each_mcu(sc, br, [&](int, int bx, int by) {
      int16_t* blk = cm.coef.data() + (static_cast<size_t>(by) * cm.wb + bx) * 64;
      int k = ss;
      if (eobrun_ == 0) {
        for (; k <= se; ++k) {
          br.ensure(32);
          const int rs = br.decode(act);
          int r = rs >> 4;
          int s = rs & 15;
          if (s) {
            if (s != 1) fail("corrupt entropy-coded data (bad refinement symbol)");
            s = br.bit() ? p1 : m1;
          } else if (r != 15) {
            eobrun_ = 1u << r;
            if (r) eobrun_ += br.bits(r);
            break;  // end of band: the code below finishes this block
          }
          // skip over already non-zero coefficients (appending correction bits) and r zero ones
          do {
            int16_t& c = blk[kNatural[k]];
            if (c != 0) {
              correct(c);
            } else if (--r < 0) {
              break;
            }
            ++k;
          } while (k <= se);
          if (s) {
            if (k > se) fail("corrupt entropy-coded data (new coefficient past the end of the band)");
            blk[kNatural[k]] = static_cast<int16_t>(s);
          }
        }
      }
      if (eobrun_ > 0) {
        for (; k <= se; ++k) {
          int16_t& c = blk[kNatural[k]];
          if (c != 0) correct(c);
        }
        --eobrun_;
      }
    });
  }

  bool image_complete() const {
    for (const Comp& c : comps_) {
      if (!progressive_) {
        if (!c.seen) return false;
      } else {
        for (int k = 0; k < 64; ++k)
          if (c.bits[k] != 0) return false;
      }
    }
    return true;
  }

  // After a scan: find the next SOS, handling table segments on the way. False when the image ended (EOI / end of data).
  bool next_scan() {
    for (;;) {
      while (pos_ < n_ && d_[pos_] != 0xFF) ++pos_;  // padding after the entropy-coded data
      if (pos_ + 1 >= n_) return false;
      const uint8_t m = d_[pos_ + 1];
      if (m == 0xFF) {
        ++pos_;
        continue;
      }
      if (m == 0) {
        pos_ += 2;
        continue;
      }
      pos_ += 2;
      if (m == 0xD9) return false;
      if (m == 0xDA) return true;
      handle_marker(m);
    }
  }

  void idct_progressive() {
    for (Comp& cm : comps_) {
      for (int by = 0; by < cm.hb; ++by) {
        for (int bx = 0; bx < cm.wb; ++bx) {
          const int16_t* blk = cm.coef.data() + (static_cast<size_t>(by) * cm.wb + bx) * 64;
          uint64_t ac = 0;
          for (int i = 1; i < 64; ++i) ac |= static_cast<uint16_t>(blk[i]);
          put_block(cm, bx, by, blk, ac != 0);
        }
      }
      std::vector<int16_t>().swap(cm.coef);
    }
  }

  // ------------------------------------------------------------------------------------------------ output stage
  static void h2v1_fancy(const uint8_t* in, int n, uint8_t* out) {  // n >= 3
    out[0] = in[0];
    out[1] = static_cast<uint8_t>((in[0] * 3 + in[1] + 2) >> 2);
    for (int i = 1; i < n - 1; ++i) {
      const int v = in[i] * 3;
      out[2 * i] = static_cast<uint8_t>((v + in[i - 1] + 1) >> 2);
      out[2 * i + 1] = static_cast<uint8_t>((v + in[i + 1] + 2) >> 2);
    }
    out[2 * n - 2] = static_cast<uint8_t>((in[n - 1] * 3 + in[n - 2] + 1) >> 2);
    out[2 * n - 1] = in[n - 1];
  }
  static void h2v2_fancy(const uint8_t* in0, const uint8_t* in1, int n, uint8_t* out) {  // n >= 3
    int last = in0[0] * 3 + in1[0];
    int cur = last;
    int next = in0[1] * 3 + in1[1];
    out[0] = static_cast<uint8_t>((cur * 4 + 8) >> 4);
    out[1] = static_cast<uint8_t>((cur * 3 + next + 7) >> 4);
    last = cur;
    cur = next;
    for (int i = 1; i < n - 1; ++i) {
      next = in0[i + 1] * 3 + in1[i + 1];
      out[2 * i] = static_cast<uint8_t>((cur * 3 + last + 8) >> 4);
      out[2 * i + 1] = static_cast<uint8_t>((cur * 3 + next + 7) >> 4);
      last = cur;
      cur = next;
    }
    out[2 * n - 2] = static_cast<uint8_t>((cur * 3 + last + 8) >> 4);
    out[2 * n - 1] = static_cast<uint8_t>((cur * 4 + 7) >> 4);
  }

  // The samples of component c for output row y, upsampled to the output width. May use tmp (at least c.dsw * 4 + 8 bytes).
  const uint8_t* comp_row(const Comp& c, int y, uint8_t* tmp) const {
    auto row = [&](int r) { return c.plane.data() + static_cast<size_t>(r) * c.stride; };
    switch (c.up) {
      case Up::Full:
        return row(y);
      case Up::H2V1Fancy:
        h2v1_fancy(row(y), c.dsw, tmp);
        return tmp;
      case Up::H2V2Fancy: {
        const int r = y >> 1;
        const int o = (y & 1) ? std::min(r + 1, c.dsh - 1) : std::max(r - 1, 0);
        h2v2_fancy(row(r), row(o), c.dsw, tmp);
        return tmp;
      }
      case Up::H1V2Fancy: {
        const int r = y >> 1;
        const int o = (y & 1) ? std::min(r + 1, c.dsh - 1) : std::max(r - 1, 0);
        const int bias = (y & 1) ? 2 : 1;
        const uint8_t *a = row(r), *b = row(o);
        for (int i = 0; i < c.dsw; ++i) tmp[i] = static_cast<uint8_t>((a[i] * 3 + b[i] + bias) >> 2);
        return tmp;
      }
      case Up::Replicate: {
        const uint8_t* src = row(y / c.vexp);
        if (c.hexp == 1) return src;
        for (int i = 0, o = 0; i < c.dsw; ++i)
          for (int e = 0; e < c.hexp; ++e) tmp[o++] = src[i];
        return tmp;
      }
    }
    return row(y);
  }

  JpegImage emit() {
    JpegImage img;
    img.width = out_w_;
    img.height = out_h_;
    img.channels = comps_.size() == 1 ? 1 : 3;
    img.exif_orientation = orientation_;
    img.pixels.resize(static_cast<size_t>(out_w_) * static_cast<size_t>(out_h_) * static_cast<size_t>(img.channels));
    std::vector<uint8_t> tmp[4];
    for (size_t i = 0; i < comps_.size(); ++i) {
      const Comp& c = comps_[i];
      if (c.up != Up::Full) tmp[i].resize(static_cast<size_t>(c.dsw) * static_cast<size_t>(c.hexp) * 2 + 16);
    }
    const YccTables& T = ycc_tables();
    const int w = out_w_;
    for (int y = 0; y < out_h_; ++y) {
      uint8_t* out = img.pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(img.channels);
      const uint8_t* r0 = comp_row(comps_[0], y, tmp[0].data());
      if (space_ == Space::Gray) {
        std::memcpy(out, r0, static_cast<size_t>(w));
        continue;
      }
      const uint8_t* r1 = comp_row(comps_[1], y, tmp[1].data());
      const uint8_t* r2 = comp_row(comps_[2], y, tmp[2].data());
      if (space_ == Space::RGB) {
        for (int x = 0; x < w; ++x) {
          out[3 * x] = r0[x];
          out[3 * x + 1] = r1[x];
          out[3 * x + 2] = r2[x];
        }
      } else if (space_ == Space::YCbCr) {
        for (int x = 0; x < w; ++x) {
          const int yy = r0[x], cb = r1[x], cr = r2[x];
          out[3 * x] = clamp8(yy + T.cr_r[cr]);
          out[3 * x + 1] = clamp8(yy + ((T.cb_g[cb] + T.cr_g[cr]) >> 16));
          out[3 * x + 2] = clamp8(yy + T.cb_b[cb]);
        }
      } else {
        // CMYK / YCCK with Adobe polarity (stored 255 = no ink), converted like Pillow's Image.convert("RGB")
        const uint8_t* r3 = comp_row(comps_[3], y, tmp[3].data());
        for (int x = 0; x < w; ++x) {
          int c, m, ye;  // ink amounts
          if (space_ == Space::YCCK) {
            const int yy = r0[x], cb = r1[x], cr = r2[x];
            c = clamp8(yy + T.cr_r[cr]);
            m = clamp8(yy + ((T.cb_g[cb] + T.cr_g[cr]) >> 16));
            ye = clamp8(yy + T.cb_b[cb]);
          } else {
            c = 255 - r0[x];
            m = 255 - r1[x];
            ye = 255 - r2[x];
          }
          ink_to_rgb(c, m, ye, 255 - r3[x], out + 3 * x);
        }
      }
    }
    return img;
  }
};

}  // namespace

JpegImage decode_jpeg(const uint8_t* data, size_t size, int scale_denom, size_t max_pixels) {
  if (!data && size) fail("null input");
  Decoder dec(data, size, scale_denom, max_pixels);
  return dec.decode();
}

JpegInfo jpeg_info(const uint8_t* data, size_t size) {
  if (!data && size) fail("null input");
  Decoder dec(data, size, 1, SIZE_MAX);
  dec.read_headers();
  return dec.info();
}

}  // namespace aic::io
