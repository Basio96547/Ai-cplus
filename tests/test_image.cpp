// CPU-only tests for io/image: PNG / BMP / PNM decoding against Pillow, own inflate, Pillow-exact resize, the
// torchvision pipelines, encoders, and fuzzing of every parser. Fixtures: tests/data/image (scripts/make_image_fixture.py).
// Environment: AIC_IMAGE_FUZZ_ITERS = mutations per fixture file (default 60); AIC_TEST_DATA = directory holding image/.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

#include "io/image.h"
#include "io/json.h"

using namespace aic;
using namespace aic::io;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  if (ok) { std::cout << "  ok   " << what << "\n"; return; }
  std::cout << "  FAIL " << what << "\n";
  ++g_fail;
}
// Many small comparisons: print one line per group and every failure by name.
struct Tally {
  std::string group;
  int total = 0, bad = 0;
  std::vector<std::string> first_bad;
  void add(bool ok, const std::string& name) {
    ++total;
    if (!ok) { ++bad; if (first_bad.size() < (std::getenv("AIC_VERBOSE") ? 1000u : 5u)) first_bad.push_back(name); }
  }
  void report() const {
    std::string extra;
    for (const auto& s : first_bad) extra += "\n         failed: " + s;
    check(bad == 0 && total > 0, group + ": " + std::to_string(total - bad) + "/" + std::to_string(total) + " exact" + extra);
  }
};

template <class F> static bool throws(F&& f) {
  try { f(); } catch (const std::runtime_error&) { return true; }
  return false;
}

// ---- fixtures ------------------------------------------------------------------------------------------------------

static std::vector<uint8_t> read_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Fixtures {
  std::string dir;
  Json manifest;
  std::vector<uint8_t> expected, zdata;
  bool ok = false;
  Fixtures() {
    std::vector<std::string> cands;
    if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(std::string(e) + "/image");
    cands.push_back("tests/data/image");
    cands.push_back((fs::path(__FILE__).parent_path() / "data/image").string());
    cands.push_back("../tests/data/image");
    for (const auto& c : cands) {
      if (!fs::exists(c + "/manifest.json")) continue;
      dir = c;
      manifest = parse_json(read_file(c + "/manifest.json"));
      expected = read_bytes(c + "/expected.bin");
      zdata = read_bytes(c + "/zlib.bin");
      ok = true;
      return;
    }
  }
  const std::vector<Json>& cases() const { return manifest.get("cases")->a; }
  Image image_at(size_t off, int w, int h, int c) const {
    Image im;
    im.width = w; im.height = h; im.channels = c;
    const size_t n = static_cast<size_t>(w) * h * c;
    im.pixels.assign(expected.begin() + static_cast<std::ptrdiff_t>(off), expected.begin() + static_cast<std::ptrdiff_t>(off + n));
    return im;
  }
};

static size_t uint_of(const Json& j, const char* k) { return static_cast<size_t>(j.num(k, 0)); }
static Filter filter_of(const std::string& s) {
  static const std::map<std::string, Filter> m = {{"nearest", Filter::Nearest}, {"box", Filter::Box}, {"bilinear", Filter::Bilinear},
                                                  {"hamming", Filter::Hamming}, {"bicubic", Filter::Bicubic}, {"lanczos", Filter::Lanczos}};
  return m.at(s);
}
static int max_abs_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  if (a.size() != b.size()) return 255;
  int m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i])));
  return m;
}

// ---- decoders against Pillow ---------------------------------------------------------------------------------------

static void test_decode_fixtures(const Fixtures& fx) {
  std::cout << "[decoders vs Pillow]\n";
  std::map<std::string, Tally> tallies;
  tallies["png"].group = "PNG decode (all colour types, bit depths, Adam7, filters, tRNS)";
  tallies["bmp"].group = "BMP decode (palette, RLE4/8, bit fields, top-down)";
  tallies["pnm"].group = "PNM decode (P1-P6, maxval 1..65535)";
  for (const Json& c : fx.cases()) {
    const std::string kind = c.get("kind")->s;
    if (kind != "png" && kind != "bmp" && kind != "pnm") continue;
    const std::string file = c.get("file")->s;
    try {
      const std::vector<uint8_t> bytes = read_bytes(fx.dir + "/" + file);
      const Format fmt = detect_format(bytes);
      Image got = kind == "png" ? decode_png(bytes) : kind == "bmp" ? decode_bmp(bytes) : decode_pnm(bytes);
      const Image want = fx.image_at(uint_of(c, "off"), static_cast<int>(c.num("w", 0)), static_cast<int>(c.num("h", 0)), static_cast<int>(c.num("c", 0)));
      const bool fmt_ok = fmt == (kind == "png" ? Format::Png : kind == "bmp" ? Format::Bmp : Format::Pnm);
      tallies[kind].add(fmt_ok && got.width == want.width && got.height == want.height && got.channels == want.channels && got.pixels == want.pixels, file);
    } catch (const std::exception& e) {
      tallies[kind].add(false, file + " threw: " + e.what());
    }
  }
  for (auto& kv : tallies) kv.second.report();
}

// ---- inflate -------------------------------------------------------------------------------------------------------

static uint32_t adler(const std::vector<uint8_t>& d) {
  uint32_t a = 1, b = 0;
  for (uint8_t x : d) { a = (a + x) % 65521; b = (b + a) % 65521; }
  return (b << 16) | a;
}
static std::vector<uint8_t> with_adler(std::vector<uint8_t> z, const std::vector<uint8_t>& plain) {
  const uint32_t a = adler(plain);
  for (int s = 24; s >= 0; s -= 8) z.push_back(static_cast<uint8_t>(a >> s));
  return z;
}

static void test_inflate(const Fixtures& fx) {
  std::cout << "[inflate]\n";
  Tally t;
  t.group = "zlib streams from Python's zlib (stored, fixed, dynamic Huffman, several strategies and window sizes)";
  for (const Json& c : fx.cases()) {
    if (c.get("kind")->s != "zlib") continue;
    const size_t zoff = uint_of(c, "zoff"), zlen = uint_of(c, "zlen"), off = uint_of(c, "off"), len = uint_of(c, "len");
    try {
      const std::vector<uint8_t> out = zlib_decompress(fx.zdata.data() + zoff, zlen, len);
      t.add(out.size() == len && (len == 0 || std::memcmp(out.data(), fx.expected.data() + off, len) == 0), c.get("tag")->s);
    } catch (const std::exception& e) {
      t.add(false, c.get("tag")->s + " threw: " + e.what());
    }
  }
  t.report();

  const std::vector<uint8_t> hello = {'h', 'e', 'l', 'l', 'o'};
  // stored block: header 78 01, BFINAL=1 BTYPE=00, LEN=5, NLEN=~5, data
  std::vector<uint8_t> stored = {0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, 'h', 'e', 'l', 'l', 'o'};
  check(zlib_decompress(with_adler(stored, hello).data(), stored.size() + 4, 100) == hello, "stored block");
  // fixed Huffman "aaaaaaaaaa" by hand-made match: 'a' then length 9 distance 1
  const std::vector<uint8_t> aaaa(10, 'a');
  std::vector<uint8_t> fixed = {0x78, 0x01, 0x4B, 0x4C, 0x84, 0x01, 0x00};
  const std::vector<uint8_t> fz = with_adler(fixed, aaaa);
  check(zlib_decompress(fz.data(), fz.size(), 100) == aaaa, "fixed Huffman block with an overlapping match (distance 1)");
  // limits and corruption
  check(throws([&] { zlib_decompress(fz.data(), fz.size(), 9); }), "output limit smaller than the data throws");
  check(zlib_decompress(fz.data(), fz.size(), 10) == aaaa, "output limit equal to the data is fine");
  std::vector<uint8_t> bad = fz; bad.back() ^= 1;
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "Adler-32 mismatch throws");
  bad = fz; bad[1] ^= 1;
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "bad zlib header check bits throws");
  bad = fz; bad[0] = 0x79;
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "wrong compression method throws");
  bad = {0x78, 0x01, 0x07, 0x00};  // BTYPE = 3
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "block type 3 throws");
  bad = {0x78, 0x01, 0x01, 0x05, 0x00, 0xFB, 0xFF, 'h', 'e', 'l', 'l', 'o'};  // NLEN wrong
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "stored LEN / NLEN mismatch throws");
  bad = {0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, 'h', 'e'};
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "truncated stored block throws");
  check(throws([&] { zlib_decompress(fz.data(), fz.size() - 5, 100); }), "truncated stream throws");
  check(throws([&] { zlib_decompress(fz.data(), 1, 100); }), "one byte throws");
  // distance beyond the start: fixed block, literal 'a', then length 3 distance 2 -> invalid
  bad = {0x78, 0x01, 0x4B, 0x04, 0x02, 0x00};
  check(throws([&] { zlib_decompress(bad.data(), bad.size(), 100); }), "distance before the start of the data throws");
  // Zip bomb: 1 MiB of zeros in a fixed-Huffman stream is ~2 KB; a limit of 1000 must stop it without allocating 1 MiB.
  Image zeros; zeros.width = 1024; zeros.height = 1024; zeros.channels = 1; zeros.pixels.assign(1024 * 1024, 0);
  PngEncodeOptions eo; eo.filter = 0;
  const std::vector<uint8_t> png = encode_png(zeros, eo);
  check(png.size() < 8000, "encoder: 1 MiB of zeros compresses below 8 KB (" + std::to_string(png.size()) + " bytes)");
  // pull the zlib payload out of the single IDAT run and bomb it
  std::vector<uint8_t> z;
  for (size_t p = 8; p + 12 <= png.size();) {
    const uint32_t len = (png[p] << 24) | (png[p + 1] << 16) | (png[p + 2] << 8) | png[p + 3];
    if (std::memcmp(&png[p + 4], "IDAT", 4) == 0) z.insert(z.end(), png.begin() + static_cast<std::ptrdiff_t>(p + 8), png.begin() + static_cast<std::ptrdiff_t>(p + 8 + len));
    p += 12 + len;
  }
  check(throws([&] { zlib_decompress(z.data(), z.size(), 1000); }), "zip bomb is refused at the output limit");
  check(zlib_decompress(z.data(), z.size(), 1024 * 1025).size() == 1024 * 1025, "the same stream inflates when the limit allows it");
}

// ---- resize / geometry / colour goldens ----------------------------------------------------------------------------

static void test_resize_goldens(const Fixtures& fx) {
  std::cout << "[resize vs Pillow]\n";
  std::map<std::string, Tally> per_filter;
  std::map<std::string, int> worst;
  Tally all; all.group = "resize: every filter, up / down / 1xN / Nx1 / one axis, L / RGB / RGBA";
  for (const Json& c : fx.cases()) {
    if (c.get("kind")->s != "resize") continue;
    const std::string f = c.get("filter")->s;
    const int sw = static_cast<int>(c.num("src_w", 0)), sh = static_cast<int>(c.num("src_h", 0)), ch = static_cast<int>(c.num("c", 0));
    const int w = static_cast<int>(c.num("w", 0)), h = static_cast<int>(c.num("h", 0));
    const Image src = fx.image_at(uint_of(c, "src_off"), sw, sh, ch);
    const Image want = fx.image_at(uint_of(c, "off"), w, h, ch);
    const Image got = resize(src, w, h, filter_of(f));
    const int d = max_abs_diff(got.pixels, want.pixels);
    worst[f] = std::max(worst[f], d);
    const std::string name = f + " " + c.get("tag")->s + " -> " + std::to_string(w) + "x" + std::to_string(h) + " (max diff " + std::to_string(d) + ")";
    all.add(got.width == w && got.height == h && got.channels == ch && d == 0, name);
    per_filter[f].group = f;
    per_filter[f].add(d == 0, name);
  }
  for (const auto& kv : per_filter) std::cout << "         " << kv.first << ": " << kv.second.total - kv.second.bad << "/" << kv.second.total << " bit-exact, max difference " << worst[kv.first] << "\n";
  all.report();
}

static void test_geometry_goldens(const Fixtures& fx) {
  std::cout << "[orientation / colour / crop / shorter side vs Pillow + torchvision]\n";
  Tally orient, rgb, crop, side;
  orient.group = "apply_orientation 1..8 for 1, 3 and 4 channels (Pillow transpose)";
  rgb.group = "to_rgb: RGBA over a background (Pillow paste with alpha mask)";
  crop.group = "center_crop incl. padding and round-half-even offsets (torchvision)";
  side.group = "resize_shorter_side output size (torchvision Resize(int))";
  for (const Json& c : fx.cases()) {
    const std::string kind = c.get("kind")->s;
    const int sw = static_cast<int>(c.num("src_w", 0)), sh = static_cast<int>(c.num("src_h", 0)), ch = static_cast<int>(c.num("c", 3));
    const int w = static_cast<int>(c.num("w", 0)), h = static_cast<int>(c.num("h", 0));
    if (kind == "orient") {
      const Image src = fx.image_at(uint_of(c, "src_off"), sw, sh, ch), want = fx.image_at(uint_of(c, "off"), w, h, ch);
      const Image got = apply_orientation(src, static_cast<int>(c.num("o", 1)));
      orient.add(got.width == w && got.height == h && got.pixels == want.pixels, "orientation " + std::to_string(static_cast<int>(c.num("o", 1))) + " c=" + std::to_string(ch));
    } else if (kind == "rgb") {
      const Image src = fx.image_at(uint_of(c, "src_off"), sw, sh, 4), want = fx.image_at(uint_of(c, "off"), w, h, 3);
      const auto& b = c.get("bg")->a;
      const Image got = to_rgb(src, {static_cast<uint8_t>(b[0].n), static_cast<uint8_t>(b[1].n), static_cast<uint8_t>(b[2].n)});
      rgb.add(got.channels == 3 && got.pixels == want.pixels, "bg " + std::to_string(static_cast<int>(b[0].n)) + "," + std::to_string(static_cast<int>(b[1].n)));
    } else if (kind == "center_crop") {
      const Image src = fx.image_at(uint_of(c, "src_off"), sw, sh, 3), want = fx.image_at(uint_of(c, "off"), w, h, 3);
      const Image got = center_crop(src, static_cast<int>(c.num("cw", 0)), static_cast<int>(c.num("ch", 0)));
      crop.add(got.width == w && got.height == h && got.pixels == want.pixels, std::to_string(sw) + "x" + std::to_string(sh) + " crop " + std::to_string(w) + "x" + std::to_string(h));
    } else if (kind == "short_side") {
      Image src; src.width = sw; src.height = sh; src.channels = 1; src.pixels.assign(static_cast<size_t>(sw) * sh, 7);
      const Image got = resize_shorter_side(src, static_cast<int>(c.num("size", 0)), Filter::Nearest);
      side.add(got.width == w && got.height == h, std::to_string(sw) + "x" + std::to_string(sh) + " size " + std::to_string(static_cast<int>(c.num("size", 0))) + " -> " + std::to_string(got.width) + "x" + std::to_string(got.height) + " want " + std::to_string(w) + "x" + std::to_string(h));
    }
  }
  orient.report(); rgb.report(); crop.report(); side.report();
}

static void test_torchvision(const Fixtures& fx) {
  std::cout << "[presets vs torchvision]\n";
  double worst = 0;
  Tally t; t.group = "preset tensors (PIL -> Resize -> CenterCrop -> ToTensor -> Normalize)";
  for (const Json& c : fx.cases()) {
    if (c.get("kind")->s != "tv") continue;
    const int sw = static_cast<int>(c.num("src_w", 0)), sh = static_cast<int>(c.num("src_h", 0)), size = static_cast<int>(c.num("size", 0));
    const Image src = fx.image_at(uint_of(c, "src_off"), sw, sh, 3);
    Preset p;
    if (!parse_preset(c.get("preset")->s, &p)) { t.add(false, "unknown preset"); continue; }
    const Tensor got = preprocess(src, p, size);
    const float* want = reinterpret_cast<const float*>(fx.expected.data() + uint_of(c, "off"));
    double d = 0;
    for (size_t i = 0; i < got.numel(); ++i) d = std::max(d, static_cast<double>(std::fabs(got[i] - want[i])));
    worst = std::max(worst, d);
    t.add(got.rank() == 3 && got.dim(0) == 3 && got.dim(1) == size && got.dim(2) == size && d <= 1e-5,
          c.get("preset")->s + " " + std::to_string(sw) + "x" + std::to_string(sh) + " size " + std::to_string(size) + " max diff " + std::to_string(d));
  }
  t.report();
  std::cout << "         largest absolute difference to torchvision: " << worst << "\n";
  // HWC layout holds the same numbers
  Image im; im.width = 4; im.height = 3; im.channels = 3; im.pixels.resize(36);
  for (size_t i = 0; i < 36; ++i) im.pixels[i] = static_cast<uint8_t>(i * 7);
  const Tensor chw = to_tensor(im, {0.1f, 0.2f, 0.3f}, {0.5f, 0.6f, 0.7f}, Layout::CHW), hwc = to_tensor(im, {0.1f, 0.2f, 0.3f}, {0.5f, 0.6f, 0.7f}, Layout::HWC);
  bool same = chw.dim(0) == 3 && hwc.dim(2) == 3;
  for (int y = 0; y < 3; ++y) for (int x = 0; x < 4; ++x) for (int k = 0; k < 3; ++k) same = same && chw[(k * 3 + y) * 4 + x] == hwc[(y * 4 + x) * 3 + k];
  check(same, "to_tensor: CHW and HWC hold the same values");
  check(chw[0] == (0.0f / 255.0f - 0.1f) / 0.5f, "to_tensor: (x/255 - mean) / std in float32");
  Image gray; gray.width = 2; gray.height = 1; gray.channels = 1; gray.pixels = {0, 255};
  const Tensor g = to_tensor(gray, {0.5f, 9, 9}, {0.5f, 9, 9});
  check(g.rank() == 3 && g.dim(0) == 1 && g[0] == -1.0f && g[1] == 1.0f, "to_tensor: gray uses mean[0] / std[0]");
  Image rgba; rgba.width = 1; rgba.height = 1; rgba.channels = 4; rgba.pixels = {1, 2, 3, 4};
  check(throws([&] { to_tensor(rgba, {0, 0, 0}, {1, 1, 1}); }), "to_tensor refuses RGBA");
  // presets accept gray and RGBA photos
  check(preprocess(gray, Preset::Raw01, 8).dim(0) == 3 && preprocess(rgba, Preset::ImageNet, 16).dim(1) == 16, "presets convert gray / RGBA to RGB first");
  Preset p;
  check(parse_preset("clip", &p) && p == Preset::Clip && !parse_preset("nope", &p), "parse_preset");
}

// ---- helpers for synthetic images -----------------------------------------------------------------------------------

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return static_cast<uint32_t>(g_rng >> 11); }
static Image random_image(int w, int h, int c, int flat_every = 3) {
  Image im; im.width = w; im.height = h; im.channels = c; im.pixels.resize(static_cast<size_t>(w) * h * c);
  for (size_t i = 0; i < im.pixels.size(); ++i) im.pixels[i] = (i / static_cast<size_t>(c) % flat_every == 0) ? static_cast<uint8_t>(rnd()) : static_cast<uint8_t>(40 + (i % 5));
  return im;
}

static void test_encoders() {
  std::cout << "[encoders]\n";
  Tally t; t.group = "encode_png -> decode_png round trip (channels x sizes x filters x deflate x IDAT chunking)";
  for (int c : {1, 3, 4})
    for (auto sz : {std::pair<int, int>{1, 1}, {3, 5}, {17, 33}, {255, 2}, {64, 1}})
      for (int f = -1; f <= 4; ++f)
        for (auto z : {PngEncodeOptions::Deflate::Stored, PngEncodeOptions::Deflate::Fixed})
          for (size_t chunk : {size_t{1} << 16, size_t{13}}) {
            const Image im = random_image(sz.first, sz.second, c);
            PngEncodeOptions o; o.filter = f; o.deflate = z; o.idat_chunk = chunk;
            const std::vector<uint8_t> png = encode_png(im, o);
            try {
              const Image back = decode_png(png);
              t.add(detect_format(png) == Format::Png && back.width == im.width && back.height == im.height && back.channels == c && back.pixels == im.pixels,
                    "c=" + std::to_string(c) + " " + std::to_string(sz.first) + "x" + std::to_string(sz.second) + " filter " + std::to_string(f));
            } catch (const std::exception& e) { t.add(false, std::string("threw ") + e.what()); }
          }
  t.report();
  // Large compressible image: fixed Huffman must really use matches (and still decode exactly).
  Image big = random_image(300, 200, 3, 7);
  const std::vector<uint8_t> stored = encode_png(big, [] { PngEncodeOptions o; o.deflate = PngEncodeOptions::Deflate::Stored; return o; }());
  const std::vector<uint8_t> fixed = encode_png(big);
  check(fixed.size() < stored.size() && decode_png(fixed).pixels == big.pixels, "fixed-Huffman output is smaller than stored (" + std::to_string(fixed.size()) + " < " + std::to_string(stored.size()) + ") and exact");
  check(throws([&] { PngEncodeOptions o; o.filter = 9; encode_png(big, o); }), "encode_png rejects filter 9");
  Image bad = big; bad.pixels.pop_back();
  check(throws([&] { encode_png(bad); }), "encode_png rejects a pixel buffer of the wrong size");

  // PPM
  const Image rgb = random_image(7, 5, 3), gray = random_image(7, 5, 1), rgba = random_image(7, 5, 4);
  check(decode_pnm(encode_ppm(rgb)).pixels == rgb.pixels && decode_pnm(encode_ppm(rgb)).channels == 3, "encode_ppm P6 round trip");
  check(decode_pnm(encode_ppm(gray)).pixels == gray.pixels && decode_pnm(encode_ppm(gray)).channels == 1, "encode_ppm P5 round trip");
  const Image a = decode_pnm(encode_ppm(rgba));
  bool ok = a.channels == 3;
  for (size_t i = 0; i < 35 && ok; ++i) ok = a.pixels[3 * i] == rgba.pixels[4 * i] && a.pixels[3 * i + 2] == rgba.pixels[4 * i + 2];
  check(ok, "encode_ppm drops alpha");
}

static void test_detect_and_limits() {
  std::cout << "[format detection / limits / errors]\n";
  const std::vector<uint8_t> png = encode_png(random_image(4, 4, 3));
  const Image im3 = random_image(4, 4, 3);
  const std::vector<uint8_t> ppm = encode_ppm(im3);
  const std::vector<uint8_t> jpg = {0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F', 0};
  std::vector<uint8_t> bmp(40, 0); bmp[0] = 'B'; bmp[1] = 'M'; bmp[14] = 40;
  check(detect_format(png) == Format::Png && detect_format(ppm) == Format::Pnm && detect_format(jpg) == Format::Jpeg && detect_format(bmp) == Format::Bmp, "detect_format png / pnm / jpeg / bmp");
  check(detect_format(std::vector<uint8_t>{}) == Format::Unknown && detect_format(std::vector<uint8_t>{'B', 'M'}) == Format::Unknown &&
            detect_format(std::vector<uint8_t>{'P', '7', '\n'}) == Format::Unknown && detect_format(std::vector<uint8_t>{'H', 'i'}) == Format::Unknown,
        "detect_format: empty, short, P7 and text are unknown");
  check(std::string(format_name(Format::Jpeg)) == "jpeg" && std::string(format_name(Format::Unknown)) == "unknown", "format_name");
  check(throws([&] { decode_png(jpg); }) && throws([&] { decode_bmp(png); }) && throws([&] { decode_pnm(png); }), "decoders reject foreign formats");
  check(throws([] { decode_png(std::vector<uint8_t>{}); }) && throws([] { decode_bmp(std::vector<uint8_t>{}); }) && throws([] { decode_pnm(std::vector<uint8_t>{}); }), "decoders reject empty input");

  // pixel limit is checked before allocation
  DecodeOptions small; small.max_pixels = 15;
  check(throws([&] { decode_png(png, small); }), "PNG: 16 px above a limit of 15 throws");
  small.max_pixels = 16;
  check(decode_png(png, small).width == 4, "PNG: exactly at the limit decodes");
  check(throws([&] { DecodeOptions o; o.max_pixels = 15; decode_pnm(ppm, o); }), "PNM: pixel limit");
  // a PNG header that claims 2^31-1 x 2^31-1 (CRC repaired): rejected by the limit, instantly
  std::vector<uint8_t> huge = png;
  auto set32 = [&](size_t pos, uint32_t v) { for (int i = 0; i < 4; ++i) huge[pos + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (24 - 8 * i)); };
  set32(16, 0x7fffffff); set32(20, 0x7fffffff);
  // repair the IHDR CRC (bytes 29..32 cover type + 13 data bytes starting at 12)
  {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 12; i < 29; ++i) { crc ^= huge[i]; for (int k = 0; k < 8; ++k) crc = (crc & 1) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1; }
    set32(29, ~crc);
  }
  const auto t0 = std::chrono::steady_clock::now();
  check(throws([&] { decode_png(huge); }), "PNG claiming 2147483647 x 2147483647 pixels is rejected");
  check(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0, "... without allocating or looping");
  // PNM header claiming a large image with a few bytes of data
  const std::string head = "P6\n8000 8000\n255\nabc";
  check(throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(head.data()), head.size()); }), "PNM: 8000x8000 header with 3 bytes of data throws");
  const std::string head2 = "P3\n8000 8000\n255\n1 2 3";
  check(throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(head2.data()), head2.size()); }), "PNM ascii: 8000x8000 header with 3 samples throws");
  const std::string bad1 = "P5\n0 5\n255\n", bad2 = "P5\n3 3\n0\n", bad3 = "P5\n3 3\n65536\n", bad4 = "P2\n1 1\n10\n11\n", bad5 = "P5\n3 x\n255\n";
  check(throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(bad1.data()), bad1.size()); }) && throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(bad2.data()), bad2.size()); }) &&
            throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(bad3.data()), bad3.size()); }) && throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(bad4.data()), bad4.size()); }) &&
            throws([&] { decode_pnm(reinterpret_cast<const uint8_t*>(bad5.data()), bad5.size()); }),
        "PNM: zero width, maxval 0 / 65536, sample above maxval, non-numeric token throw");
  // BMP 8000x8000 24-bit header without pixel data
  std::vector<uint8_t> bm(54, 0);
  bm[0] = 'B'; bm[1] = 'M'; bm[10] = 54; bm[14] = 40; bm[18] = 0x40; bm[19] = 0x1F; bm[22] = 0x40; bm[23] = 0x1F; bm[26] = 1; bm[28] = 24;
  check(throws([&] { decode_bmp(bm); }), "BMP: 8000x8000 header without pixel data throws");
  bm[18] = bm[19] = bm[20] = bm[21] = 0xff; bm[22] = bm[23] = bm[24] = bm[25] = 0x7f;  // width -1, height huge
  check(throws([&] { decode_bmp(bm); }), "BMP: negative width / huge height throws");

  // preprocessing argument errors
  const Image im = random_image(8, 6, 3);
  check(throws([&] { apply_orientation(im, 0); }) && throws([&] { apply_orientation(im, 9); }), "apply_orientation rejects 0 and 9");
  check(throws([&] { resize(im, 0, 3, Filter::Bilinear); }) && throws([&] { resize(im, 3, -1, Filter::Bilinear); }), "resize rejects non-positive sizes");
  check(throws([&] { crop(im, 5, 0, 4, 2); }) && throws([&] { center_crop(im, 0, 3); }) && throws([&] { pad(im, -1, 0, 0, 0); }), "crop / center_crop / pad reject bad arguments");
  Image empty;
  check(throws([&] { resize(empty, 2, 2, Filter::Box); }) && throws([&] { to_rgb(empty); }), "empty images are rejected");
  Image five = im; five.channels = 2;
  check(throws([&] { resize(five, 2, 2, Filter::Box); }), "unsupported channel count is rejected");
}

// ---- corrupt PNG / BMP / PNM behaviour ------------------------------------------------------------------------------

static uint32_t crc_of(const uint8_t* p, size_t n) {
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) { crc ^= p[i]; for (int k = 0; k < 8; ++k) crc = (crc & 1) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1; }
  return ~crc;
}
// Recomputes every chunk CRC (walks as far as the chunk structure is intact) so that mutations reach the decoder proper.
static void fix_png_crcs(std::vector<uint8_t>& d) {
  size_t pos = 8;
  while (pos + 12 <= d.size()) {
    const size_t len = (static_cast<size_t>(d[pos]) << 24) | (static_cast<size_t>(d[pos + 1]) << 16) | (static_cast<size_t>(d[pos + 2]) << 8) | d[pos + 3];
    if (len > d.size() || pos + 12 + len > d.size()) return;
    const uint32_t c = crc_of(&d[pos + 4], 4 + len);
    for (int i = 0; i < 4; ++i) d[pos + 8 + len + static_cast<size_t>(i)] = static_cast<uint8_t>(c >> (24 - 8 * i));
    pos += 12 + len;
  }
}
// {offset of the chunk, length of its data} for the first chunk of this type
static std::pair<size_t, size_t> find_chunk(const std::vector<uint8_t>& d, const char* type) {
  size_t pos = 8;
  while (pos + 12 <= d.size()) {
    const size_t len = (static_cast<size_t>(d[pos]) << 24) | (static_cast<size_t>(d[pos + 1]) << 16) | (static_cast<size_t>(d[pos + 2]) << 8) | d[pos + 3];
    if (std::memcmp(&d[pos + 4], type, 4) == 0) return {pos, len};
    pos += 12 + len;
  }
  return {0, 0};
}

static void test_png_errors() {
  std::cout << "[PNG error handling]\n";
  const Image im = random_image(9, 7, 3);
  PngEncodeOptions o; o.filter = 2; o.deflate = PngEncodeOptions::Deflate::Stored;
  const std::vector<uint8_t> png = encode_png(im, o);
  check(decode_png(png).pixels == im.pixels, "baseline file decodes");
  // every proper prefix is an error (the decoder requires IEND)
  bool all_throw = true;
  for (size_t n = 0; n < png.size(); ++n) all_throw = all_throw && throws([&] { decode_png(png.data(), n); });
  check(all_throw, "every proper prefix of a PNG throws (" + std::to_string(png.size()) + " lengths)");
  std::vector<uint8_t> d = png;
  auto idat = find_chunk(d, "IDAT");
  d[idat.first + 10] ^= 0x55;  // inside the IDAT data without fixing the CRC
  check(throws([&] { decode_png(d); }), "bad CRC in a critical chunk throws");
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "corrupted deflate data / Adler-32 throws");
  d = png;
  d[idat.first + 8 + 2 + 5 + 0] = 9;  // the first scanline's filter byte (after zlib header and stored block header)
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "unknown scanline filter type 9 throws");
  d = png;  // an unknown ancillary chunk with a bad CRC is ignored, a good one too
  std::vector<uint8_t> extra = {0, 0, 0, 2, 'p', 'r', 'V', 't', 1, 2, 0, 0, 0, 0};
  d.insert(d.begin() + static_cast<std::ptrdiff_t>(find_chunk(d, "IDAT").first), extra.begin(), extra.end());
  check(decode_png(d).pixels == im.pixels, "ancillary chunk with a bad CRC is skipped");
  d = png;
  d[find_chunk(d, "IHDR").first + 8 + 8] = 7;  // bit depth 7
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "bit depth 7 throws");
  d = png;
  d[find_chunk(d, "IHDR").first + 8 + 9] = 3;  // palette colour type, no PLTE
  d[find_chunk(d, "IHDR").first + 8 + 8] = 8;
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "palette image without PLTE throws");
  d = png;
  d[find_chunk(d, "IHDR").first + 8 + 12] = 2;  // interlace method 2
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "interlace method 2 throws");
  d = png;
  d[find_chunk(d, "IHDR").first + 8 + 3] = 0; d[find_chunk(d, "IHDR").first + 8 + 2] = 0; d[find_chunk(d, "IHDR").first + 8 + 1] = 0; d[find_chunk(d, "IHDR").first + 8] = 0;  // width 0
  fix_png_crcs(d);
  check(throws([&] { decode_png(d); }), "width 0 throws");
  // palette index beyond PLTE
  Image pal_img; pal_img.width = 2; pal_img.height = 1; pal_img.channels = 1; pal_img.pixels = {0, 0};
  {
    // hand-built 8-bit palette PNG with two entries and an index 5
    std::vector<uint8_t> raw = {0, 0, 5};
    std::vector<uint8_t> z = {0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, 0, 0, 5};
    const uint32_t ad = adler(raw);
    for (int s = 24; s >= 0; s -= 8) z.push_back(static_cast<uint8_t>(ad >> s));
    auto chunk = [](const char* t, const std::vector<uint8_t>& body) {
      std::vector<uint8_t> c = {0, 0, 0, 0};
      c[0] = static_cast<uint8_t>(body.size() >> 24); c[1] = static_cast<uint8_t>(body.size() >> 16); c[2] = static_cast<uint8_t>(body.size() >> 8); c[3] = static_cast<uint8_t>(body.size());
      c.insert(c.end(), t, t + 4); c.insert(c.end(), body.begin(), body.end());
      const uint32_t crc = crc_of(&c[4], 4 + body.size());
      for (int s = 24; s >= 0; s -= 8) c.push_back(static_cast<uint8_t>(crc >> s));
      return c;
    };
    std::vector<uint8_t> f = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    auto add = [&](const std::vector<uint8_t>& c) { f.insert(f.end(), c.begin(), c.end()); };
    add(chunk("IHDR", {0, 0, 0, 2, 0, 0, 0, 1, 8, 3, 0, 0, 0}));
    add(chunk("PLTE", {10, 20, 30, 40, 50, 60}));
    add(chunk("IDAT", z));
    add(chunk("IEND", {}));
    check(throws([&] { decode_png(f); }), "palette index beyond PLTE throws");
  }
  // IDAT split in two non-consecutive runs
  d = png;
  {
    auto at = find_chunk(d, "IDAT");
    std::vector<uint8_t> text = {0, 0, 0, 1, 't', 'E', 'X', 't', 'x', 0, 0, 0, 0};
    // IDAT, tEXt, IDAT: copy the IDAT chunk after a foreign chunk
    std::vector<uint8_t> idat_chunk(d.begin() + static_cast<std::ptrdiff_t>(at.first), d.begin() + static_cast<std::ptrdiff_t>(at.first + 12 + at.second));
    d.insert(d.begin() + static_cast<std::ptrdiff_t>(at.first + 12 + at.second), text.begin(), text.end());
    d.insert(d.begin() + static_cast<std::ptrdiff_t>(at.first + 12 + at.second + text.size()), idat_chunk.begin(), idat_chunk.end());
    fix_png_crcs(d);
    check(throws([&] { decode_png(d); }), "non-consecutive IDAT chunks throw");
  }
  // a header that claims 8000 x 8000 (inside the default 64 Mpx limit) over a tiny IDAT: refused after inflating the few bytes
  // there are, long before a pixel buffer of that size would be allocated
  {
    std::vector<uint8_t> f = png;
    const size_t ih = find_chunk(f, "IHDR").first + 8;
    f[ih + 0] = 0; f[ih + 1] = 0; f[ih + 2] = 0x1F; f[ih + 3] = 0x40; f[ih + 4] = 0; f[ih + 5] = 0; f[ih + 6] = 0x1F; f[ih + 7] = 0x40;
    fix_png_crcs(f);
    const auto t0 = std::chrono::steady_clock::now();
    check(throws([&] { decode_png(f); }), "PNG 8000x8000 header over 300 bytes of data throws (not enough image data)");
    check(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.5, "... quickly");
  }
  // zip bomb inside a PNG: 1 MiB of zeros in the IDAT of a file whose header says 4x4 -> decoded from the first bytes only
  {
    Image zeros; zeros.width = 1024; zeros.height = 1024; zeros.channels = 1; zeros.pixels.assign(1024 * 1024, 0);
    PngEncodeOptions eo; eo.filter = 0;
    std::vector<uint8_t> f = encode_png(zeros, eo);
    const size_t ih = find_chunk(f, "IHDR").first + 8;
    f[ih + 2] = 0; f[ih + 3] = 4; f[ih + 6] = 0; f[ih + 7] = 4;
    fix_png_crcs(f);
    const Image got = decode_png(f);
    check(got.width == 4 && got.height == 4 && got.pixels == std::vector<uint8_t>(16, 0), "IDAT that inflates to 1 MiB under a 4x4 header: surplus is dropped, the image decodes");
  }
  // surplus decompressed data (larger IDAT than the image needs) is ignored, not an error
  Image big = random_image(9, 7, 3);
  std::vector<uint8_t> two = encode_png(big, o);
  Image taller = random_image(9, 14, 3);
  std::vector<uint8_t> tall = encode_png(taller, o);
  // tall's IDAT data inside a file whose IHDR says 9x7
  {
    std::vector<uint8_t> f = tall;
    f[find_chunk(f, "IHDR").first + 8 + 7] = 7;
    fix_png_crcs(f);
    const Image got = decode_png(f);
    check(got.height == 7 && std::equal(got.pixels.begin(), got.pixels.end(), taller.pixels.begin()), "extra image data after the last row is ignored (output is the first rows)");
  }
}

// ---- property test: random valid PNGs of every kind --------------------------------------------------------------------

namespace {
struct RandPng {
  int w, h, bd, ct, interlace;
  std::vector<uint32_t> samples;  // (y * w + x) * ns + k
  std::vector<uint8_t> plte, trns;
};
int ns_of(int ct) { return ct == 0 ? 1 : ct == 2 ? 3 : ct == 3 ? 1 : ct == 4 ? 2 : 4; }

// A second, independent PNG writer (any colour type / depth / interlace, forward filters cycling 0..4, stored deflate).
std::vector<uint8_t> write_rand_png(const RandPng& r, int filter_seed) {
  const int ns = ns_of(r.ct), bits = r.bd * ns, bpp = std::max(1, bits / 8);
  static const int P[7][4] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
  std::vector<uint8_t> raw;
  int row_no = filter_seed;
  for (int pass = 0; pass < (r.interlace ? 7 : 1); ++pass) {
    const int x0 = r.interlace ? P[pass][0] : 0, y0 = r.interlace ? P[pass][1] : 0, dx = r.interlace ? P[pass][2] : 1, dy = r.interlace ? P[pass][3] : 1;
    std::vector<uint8_t> prev;
    if (x0 >= r.w) continue;  // a pass without pixels has no rows at all, not even filter bytes
    for (int y = y0; y < r.h; y += dy) {
      std::vector<uint8_t> row;
      int acc = 0, nacc = 0;
      for (int x = x0; x < r.w; x += dx)
        for (int k = 0; k < ns; ++k) {
          const uint32_t v = r.samples[(static_cast<size_t>(y) * r.w + x) * ns + k];
          if (r.bd == 16) { row.push_back(static_cast<uint8_t>(v >> 8)); row.push_back(static_cast<uint8_t>(v)); }
          else if (r.bd == 8) row.push_back(static_cast<uint8_t>(v));
          else { acc = (acc << r.bd) | static_cast<int>(v); nacc += r.bd; if (nacc == 8) { row.push_back(static_cast<uint8_t>(acc)); acc = nacc = 0; } }
        }
      if (nacc) row.push_back(static_cast<uint8_t>(acc << (8 - nacc)));
      if (prev.empty()) prev.assign(row.size(), 0);
      const int ft = (row_no++) % 5;
      raw.push_back(static_cast<uint8_t>(ft));
      for (size_t i = 0; i < row.size(); ++i) {
        const int a = i >= static_cast<size_t>(bpp) ? row[i - bpp] : 0, b = prev[i], c = i >= static_cast<size_t>(bpp) ? prev[i - bpp] : 0;
        int pr = 0;
        if (ft == 1) pr = a; else if (ft == 2) pr = b; else if (ft == 3) pr = (a + b) / 2;
        else if (ft == 4) { const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c); pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c); }
        raw.push_back(static_cast<uint8_t>(row[i] - pr));
      }
      prev = row;
    }
  }
  std::vector<uint8_t> z = {0x78, 0x01};
  for (size_t pos = 0; pos < raw.size() || pos == 0;) {
    const size_t len = std::min<size_t>(65535, raw.size() - pos);
    z.push_back(pos + len >= raw.size() ? 1 : 0);
    z.push_back(static_cast<uint8_t>(len)); z.push_back(static_cast<uint8_t>(len >> 8)); z.push_back(static_cast<uint8_t>(~len)); z.push_back(static_cast<uint8_t>((~len) >> 8));
    z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos), raw.begin() + static_cast<std::ptrdiff_t>(pos + len));
    pos += len;
    if (len == 0) break;
  }
  const uint32_t ad = adler(raw);
  for (int sh = 24; sh >= 0; sh -= 8) z.push_back(static_cast<uint8_t>(ad >> sh));
  std::vector<uint8_t> f = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  auto chunk = [&](const char* t, const std::vector<uint8_t>& body) {
    for (int sh = 24; sh >= 0; sh -= 8) f.push_back(static_cast<uint8_t>(body.size() >> sh));
    const size_t start = f.size();
    f.insert(f.end(), t, t + 4); f.insert(f.end(), body.begin(), body.end());
    const uint32_t crc = crc_of(&f[start], f.size() - start);
    for (int sh = 24; sh >= 0; sh -= 8) f.push_back(static_cast<uint8_t>(crc >> sh));
  };
  std::vector<uint8_t> ihdr;
  for (int v : {r.w, r.h}) for (int sh = 24; sh >= 0; sh -= 8) ihdr.push_back(static_cast<uint8_t>(v >> sh));
  ihdr.insert(ihdr.end(), {static_cast<uint8_t>(r.bd), static_cast<uint8_t>(r.ct), 0, 0, static_cast<uint8_t>(r.interlace)});
  chunk("IHDR", ihdr);
  if (!r.plte.empty()) chunk("PLTE", r.plte);
  if (!r.trns.empty()) chunk("tRNS", r.trns);
  chunk("IDAT", z);
  chunk("IEND", {});
  return f;
}

// What the decoder must return, straight from the PNG rules (see io/image.h).
Image rand_png_expected(const RandPng& r) {
  const int ns = ns_of(r.ct);
  const bool key = r.ct == 0 || r.ct == 2 ? !r.trns.empty() : false;
  const bool pal_alpha = r.ct == 3 && !r.trns.empty();
  const int oc = (r.ct == 4 || r.ct == 6 || key || pal_alpha) ? 4 : (r.ct == 0 ? 1 : 3);
  Image e; e.width = r.w; e.height = r.h; e.channels = oc; e.pixels.resize(static_cast<size_t>(r.w) * r.h * oc);
  const uint32_t maxv = (1u << std::min(r.bd, 8)) - 1;
  for (int i = 0; i < r.w * r.h; ++i) {
    const uint32_t* s = &r.samples[static_cast<size_t>(i) * ns];
    auto hi = [&](uint32_t v) { return static_cast<uint8_t>(r.bd == 16 ? v >> 8 : v); };
    uint8_t* o = &e.pixels[static_cast<size_t>(i) * oc];
    switch (r.ct) {
      case 0: {
        const uint8_t g = r.bd == 16 ? static_cast<uint8_t>(s[0] >> 8) : static_cast<uint8_t>(s[0] * 255 / maxv);
        if (oc == 1) o[0] = g;
        else { o[0] = o[1] = o[2] = g; o[3] = s[0] == (static_cast<uint32_t>(r.trns[0]) << 8 | r.trns[1]) ? 0 : 255; }
        break;
      }
      case 2:
        for (int k = 0; k < 3; ++k) o[k] = hi(s[k]);
        if (oc == 4) o[3] = (s[0] == (static_cast<uint32_t>(r.trns[0]) << 8 | r.trns[1]) && s[1] == (static_cast<uint32_t>(r.trns[2]) << 8 | r.trns[3]) && s[2] == (static_cast<uint32_t>(r.trns[4]) << 8 | r.trns[5])) ? 0 : 255;
        break;
      case 3:
        for (int k = 0; k < 3; ++k) o[k] = r.plte[3 * s[0] + k];
        if (oc == 4) o[3] = s[0] < r.trns.size() ? r.trns[s[0]] : 255;
        break;
      case 4: o[0] = o[1] = o[2] = hi(s[0]); o[3] = hi(s[1]); break;
      default: for (int k = 0; k < 4; ++k) o[k] = hi(s[k]); break;
    }
  }
  return e;
}
}  // namespace

static void test_random_pngs() {
  std::cout << "[random valid PNGs]\n";
  Tally t; t.group = "random PNGs (every colour type / depth, Adam7 and plain, tRNS, cycling filters) decode to the rule-based expectation";
  const int combos[][2] = {{0, 1}, {0, 2}, {0, 4}, {0, 8}, {0, 16}, {2, 8}, {2, 16}, {3, 1}, {3, 2}, {3, 4}, {3, 8}, {4, 8}, {4, 16}, {6, 8}, {6, 16}};
  for (const auto& cb : combos)
    for (int trial = 0; trial < 24; ++trial) {
      RandPng r;
      r.ct = cb[0]; r.bd = cb[1];
      r.w = 1 + static_cast<int>(rnd() % 13); r.h = 1 + static_cast<int>(rnd() % 13);
      if (trial % 6 == 0) { r.w = 1 + static_cast<int>(rnd() % 3); }  // narrow images: empty Adam7 passes
      const int ns = ns_of(r.ct);
      const uint32_t mask = r.bd == 16 ? 0xffffu : (1u << r.bd) - 1;
      const int npal = r.ct == 3 ? (1 << r.bd) : 0;
      r.samples.resize(static_cast<size_t>(r.w) * r.h * ns);
      for (auto& v : r.samples) v = ((rnd() % 4 == 0) ? (rnd() & 3) : rnd()) & mask;
      if (r.ct == 3) {
        for (auto& v : r.samples) v %= static_cast<uint32_t>(npal);
        r.plte.resize(static_cast<size_t>(npal) * 3);
        for (auto& b : r.plte) b = static_cast<uint8_t>(rnd());
      }
      if (trial % 3 == 1 && r.ct != 4 && r.ct != 6) {
        if (r.ct == 3) { r.trns.resize(1 + rnd() % static_cast<uint32_t>(npal)); for (auto& b : r.trns) b = static_cast<uint8_t>(rnd()); }
        else {
          const size_t pick = (rnd() % static_cast<uint32_t>(r.w * r.h)) * static_cast<size_t>(ns);
          for (int k = 0; k < ns; ++k) { r.trns.push_back(static_cast<uint8_t>(r.samples[pick + static_cast<size_t>(k)] >> 8)); r.trns.push_back(static_cast<uint8_t>(r.samples[pick + static_cast<size_t>(k)])); }
        }
      }
      const Image want = rand_png_expected(r);
      for (int il = 0; il < 2; ++il) {
        r.interlace = il;
        try {
          const Image got = decode_png(write_rand_png(r, trial));
          std::string detail;
          if (got.pixels != want.pixels) {
            detail = " got c" + std::to_string(got.channels) + " want c" + std::to_string(want.channels) + ":";
            for (size_t q = 0; q < std::min<size_t>(8, want.pixels.size()); ++q) detail += " " + std::to_string(q < got.pixels.size() ? got.pixels[q] : -1) + "/" + std::to_string(want.pixels[q]);
          }
          t.add(got.width == want.width && got.height == want.height && got.channels == want.channels && got.pixels == want.pixels,
                "ct" + std::to_string(r.ct) + " bd" + std::to_string(r.bd) + " " + std::to_string(r.w) + "x" + std::to_string(r.h) + " interlace " + std::to_string(il) + (r.trns.empty() ? "" : " tRNS") + detail);
        } catch (const std::exception& e) { t.add(false, std::string("threw ") + e.what()); }
      }
    }
  t.report();
}

// ---- fuzzing -------------------------------------------------------------------------------------------------------

static std::vector<uint8_t> mutate(const std::vector<uint8_t>& src, bool png_aware) {
  std::vector<uint8_t> d = src;
  if (d.empty()) return d;
  const int kind = static_cast<int>(rnd() % 8);
  switch (kind) {
    case 0: for (int i = 0, n = 1 + static_cast<int>(rnd() % 8); i < n; ++i) d[rnd() % d.size()] ^= static_cast<uint8_t>(1u << (rnd() % 8)); break;
    case 1: for (int i = 0, n = 1 + static_cast<int>(rnd() % 4); i < n; ++i) d[rnd() % d.size()] = static_cast<uint8_t>(rnd()); break;
    case 2: d.resize(rnd() % (d.size() + 1)); break;  // truncate
    case 3: if (d.size() > 2) { size_t a = rnd() % d.size(), n = 1 + rnd() % std::min<size_t>(16, d.size() - a); d.erase(d.begin() + static_cast<std::ptrdiff_t>(a), d.begin() + static_cast<std::ptrdiff_t>(a + n)); } break;
    case 4: { size_t a = rnd() % d.size(); for (uint32_t i = 0, n = 1 + rnd() % 12; i < n; ++i) d.insert(d.begin() + static_cast<std::ptrdiff_t>(a), static_cast<uint8_t>(rnd())); break; }
    case 5: if (d.size() >= 4) { size_t a = rnd() % (d.size() - 3); static const uint32_t v[] = {0, 0xffffffffu, 0x7fffffffu, 0x80000000u, 0x00010000u, 0xffffu, 0x100u}; const uint32_t x = v[rnd() % 7]; for (int i = 0; i < 4; ++i) d[a + static_cast<size_t>(i)] = static_cast<uint8_t>(x >> (8 * i)); } break;
    case 6: { size_t a = rnd() % d.size(), n = 1 + rnd() % std::min<size_t>(32, d.size() - a); std::vector<uint8_t> piece(d.begin() + static_cast<std::ptrdiff_t>(a), d.begin() + static_cast<std::ptrdiff_t>(a + n)); size_t b = rnd() % d.size(); d.insert(d.begin() + static_cast<std::ptrdiff_t>(b), piece.begin(), piece.end()); break; }
    default: for (size_t i = 0, n = 1 + rnd() % 6; i < n; ++i) d[rnd() % d.size()] = (rnd() & 1) ? 0xff : 0x00; break;
  }
  if (png_aware && kind != 2) fix_png_crcs(d);  // so that header / zlib damage is reached instead of stopping at the CRC check
  return d;
}

static void test_fuzz(const Fixtures& fx) {
  std::cout << "[fuzz]\n";
  const char* it = std::getenv("AIC_IMAGE_FUZZ_ITERS");
  const int iters = it ? std::atoi(it) : 60;
  DecodeOptions opt; opt.max_pixels = 1u << 22;  // 4 Mpx keeps worst-case memory small
  long decodes = 0, accepted = 0, rejected = 0, other = 0;
  double slowest = 0;
  auto run = [&](const std::vector<uint8_t>& bytes) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int which = 0; which < 3; ++which) {
      try {
        const Image im = which == 0 ? decode_png(bytes, opt) : which == 1 ? decode_bmp(bytes, opt) : decode_pnm(bytes, opt);
        // an accepted image must be self-consistent
        if (im.pixels.size() != static_cast<size_t>(im.width) * im.height * im.channels || (im.channels != 1 && im.channels != 3 && im.channels != 4)) ++other;
        ++accepted;
      } catch (const std::runtime_error&) {
        ++rejected;
      } catch (...) {
        ++other;
      }
      ++decodes;
    }
    slowest = std::max(slowest, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  };
  int files = 0;
  size_t idx = 0;
  for (const Json& c : fx.cases()) {
    const std::string kind = c.get("kind")->s;
    if (kind != "png" && kind != "bmp" && kind != "pnm") continue;
    if (idx++ % 3 != 0) continue;  // a third of the fixtures is plenty: they cover every code path already
    const std::vector<uint8_t> seed = read_bytes(fx.dir + "/" + c.get("file")->s);
    if (seed.size() > 20000) continue;
    ++files;
    for (int i = 0; i < iters; ++i) {
      std::vector<uint8_t> m = mutate(seed, kind == "png");
      if (rnd() % 3 == 0) m = mutate(m, kind == "png");  // stacked damage
      run(m);
    }
  }
  // inflate directly, from the zlib fixtures
  long zdec = 0, zrej = 0;
  for (const Json& c : fx.cases()) {
    if (c.get("kind")->s != "zlib") continue;
    const std::vector<uint8_t> z(fx.zdata.begin() + static_cast<std::ptrdiff_t>(uint_of(c, "zoff")), fx.zdata.begin() + static_cast<std::ptrdiff_t>(uint_of(c, "zoff") + uint_of(c, "zlen")));
    for (int i = 0; i < iters * 3; ++i) {
      std::vector<uint8_t> m = mutate(z, false);
      if (m.size() >= 2 && (rnd() & 1)) { m[0] = 0x78; m[1] = 0x9C; }  // keep a valid header so the deflate part is exercised
      try { zlib_decompress(m.data(), m.size(), 1 << 20); } catch (const std::runtime_error&) { ++zrej; } catch (...) { ++other; }
      ++zdec;
    }
  }
  // pure noise after a valid zlib header must never hang or crash
  for (int i = 0; i < 2000; ++i) {
    std::vector<uint8_t> m = {0x78, 0x9C};
    for (uint32_t k = 0, n = rnd() % 64; k < n; ++k) m.push_back(static_cast<uint8_t>(rnd()));
    try { zlib_decompress(m.data(), m.size(), 1 << 16); } catch (const std::runtime_error&) { ++zrej; } catch (...) { ++other; }
    ++zdec;
  }
  std::cout << "         " << files << " seed files x " << iters << " mutations, " << decodes << " decodes (" << accepted << " accepted, " << rejected << " rejected), "
            << zdec << " inflate runs (" << zrej << " rejected), slowest file " << slowest << " s\n";
  check(other == 0, "fuzz: only std::runtime_error escapes a decoder, accepted images are consistent");
  check(slowest < 5.0, "fuzz: no input takes more than 5 s");
}

// ---- misc preprocessing semantics -----------------------------------------------------------------------------------

static void test_preprocessing() {
  std::cout << "[preprocessing]\n";
  Image g; g.width = 3; g.height = 1; g.channels = 1; g.pixels = {10, 20, 30};
  const Image r = to_rgb(g);
  check(r.channels == 3 && r.pixels == std::vector<uint8_t>({10, 10, 10, 20, 20, 20, 30, 30, 30}), "to_rgb: gray replicated");
  Image a; a.width = 2; a.height = 1; a.channels = 4; a.pixels = {200, 100, 50, 0, 200, 100, 50, 255};
  const Image ra = to_rgb(a, {7, 8, 9});
  check(ra.pixels[0] == 7 && ra.pixels[1] == 8 && ra.pixels[2] == 9 && ra.pixels[3] == 200 && ra.pixels[5] == 50, "to_rgb: alpha 0 shows the background, alpha 255 the pixel");
  check(to_rgb(a).pixels[0] == 255, "to_rgb: default background is white");

  const Image src = random_image(10, 6, 3);
  check(resize(src, 10, 6, Filter::Lanczos).pixels == src.pixels, "resize to the same size is the identity");
  const Image up = resize(src, 20, 12, Filter::Nearest);
  bool nn = up.width == 20 && up.height == 12;
  for (int y = 0; y < 12 && nn; ++y) for (int x = 0; x < 20 && nn; ++x) nn = std::memcmp(up.row(y) + 3 * x, src.row(y / 2) + 3 * (x / 2), 3) == 0;
  check(nn, "nearest 2x upscale replicates pixels");
  Image flat; flat.width = 17; flat.height = 9; flat.channels = 3; flat.pixels.assign(17 * 9 * 3, 123);
  bool flat_ok = true;
  for (Filter f : {Filter::Nearest, Filter::Box, Filter::Bilinear, Filter::Hamming, Filter::Bicubic, Filter::Lanczos}) {
    const Image o = resize(flat, 5, 31, f), o2 = resize(flat, 40, 4, f);
    for (uint8_t v : o.pixels) flat_ok = flat_ok && v == 123;
    for (uint8_t v : o2.pixels) flat_ok = flat_ok && v == 123;
  }
  check(flat_ok, "resize keeps a flat colour exactly (coefficients sum to 1) for every filter");

  const Image rs = resize_shorter_side(src, 3, Filter::Box);  // 10x6 -> 5x3
  check(rs.width == 5 && rs.height == 3, "resize_shorter_side landscape");
  check(resize_shorter_side(src, 6, Filter::Box).pixels == src.pixels, "resize_shorter_side: already that size is the identity");
  const Image cc = center_crop(src, 4, 2);  // offsets (10-4)/2 = 3, (6-2)/2 = 2
  check(cc.width == 4 && cc.height == 2 && std::memcmp(cc.row(0), src.row(2) + 9, 12) == 0, "center_crop picks the middle");
  const Image cc2 = center_crop(src, 5, 3);  // odd differences: (10-5)/2 = 2.5 -> 2 (even), (6-3)/2 = 1.5 -> 2 (even)
  check(std::memcmp(cc2.row(0), src.row(2) + 6, 15) == 0, "center_crop rounds half to even like Python's round()");
  const Image big = center_crop(src, 12, 8, 9);  // pads (1,1,1,1)... left (12-10)//2 = 1, top (8-6)//2 = 1
  check(big.width == 12 && big.height == 8 && big.row(0)[0] == 9 && std::memcmp(big.row(1) + 3, src.row(0), 30) == 0, "center_crop larger than the image pads with the fill value");
  const Image pd = pad(src, 1, 2, 3, 4, {1, 2, 3, 4});
  check(pd.width == 14 && pd.height == 12 && pd.row(0)[0] == 1 && pd.row(0)[1] == 2 && pd.row(0)[2] == 3 && std::memcmp(pd.row(2) + 3, src.row(0), 30) == 0, "pad: borders per channel, content in place");

  // letterbox: a 200x100 photo into 64x64
  const Image wide = random_image(200, 100, 3);
  const Letterbox lb = letterbox(wide, 64, Filter::Bilinear, {114, 114, 114, 255});
  check(lb.image.width == 64 && lb.image.height == 64 && lb.scale == 0.32 && lb.content_w == 64 && lb.content_h == 32 && lb.offset_x == 0 && lb.offset_y == 16, "letterbox geometry (scale 0.32, content 64x32, offset 0,16)");
  check(lb.image.row(0)[0] == 114 && lb.image.row(15)[2] == 114 && lb.image.row(48)[1] == 114 && lb.image.row(16)[0] == resize(wide, 64, 32, Filter::Bilinear).row(0)[0], "letterbox: fill outside, resized image inside");
  check(std::fabs(lb.to_source_x(32) - 100.0) < 1e-9 && std::fabs(lb.to_source_y(32) - 50.0) < 1e-9 && std::fabs(lb.to_source_y(16) - 0.0) < 1e-9, "letterbox: canvas coordinates map back to the source photo");
  const Image tall = random_image(30, 90, 1);
  const Letterbox lt = letterbox(tall, 90);
  check(lt.content_w == 30 && lt.content_h == 90 && lt.offset_x == 30 && lt.offset_y == 0 && lt.scale == 1.0, "letterbox: tall image, scale 1");
  const Letterbox sq = pad_to_square(tall, {5, 5, 5, 5});
  check(sq.image.width == 90 && sq.image.height == 90 && sq.scale == 1.0 && sq.offset_x == 30 && sq.image.row(0)[0] == 5 && sq.image.row(0)[30] == tall.row(0)[0], "pad_to_square keeps pixels and reports offsets");
  const Image tiny = random_image(1, 1, 3);
  check(letterbox(tiny, 8).content_w == 8 && letterbox(random_image(1000, 3, 3), 10).content_h == 1, "letterbox: a very thin image keeps at least one row");
}

int main() {
  const Fixtures fx;
  if (!fx.ok) {
    check(false, "fixtures not found: run from the repository root (tests/data/image/manifest.json) or set AIC_TEST_DATA");
  } else {
    std::cout << "fixtures: " << fx.dir << " (" << fx.cases().size() << " cases)\n";
    test_decode_fixtures(fx);
    test_inflate(fx);
    test_resize_goldens(fx);
    test_geometry_goldens(fx);
    test_torchvision(fx);
  }
  test_encoders();
  test_detect_and_limits();
  test_png_errors();
  test_preprocessing();
  test_random_pngs();
  if (fx.ok) test_fuzz(fx);
  std::cout << (g_fail == 0 ? "\nALL IMAGE TESTS PASSED\n" : "\nIMAGE TESTS FAILED: " + std::to_string(g_fail) + "\n");
  return g_fail == 0 ? 0 : 1;
}
