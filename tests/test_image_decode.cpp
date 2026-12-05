// CPU test of io/image_decode (the one entry point for PNG / BMP / PNM / JPEG): dispatch by magic bytes, equality with the
// format-specific decoders, JPEG against the Pillow references of tests/data/jpeg, EXIF orientation, reduced-size decoding,
// limits and errors.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "io/image_decode.h"
#include "io/jpeg.h"
#include "io/json.h"

using namespace aic;
namespace fs = std::filesystem;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; }
  return false;
}

static fs::path find_data(const char* name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  return {};
}
static std::vector<uint8_t> bytes_of(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static bool same(const io::Image& a, const io::Image& b) { return a.width == b.width && a.height == b.height && a.channels == b.channels && a.pixels == b.pixels; }

int main() {
  const fs::path img = find_data("image"), jpg = find_data("jpeg");
  check(!img.empty() && !jpg.empty(), "fixtures tests/data/image and tests/data/jpeg found");
  if (img.empty() || jpg.empty()) return 1;

  std::cout << "[PNG / BMP / PNM: same pixels as the format-specific decoders]\n";
  int n_png = 0, n_bmp = 0, n_pnm = 0, differs = 0;
  for (const char* sub : {"png", "bmp", "pnm"})
    for (const auto& e : fs::directory_iterator(img / sub)) {
      const auto d = bytes_of(e.path());
      io::Image want;
      try {
        want = io::detect_format(d) == io::Format::Png ? io::decode_png(d) : io::detect_format(d) == io::Format::Bmp ? io::decode_bmp(d) : io::decode_pnm(d);
      } catch (const std::exception&) { continue; }  // fixtures that exist to be refused: decode_image must refuse them too
      ++(std::string(sub) == "png" ? n_png : std::string(sub) == "bmp" ? n_bmp : n_pnm);
      if (!same(io::decode_image(d), want)) { ++differs; std::cout << "      differs: " << e.path() << "\n"; }
    }
  std::cout << "      " << n_png << " PNG, " << n_bmp << " BMP, " << n_pnm << " PNM files\n";
  check(n_png > 20 && n_bmp > 5 && n_pnm > 3 && differs == 0, "decode_image == decode_png / decode_bmp / decode_pnm on every fixture");

  std::cout << "[JPEG against Pillow]\n";
  const io::Json manifest = io::parse_json(io::read_file((jpg / "manifest.json").string()));
  int checked = 0, bad = 0, scaled = 0;
  for (const io::Json& c : manifest.get("cases")->a) {
    if (c.get("kind")->s == "reject" || c.get("kind")->s == "exif") continue;
    const auto d = bytes_of(jpg / c.get("jpg")->s);
    const auto ref = bytes_of(jpg / c.get("ref")->s);
    io::DecodeImageOptions o;
    o.jpeg_scale_denom = static_cast<int>(c.num("scale", 1));
    const io::Image got = io::decode_image(d, o);
    const io::Image want = io::decode_pnm(ref);
    ++checked;
    scaled += o.jpeg_scale_denom > 1;
    if (!same(got, want)) { ++bad; if (bad <= 5) std::cout << "      differs: " << c.get("name")->s << "\n"; }
  }
  std::cout << "      " << checked << " files (" << scaled << " at reduced size)\n";
  check(checked > 100 && scaled > 5 && bad == 0, "decode_image(JPEG) equals the Pillow reference pixel for pixel (all layouts, scans, CMYK, reduced size)");

  std::cout << "[EXIF orientation]\n";
  bool upright_ok = true, raw_ok = true;
  int exif_cases = 0;
  for (const io::Json& c : manifest.get("cases")->a) {
    if (c.get("kind")->s != "exif") continue;
    const auto d = bytes_of(jpg / c.get("jpg")->s);
    const int orient = static_cast<int>(c.num("orientation", 1));
    io::DecodeImageOptions off;
    off.apply_exif_orientation = false;
    const io::Image raw = io::decode_image(d, off), up = io::decode_image(d);
    ++exif_cases;
    raw_ok = raw_ok && raw.width == c.num("width", 0) && raw.height == c.num("height", 0);
    const bool swapped = orient >= 5;
    upright_ok = upright_ok && (swapped ? up.width == raw.height && up.height == raw.width : up.width == raw.width && up.height == raw.height);
    if (orient == 2) for (int y = 0; y < raw.height; ++y) for (int x = 0; x < raw.width; ++x) for (int ch = 0; ch < raw.channels; ++ch)
      upright_ok = upright_ok && up.row(y)[static_cast<size_t>(x) * raw.channels + ch] == raw.row(y)[static_cast<size_t>(raw.width - 1 - x) * raw.channels + ch];  // mirrored left-right
    if (orient == 4) for (int y = 0; y < raw.height; ++y) upright_ok = upright_ok && std::equal(up.row(y), up.row(y) + up.stride(), raw.row(raw.height - 1 - y));  // flipped top-bottom
    if (orient == 1) upright_ok = upright_ok && same(up, raw);
  }
  check(exif_cases >= 8 && raw_ok, "apply_exif_orientation=false returns the stored pixels");
  check(upright_ok, "apply_exif_orientation=true: sizes swap for 5..8, mirror and flip are right, orientation 1 unchanged");

  std::cout << "[limits and errors]\n";
  const auto png = bytes_of(img / "png" / "ct0_bd16_i0_17x33_cycle_huffman.png");  // 17 x 33 px
  io::DecodeImageOptions tiny;
  tiny.max_pixels = 4;
  check(throws([&] { io::decode_image(png, tiny); }), "PNG over max_pixels is refused");
  const auto some_jpg = bytes_of(jpg / manifest.get("cases")->a[0].get("jpg")->s);
  check(throws([&] { io::decode_image(some_jpg, tiny); }), "JPEG over max_pixels is refused");
  check(throws([&] { io::decode_image(std::vector<uint8_t>{}); }), "empty input");
  check(throws([&] { io::decode_image(std::vector<uint8_t>(100, 0x41)); }), "unrecognised bytes");
  std::vector<uint8_t> cut(some_jpg.begin(), some_jpg.begin() + static_cast<std::ptrdiff_t>(some_jpg.size() / 3));
  check(throws([&] { io::decode_image(cut); }), "truncated JPEG");
  check(throws([&] { io::decode_image_file("/nonexistent/photo.jpg"); }), "missing file");
  const std::string tmp = (fs::temp_directory_path() / "aic_test_image_decode.jpg").string();
  { std::ofstream f(tmp, std::ios::binary); f.write(reinterpret_cast<const char*>(some_jpg.data()), static_cast<std::streamsize>(some_jpg.size())); }
  check(same(io::decode_image_file(tmp), io::decode_image(some_jpg)), "decode_image_file reads the same pixels");
  fs::remove(tmp);

  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nALL IMAGE DECODE TESTS PASSED") << "\n";
  return g_fail ? 1 : 0;
}
