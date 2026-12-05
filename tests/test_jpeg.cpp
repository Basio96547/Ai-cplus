// CPU-only tests for the JPEG decoder (io/jpeg.cpp).
//  * every case of tests/data/jpeg/manifest.json (made by scripts/make_jpeg_fixture.py) is decoded and compared with what
//    Pillow / libjpeg-turbo produced from the same bytes: baseline, progressive, all sampling layouts, restart markers,
//    CMYK / YCCK / Adobe RGB, EXIF orientation, scaled decoding (1/2, 1/4, 1/8). The comparison must be bit-exact.
//  * files that must be refused (arithmetic, lossless, 12-bit, missing tables, truncated, dimension bombs, ...)
//  * truncation sweep: cutting a valid file anywhere either throws or reproduces the full decode exactly
//  * fuzz: >= 20000 deterministic mutations; no crash, no hang (watchdog + per-call limit), bounded memory,
//    only std::runtime_error ever escapes. Build with -fsanitize=address,undefined for the full effect.
// Optional environment: AIC_JPEG_CORPUS=dir (a corpus from `make_jpeg_fixture.py --corpus dir`, compared the same way),
// AIC_JPEG_BENCH=dir (files from `make_jpeg_fixture.py --bench dir`, timed), AIC_JPEG_FUZZ=n (iterations, default 24000).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "io/jpeg.h"
#include "io/json.h"

using namespace aic;
namespace fs = std::filesystem;

// ---- allocation accounting: the fuzz asserts that no input makes the decoder allocate more than a bounded amount ----------
static std::atomic<size_t> g_live{0}, g_peak{0};
void* operator new(size_t n) {
  void* p = std::malloc(n + 16);
  if (!p) throw std::bad_alloc();
  *static_cast<size_t*>(p) = n;
  const size_t live = g_live.fetch_add(n) + n;
  size_t peak = g_peak.load();
  while (live > peak && !g_peak.compare_exchange_weak(peak, live)) {}
  return static_cast<char*>(p) + 16;
}
void operator delete(void* p) noexcept {
  if (!p) return;
  char* b = static_cast<char*>(p) - 16;
  g_live.fetch_sub(*reinterpret_cast<size_t*>(b));
  std::free(b);
}
void operator delete(void* p, size_t) noexcept { operator delete(p); }

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

using Bytes = std::vector<uint8_t>;
static Bytes read_bytes(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return Bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string fixture_dir() {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / "jpeg");
  cands.push_back(fs::path(__FILE__).parent_path() / "data" / "jpeg");
  cands.push_back("tests/data/jpeg");
  cands.push_back("../tests/data/jpeg");
  for (const fs::path& c : cands)
    if (fs::exists(c / "manifest.json")) return c.string();
  return "";
}

struct Ppm {
  int w = 0, h = 0, c = 0;
  Bytes px;
};
static bool read_ppm(const fs::path& p, Ppm& out) {
  const Bytes b = read_bytes(p);
  if (b.size() < 8 || b[0] != 'P' || (b[1] != '5' && b[1] != '6')) return false;
  size_t pos = 2;
  long v[3];
  for (int i = 0; i < 3; ++i) {
    while (pos < b.size() && (b[pos] == ' ' || b[pos] == '\n')) ++pos;
    char* e = nullptr;
    v[i] = std::strtol(reinterpret_cast<const char*>(&b[pos]), &e, 10);
    pos += static_cast<size_t>(e - reinterpret_cast<const char*>(&b[pos]));
  }
  ++pos;  // single whitespace after maxval
  out.w = static_cast<int>(v[0]);
  out.h = static_cast<int>(v[1]);
  out.c = b[1] == '6' ? 3 : 1;
  out.px.assign(b.begin() + static_cast<ptrdiff_t>(pos), b.end());
  return out.px.size() == static_cast<size_t>(out.w) * static_cast<size_t>(out.h) * static_cast<size_t>(out.c);
}

// ---- watchdog: a hang anywhere aborts the process with a message instead of blocking the suite --------------------------
static std::atomic<uint64_t> g_progress{0};
static std::atomic<bool> g_stop{false};
static const char* g_where = "";
static void watchdog() {
  uint64_t last = ~uint64_t{0};
  int still = 0;
  while (!g_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    const uint64_t cur = g_progress.load();
    if (cur == last) {
      if (++still > 120) {  // 30 s without any decode finishing
        std::cerr << "WATCHDOG: no progress for 30 s in " << g_where << " (decoder hang)\n";
        std::abort();
      }
    } else {
      still = 0;
      last = cur;
    }
  }
}
static void tick(const char* where) {
  g_where = where;
  g_progress.fetch_add(1);
}

// ---- manifest cases --------------------------------------------------------------------------------------------------
struct Stats {
  size_t files = 0, bad_files = 0, samples = 0, bad_samples = 0;
  int max_diff = 0;
};

static void run_manifest(const std::string& dir, const std::string& label, bool verbose) {
  std::cout << "[" << label << "] " << dir << "\n";
  const io::Json man = io::parse_json(io::read_file(dir + "/manifest.json"));
  const io::Json* cases = man.get("cases");
  check(cases && !cases->a.empty(), "manifest has cases");
  if (!cases) return;
  std::map<std::string, Stats> by_kind;
  Stats all;
  size_t rejects = 0, rejects_ok = 0;
  std::map<std::string, std::string> reject_msgs;
  std::vector<std::string> failures;
  for (const io::Json& c : cases->a) {
    const std::string name = c.get("name")->s, kind = c.get("kind") ? c.get("kind")->s : "";
    const Bytes jpg = read_bytes(fs::path(dir) / c.get("jpg")->s);
    tick("manifest");
    if (c.get("expect") && c.get("expect")->s == "error") {
      ++rejects;
      try {
        io::decode_jpeg(jpg.data(), jpg.size());
        failures.push_back(name + " was decoded but must be rejected");
      } catch (const std::runtime_error& e) {
        ++rejects_ok;
        reject_msgs[name] = e.what();
      } catch (...) {
        failures.push_back(name + " threw something other than std::runtime_error");
      }
      continue;
    }
    const int scale = static_cast<int>(c.num("scale", 1));
    Ppm ref;
    if (!read_ppm(fs::path(dir) / c.get("ref")->s, ref)) {
      failures.push_back(name + ": unreadable reference");
      continue;
    }
    Stats& ks = by_kind[kind];
    ++ks.files;
    ++all.files;
    bool bad = false;
    try {
      const io::JpegImage im = io::decode_jpeg(jpg.data(), jpg.size(), scale);
      if (im.width != ref.w || im.height != ref.h || im.channels != ref.c ||
          im.pixels.size() != ref.px.size()) {
        failures.push_back(name + ": shape " + std::to_string(im.width) + "x" + std::to_string(im.height) + "x" +
                           std::to_string(im.channels) + " instead of " + std::to_string(ref.w) + "x" + std::to_string(ref.h) +
                           "x" + std::to_string(ref.c));
        bad = true;
      } else {
        size_t nbad = 0;
        int md = 0;
        for (size_t i = 0; i < ref.px.size(); ++i) {
          const int d = std::abs(int{im.pixels[i]} - int{ref.px[i]});
          if (d) ++nbad;
          md = std::max(md, d);
        }
        ks.samples += ref.px.size();
        all.samples += ref.px.size();
        ks.bad_samples += nbad;
        all.bad_samples += nbad;
        ks.max_diff = std::max(ks.max_diff, md);
        all.max_diff = std::max(all.max_diff, md);
        if (md > static_cast<int>(c.num("max_diff", 0))) {
          failures.push_back(name + ": " + std::to_string(nbad) + " samples differ, max difference " + std::to_string(md));
          bad = true;
        }
      }
      if (im.exif_orientation != static_cast<int>(c.num("orientation", 1))) {
        failures.push_back(name + ": exif orientation " + std::to_string(im.exif_orientation));
        bad = true;
      }
      if (scale == 1) {
        const io::JpegInfo inf = io::jpeg_info(jpg.data(), jpg.size());
        if (inf.width != ref.w || inf.height != ref.h || inf.channels != ref.c ||
            inf.exif_orientation != static_cast<int>(c.num("orientation", 1))) {
          failures.push_back(name + ": jpeg_info disagrees with the decode");
          bad = true;
        }
      }
    } catch (const std::exception& e) {
      failures.push_back(name + ": threw " + e.what());
      bad = true;
    }
    if (bad) {
      ++ks.bad_files;
      ++all.bad_files;
    }
  }
  for (const std::string& f : failures) std::cout << "    " << f << "\n";
  if (verbose) {
    for (auto& [k, s] : by_kind)
      std::cout << "    " << k << ": " << s.files << " files, " << s.samples << " samples compared, " << s.bad_samples
                << " differ, max diff " << s.max_diff << "\n";
    for (auto& [n, m] : reject_msgs) std::cout << "    rejected " << n << ": " << m << "\n";
  }
  check(failures.empty(), label + ": " + std::to_string(all.files) + " decodes equal Pillow/libjpeg-turbo (" +
                              std::to_string(all.samples) + " samples, " + std::to_string(all.bad_samples) +
                              " differ, max difference " + std::to_string(all.max_diff) + "), " + std::to_string(rejects_ok) + "/" +
                              std::to_string(rejects) + " bad files rejected");
}

// ---- small helpers on the bytes of a fixture --------------------------------------------------------------------------
static Bytes load_fixture(const std::string& dir, const std::string& name) { return read_bytes(fs::path(dir) / (name + ".jpg")); }

static bool same_image(const io::JpegImage& a, const io::JpegImage& b) {
  return a.width == b.width && a.height == b.height && a.channels == b.channels && a.pixels == b.pixels;
}

static void test_api(const std::string& dir) {
  std::cout << "[api]\n";
  const Bytes j = load_fixture(dir, "pil_sub420");
  const io::JpegInfo inf = io::jpeg_info(j.data(), j.size());
  check(inf.width == 64 && inf.height == 48 && inf.channels == 3 && inf.components == 3 && !inf.progressive,
        "jpeg_info: 64x48, 3 channels, baseline");
  const Bytes pj = load_fixture(dir, "pil_prog_sub420");
  check(io::jpeg_info(pj.data(), pj.size()).progressive, "jpeg_info: progressive flag");
  const Bytes cj = load_fixture(dir, "pil_cmyk");
  const io::JpegInfo ci = io::jpeg_info(cj.data(), cj.size());
  check(ci.components == 4 && ci.channels == 3, "jpeg_info: CMYK has 4 components and decodes to 3 channels");
  const Bytes gj = load_fixture(dir, "pil_gray");
  check(io::jpeg_info(gj.data(), gj.size()).channels == 1 && io::decode_jpeg(gj.data(), gj.size()).channels == 1, "gray -> 1 channel");
  // jpeg_info reads headers only: the entropy-coded data may be missing entirely
  size_t sos = 0;
  for (size_t i = 2; i + 3 < j.size(); ++i)
    if (j[i] == 0xFF && j[i + 1] == 0xDA) { sos = i; break; }
  check(sos > 0 && io::jpeg_info(j.data(), sos + 14).width == 64, "jpeg_info works on a file cut right behind the SOS header");
  bool threw = false;
  try { io::decode_jpeg(j.data(), sos + 14); } catch (const std::runtime_error&) { threw = true; }
  check(threw, "... while decode_jpeg of the same bytes throws");

  for (int bad : {0, 3, 5, 6, 7, 16, -1}) {
    threw = false;
    try { io::decode_jpeg(j.data(), j.size(), bad); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "scale_denom " + std::to_string(bad) + " is refused");
  }
  for (int s : {1, 2, 4, 8}) {
    const io::JpegImage im = io::decode_jpeg(j.data(), j.size(), s);
    check(im.width == (64 + s - 1) / s && im.height == (48 + s - 1) / s, "scale_denom " + std::to_string(s) + ": ceil(w/s) x ceil(h/s)");
  }
  // max_pixels is compared with width * height before anything is allocated
  size_t before = g_live.load();
  g_peak = before;
  threw = false;
  try { io::decode_jpeg(j.data(), j.size(), 1, 64 * 48 - 1); } catch (const std::runtime_error&) { threw = true; }
  const size_t peak = g_peak.load() - before;
  check(threw && peak < 4096, "max_pixels one below w*h throws without allocating image buffers (peak " + std::to_string(peak) + " bytes)");
  check(io::decode_jpeg(j.data(), j.size(), 1, 64 * 48).pixels.size() == 64 * 48 * 3, "max_pixels == w*h is accepted");
  threw = false;
  try { io::decode_jpeg(nullptr, 0); } catch (const std::runtime_error&) { threw = true; }
  check(threw, "empty input throws");
  // the decoder is deterministic and keeps no state between calls
  check(same_image(io::decode_jpeg(j.data(), j.size()), io::decode_jpeg(j.data(), j.size())), "repeated decode gives the same pixels");
  // a missing EOI marker is tolerated (all scan data is there), trailing junk after EOI is ignored
  Bytes noeoi(j.begin(), j.end() - 2);
  check(same_image(io::decode_jpeg(noeoi.data(), noeoi.size()), io::decode_jpeg(j.data(), j.size())), "missing EOI at the end of a complete scan is accepted");
  Bytes junk = j;
  junk.insert(junk.end(), 1000, 0x5A);
  check(same_image(io::decode_jpeg(junk.data(), junk.size()), io::decode_jpeg(j.data(), j.size())), "bytes after EOI are ignored");
}

// Cutting a valid file anywhere must throw, or give exactly the pixels of the whole file (when only the EOI was cut).
static void test_truncation(const std::string& dir) {
  std::cout << "[truncation sweep]\n";
  size_t total = 0, threw_n = 0, equal_n = 0, wrong = 0;
  for (const char* name : {"pil_sub420", "pil_prog_sub420", "hand_restart_5", "samp_411", "prog_deep_420", "pil_gray", "scans_y_then_cbcr", "adobe_ycck_hand"}) {
    const Bytes full = load_fixture(dir, name);
    const io::JpegImage ref = io::decode_jpeg(full.data(), full.size());
    for (size_t len = 0; len < full.size(); ++len) {
      ++total;
      tick("truncation");
      try {
        const io::JpegImage im = io::decode_jpeg(full.data(), len);
        if (same_image(im, ref)) ++equal_n;
        else {
          ++wrong;
          if (wrong < 5) std::cout << "    " << name << " cut at " << len << " of " << full.size() << " returned a different image\n";
        }
      } catch (const std::runtime_error&) {
        ++threw_n;
      }
    }
  }
  std::cout << "    " << total << " cuts: " << threw_n << " threw, " << equal_n << " decoded identically to the full file, " << wrong
            << " returned a different image\n";
  check(wrong == 0, "no truncation returns a damaged image");
  check(equal_n < total / 100, "(sanity) nearly every cut is detected, only cuts of the trailing EOI are not");
}

// ---- fuzz ------------------------------------------------------------------------------------------------------------------
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  }
  size_t below(size_t n) { return n ? static_cast<size_t>(next() % n) : 0; }
};

static Bytes mutate(const Bytes& src, Rng& r) {
  Bytes b = src;
  const int kind = static_cast<int>(r.below(9));
  const size_t n = b.size();
  switch (kind) {
    case 0: {  // flip bits anywhere
      for (size_t k = 1 + r.below(4); k; --k) b[r.below(n)] ^= static_cast<uint8_t>(1u << r.below(8));
      break;
    }
    case 1: {  // random bytes anywhere
      for (size_t k = 1 + r.below(6); k; --k) b[r.below(n)] = static_cast<uint8_t>(r.next());
      break;
    }
    case 2: {  // random bytes in the header region (marker segments, tables, frame, scan header)
      const size_t hdr = std::min<size_t>(n, 700);
      for (size_t k = 1 + r.below(3); k; --k) b[r.below(hdr)] = static_cast<uint8_t>(r.next());
      break;
    }
    case 3:  // truncate
      b.resize(r.below(n));
      break;
    case 4: {  // delete a range
      const size_t at = r.below(n), len = 1 + r.below(64);
      b.erase(b.begin() + static_cast<ptrdiff_t>(at), b.begin() + static_cast<ptrdiff_t>(std::min(n, at + len)));
      break;
    }
    case 5: {  // insert random bytes
      const size_t at = r.below(n + 1), len = 1 + r.below(32);
      Bytes ins(len);
      for (auto& v : ins) v = static_cast<uint8_t>(r.next());
      b.insert(b.begin() + static_cast<ptrdiff_t>(at), ins.begin(), ins.end());
      break;
    }
    case 6: {  // plant a marker
      static const uint8_t m[] = {0xD9, 0xD0, 0xD7, 0xDA, 0xC4, 0xDB, 0xC0, 0xC2, 0xDD, 0xE1, 0xEE, 0xFF, 0x00, 0xC9, 0x01};
      const size_t at = r.below(n - 1);
      b[at] = 0xFF;
      b[at + 1] = m[r.below(sizeof m)];
      break;
    }
    case 7: {  // overwrite a short range with a constant
      const size_t at = r.below(n), len = 1 + r.below(24);
      const uint8_t v = static_cast<uint8_t>(r.below(3) == 0 ? 0xFF : r.below(2) ? 0x00 : r.next());
      for (size_t i = at; i < std::min(n, at + len); ++i) b[i] = v;
      break;
    }
    default: {  // splice: copy a range of the file over another place
      const size_t a = r.below(n), c = r.below(n), len = 1 + r.below(48);
      for (size_t i = 0; i < len && a + i < n && c + i < n; ++i) b[c + i] = b[a + i];
      break;
    }
  }
  return b;
}

static void test_fuzz(const std::string& dir) {
  std::cout << "[fuzz]\n";
  size_t iters = 24000;
  if (const char* e = std::getenv("AIC_JPEG_FUZZ")) iters = static_cast<size_t>(std::atol(e));
  // seeds: every valid fixture of at most 6 KiB (small, so that 20000+ rounds stay fast also under sanitizers)
  std::vector<Bytes> seeds;
  std::vector<std::string> seed_names;
  const io::Json man = io::parse_json(io::read_file(dir + "/manifest.json"));
  for (const io::Json& c : man.get("cases")->a) {
    if (c.num("scale", 1) != 1) continue;
    Bytes b = read_bytes(fs::path(dir) / c.get("jpg")->s);
    if (b.size() >= 8 && b.size() <= 6144) {
      seeds.push_back(std::move(b));
      seed_names.push_back(c.get("name")->s);
    }
  }
  check(seeds.size() >= 80, "fuzz seeds: " + std::to_string(seeds.size()) + " fixtures");
  size_t decoded = 0, rejected = 0, bad = 0, info_ok = 0;
  size_t max_peak = 0;
  double max_ms = 0;
  uint64_t px_total = 0;
  const size_t kMaxPixels = size_t{1} << 22;  // 4 MP: enough for any seed, tight enough to bound memory and time
  for (size_t it = 0; it < iters; ++it) {
    Rng r(it + 1);
    const size_t si = r.below(seeds.size());
    Bytes b = seeds[si];
    for (size_t k = 1 + r.below(3) / 2; k && b.size() > 2; --k) b = mutate(b, r);  // 1 or 2 stacked mutations
    const int scales[] = {1, 1, 1, 2, 4, 8};
    const int scale = scales[r.below(6)];
    tick("fuzz");
    const size_t before = g_live.load();
    g_peak = before;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      const io::JpegImage im = io::decode_jpeg(b.data(), b.size(), scale, kMaxPixels);
      const bool sane = im.width >= 1 && im.height >= 1 && (im.channels == 1 || im.channels == 3) &&
                        im.pixels.size() == static_cast<size_t>(im.width) * static_cast<size_t>(im.height) * static_cast<size_t>(im.channels) &&
                        im.exif_orientation >= 1 && im.exif_orientation <= 8 && static_cast<size_t>(im.width) * static_cast<size_t>(im.height) <= kMaxPixels;
      if (!sane) {
        ++bad;
        std::cout << "    iteration " << it << " (" << seed_names[si] << "): returned an inconsistent image\n";
      }
      ++decoded;
      px_total += im.pixels.size();
    } catch (const std::runtime_error&) {
      ++rejected;
    } catch (const std::exception& e) {
      ++bad;
      std::cout << "    iteration " << it << " (" << seed_names[si] << "): threw " << e.what() << " instead of std::runtime_error\n";
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    max_ms = std::max(max_ms, ms);
    max_peak = std::max(max_peak, g_peak.load() - before);
    try {  // the header-only entry point on the same bytes
      const io::JpegInfo inf = io::jpeg_info(b.data(), b.size());
      if (inf.width >= 1 && inf.height >= 1) ++info_ok;
    } catch (const std::runtime_error&) {
    } catch (...) {
      ++bad;
      std::cout << "    iteration " << it << ": jpeg_info threw a foreign exception\n";
    }
  }
  std::cout << "    " << iters << " mutated inputs: " << decoded << " decoded, " << rejected << " rejected with std::runtime_error, "
            << info_ok << " passed jpeg_info; slowest call " << max_ms << " ms, largest allocation peak " << max_peak / 1024
            << " KiB, " << px_total / (1024 * 1024) << " MiB of pixels produced\n";
  check(bad == 0, "fuzz: only std::runtime_error, consistent images when decoding succeeds");
  check(iters >= 20000 || std::getenv("AIC_JPEG_FUZZ"), "fuzz: at least 20000 iterations");
  check(max_ms < 3000, "fuzz: no call took 3 s or more");
  check(decoded * 20 > iters, "(sanity) at least 5% of the mutated files still decode, so the pixel paths are exercised");
  check(max_peak <= size_t{160} << 20, "fuzz: allocation peak stays below 160 MiB for max_pixels = 4 MP");
}

static void test_fuzz_dimensions() {
  std::cout << "[dimension bombs]\n";
  // a valid 1x1 baseline file with hostile frame dimensions: must be refused before big allocations
  const std::string dir = fixture_dir();
  Bytes b = load_fixture(dir, "size_1x1");
  size_t sof = 0;
  for (size_t i = 2; i + 8 < b.size(); ++i)
    if (b[i] == 0xFF && b[i + 1] == 0xC0) { sof = i; break; }
  check(sof > 0, "found the SOF marker of size_1x1");
  size_t worst = 0, n = 0, thrown = 0;
  for (unsigned dims : {0xFFFFFFFFu, 0x7FFF7FFFu, 0x2EE02EE0u, 0x03E803E8u, 0x4E204E20u, 0xFFFF0001u, 0x0001FFFFu}) {
    Bytes c = b;
    c[sof + 5] = static_cast<uint8_t>(dims >> 24);
    c[sof + 6] = static_cast<uint8_t>(dims >> 16);
    c[sof + 7] = static_cast<uint8_t>(dims >> 8);
    c[sof + 8] = static_cast<uint8_t>(dims);
    const size_t before = g_live.load();
    g_peak = before;
    ++n;
    try { io::decode_jpeg(c.data(), c.size()); } catch (const std::runtime_error&) { ++thrown; }
    worst = std::max(worst, g_peak.load() - before);
  }
  check(thrown == n && worst < (1 << 20), "7 hostile frame sizes with a ~700 byte file: all rejected, peak allocation " + std::to_string(worst / 1024) + " KiB");
}

// ---- speed -----------------------------------------------------------------------------------------------------------------
static void test_speed(const std::string& dir) {
  std::cout << "[speed]\n";
  const Bytes j = load_fixture(dir, "photo_128x96_420");
  const auto t0 = std::chrono::steady_clock::now();
  const int reps = 200;
  for (int i = 0; i < reps; ++i) io::decode_jpeg(j.data(), j.size());
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
  std::cout << "    128x96 4:2:0: " << ms << " ms per decode (" << 128.0 * 96 / ms / 1000 << " Mpixel/s)\n";
  check(ms < 50, "a 128x96 photo decodes in well under 50 ms");
  if (const char* b = std::getenv("AIC_JPEG_BENCH")) {
    for (const char* name : {"photo12mp_420.jpg", "photo12mp_420_prog.jpg", "photo12mp_444.jpg"}) {
      const fs::path p = fs::path(b) / name;
      if (!fs::exists(p)) continue;
      const Bytes d = read_bytes(p);
      for (int s : {1, 2, 4, 8}) {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
          const auto a = std::chrono::steady_clock::now();
          const io::JpegImage im = io::decode_jpeg(d.data(), d.size(), s);
          best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
          if (im.pixels.empty()) std::abort();
        }
        std::cout << "    " << name << " (" << d.size() / 1024 << " KiB) scale 1/" << s << ": " << best * 1000 << " ms\n";
      }
      const size_t base = g_live.load();
      g_peak = base;
      { io::JpegImage im = io::decode_jpeg(d.data(), d.size()); (void)im; }
      std::cout << "    " << name << " peak heap during a full decode: " << (g_peak.load() - base) / (1024 * 1024) << " MiB\n";
    }
  }
}

int main() {
  std::thread wd(watchdog);
  const std::string dir = fixture_dir();
  check(!dir.empty(), "fixture tests/data/jpeg found");
  if (!dir.empty()) {
    run_manifest(dir, "fixtures", true);
    test_api(dir);
    test_truncation(dir);
    test_fuzz_dimensions();
    test_speed(dir);
    test_fuzz(dir);
  }
  if (const char* c = std::getenv("AIC_JPEG_CORPUS")) {
    if (fs::exists(fs::path(c) / "manifest.json")) run_manifest(c, "offline corpus", false);
    else check(false, std::string("AIC_JPEG_CORPUS=") + c + " has no manifest.json");
  }
  g_stop = true;
  wd.join();
  std::cout << (g_fail ? "\nSOME JPEG TESTS FAILED\n" : "\nALL JPEG TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
