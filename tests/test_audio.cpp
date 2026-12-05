// CPU-only tests for the audio front end (io/audio.h): WAV reader, resampler, FFT, log-mel / MFCC / PANNs / Whisper
// features and deltas. Reference numbers come from real libraries (soundfile, scipy, numpy, librosa, transformers)
// and are committed under tests/data/audio/ by scripts/make_audio_fixture.py, so this test needs no Python.
// Set AIC_FUZZ_ITERS to scale the fuzz tests (default 3000 WAV mutations).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>

#include "io/audio.h"
#include "io/json.h"

using namespace aic;
using namespace aic::io;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}

// ---------------------------------------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------------------------------------

static std::string fixture_dir() {
  std::vector<std::string> cands = {"tests/data/audio", "../tests/data/audio", "../../tests/data/audio"};
  const std::string here = __FILE__;  // relative to the compile directory, absolute with CMake
  cands.push_back(fs::path(here).parent_path().string() + "/data/audio");
  if (const char* e = std::getenv("AIC_AUDIO_FIXTURES")) cands.insert(cands.begin(), e);
  for (const auto& c : cands)
    if (fs::exists(fs::path(c) / "manifest.json")) return c;
  throw std::runtime_error("tests/data/audio not found (run from the repository root)");
}
static const std::string& FX() { static const std::string d = fixture_dir(); return d; }

static std::vector<float> read_f32(const std::string& name) {
  std::ifstream f(FX() + "/" + name, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("missing fixture " + name);
  const size_t n = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<float> v(n / 4);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}
static const io::Json& manifest() { static const io::Json j = io::parse_json(io::read_file(FX() + "/manifest.json")); return j; }

static double max_abs_diff(const float* a, const float* b, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}
static double snr_db(const float* got, const float* ref, size_t n) {
  double s = 0, e = 0;
  for (size_t i = 0; i < n; ++i) { s += static_cast<double>(ref[i]) * ref[i]; const double d = static_cast<double>(got[i]) - ref[i]; e += d * d; }
  return e == 0 ? 400.0 : 10.0 * std::log10(s / e);
}

// ---------------------------------------------------------------------------------------------------------
// deterministic signals: the same formulas as scripts/make_audio_fixture.py (keep in sync)
// ---------------------------------------------------------------------------------------------------------

static std::vector<double> lcg_uniform(uint64_t seed, size_t n) {
  std::vector<double> out(n);
  uint64_t x = seed;
  for (size_t i = 0; i < n; ++i) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    out[i] = static_cast<double>(x >> 40) / 16777216.0;
  }
  return out;
}
static float q16(double v) {
  double q = std::floor(v * 32768.0 + 0.5);
  q = std::min(32767.0, std::max(-32768.0, q));
  return static_cast<float>(q / 32768.0);
}
static std::vector<float> sig_noise(size_t n, uint64_t seed = 7) {
  const auto u = lcg_uniform(seed, n);
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = q16((u[i] - 0.5) * 0.5);
  return x;
}
static std::vector<float> sig_chirp(size_t n, int sr) {
  const double kPi = 3.141592653589793, f0 = 100.0, f1 = 0.45 * sr, T = static_cast<double>(n) / sr, k = (f1 - f0) / T;
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;
    x[i] = q16(0.5 * std::sin(2.0 * kPi * (f0 * t + 0.5 * k * t * t)));
  }
  return x;
}
static std::vector<float> sig_speech(size_t n, int sr, uint64_t seed) {
  const double w = 2.0 * 3.141592653589793;
  const auto u = lcg_uniform(seed, n);
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;
    const double ph = w * (120.0 * t + 60.0 / (w * 0.7) * (1.0 - std::cos(w * 0.7 * t)));
    double s = 0.0;
    for (int h = 1; h <= 10; ++h) s += std::sin(h * ph) / h;
    double e = std::sin(w * 3.0 * t);
    e = e * e * (0.6 + 0.4 * std::sin(w * 0.4 * t + 1.0));
    x[i] = q16(0.25 * e * s + 0.01 * (u[i] - 0.5));
  }
  return x;
}

// ---------------------------------------------------------------------------------------------------------
// hand-built WAV files
// ---------------------------------------------------------------------------------------------------------

using Bytes = std::vector<uint8_t>;
static void put16(Bytes& b, uint32_t v) { b.push_back(v & 255); b.push_back((v >> 8) & 255); }
static void put32(Bytes& b, uint32_t v) { put16(b, v & 0xFFFF); put16(b, v >> 16); }
static void put_str(Bytes& b, const char* s) { b.insert(b.end(), s, s + 4); }
// one chunk; `declared` overrides the size field (to forge sizes), the body is padded to an even length unless nopad
static Bytes chunk(const char* id, const Bytes& body, int64_t declared = -1, bool nopad = false) {
  Bytes c;
  put_str(c, id);
  put32(c, declared >= 0 ? static_cast<uint32_t>(declared) : static_cast<uint32_t>(body.size()));
  c.insert(c.end(), body.begin(), body.end());
  if ((body.size() & 1) && !nopad) c.push_back(0);
  return c;
}
static Bytes fmt_chunk(uint32_t tag, uint32_t ch, uint32_t rate, uint32_t bits) {
  Bytes b;
  put16(b, tag); put16(b, ch); put32(b, rate); put32(b, rate * ch * (bits / 8)); put16(b, ch * (bits / 8)); put16(b, bits);
  return chunk("fmt ", b);
}
static Bytes fmt_extensible(uint32_t sub, uint32_t ch, uint32_t rate, uint32_t bits, uint32_t valid_bits) {
  Bytes b;
  put16(b, 0xFFFE); put16(b, ch); put32(b, rate); put32(b, rate * ch * (bits / 8)); put16(b, ch * (bits / 8)); put16(b, bits);
  put16(b, 22); put16(b, valid_bits); put32(b, 3);
  put16(b, sub);
  const uint8_t tail[14] = {0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71};
  b.insert(b.end(), tail, tail + 14);
  return chunk("fmt ", b);
}
static Bytes riff(const std::vector<Bytes>& chunks, const char* magic = "RIFF", int64_t riff_size = -1) {
  Bytes body;
  put_str(body, "WAVE");
  for (const Bytes& c : chunks) body.insert(body.end(), c.begin(), c.end());
  Bytes out;
  put_str(out, magic);
  put32(out, riff_size >= 0 ? static_cast<uint32_t>(riff_size) : static_cast<uint32_t>(body.size()));
  out.insert(out.end(), body.begin(), body.end());
  return out;
}
static Bytes pcm16_data(const std::vector<int16_t>& v) {
  Bytes b;
  for (int16_t s : v) put16(b, static_cast<uint16_t>(s));
  return b;
}
static std::vector<int16_t> ramp16(int n) {
  std::vector<int16_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = static_cast<int16_t>((i * 1237) % 60000 - 30000);
  return v;
}
static Wav rd(const Bytes& b) { return read_wav_bytes(b.data(), b.size()); }
static bool throws(const Bytes& b) {
  try { rd(b); } catch (const std::runtime_error&) { return true; }
  return false;
}
static bool same_pcm16(const Wav& w, const std::vector<int16_t>& v) {
  if (w.samples.size() != v.size()) return false;
  for (size_t i = 0; i < v.size(); ++i) if (w.samples[i] != static_cast<float>(v[i]) / 32768.f) return false;
  return true;
}

// ---------------------------------------------------------------------------------------------------------

static void test_wav_vs_soundfile() {
  std::cout << "[wav vs soundfile / libsndfile]\n";
  double worst = 0;
  for (const io::Json& e : manifest().get("wav")->a) {
    const std::string name = e.get("name")->s;
    Wav w = read_wav(FX() + "/" + name + ".wav");
    const std::vector<float> ref = read_f32(name + ".f32");
    const int ch = static_cast<int>(e.num("channels", 0)), frames = static_cast<int>(e.num("frames", 0));
    const bool shape_ok = w.channels == ch && w.sample_rate == static_cast<int>(e.num("sample_rate", 0)) && static_cast<int>(w.frames()) == frames && !w.truncated;
    const double d = w.samples.size() == ref.size() ? max_abs_diff(w.samples.data(), ref.data(), ref.size()) : 1e9;
    worst = std::max(worst, d);
    check(shape_ok && d <= 1e-7, name + fmt(" (%.0f ch, %.0f bit) max |diff| = %.2e", ch, w.bits_per_sample, d));
  }
  check(worst <= 1e-7, fmt("all encodings decode like libsndfile (worst %.2e)", worst));
}

static void test_wav_formats() {
  std::cout << "[wav: hand-built encodings]\n";
  {  // 8 bit unsigned
    Wav w = rd(riff({fmt_chunk(1, 1, 8000, 8), chunk("data", Bytes{0, 128, 255, 64})}));
    check(w.samples == std::vector<float>({-1.f, 0.f, 127.f / 128.f, -0.5f}) && w.sample_rate == 8000 && w.channels == 1 && !w.truncated, "PCM 8 bit unsigned");
  }
  {  // 16 bit extremes
    Wav w = rd(riff({fmt_chunk(1, 1, 16000, 16), chunk("data", pcm16_data({-32768, 0, 32767, 1}))}));
    check(w.samples == std::vector<float>({-1.f, 0.f, 32767.f / 32768.f, 1.f / 32768.f}), "PCM 16 bit");
  }
  {  // 24 bit: 0x800000 = -1, 0x7FFFFF, 0xFFFFFF = -1 LSB
    Wav w = rd(riff({fmt_chunk(1, 1, 16000, 24), chunk("data", Bytes{0x00, 0x00, 0x80, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF})}));
    check(w.samples.size() == 3 && w.samples[0] == -1.f && w.samples[1] == static_cast<float>(8388607.0 / 8388608.0) && w.samples[2] == static_cast<float>(-1.0 / 8388608.0), "PCM 24 bit sign extension");
  }
  {  // 32 bit
    Bytes d;
    put32(d, 0x80000000u); put32(d, 0x7FFFFFFFu); put32(d, 0x40000000u);
    Wav w = rd(riff({fmt_chunk(1, 1, 16000, 32), chunk("data", d)}));
    check(w.samples.size() == 3 && w.samples[0] == -1.f && w.samples[1] == 1.f && w.samples[2] == 0.5f, "PCM 32 bit");
  }
  {  // float32 with NaN and Inf (replaced by 0) and float64
    Bytes d;
    const float vals[4] = {0.25f, std::nanf(""), INFINITY, -2.5f};
    for (float v : vals) { uint32_t u; std::memcpy(&u, &v, 4); put32(d, u); }
    Wav w = rd(riff({fmt_chunk(3, 1, 16000, 32), chunk("data", d)}));
    check(w.samples == std::vector<float>({0.25f, 0.f, 0.f, -2.5f}), "float32 (NaN / Inf become 0)");
    Bytes d2;
    const double dv[2] = {0.125, -3.0};
    for (double v : dv) { uint64_t u; std::memcpy(&u, &v, 8); put32(d2, static_cast<uint32_t>(u)); put32(d2, static_cast<uint32_t>(u >> 32)); }
    Wav w2 = rd(riff({fmt_chunk(3, 1, 16000, 64), chunk("data", d2)}));
    check(w2.samples == std::vector<float>({0.125f, -3.f}), "float64");
  }
  {  // G.711
    Wav a = rd(riff({fmt_chunk(7, 1, 8000, 8), chunk("data", Bytes{0xFF, 0x7F, 0x00, 0x80})}));
    check(a.samples[0] == 0.f && a.samples[1] == 0.f && std::fabs(a.samples[2] + 32124.f / 32768.f) < 1e-6 && std::fabs(a.samples[3] - 32124.f / 32768.f) < 1e-6, "mu-law decode");
    Wav b = rd(riff({fmt_chunk(6, 1, 8000, 8), chunk("data", Bytes{0xD5, 0x55, 0xAA, 0x2A})}));
    check(std::fabs(b.samples[0] - 8.f / 32768.f) < 1e-9 && std::fabs(b.samples[1] + 8.f / 32768.f) < 1e-9 && std::fabs(b.samples[2] - 32256.f / 32768.f) < 1e-6, "A-law decode");
  }
  {  // WAVE_FORMAT_EXTENSIBLE, 16 bit stereo, 12 valid bits (container width wins)
    const std::vector<int16_t> v = ramp16(20);
    Wav w = rd(riff({fmt_extensible(1, 2, 44100, 16, 12), chunk("data", pcm16_data(v))}));
    check(w.channels == 2 && w.sample_rate == 44100 && w.frames() == 10 && same_pcm16(w, v), "WAVE_FORMAT_EXTENSIBLE PCM");
    Bytes d;
    put32(d, 0x3F800000u);
    Wav f = rd(riff({fmt_extensible(3, 1, 48000, 32, 32), chunk("data", d)}));
    check(f.samples == std::vector<float>({1.f}) && f.encoding == WavEncoding::Float, "WAVE_FORMAT_EXTENSIBLE float");
  }
  {  // 6 channels
    std::vector<int16_t> v = ramp16(60);
    Wav w = rd(riff({fmt_chunk(1, 6, 16000, 16), chunk("data", pcm16_data(v))}));
    check(w.channels == 6 && w.frames() == 10 && same_pcm16(w, v), "multichannel (6)");
  }
}

static void test_wav_layout() {
  std::cout << "[wav: chunk layout, streamed and truncated files]\n";
  const std::vector<int16_t> v = ramp16(400);
  const Bytes data = pcm16_data(v);
  const Bytes fmt1 = fmt_chunk(1, 1, 16000, 16);
  {
    Wav w = rd(riff({fmt1, chunk("data", data)}));
    check(same_pcm16(w, v) && !w.truncated, "plain file");
  }
  {  // unknown chunks, odd sized chunk (padded) before fmt and data, LIST before data
    Wav w = rd(riff({chunk("junk", Bytes{1, 2, 3}), fmt1, chunk("LIST", Bytes{'I', 'N', 'F', 'O', 'a', 'b', 'c'}), chunk("fact", Bytes{9, 9, 9, 9}), chunk("data", data)}));
    check(same_pcm16(w, v) && !w.truncated, "unknown chunks, odd chunk padding, LIST before data");
  }
  {  // LIST and an odd chunk behind the data are ignored
    Wav w = rd(riff({fmt1, chunk("data", data), chunk("LIST", Bytes{'I', 'N', 'F', 'O', 1, 2, 3}), chunk("id3 ", Bytes(10, 0x41))}));
    check(same_pcm16(w, v) && !w.truncated, "LIST after data");
  }
  {  // odd-sized data chunk (8 bit) followed by padding and another chunk
    Wav w = rd(riff({fmt_chunk(1, 1, 8000, 8), chunk("data", Bytes{128, 255, 0}), chunk("LIST", Bytes{'I', 'N', 'F', 'O'})}));
    check(w.samples.size() == 3 && w.samples[1] == 127.f / 128.f && !w.truncated, "odd data size with pad byte");
  }
  {  // wrong RIFF size (0 and huge) does not matter
    check(same_pcm16(rd(riff({fmt1, chunk("data", data)}, "RIFF", 0)), v), "RIFF size 0");
    check(same_pcm16(rd(riff({fmt1, chunk("data", data)}, "RIFF", 0xFFFFFFFF)), v), "RIFF size 0xFFFFFFFF");
  }
  {  // streamed recorders: data size 0xFFFFFFFF and 0 mean "until the end of the file"
    Wav a = rd(riff({fmt1, chunk("data", data, 0xFFFFFFFF)}, "RIFF", 0xFFFFFFFF));
    check(same_pcm16(a, v) && !a.truncated, "data size 0xFFFFFFFF = to the end of the file");
    Wav b = rd(riff({fmt1, chunk("data", data, 0)}, "RIFF", 0));
    check(same_pcm16(b, v) && !b.truncated, "data size 0 = to the end of the file");
    Wav e = rd(riff({fmt1, chunk("data", Bytes{}, 0)}));
    check(e.samples.empty() && !e.truncated && e.channels == 1, "empty data chunk -> 0 frames");
    Wav l = rd(riff({fmt1, chunk("data", Bytes{}, 0), chunk("LIST", Bytes{'I', 'N', 'F', 'O'})}));
    check(l.samples.empty(), "empty data chunk followed by LIST -> 0 frames");
    Bytes odd = riff({fmt1, chunk("data", data, 0xFFFFFFFF)});
    odd.push_back(0x55);  // recorder killed in the middle of a sample
    Wav o = rd(odd);
    check(o.samples.size() == v.size() && o.truncated, "streamed file ending inside a frame: partial frame dropped, flagged");
  }
  {  // truncated: header promises more than the file holds
    Bytes t = riff({fmt1, chunk("data", data)});
    t.resize(t.size() - 300);  // 150 samples lost
    Wav w = rd(t);
    check(w.truncated && w.samples.size() == v.size() - 150 && std::equal(w.samples.begin(), w.samples.end(), v.begin(), [](float a, int16_t b) { return a == static_cast<float>(b) / 32768.f; }), "truncated data: decodes what exists, flag set");
    Bytes s = riff({fmt_chunk(1, 2, 16000, 16), chunk("data", data)});
    s.resize(s.size() - 3);  // ends inside a stereo frame
    Wav ws = rd(s);
    check(ws.truncated && ws.samples.size() == 398 && ws.channels == 2, "truncated stereo file: whole frames only");
    Bytes none = riff({fmt1, chunk("data", data)});
    none.resize(44);
    Wav w0 = rd(none);
    check(w0.truncated && w0.samples.empty(), "truncated right behind the data header");
  }
  {  // RF64 with ds64
    Bytes ds;
    put32(ds, 0); put32(ds, 0); put32(ds, static_cast<uint32_t>(data.size())); put32(ds, 0); put32(ds, 0); put32(ds, 0);
    Wav w = rd(riff({chunk("ds64", ds), fmt1, chunk("data", data, 0xFFFFFFFF)}, "RF64", 0xFFFFFFFF));
    check(same_pcm16(w, v) && !w.truncated, "RF64 with ds64 data size");
  }
  {  // fmt after data of a known size is still found
    Wav w = rd(riff({chunk("data", data), fmt1}));
    check(same_pcm16(w, v), "fmt chunk behind the data chunk");
  }
}

static void test_wav_corrupt() {
  std::cout << "[wav: corrupt headers throw]\n";
  const Bytes data = pcm16_data(ramp16(40));
  const Bytes good = riff({fmt_chunk(1, 1, 16000, 16), chunk("data", data)});
  check(throws(Bytes{}), "empty input");
  check(throws(Bytes(good.begin(), good.begin() + 11)), "11 bytes");
  { Bytes b = good; b[0] = 'X'; check(throws(b), "no RIFF magic"); }
  { Bytes b = good; std::memcpy(b.data(), "RIFX", 4); check(throws(b), "big-endian RIFX"); }
  { Bytes b = good; b[8] = 'X'; check(throws(b), "RIFF but not WAVE"); }
  check(throws(riff({chunk("data", data)})), "no fmt chunk");
  check(throws(riff({fmt_chunk(1, 1, 16000, 16)})), "no data chunk");
  check(throws(riff({chunk("fmt ", Bytes(8, 0)), chunk("data", data)})), "fmt chunk shorter than 16 bytes");
  check(throws(riff({fmt_chunk(1, 0, 16000, 16), chunk("data", data)})), "zero channels");
  check(throws(riff({fmt_chunk(1, 1, 0, 16), chunk("data", data)})), "zero sample rate");
  check(throws(riff({fmt_chunk(2, 1, 16000, 4), chunk("data", data)})), "ADPCM is not decoded");
  check(throws(riff({fmt_chunk(0x55, 1, 16000, 16), chunk("data", data)})), "MP3-in-WAV is not decoded");
  check(throws(riff({fmt_chunk(1, 1, 16000, 12), chunk("data", data)})), "PCM 12 bit");
  check(throws(riff({fmt_chunk(1, 1, 16000, 0), chunk("data", data)})), "PCM 0 bit");
  check(throws(riff({fmt_chunk(3, 1, 16000, 16), chunk("data", data)})), "float 16 bit");
  check(throws(riff({fmt_chunk(7, 1, 8000, 16), chunk("data", data)})), "mu-law with 16 bit");
  { Bytes b = good; b.resize(30); check(throws(b), "file cut inside the fmt chunk"); }
  { Bytes e = fmt_extensible(1, 1, 16000, 16, 16); e.resize(e.size() - 10); e[4] = 30; check(throws(riff({e, chunk("data", data)})), "short WAVE_FORMAT_EXTENSIBLE"); }
  check(throws(riff({chunk("data", data, 0xFFFFFFFF), fmt_chunk(1, 1, 16000, 16)})), "data of unknown size before fmt");
  { Bytes b = good; for (int i = 0; i < 4; ++i) b[40 + i] = 0xFF; b.insert(b.end(), 4, 0); check(!throws(b), "unknown-size data still decodes (control)"); }
  check(!throws(good), "good file does not throw (control)");
  // read_wav on a missing file / a file above the size limit
  bool t1 = false, t2 = false, t3 = false;
  try { read_wav(FX() + "/no_such.wav"); } catch (const std::runtime_error&) { t1 = true; }
  try { read_wav(FX() + "/pcm16.wav", 16); } catch (const std::runtime_error&) { t2 = true; }
  try { read_wav(FX()); } catch (const std::runtime_error&) { t3 = true; }
  check(t1 && t2 && t3, "missing file, size limit and a directory throw");
}

static void test_wav_write_mix() {
  std::cout << "[wav: writer and mixdown]\n";
  const std::string path = (fs::temp_directory_path() / "aic_test_audio.wav").string();
  std::vector<float> x;
  for (int i = 0; i < 1000; ++i) x.push_back(static_cast<float>((i * 37) % 65536 - 32768) / 32768.f);
  write_wav16(path, x, 22050, 1);
  Wav w = read_wav(path);
  check(w.sample_rate == 22050 && w.channels == 1 && w.samples == x, "write_wav16 / read_wav round trip is bit-exact for 16-bit values");
  std::vector<float> clip = {2.f, -2.f, std::nanf(""), 0.5f};
  write_wav16(path, clip, 8000, 2);
  Wav c = read_wav(path);
  check(c.channels == 2 && c.samples.size() == 4 && c.samples[0] == 32767.f / 32768.f && c.samples[1] == -1.f && c.samples[2] == 0.f && c.samples[3] == 0.5f, "clipping, NaN -> 0, two channels");
  std::remove(path.c_str());
  bool threw = false;
  try { write_wav16(path, std::vector<float>(3), 8000, 2); } catch (const std::runtime_error&) { threw = true; }
  check(threw, "sample count not a multiple of the channel count throws");
  const float st[] = {1.f, -1.f, 0.5f, 0.25f, 0.f, 0.f};
  const std::vector<float> m = mixdown_mono(st, 3, 2);
  check(m == std::vector<float>({0.f, 0.375f, 0.f}), "stereo -> mono is the channel average");
  Wav mono;
  mono.sample_rate = 8000; mono.channels = 1; mono.samples = {0.1f, 0.2f};
  check(mixdown_mono(mono) == mono.samples, "mono stays mono");
}

static void test_wav_fuzz() {
  std::cout << "[wav: fuzz]\n";
  const int iters = std::getenv("AIC_FUZZ_ITERS") ? std::atoi(std::getenv("AIC_FUZZ_ITERS")) : 3000;
  std::vector<Bytes> seeds;
  const Bytes d16 = pcm16_data(ramp16(64)), fm = fmt_chunk(1, 1, 16000, 16);
  seeds.push_back(riff({fm, chunk("data", d16)}));
  seeds.push_back(riff({fm, chunk("LIST", Bytes{'I', 'N', 'F', 'O', 1, 2, 3}), chunk("data", d16), chunk("junk", Bytes{1, 2, 3})}));
  seeds.push_back(riff({fmt_extensible(1, 2, 44100, 16, 16), chunk("data", d16)}));
  seeds.push_back(riff({fmt_chunk(3, 2, 16000, 32), chunk("data", Bytes(64, 0x3F))}));
  seeds.push_back(riff({fmt_chunk(1, 3, 16000, 24), chunk("data", Bytes(99, 0x11))}));
  seeds.push_back(riff({fmt_chunk(7, 1, 8000, 8), chunk("data", Bytes(50, 0x7F))}));
  seeds.push_back(riff({fmt_chunk(1, 1, 8000, 8), chunk("data", Bytes(50, 0x80), 0xFFFFFFFF)}));
  seeds.push_back(riff({fmt_chunk(3, 1, 8000, 64), chunk("data", Bytes(72, 0x7F))}));
  for (const char* n : {"pcm24", "float32", "wavex_pcm24_6ch", "rf64_pcm16", "alaw", "stereo16"}) {
    std::ifstream f(FX() + "/" + n + ".wav", std::ios::binary);
    seeds.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  std::mt19937_64 rng(12345);
  const uint32_t specials[] = {0, 1, 2, 3, 15, 16, 17, 255, 256, 0x7FFF, 0xFFFF, 0x10000, 0x7FFFFFFF, 0x80000000u, 0xFFFFFFFEu, 0xFFFFFFFFu};
  size_t ok = 0, rejected = 0;
  bool crashed = false;
  auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < iters && !crashed; ++it) {
    Bytes b = seeds[rng() % seeds.size()];
    const int muts = 1 + static_cast<int>(rng() % 6);
    for (int m = 0; m < muts; ++m) {
      switch (rng() % 7) {
        case 0: if (!b.empty()) b[rng() % std::min<size_t>(b.size(), 64)] ^= static_cast<uint8_t>(1u << (rng() % 8)); break;
        case 1: if (!b.empty()) b[rng() % b.size()] = static_cast<uint8_t>(rng()); break;
        case 2: b.resize(rng() % (b.size() + 1)); break;
        case 3: if (b.size() >= 4) { const size_t at = rng() % (b.size() - 3); const uint32_t v = specials[rng() % 16]; for (int i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i)); } break;
        case 4: if (!b.empty()) b.erase(b.begin() + static_cast<long>(rng() % b.size())); break;
        case 5: b.insert(b.begin() + static_cast<long>(rng() % (b.size() + 1)), static_cast<uint8_t>(rng())); break;
        case 6: { const size_t at = rng() % (b.size() + 1); const size_t len = rng() % 40; b.insert(b.begin() + static_cast<long>(at), len, static_cast<uint8_t>(rng())); } break;
      }
    }
    try {
      Wav w = read_wav_bytes(b.data(), b.size());
      bool good = w.channels >= 1 && w.sample_rate >= 1 && w.samples.size() % static_cast<size_t>(w.channels) == 0 && w.samples.size() <= b.size();
      for (float s : w.samples) if (!std::isfinite(s)) { good = false; break; }
      if (!good) { check(false, "fuzz: invariant violated on iteration " + std::to_string(it)); crashed = true; }
      ++ok;
    } catch (const std::runtime_error&) {
      ++rejected;
    } catch (const std::exception& e) {
      check(false, std::string("fuzz: unexpected exception type: ") + e.what());
      crashed = true;
    }
  }
  // fully random garbage with a valid magic, and with a valid fmt chunk
  for (int it = 0; it < iters / 3 && !crashed; ++it) {
    Bytes b(rng() % 200);
    for (auto& c : b) c = static_cast<uint8_t>(rng());
    if (it % 2 == 0 && b.size() >= 12) { std::memcpy(b.data(), "RIFF", 4); std::memcpy(b.data() + 8, "WAVE", 4); }
    try { read_wav_bytes(b.data(), b.size()); ++ok; } catch (const std::runtime_error&) { ++rejected; }
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  check(!crashed, fmt("%.0f mutated files survived (%.0f decoded, ", static_cast<double>(ok + rejected), static_cast<double>(ok)) + fmt("%.0f rejected) in %.2f s", static_cast<double>(rejected), secs));
}

// ---------------------------------------------------------------------------------------------------------

static void test_resample() {
  std::cout << "[resample vs scipy.signal.resample_poly]\n";
  for (const io::Json& e : manifest().get("resample")->a) {
    const std::string name = e.get("name")->s;
    const int a = static_cast<int>(e.num("sr_in", 0)), b = static_cast<int>(e.num("sr_out", 0));
    const std::vector<float> in = read_f32(name + "_in.f32"), ref = read_f32(name + "_out.f32");
    const std::vector<float> out = resample(in, a, b);
    const bool len_ok = out.size() == ref.size() && out.size() == static_cast<size_t>(e.num("n_out", 0));
    const double snr = len_ok ? snr_db(out.data(), ref.data(), ref.size()) : -1;
    check(len_ok && snr > 60.0, name + fmt(": %.1f dB SNR vs scipy", snr) + fmt(", max |err| %.1e", len_ok ? max_abs_diff(out.data(), ref.data(), ref.size()) : -1));
  }
  {
    std::vector<float> x = sig_noise(1000);
    check(resample(x, 16000, 16000) == x, "16000 -> 16000 is the identity");
  }
  {  // against the exact band-limited answer (not scipy): sum of sines below the pass band edge
    for (auto [sa, sb] : std::vector<std::pair<int, int>>{{44100, 16000}, {48000, 16000}, {8000, 16000}, {16000, 8000}, {22050, 16000}}) {
      const double kPi = 3.141592653589793, fmax = 0.4 * std::min(sa, sb);
      const double fr[4] = {0.11 * fmax, 0.37 * fmax, 0.62 * fmax, 0.95 * fmax}, ph[4] = {0.3, 1.1, 2.0, 4.0};
      const size_t n = static_cast<size_t>(sa);  // 1 s
      std::vector<float> x(n);
      for (size_t i = 0; i < n; ++i) { double s = 0; for (int k = 0; k < 4; ++k) s += 0.2 * std::sin(2 * kPi * fr[k] * static_cast<double>(i) / sa + ph[k]); x[i] = static_cast<float>(s); }
      const std::vector<float> y = resample(x, sa, sb);
      const size_t m = y.size(), margin = static_cast<size_t>(sb / 20);  // skip 50 ms at both ends (filter edge)
      std::vector<float> ref(m);
      for (size_t i = 0; i < m; ++i) { double s = 0; for (int k = 0; k < 4; ++k) s += 0.2 * std::sin(2 * kPi * fr[k] * static_cast<double>(i) / sb + ph[k]); ref[i] = static_cast<float>(s); }
      const double snr = snr_db(y.data() + margin, ref.data() + margin, m - 2 * margin);
      check(y.size() == (n * static_cast<size_t>(sb) + sa - 1) / sa && snr > 50.0, fmt("%.0f -> ", sa) + fmt("%.0f Hz: ", sb) + fmt("%.1f dB SNR vs the exact signal (interior)", snr));
    }
  }
  {  // edge cases and errors
    check(resample(std::vector<float>{}, 44100, 16000).empty(), "empty input");
    const std::vector<float> one = resample(std::vector<float>{1.f}, 8000, 16000);
    check(one.size() == 2 && std::isfinite(one[0]) && std::isfinite(one[1]), "one sample");
    bool t1 = false, t2 = false, t3 = false;
    try { resample(std::vector<float>(10), 0, 16000); } catch (const std::runtime_error&) { t1 = true; }
    try { resample(std::vector<float>(10), 16000, -1); } catch (const std::runtime_error&) { t2 = true; }
    try { resample(std::vector<float>(10), 44100, 10000019); } catch (const std::runtime_error&) { t3 = true; }
    check(t1 && t2 && t3, "non-positive rates and absurd ratios throw");
    ResampleOptions sharp;
    sharp.kaiser_beta = 9.0; sharp.half_width = 16;
    check(resample(sig_noise(2000), 44100, 16000, sharp).size() == 726, "custom filter options (length is ceil(n*out/in))");
  }
  {  // linear time: 4x the audio takes about 4x as long (a loose bound, timing is noisy)
    auto run = [](double seconds) {
      std::vector<float> x(static_cast<size_t>(seconds * 44100));
      for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.01f * static_cast<float>(i % 6283));
      auto t0 = std::chrono::steady_clock::now();
      std::vector<float> y = resample(x, 44100, 16000);
      return std::pair<double, size_t>(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), y.size());
    };
    const auto a = run(30), b = run(120);
    check(b.second > 4 * a.second - 8 && b.first < 12 * a.first + 0.05, fmt("30 s took %.3f s, 120 s took %.3f s (44100 -> 16000)", a.first, b.first));
  }
}

static void test_fft() {
  std::cout << "[fft vs numpy.fft.rfft]\n";
  double worst = 0;
  for (const io::Json& e : manifest().get("fft")->a) {
    const size_t n = static_cast<size_t>(e.num("n", 0));
    const std::vector<float> in = read_f32("fft_" + std::to_string(n) + "_in.f32"), ref = read_f32("fft_" + std::to_string(n) + "_out.f32");
    const std::vector<float> y = rfft(in.data(), n);
    double mx = 0;
    for (float v : ref) mx = std::max(mx, static_cast<double>(std::fabs(v)));
    const double err = y.size() == ref.size() ? max_abs_diff(y.data(), ref.data(), ref.size()) / mx : 1e9;
    worst = std::max(worst, err);
    check(err < 2e-7, "n = " + std::to_string(n) + fmt(": max |err| / max |X| = %.2e", err));
  }
  // the definition, in long double, for every small length and a set of awkward larger ones (primes use Bluestein)
  std::vector<size_t> sizes;
  for (size_t n = 1; n <= 66; ++n) sizes.push_back(n);
  for (size_t n : {97, 101, 127, 128, 243, 255, 256, 257, 289, 343, 360, 400, 441, 500, 509, 512, 625, 640, 719, 1000, 1009, 1296, 1600, 2310}) sizes.push_back(n);
  double worst_def = 0, worst_dbl = 0;
  size_t bad = 0;
  for (size_t n : sizes) {
    const auto u = lcg_uniform(900 + n, n);
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = static_cast<float>(u[i] * 2 - 1);
    const std::vector<float> y = rfft(x.data(), n);
    std::vector<double> xd(x.begin(), x.end()), dre(n / 2 + 1), dim(n / 2 + 1);
    RealFft(n).forward(xd.data(), dre.data(), dim.data());
    double mx = 1e-30, err = 0, err_dbl = 0;
    const long double pi = 3.14159265358979323846264338327950288L;
    std::vector<long double> cs(n), sn(n);
    for (size_t m = 0; m < n; ++m) { const long double a = 2 * pi * static_cast<long double>(m) / static_cast<long double>(n); cs[m] = std::cos(a); sn[m] = std::sin(a); }
    for (size_t k = 0; k <= n / 2; ++k) {
      long double re = 0, im = 0;
      for (size_t j = 0; j < n; ++j) {
        re += x[j] * cs[(j * k) % n];
        im -= x[j] * sn[(j * k) % n];
      }
      mx = std::max(mx, static_cast<double>(std::hypot(static_cast<double>(re), static_cast<double>(im))));
      err = std::max({err, std::fabs(static_cast<double>(re) - y[2 * k]), std::fabs(static_cast<double>(im) - y[2 * k + 1])});
      err_dbl = std::max({err_dbl, std::fabs(static_cast<double>(re - dre[k])), std::fabs(static_cast<double>(im - dim[k]))});
    }
    worst_def = std::max(worst_def, err / mx);
    worst_dbl = std::max(worst_dbl, err_dbl / mx);
    if (err_dbl / mx > 1e-12) { ++bad; std::cout << "    n=" << n << " double err " << err_dbl / mx << "\n"; }
    if (err / mx > 5e-7) { ++bad; std::cout << "    n=" << n << " err " << err / mx << "\n"; }
  }
  check(bad == 0, fmt("%.0f lengths 1..2310 (incl. primes, odd, mixed radix) match the DFT definition: worst rel err %.2e (float output), ", static_cast<double>(sizes.size()), worst_def) + fmt("%.2e (double interface)", worst_dbl));
  {
    std::vector<float> imp(400, 0.f), dc(400, 1.f);
    imp[0] = 1.f;
    const auto a = rfft(imp.data(), 400), b = rfft(dc.data(), 400);
    bool ok = true;
    for (size_t k = 0; k <= 200; ++k) ok = ok && std::fabs(a[2 * k] - 1.f) < 1e-6 && std::fabs(a[2 * k + 1]) < 1e-6;
    ok = ok && std::fabs(b[0] - 400.f) < 1e-3 && std::fabs(b[2] ) < 1e-3;
    check(ok, "impulse -> flat spectrum, constant -> DC only (n = 400)");
    bool threw = false;
    try { RealFft f(0); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "length 0 throws");
    RealFft f(400);
    RealFft g = std::move(f);
    std::vector<double> xd(400, 1.0), re(201), im(201);
    g.forward(xd.data(), re.data(), im.data());
    check(std::fabs(re[0] - 400.0) < 1e-9 && g.bins() == 201, "moved plan works; double interface");
  }
}

static void test_filters() {
  std::cout << "[mel filter banks vs librosa.filters.mel]\n";
  for (const io::Json& e : manifest().get("filters")->a) {
    const std::string name = e.get("name")->s;
    const int sr = static_cast<int>(e.num("sr", 0)), nfft = static_cast<int>(e.num("n_fft", 0)), nm = static_cast<int>(e.num("n_mels", 0));
    const bool htk = e.get("htk")->b, norm = e.get("norm")->b;
    const std::vector<float> got = mel_filter_bank(sr, nfft, nm, e.num("f_min", 0), e.num("f_max", 0), htk ? MelScale::Htk : MelScale::Slaney, norm ? MelNorm::Slaney : MelNorm::None);
    if (!e.get("stored")->b) {  // whisper128: compare through the preset instead
      MelSpectrogram m(MelConfig::whisper128());
      check(m.filter_bank() == got && got.size() == static_cast<size_t>(nm * (nfft / 2 + 1)), name + ": preset filter bank equals the function (file not stored; checked inside the 128-mel features)");
      continue;
    }
    const std::vector<float> ref = read_f32("filters_" + name + ".f32");
    const double d = got.size() == ref.size() ? max_abs_diff(got.data(), ref.data(), ref.size()) : 1e9;
    check(d < 1e-6, name + fmt(" (%.0f mels x ", nm) + fmt("%.0f bins): max abs diff %.2e", nfft / 2 + 1, d));
  }
  for (MelScale s : {MelScale::Slaney, MelScale::Htk}) {
    double worst = 0;
    for (double f = 0; f < 20000; f += 37.3) worst = std::max(worst, std::fabs(mel_to_hz(hz_to_mel(f, s), s) - f));
    check(worst < 1e-9, fmt("mel <-> hz round trip %.1e Hz", worst));
  }
  bool t = false;
  try { mel_filter_bank(16000, 400, 80, 9000, 8000, MelScale::Slaney, MelNorm::Slaney); } catch (const std::runtime_error&) { t = true; }
  check(t, "f_min >= f_max throws");
}

static AudioFeatures compute_pre(const MelConfig& c, const std::vector<float>& x) { return MelSpectrogram(c).compute(x); }

static void test_whisper() {
  std::cout << "[whisper features vs transformers.WhisperFeatureExtractor]\n";
  const int sr = 16000;
  struct Case { std::string name; std::string preset; std::vector<float> x; };
  const Wav chirp_wav = read_wav(FX() + "/chirp_2s_16k.wav");
  const std::vector<float> chirp = sig_chirp(2 * sr, sr);
  check(chirp_wav.samples == chirp && chirp_wav.sample_rate == sr, "generator parity: chirp_2s_16k.wav (soundfile) == C++ chirp");
  std::vector<Case> cases = {{"silence_2s", "whisper80", std::vector<float>(2 * sr, 0.f)},
                             {"noise_2s", "whisper80", sig_noise(2 * sr)},
                             {"chirp_2s", "whisper80", chirp_wav.samples},
                             {"chirp_2s", "whisper128", chirp_wav.samples}};
  double worst = 0;
  for (const Case& c : cases) {
    const MelConfig cfg = c.preset == "whisper80" ? MelConfig::whisper80() : MelConfig::whisper128();
    const AudioFeatures f = compute_pre(cfg, c.x);
    const std::vector<float> ref = read_f32(c.preset + "_" + c.name + ".f32");
    const double d = f.data.size() == ref.size() ? max_abs_diff(f.data.data(), ref.data(), ref.size()) : 1e9;
    worst = std::max(worst, d);
    check(f.frames == 200 && d < 1e-6, c.preset + " " + c.name + fmt(": [%.0f, ", f.rows) + fmt("%.0f] max abs err %.2e", f.frames, d));
  }
  {
    const std::vector<float> x = pad_or_trim(sig_speech(30 * sr, sr, 11));
    const AudioFeatures f = compute_pre(MelConfig::whisper80(), x);
    const std::vector<float> ref = read_f32("whisper80_speech_30s.f32");
    const double d = f.data.size() == ref.size() ? max_abs_diff(f.data.data(), ref.data(), ref.size()) : 1e9;
    worst = std::max(worst, d);
    check(f.rows == 80 && f.frames == 3000 && d < 1e-6, fmt("whisper80 speech_30s [80, 3000]: max abs err %.2e", d));
  }
  {
    const std::vector<float> speech = sig_speech(7 * sr, sr, 12);
    const std::vector<float> x = pad_or_trim(speech);
    check(x.size() == kWhisperSamples && std::equal(speech.begin(), speech.end(), x.begin()) && x[7 * sr] == 0.f && x.back() == 0.f, "pad_or_trim pads 7 s with zeros at the end");
    const AudioFeatures f = compute_pre(MelConfig::whisper80(), x);
    const std::vector<float> head = read_f32("whisper80_speech_7s_padded_head.f32");
    const int stored = 800;
    double d = 0;
    for (int r = 0; r < 80; ++r) for (int t = 0; t < stored; ++t) d = std::max(d, static_cast<double>(std::fabs(f.at(r, t) - head[static_cast<size_t>(r) * stored + t])));
    double tail = 0;
    for (const io::Json& e : manifest().get("whisper")->a) if (e.get("name")->s == "speech_7s_padded") tail = e.num("tail", 0);
    double dt = 0;
    for (int r = 0; r < 80; ++r) for (int t = stored; t < f.frames; ++t) dt = std::max(dt, static_cast<double>(std::fabs(f.at(r, t) - tail)));
    worst = std::max({worst, d, dt});
    check(f.frames == 3000 && d < 1e-6 && dt < 1e-6, fmt("whisper80 speech_7s padded to 30 s: first 800 frames max err %.2e", d) + fmt(", constant tail max err %.2e", dt));
  }
  check(worst < 1e-6, fmt("worst Whisper feature error over all 6 cases: %.2e (limit 1e-6 vs the float64 reference; the float32 torch path of the extractor differs from it by up to 4.6e-5)", worst));
  {
    const std::vector<float> a(10, 1.f);
    check(pad_or_trim(a, 4) == std::vector<float>(4, 1.f) && pad_or_trim(a, 12).size() == 12 && pad_or_trim(a, 12)[10] == 0.f && pad_or_trim({}, 3) == std::vector<float>(3, 0.f), "pad_or_trim trims, pads, handles empty");
  }
}

static void test_librosa() {
  std::cout << "[kws40 / panns64 / deltas vs librosa]\n";
  const int sr = 16000;
  const std::vector<float> x = sig_speech(sr, sr, 21);
  {
    MelConfig c = MelConfig::kws40();
    c.n_mfcc = 0;  // log-mel in dB only
    const AudioFeatures f = compute_pre(c, x);
    const std::vector<float> ref = read_f32("kws40_logmel_db.f32");
    const double d = f.data.size() == ref.size() ? max_abs_diff(f.data.data(), ref.data(), ref.size()) : 1e9;
    check(f.rows == 40 && f.frames == 51 && d < 3e-5, fmt("power_to_db(melspectrogram) 40 x 51 (top_db 80, zero padding): max err %.2e dB", d));
  }
  AudioFeatures mfcc;
  {
    mfcc = compute_pre(MelConfig::kws40(), x);
    const std::vector<float> ref = read_f32("kws40_mfcc.f32");
    const double d = mfcc.data.size() == ref.size() ? max_abs_diff(mfcc.data.data(), ref.data(), ref.size()) : 1e9;
    check(mfcc.rows == 40 && mfcc.frames == 51 && d < 3e-5, fmt("librosa.feature.mfcc 40 x 51: max abs err %.2e", d));
    MelConfig c = MelConfig::kws40();
    c.n_mfcc = 20; c.lifter = 22;
    const AudioFeatures l = compute_pre(c, x);
    const std::vector<float> lr = read_f32("kws40_mfcc20_lifter22.f32");
    const double dl = l.data.size() == lr.size() ? max_abs_diff(l.data.data(), lr.data(), lr.size()) : 1e9;
    check(l.rows == 20 && dl < 5e-5, fmt("mfcc 20 coefficients with lifter 22: max abs err %.2e", dl));
  }
  {
    const std::vector<float> p = read_f32("kws40_mfcc.f32");  // library input, so only the delta code is tested
    AudioFeatures in;
    in.rows = 40; in.frames = 51; in.data = p;
    struct D { const char* file; int order; DeltaMode mode; int width; };
    for (const D& d : {D{"kws40_mfcc_delta1_savgol9.f32", 1, DeltaMode::SavGol, 9}, D{"kws40_mfcc_delta2_savgol9.f32", 2, DeltaMode::SavGol, 9},
                       D{"kws40_mfcc_delta1_savgol5.f32", 1, DeltaMode::SavGol, 5}, D{"kws40_mfcc_delta1_htk2.f32", 1, DeltaMode::Regression, 2},
                       D{"kws40_mfcc_delta2_htk2.f32", 2, DeltaMode::Regression, 2}}) {
      const AudioFeatures g = delta_features(in, d.order, d.mode, d.width);
      const std::vector<float> ref = read_f32(d.file);
      const double err = g.data.size() == ref.size() ? max_abs_diff(g.data.data(), ref.data(), ref.size()) : 1e9;
      double scale = 0;
      for (float v : ref) scale = std::max(scale, static_cast<double>(std::fabs(v)));
      check(err < 2e-5 * std::max(1.0, scale), std::string(d.file) + fmt(": max abs err %.2e", err) + fmt(" (max |value| %.1f)", scale));
    }
    const AudioFeatures st = stack_deltas(in);
    check(st.rows == 120 && st.frames == 51 && std::equal(in.data.begin(), in.data.end(), st.data.begin()), "stack_deltas [x; d; dd]");
    bool t1 = false, t2 = false;
    try { delta_features(in, 1, DeltaMode::SavGol, 8); } catch (const std::runtime_error&) { t1 = true; }
    AudioFeatures tiny; tiny.rows = 1; tiny.frames = 5; tiny.data.assign(5, 1.f);
    try { delta_features(tiny, 1, DeltaMode::SavGol, 9); } catch (const std::runtime_error&) { t2 = true; }
    check(t1 && t2 && delta_features(tiny, 1, DeltaMode::Regression).frames == 5, "even / too-wide Savitzky-Golay windows throw; regression works on 5 frames");
  }
  {
    const int sr2 = 32000;
    const std::vector<float> x2 = sig_speech(2 * sr2, sr2, 31);
    const std::vector<float> a = read_f32("panns64_db_nodb.f32"), b = read_f32("panns64_db_top40.f32");
    const AudioFeatures f = compute_pre(MelConfig::panns64(), x2);
    const double d = f.data.size() == a.size() ? max_abs_diff(f.data.data(), a.data(), a.size()) : 1e9;
    check(f.rows == 64 && f.frames == 201 && d < 3e-5, fmt("panns64 power_to_db(top_db=None) 64 x 201 (reflect padding): max err %.2e dB", d));
    MelConfig c = MelConfig::panns64();
    c.top_db = 40;
    const AudioFeatures g = compute_pre(c, x2);
    const double d2 = g.data.size() == b.size() ? max_abs_diff(g.data.data(), b.data(), b.size()) : 1e9;
    check(d2 < 3e-5, fmt("panns64 with top_db = 40 (clips values): max err %.2e dB", d2));
  }
  {
    const std::vector<float> a = read_f32("w2v_in.f32"), ref = read_f32("w2v_out.f32");
    std::vector<float> y = a;
    normalize_zero_mean_unit_var(y.data(), y.size());
    const double d = max_abs_diff(y.data(), ref.data(), ref.size());
    check(y.size() == ref.size() && d < 1e-5, fmt("wav2vec2 zero-mean unit-variance vs Wav2Vec2FeatureExtractor: max err %.2e", d));
  }
}

// ---------------------------------------------------------------------------------------------------------

static void test_features_misc() {
  std::cout << "[features: shapes, styles, edge cases]\n";
  {
    MelSpectrogram w(MelConfig::whisper80());
    check(w.frame_count(480000) == 3000 && w.frame_count(32000) == 200 && w.frame_count(0) == 0 && w.frame_count(1) == 0 && w.frame_count(159) == 0 && w.frame_count(160) == 1 && w.frame_count(161) == 1, "whisper frame counts (center, last frame dropped)");
    MelSpectrogram k(MelConfig::kws40()), p(MelConfig::panns64());
    check(k.frame_count(16000) == 51 && p.frame_count(64000) == 201 && k.rows() == 40 && p.rows() == 64, "kws40 / panns64 frame counts");
  }
  {  // a pure tone peaks in the expected mel row; every pad mode and log style runs
    const int sr = 16000;
    std::vector<float> tone(sr);
    for (int i = 0; i < sr; ++i) tone[static_cast<size_t>(i)] = 0.5f * std::sin(2 * 3.14159265358979 * 1000.0 * i / sr);
    MelConfig c = MelConfig::whisper80();
    c.drop_last_frame = false;
    c.log_style = LogStyle::None;
    const AudioFeatures f = compute_pre(c, tone);
    int best = 0;
    for (int r = 0; r < 80; ++r) if (f.at(r, 50) > f.at(best, 50)) best = r;
    const std::vector<float> fb = MelSpectrogram(c).filter_bank();
    int peak_bin = 0;
    for (int k = 0; k < 201; ++k) if (fb[static_cast<size_t>(best) * 201 + k] > fb[static_cast<size_t>(best) * 201 + peak_bin]) peak_bin = k;
    check(std::abs(peak_bin * 40 - 1000) <= 160, "1 kHz tone lands in the mel row whose triangle peaks near 1 kHz");
    int finite = 0, runs = 0;
    for (PadMode pm : {PadMode::Reflect, PadMode::Constant, PadMode::None})
      for (LogStyle ls : {LogStyle::None, LogStyle::Whisper, LogStyle::Log, LogStyle::PowerToDb})
        for (int pw : {1, 2}) {
          MelConfig d = MelConfig::whisper80();
          d.pad_mode = pm; d.log_style = ls; d.power = pw; d.drop_last_frame = false;
          const AudioFeatures g = compute_pre(d, tone);
          ++runs;
          bool ok = g.frames > 0;
          for (float v : g.data) ok = ok && std::isfinite(v);
          finite += ok;
        }
    check(finite == runs, "every pad mode x log style x power gives finite output");
  }
  {  // natural log and amplitude dB definitions
    const std::vector<float> x = sig_speech(8000, 16000, 3);
    MelConfig lin = MelConfig::whisper80(), ln = lin, db = lin, db1 = lin, lin1 = lin;
    lin.log_style = LogStyle::None; lin.drop_last_frame = false;
    ln = lin; ln.log_style = LogStyle::Log; ln.log_floor = 1e-6;
    db = lin; db.log_style = LogStyle::PowerToDb; db.top_db = 0;
    lin1 = lin; lin1.power = 1;
    db1 = lin1; db1.log_style = LogStyle::PowerToDb; db1.top_db = 0;
    const AudioFeatures a = compute_pre(lin, x), b = compute_pre(ln, x), c = compute_pre(db, x), a1 = compute_pre(lin1, x), c1 = compute_pre(db1, x);
    double e1 = 0, e2 = 0, e3 = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
      e1 = std::max(e1, std::fabs(std::log(std::max(1e-6, static_cast<double>(a.data[i]))) - b.data[i]));
      e2 = std::max(e2, std::fabs(10 * std::log10(std::max(1e-10, static_cast<double>(a.data[i]))) - c.data[i]));
      e3 = std::max(e3, std::fabs(20 * std::log10(std::max(1e-10, static_cast<double>(a1.data[i]))) - c1.data[i]));
    }
    check(e1 < 1e-4 && e2 < 1e-3 && e3 < 1e-3, fmt("ln(max(x, floor)) %.1e, 10 log10 (power) %.1e, ", e1, e2) + fmt("20 log10 (magnitude) %.1e", e3));
  }
  {  // short and empty inputs for all presets
    bool ok = true;
    for (const MelConfig& c : {MelConfig::whisper80(), MelConfig::whisper128(), MelConfig::kws40(), MelConfig::panns64()})
      for (size_t n : {0, 1, 2, 3, 100, 399, 400, 401, 639, 640, 641, 1023, 1024, 1025, 5000}) {
        std::vector<float> x(n);
        for (size_t i = 0; i < n; ++i) x[i] = std::sin(0.3f * static_cast<float>(i));
        const MelSpectrogram m(c);
        const AudioFeatures f = m.compute(x);
        ok = ok && f.frames == m.frame_count(n) && f.data.size() == static_cast<size_t>(f.rows) * f.frames;
        for (float v : f.data) ok = ok && std::isfinite(v);
      }
    check(ok, "0..5000 samples through all presets: finite, sizes consistent");
    MelConfig c = MelConfig::whisper80();
    std::vector<float> bad(2000, 0.1f);
    bad[777] = std::nanf("");
    bad[1000] = INFINITY;
    const AudioFeatures f = compute_pre(c, bad);  // NaN in -> garbage out, but no crash
    check(f.frames == 12, "NaN / Inf input does not crash");
  }
  {  // invalid configs throw readable errors
    auto bad = [](auto mutate) {
      MelConfig c = MelConfig::whisper80();
      mutate(c);
      try { MelSpectrogram m(c); } catch (const std::runtime_error& e) { return std::string(e.what()).size() > 10; }
      return false;
    };
    check(bad([](MelConfig& c) { c.n_fft = 1; }) && bad([](MelConfig& c) { c.win_length = 401; }) && bad([](MelConfig& c) { c.hop_length = 0; }) &&
              bad([](MelConfig& c) { c.n_mels = 0; }) && bad([](MelConfig& c) { c.power = 3; }) && bad([](MelConfig& c) { c.f_max = 9000; }) &&
              bad([](MelConfig& c) { c.f_min = 8000; }) && bad([](MelConfig& c) { c.sample_rate = 0; }) && bad([](MelConfig& c) { c.n_mfcc = 100; }) &&
              bad([](MelConfig& c) { c.n_fft = 1 << 30; }) && bad([](MelConfig& c) { c.log_floor = 0; }) && bad([](MelConfig& c) { c.n_mfcc = 10; c.log_style = LogStyle::None; }),
          "invalid MelConfig values throw");
  }
  {  // windows
    for (WindowType wt : {WindowType::HannPeriodic, WindowType::HannSymmetric, WindowType::HammingPeriodic, WindowType::Rect}) {
      MelConfig c = MelConfig::whisper80();
      c.window = wt; c.win_length = 300;  // shorter than n_fft: centred
      const AudioFeatures f = compute_pre(c, sig_noise(4000));
      bool ok = f.frames > 0;
      for (float v : f.data) ok = ok && std::isfinite(v);
      check(ok, "window type with win_length < n_fft runs");
    }
  }
}

static void test_features_fuzz() {
  std::cout << "[features: fuzz]\n";
  const int iters = std::getenv("AIC_FUZZ_ITERS") ? std::max(50, std::atoi(std::getenv("AIC_FUZZ_ITERS")) / 15) : 200;
  std::mt19937_64 rng(777);
  size_t made = 0, rejected = 0;
  bool ok = true;
  for (int it = 0; it < iters && ok; ++it) {
    MelConfig c;
    c.sample_rate = static_cast<int>(2000 + rng() % 46000);
    c.n_fft = static_cast<int>(2 + rng() % 1300);
    c.win_length = static_cast<int>(1 + rng() % static_cast<uint64_t>(c.n_fft));
    c.hop_length = static_cast<int>(1 + rng() % 700);
    c.n_mels = static_cast<int>(1 + rng() % 90);
    c.f_min = static_cast<double>(rng() % 1000);
    c.f_max = (rng() % 3 == 0) ? 0 : std::min(c.sample_rate / 2.0, c.f_min + 100 + static_cast<double>(rng() % 5000));
    c.mel_scale = rng() % 2 ? MelScale::Htk : MelScale::Slaney;
    c.mel_norm = rng() % 2 ? MelNorm::None : MelNorm::Slaney;
    c.power = 1 + static_cast<int>(rng() % 2);
    c.window = static_cast<WindowType>(rng() % 4);
    c.pad_mode = static_cast<PadMode>(rng() % 3);
    c.log_style = static_cast<LogStyle>(rng() % 4);
    c.drop_last_frame = rng() % 2;
    c.top_db = static_cast<double>(rng() % 100);
    if (rng() % 3 == 0 && c.log_style != LogStyle::None) c.n_mfcc = 1 + static_cast<int>(rng() % static_cast<uint64_t>(c.n_mels));
    try {
      MelSpectrogram m(c);
      ++made;
      const size_t n = rng() % 6000;
      std::vector<float> x(n);
      for (float& v : x) v = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.f;
      const AudioFeatures f = m.compute(x);
      ok = f.frames == m.frame_count(n) && f.data.size() == static_cast<size_t>(f.rows) * f.frames;
      for (float v : f.data) ok = ok && std::isfinite(v);
      if (!ok) std::cout << "    iteration " << it << " n_fft=" << c.n_fft << " hop=" << c.hop_length << " n=" << n << "\n";
    } catch (const std::runtime_error&) {
      ++rejected;
    }
    // resampling with random rates
    const int common[] = {8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000};
    const int a = rng() % 2 ? common[rng() % 8] : static_cast<int>(1 + rng() % 3000), b = rng() % 2 ? common[rng() % 8] : static_cast<int>(1 + rng() % 3000);
    std::vector<float> x(rng() % 3000);
    for (float& v : x) v = static_cast<float>(static_cast<int>(rng() % 201) - 100) / 100.f;
    try {
      const std::vector<float> y = resample(x, a, b);
      const int64_t g = std::gcd<int64_t, int64_t>(a, b);
      ok = ok && y.size() == (x.size() * static_cast<size_t>(b / g) + static_cast<size_t>(a / g) - 1) / static_cast<size_t>(a / g);
      for (float v : y) ok = ok && std::isfinite(v);
    } catch (const std::runtime_error&) { ++rejected; }
  }
  check(ok, fmt("%.0f random MelConfigs / signals and random resample rates: no crash, finite, sizes consistent ", static_cast<double>(made)) + fmt("(%.0f rejected)", static_cast<double>(rejected)));
}

static void test_end_to_end() {
  std::cout << "[end to end: 44.1 kHz stereo wav -> mono -> 16 kHz -> whisper80]\n";
  const int sr = 44100, n = 3 * sr;
  std::vector<float> st(2 * static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;  // sweep 300 .. 4800 Hz
    st[2 * static_cast<size_t>(i)] = static_cast<float>(0.4 * std::sin(2 * 3.14159265358979 * (300 * t + 750 * t * t)));
    st[2 * static_cast<size_t>(i) + 1] = st[2 * static_cast<size_t>(i)] * 0.5f;
  }
  const std::string path = (fs::temp_directory_path() / "aic_test_audio_e2e.wav").string();
  write_wav16(path, st, sr, 2);
  const Wav w = read_wav(path);
  std::remove(path.c_str());
  const std::vector<float> mono = mixdown_mono(w);
  const std::vector<float> x16 = resample(mono, w.sample_rate, kWhisperSampleRate);
  const AudioFeatures f = MelSpectrogram(MelConfig::whisper80()).compute(pad_or_trim(x16));
  int prev = -1;
  bool rising = true;
  for (int t = 20; t < 290; t += 30) {  // frames 0.2 .. 2.9 s: the loudest mel row must climb with the sweep
    int best = 0;
    for (int r = 0; r < 80; ++r) if (f.at(r, t) > f.at(best, t)) best = r;
    rising = rising && best >= prev;
    prev = best;
  }
  check(w.channels == 2 && x16.size() == 48000 && f.rows == 80 && f.frames == 3000 && rising, "sweep peak climbs through the mel rows over time; shapes [80, 3000]");
}

int main() {
  try {
    test_wav_vs_soundfile();
    test_wav_formats();
    test_wav_layout();
    test_wav_corrupt();
    test_wav_write_mix();
    test_wav_fuzz();
    test_resample();
    test_fft();
    test_filters();
    test_whisper();
    test_librosa();
    test_features_misc();
    test_features_fuzz();
    test_end_to_end();
  } catch (const std::exception& e) {
    std::cout << "  FAIL uncaught exception: " << e.what() << "\n";
    ++g_fail;
  }
  std::cout << (g_fail ? "audio tests FAILED\n" : "audio tests passed\n");
  return g_fail ? 1 : 0;
}
