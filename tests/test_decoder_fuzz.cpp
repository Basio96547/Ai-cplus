// Fuzzing the parsers behind the decoder loader: config.json (io/json.cpp + engine/model_config.cpp) and model.safetensors
// (io/safetensors.cpp + load_llama_weights). Contract under test: every input either loads or throws std::runtime_error with a
// readable message. Never another exception type, never a crash, no undefined behaviour, and no allocation sized by the file's
// claims instead of the file's actual size. The inputs are mutated copies of the committed HF fixtures (tests/data/decoder_*).
//
// Deterministic (fixed seeds), so a failure reproduces. AIC_FUZZ_ITERS scales the work (default: a few seconds); a run with
// -fsanitize=address,undefined -fno-sanitize-recover and AIC_FUZZ_ITERS=20000 is how the sanitizer pass is done:
//   clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -I. <library sources> tests/test_decoder_fuzz.cpp
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/model_config.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "nn/llama.h"
#include "tests/decoder_fixture.h"

using namespace aic;
using namespace aic::test;
namespace fs = std::filesystem;

static int g_failures = 0;
static void check(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++g_failures; }

struct Rng {
  uint64_t s;
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  size_t below(size_t n) { return n ? static_cast<size_t>(next() % n) : 0; }
};

// ---- text / byte mutations ---------------------------------------------------------------------------------------------
static const char* const kTokens[] = {"null", "[]", "{}", "true", "false", "1e999", "-1", "0", "2147483648", "4294967296", "1e30", "-1e30", "NaN", "Infinity", "-Infinity", "-0", "0.5",
                                      "0x10", "\"x\"", "\"\"", "\"llama3\"", "\"linear\"", "\"yarn\"", "\"default\"", "\"qwen3\"", "\"qwen2\"", "\"gemma3_text\"", "\"full_attention\"",
                                      "\"sliding_attention\"", "\"gelu\"", "\"\\uZZZZ\"", "\"\\ud800\\u0041\"", "\"\\u12\"", "\"\\", "[[[[[[[[", "]]]]", "{\"a\":", ",", ":", "\"", "\\", "\xff\xfe", "\xc3"};

static std::string mutate(const std::string& base, Rng& r) {
  std::string t = base;
  const int rounds = 1 + static_cast<int>(r.below(3));
  for (int k = 0; k < rounds && !t.empty(); ++k) {
    switch (r.below(9)) {
      case 0: t[r.below(t.size())] = static_cast<char>(r.next()); break;                                         // any byte
      case 1: t[r.below(t.size())] = " \t\n{}[]\",:0123456789.-+eE"[r.below(25)]; break;                         // JSON-ish byte
      case 2: { const size_t a = r.below(t.size()); t.erase(a, 1 + r.below(24)); break; }                         // delete a run
      case 3: { const size_t a = r.below(t.size() + 1); t.insert(a, kTokens[r.below(sizeof kTokens / sizeof *kTokens)]); break; }
      case 4: t.resize(r.below(t.size() + 1)); break;                                                            // truncate
      case 5: { const size_t a = r.below(t.size()), n = 1 + r.below(64); t.insert(r.below(t.size() + 1), t.substr(a, n)); break; }  // duplicate a chunk
      case 6: {                                                                                                   // replace a number by an extreme one
        std::vector<size_t> digits;
        for (size_t i = 0; i < t.size(); ++i) if (t[i] >= '0' && t[i] <= '9') digits.push_back(i);
        if (digits.empty()) break;
        size_t a = digits[r.below(digits.size())], b = a;
        auto num = [](char c) { return (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-'; };
        while (a > 0 && num(t[a - 1])) --a;
        while (b < t.size() && num(t[b])) ++b;
        static const char* const ext[] = {"1e999", "-1", "0", "2147483648", "4294967296", "1e30", "-1e30", "NaN", "1e-999", "0.5", "9007199254740993", "18446744073709551616", "1099511627777", "3"};
        t.replace(a, b - a, ext[r.below(sizeof ext / sizeof *ext)]);
        break;
      }
      case 7: { const size_t a = r.below(t.size()), b = r.below(t.size()); std::swap(t[a], t[b]); break; }
      default: t.insert(r.below(t.size() + 1), 1, static_cast<char>(r.next())); break;
    }
  }
  return t;
}

// ---- outcomes ------------------------------------------------------------------------------------------------------------
struct Tally {
  size_t total = 0, accepted = 0, rejected = 0, other = 0, built = 0, loaded = 0, load_rejected = 0;
  std::string first_other;
  void note_other(const std::string& what) { ++other; if (first_other.empty()) first_other = what; }
};

static bool plausible(const nn::LlamaConfig& c, std::string* why) {
  auto bad = [&](const char* m) { *why = m; return false; };
  if (c.vocab <= 0 || c.vocab > (1 << 22) || c.hidden <= 0 || c.hidden > (1 << 17) || c.layers <= 0 || c.layers > 1024 || c.inter <= 0 || c.inter > (1 << 20)) return bad("dimension outside the documented limits");
  if (c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads) return bad("heads / kv_heads");
  if (c.head_dim() <= 0 || c.head_dim() % 2 || c.head_dim() > 128) return bad("head_dim");
  if (!std::isfinite(c.rope_theta) || !(c.rope_theta > 1.0f)) return bad("rope_theta");
  if (!std::isfinite(c.rms_eps) || c.rms_eps < 0) return bad("rms_eps");
  const RopeScaling& s = c.rope;
  if (s.kind != RopeScaling::None && !(std::isfinite(s.factor) && s.factor >= 1.0f)) return bad("rope factor");
  if (s.kind == RopeScaling::Llama3 && !(std::isfinite(s.low_wavelen) && std::isfinite(s.high_wavelen) && s.low_wavelen > s.high_wavelen && s.high_wavelen > 0)) return bad("llama3 wavelengths");
  return true;
}

// One input through the whole path the engine takes. `weights_dir`: where model.safetensors lives (empty: config only).
static void run_config(const std::string& text, const std::string& dir, bool with_weights, Tally& t) {
  ++t.total;
  try {
    const io::Json j = io::parse_json(text);
    const nn::LlamaConfig cfg = engine::llama_config_from_json(j, dir);
    ++t.accepted;
    std::string why;
    if (!plausible(cfg, &why)) { t.note_other("accepted a config that is not plausible: " + why + "  input: " + text.substr(0, 200)); return; }
    if (cfg.layers <= 8 && cfg.hidden <= 4096 && cfg.vocab <= (1 << 16) && cfg.inter <= (1 << 14) && cfg.heads <= 256) {
      try {
        nn::LlamaConfig bc = cfg;
        bc.batch = 1; bc.seq = 8;
        const nn::LlamaModel m = nn::build_llama(bc);
        ++t.built;
        if (with_weights && !dir.empty()) {
          try { engine::load_llama_weights(m, bc, dir, [](int, const Tensor&) {}); ++t.loaded; }
          catch (const std::runtime_error&) { ++t.load_rejected; }
        }
      } catch (const std::runtime_error&) { /* the builder refused: fine */ }
    }
  } catch (const std::runtime_error&) {
    ++t.rejected;
  } catch (const std::exception& e) {
    t.note_other(std::string("config input threw ") + e.what() + "  input: " + text.substr(0, 200));
  }
}

static void run_checkpoint(const std::string& dir, Tally& t) {
  ++t.total;
  try {
    nn::LlamaConfig cfg = engine::read_llama_config(dir);
    ++t.accepted;
    cfg.batch = 1; cfg.seq = 8;
    const nn::LlamaModel m = nn::build_llama(cfg);
    ++t.built;
    try { engine::load_llama_weights(m, cfg, dir, [](int, const Tensor&) {}); ++t.loaded; }
    catch (const std::runtime_error&) { ++t.load_rejected; }
  } catch (const std::runtime_error&) {
    ++t.rejected;
  } catch (const std::exception& e) {
    t.note_other(std::string("checkpoint threw ") + e.what());
  }
}

static std::string slurp(const std::string& path) { std::ifstream f(path, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); }
static void spit(const std::string& path, const std::string& bytes) { std::ofstream f(path, std::ios::binary | std::ios::trunc); f.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); }

static uint64_t le64(const std::string& b) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<unsigned char>(b[static_cast<size_t>(i)]); return v; }
static void put_le64(std::string& b, uint64_t v) { for (int i = 0; i < 8; ++i) b[static_cast<size_t>(i)] = static_cast<char>((v >> (8 * i)) & 0xFF); }

// A safetensors file with the given header text and payload (the length prefix is computed here).
static std::string make_st(const std::string& header, const std::string& payload = "") {
  std::string b(8, '\0');
  put_le64(b, header.size());
  return b + header + payload;
}

static bool throws_runtime(const std::function<void()>& f, std::string* msg = nullptr) {
  try { f(); } catch (const std::runtime_error& e) { if (msg) *msg = e.what(); return true; } catch (...) { if (msg) *msg = "(another exception type)"; }
  return false;
}

// ---- named regressions ---------------------------------------------------------------------------------------------------
static void regressions(const std::string& tmp) {
  std::printf("== regressions for crashes and over-allocation found while fuzzing the parsers\n");
  std::string msg;
  const std::string deep_arr(200000, '[');
  check(throws_runtime([&] { io::parse_json(deep_arr); }, &msg) && msg.find("deeply") != std::string::npos, "json: 200000 nested '[' is an error, not a stack overflow");
  std::string deep_obj;
  for (int i = 0; i < 100000; ++i) deep_obj += "{\"a\":";
  check(throws_runtime([&] { io::parse_json(deep_obj); }, &msg) && msg.find("deeply") != std::string::npos, "json: 100000 nested objects is an error, not a stack overflow");
  std::string ok_nest(150, '['); ok_nest += std::string(150, ']');
  check(!throws_runtime([&] { io::parse_json(ok_nest); }), "json: 150 levels of nesting still parse");
  check(throws_runtime([&] { io::parse_json("\"\\uZZZZ\""); }, &msg) && msg != "(another exception type)", "json: \\uZZZZ is a runtime_error (was std::invalid_argument)");
  check(throws_runtime([&] { io::parse_json("\"\\u 12 \""); }, &msg) && msg != "(another exception type)", "json: \\u with spaces is refused");
  check(throws_runtime([&] { io::parse_json("\"\\ud800\\u0041\""); }, &msg) && msg != "(another exception type)", "json: a high surrogate followed by a non-surrogate is refused");
  check(io::parse_json("\"\\ud83d\\ude00\"").s == "\xF0\x9F\x98\x80", "json: a valid surrogate pair still decodes");

  auto cfg_with = [&](const char* key, const char* literal) {
    std::string t = io::read_file(decoder_fixture_dir("qwen3") + "/config.json");
    const size_t k = t.find(std::string("\"") + key + "\"");
    const size_t colon = t.find(':', k), end = t.find_first_of(",\n}", colon);
    t.replace(colon + 1, end - colon - 1, std::string(" ") + literal);
    return engine::llama_config_from_json(io::parse_json(t), "");
  };
  for (const char* key : {"vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "head_dim"}) {
    for (const char* lit : {"1e30", "-1", "NaN", "2147483648", "0.5"}) {
      check(throws_runtime([&] { cfg_with(key, lit); }, &msg) && msg != "(another exception type)", std::string("config: ") + key + " = " + lit + " is refused with a message (no undefined double -> int conversion)");
    }
  }
  for (const char* lit : {"1e999", "NaN", "-5", "0"}) check(throws_runtime([&] { cfg_with("rope_theta", lit); }), std::string("config: rope_theta = ") + lit + " is refused");
  check(throws_runtime([&] { cfg_with("rms_norm_eps", "1e30"); }), "config: rms_norm_eps = 1e30 is refused");
  check(throws_runtime([&] { cfg_with("hidden_size", "4294967296"); }), "config: hidden_size = 2^32 is refused (would wrap to 0)");

  // safetensors
  const std::string d = tmp + "/st";
  fs::create_directories(d);
  const std::string f = d + "/model.safetensors";
  spit(f, std::string("\x00\x00\x00\x40\x00\x00\x00\x00", 8) + "{}");            // claims a 1 GB header in a 10-byte file
  check(throws_runtime([&] { io::SafetensorsFile s(f); }, &msg) && msg.find("truncated") != std::string::npos, "safetensors: a header longer than the file is refused before a buffer of that size is allocated");
  spit(f, std::string("\xff\xff\xff\xff\xff\xff\xff\xff", 8) + "{}");
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a 2^64-1 header length is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[10000000000],\"data_offsets\":[0,40000000000]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }, &msg) && msg.find("beyond") != std::string::npos, "safetensors: a tensor of 10^10 elements in a 16-byte payload is refused (was a 40 GB allocation)");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", std::string(4, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }, &msg) && msg.find("beyond") != std::string::npos, "safetensors: a truncated payload is reported when the file is opened");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: data_offsets with end < begin is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[-4,0]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a negative offset is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a negative dimension is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a fractional dimension is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[1099511627775,1099511627775],\"data_offsets\":[0,4]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a shape whose element count overflows is refused");
  spit(f, make_st("{\"w\":{\"dtype\":7,\"shape\":[1],\"data_offsets\":[0,4]}}", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a dtype that is not a string is refused");
  spit(f, make_st("[1,2]", std::string(16, '\0')));
  check(throws_runtime([&] { io::SafetensorsFile s(f); }), "safetensors: a header that is not an object is refused");
  spit(f, make_st("{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"__metadata__\":{\"format\":\"pt\"}}", std::string(4, '\0')));
  check(!throws_runtime([&] { io::SafetensorsFile s(f); const Tensor w = s.load("w"); if (w.numel() != 1) throw std::logic_error("shape"); }), "safetensors: a valid minimal file still loads");
  spit(f, make_st("{\"w\":{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[0,16]}}", std::string(16, '\0')));
  check(!throws_runtime([&] { io::SafetensorsFile s(f); }) && throws_runtime([&] { io::SafetensorsFile s(f); s.load("w"); }), "safetensors: an unsupported dtype opens (position-id buffers exist in real files) and is refused only when read");
}

int main() {
  const char* it = std::getenv("AIC_FUZZ_ITERS");
  const long iters = it ? std::max(1L, std::atol(it)) : 1500;
  const fs::path tmp = fs::temp_directory_path() / ("aic_fuzz_" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  regressions(tmp.string());

  Tally cfg_t, st_t;
  Rng rng{0x9E3779B97F4A7C15ull};
  const std::vector<std::string> names = decoder_fixture_names();
  std::printf("== fuzzing config.json: %ld mutated inputs per fixture, %zu fixtures\n", iters, names.size());
  for (const std::string& n : names) {
    const std::string dir = decoder_fixture_dir(n);
    const std::string base = io::read_file(dir + "/config.json");
    for (long k = 0; k < iters; ++k) run_config(mutate(base, rng), (k % 8 == 0) ? dir : std::string(), (k % 4 == 0), cfg_t);
  }
  std::printf("   %zu inputs: %zu accepted (%zu built into a graph, %zu then loaded the real weights, %zu refused by the weight loader), %zu refused with runtime_error, %zu anything else\n",
              cfg_t.total, cfg_t.accepted, cfg_t.built, cfg_t.loaded, cfg_t.load_rejected, cfg_t.rejected, cfg_t.other);
  check(cfg_t.other == 0, "config.json fuzz: every input loads or throws std::runtime_error" + (cfg_t.other ? "  [first: " + cfg_t.first_other + "]" : std::string()));
  check(cfg_t.accepted > cfg_t.total / 20 && cfg_t.rejected > cfg_t.total / 20 && cfg_t.loaded > 0 && cfg_t.load_rejected > 0, "config.json fuzz: the mutations reach both the accepting and the refusing paths");

  const long st_iters = std::max(1L, iters / 4);
  std::printf("== fuzzing model.safetensors (+ the config next to it): %ld mutated files per fixture\n", st_iters);
  const std::string work = (tmp / "ckpt").string();
  fs::create_directories(work);
  for (const std::string& n : names) {
    const std::string dir = decoder_fixture_dir(n);
    const std::string cfg_text = io::read_file(dir + "/config.json");
    const std::string st = slurp(dir + "/model.safetensors");
    const size_t header_end = 8 + static_cast<size_t>(le64(st));
    for (long k = 0; k < st_iters; ++k) {
      std::string b = st;
      const int rounds = 1 + static_cast<int>(rng.below(3));
      for (int r = 0; r < rounds; ++r) {
        switch (rng.below(7)) {
          case 0: b = b.substr(0, rng.below(b.size() + 1)); break;                                              // truncated anywhere
          case 1: b[rng.below(std::min(b.size(), header_end + 1))] = static_cast<char>(rng.next()); break;       // a header byte (or the length prefix)
          case 2: { std::string h = mutate(b.substr(8, header_end - 8), rng); std::string nb(8, '\0'); put_le64(nb, rng.below(4) ? h.size() : rng.next() % (1u << 20)); b = nb + h + (header_end <= b.size() ? b.substr(header_end) : std::string()); break; }
          case 3: put_le64(b, rng.below(2) ? rng.next() : rng.below(1u << 31)); break;                           // a wrong length prefix
          case 4: if (b.size() > header_end) b[header_end + rng.below(b.size() - header_end)] = static_cast<char>(rng.next()); break;  // payload byte (NaN / inf weights must load)
          case 5: b.erase(rng.below(b.size()), 1 + rng.below(32)); break;
          default: b.insert(rng.below(b.size() + 1), kTokens[rng.below(sizeof kTokens / sizeof *kTokens)]); break;
        }
        if (b.size() < 8) b.resize(8, '\0');
      }
      spit(work + "/model.safetensors", b);
      // half the time the config is left alone (the tensors are what is under test), half the time it is mutated as well and the tie flag removed
      spit(work + "/config.json", rng.below(2) ? cfg_text : mutate(cfg_text, rng));
      run_checkpoint(work, st_t);
    }
  }
  std::printf("   %zu files: %zu config+header accepted (%zu built, %zu then loaded every weight, %zu refused by the weight loader), %zu refused with runtime_error, %zu anything else\n",
              st_t.total, st_t.accepted, st_t.built, st_t.loaded, st_t.load_rejected, st_t.rejected, st_t.other);
  check(st_t.other == 0, "model.safetensors fuzz: every input loads or throws std::runtime_error" + (st_t.other ? "  [first: " + st_t.first_other + "]" : std::string()));
  check(st_t.loaded > 0 && st_t.load_rejected + st_t.rejected > st_t.total / 4, "model.safetensors fuzz: the mutations reach both the loading and the refusing paths");

  fs::remove_all(tmp);
  if (g_failures) { std::printf("\n%d FAILED\n", g_failures); return 1; }
  std::printf("\nALL DECODER FUZZ TESTS PASSED\n");
  return 0;
}
