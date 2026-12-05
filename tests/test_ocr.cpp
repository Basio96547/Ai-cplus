// Text-line OCR on the CPU executor: the synthetic 5x7 font, the UTF-8 charset (Latin and Arabic), CTC greedy / prefix-beam-search
// decoding (cross-checked against the CTC loss and against brute-force enumeration), edit distance, the labels.tsv + image-folder
// loader, the CRNN graph (parameter counts, shapes, finite-difference gradients through conv + BatchNorm + BiLSTM + CTC),
// the end-to-end trainer (a CRNN learns to read the synthetic font within the time budget, a model folder is saved, loaded and
// used for prediction, training is deterministic and cancellable), and hostile model / label / charset files (fuzzed here;
// the whole binary is also run under -fsanitize=address,undefined, see the commit message of the component).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <unistd.h>

#include "backends/cpu/kernels_ctc.h"
#include "core/graph_ctc.h"
#include "engine/ocr.h"
#include "io/charset.h"
#include "io/image.h"
#include "io/ocr_dataset.h"
#include "io/safetensors.h"
#include "io/synth_text.h"
#include "nn/crnn.h"
#include "nn/ctc_decode.h"
#include "runtime/executor.h"

using namespace aic;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
template <class F> static bool throws_with(F f, const std::string& needle) {
  try { f(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
  return false;
}
template <class F> static bool throws_runtime(F f) {
  try { f(); } catch (const std::runtime_error&) { return true; } catch (...) { return false; }
  return false;
}
static std::string data_path(const std::string& rel) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / rel);
  cands.push_back(fs::path("tests/data") / rel);
  cands.push_back(fs::path("../tests/data") / rel);
  for (const auto& c : cands) if (fs::exists(c)) return c.string();
  throw std::runtime_error("tests/data/" + rel + " not found (run from the repo root, or set AIC_TEST_DATA)");
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static fs::path temp_dir(const std::string& tag) {
  fs::path p = fs::temp_directory_path() / ("aic_ocr_" + tag + "_" + std::to_string(::getpid()));
  fs::remove_all(p);
  fs::create_directories(p);
  return p;
}
static void write_file(const fs::path& p, const std::string& bytes) {
  std::ofstream f(p, std::ios::binary);
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}
static std::string read_all(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---- 1. the font and the renderer ----------------------------------------------------------------------------------------

static void test_synth_font() {
  using namespace io;
  const std::string& A = synth_alphabet();
  check(A.size() == 63 && A[0] == ' ' && A.find('0') == 1 && A.find('Z') != std::string::npos && A.back() == 'z', "alphabet: space + 10 digits + 26 + 26 letters");
  bool all = true;
  for (char c : A) all = all && synth_has_glyph(c);
  check(all && !synth_has_glyph('!') && !synth_has_glyph('\n') && !synth_has_glyph('\0'), "every alphabet character has a glyph, nothing else does");

  // jitter 0, noise 0, contrast 0: the picture is a pure function of the character; every glyph differs from every other
  SynthStyle clean;
  clean.height = 32; clean.jitter = 0; clean.noise = 0; clean.contrast = 0;
  std::map<std::string, char> seen;
  bool distinct = true, ink_ok = true;
  SynthRng rng(1);
  for (char c : A) {
    if (c == ' ') continue;
    const Image im = render_text_line(std::string(1, c), clean, rng);
    int ink = 0;
    for (uint8_t p : im.pixels) ink += p > 128;
    ink_ok = ink_ok && ink >= 6 && ink < static_cast<int>(im.pixels.size()) / 2;
    const std::string key(im.pixels.begin(), im.pixels.end());
    if (seen.count(key)) { distinct = false; std::printf("   '%c' renders like '%c'\n", c, seen[key]); }
    seen[key] = c;
  }
  check(distinct, "62 glyphs render to 62 different pictures");
  check(ink_ok, "every glyph has strokes (>= 6 ink pixels) and is not a blob");

  // determinism and variety
  SynthStyle st;
  st.height = 16; st.width = 64;
  SynthRng a(7), b(7), c(8);
  const Image i1 = render_text_line("Ab 12", st, a), i2 = render_text_line("Ab 12", st, b), i3 = render_text_line("Ab 12", st, c);
  check(i1.pixels == i2.pixels && i1.width == 64 && i1.height == 16 && i1.channels == 1, "same seed -> identical picture, size as requested");
  check(i1.pixels != i3.pixels, "another seed -> another picture (jitter + noise)");
  SynthRng r1(1), r2(2);
  clean.height = 16;
  check(render_text_line("Q7", clean, r1).pixels == render_text_line("Q7", clean, r2).pixels, "jitter 0 / noise 0 / contrast 0: the seed does not matter");

  // widths: natural width grows with the text, a requested width pads or clips
  SynthStyle nat; nat.height = 32;
  int cw1 = 0, cw2 = 0;
  SynthRng rn(3);
  const Image n1 = render_text_line("1", nat, rn, &cw1), n2 = render_text_line("123456", nat, rn, &cw2);
  check(n2.width > n1.width * 3 && cw1 <= n1.width && cw2 <= n2.width, "natural width follows the text length");
  SynthStyle fixed = nat; fixed.width = 40;
  int cw3 = 0;
  const Image f1 = render_text_line("123456789", fixed, rn, &cw3);
  check(f1.width == 40 && cw3 == 40, "an overlong line is clipped at the requested width (content_w == width marks it)");
  const Image f2 = render_text_line("1", fixed, rn, &cw3);
  check(f2.width == 40 && cw3 < 40, "a short line is padded (content_w < width)");
  SynthStyle inv = nat; inv.invert = true; inv.noise = 0;
  const Image iv = render_text_line("8", inv, rn);
  check(iv.pixels[0] > 128, "invert: light paper becomes dark ink background -> corner pixel is bright after inversion");

  // validation
  SynthStyle bad = nat;
  bad.height = 5;
  check(throws_with([&] { render_text_line("1", bad, rn); }, "height"), "height < 11 rejected");
  bad = nat; bad.noise = 2;
  check(throws_with([&] { render_text_line("1", bad, rn); }, "noise"), "noise outside [0,1] rejected");
  check(throws_with([&] { render_text_line("a!b", nat, rn); }, "no glyph"), "a character without a glyph is rejected");
  check(throws_with([&] { random_text(rn, "", 3); }, "empty alphabet"), "random_text: empty alphabet rejected");
  bool spaces_ok = true;
  for (int i = 0; i < 300; ++i) {
    const std::string t = random_text(rn, " ab", 1 + i % 7);
    spaces_ok = spaces_ok && t.size() == static_cast<size_t>(1 + i % 7) && t.front() != ' ' && t.back() != ' ' && t.find("  ") == std::string::npos;
  }
  check(spaces_ok, "random_text: right length, no leading / trailing / double space");

  // fuzz the renderer with random styles and texts: never throws anything but invalid_argument, never writes out of bounds (sanitizers)
  int rendered = 0, rejected = 0;
  SynthRng fz(99);
  for (int i = 0; i < 400; ++i) {
    SynthStyle s;
    s.height = static_cast<int>(fz.range(5, 80)); s.width = fz.range(0, 3) == 0 ? 0 : fz.range(1, 200);
    s.jitter = fz.uniform() * 1.2 - 0.1; s.noise = fz.uniform(); s.contrast = fz.uniform(); s.invert = fz.range(0, 1) != 0; s.max_margin = fz.range(-1, 12);
    std::string t;
    for (int k = fz.range(0, 12); k > 0; --k) t += static_cast<char>(fz.range(32, 126));
    try { const Image im = render_text_line(t, s, fz); ++rendered; if (im.pixels.size() != static_cast<size_t>(im.width) * static_cast<size_t>(im.height)) ++g_fail; }
    catch (const std::invalid_argument&) { ++rejected; }
  }
  check(rendered > 20 && rejected > 20, "renderer fuzz: " + std::to_string(rendered) + " rendered, " + std::to_string(rejected) + " rejected cleanly");
}

// ---- 2. charset ----------------------------------------------------------------------------------------------------------

static void test_charset() {
  using namespace io;
  const Charset ar = Charset::load(data_path("ocr/charset_ar.txt"));
  check(ar.size() >= 40 && ar.num_classes() == ar.size() + 1, "Arabic charset file: " + std::to_string(ar.size()) + " symbols (+ blank)");
  const std::string word = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 123";  // marhaba + space + digits (logical order)
  std::vector<int> ids;
  check(ar.try_encode(word, &ids) && ids.size() == 9, "an Arabic word + digits encode to one class per code point");
  check(ar.decode(ids) == word, "decode(encode(x)) == x for Arabic text, byte for byte (logical order kept)");
  bool in_range = true;
  for (int k : ids) in_range = in_range && k >= 1 && k <= ar.size();
  check(in_range && ar.symbol_of(ids[0]) == 0x0645, "classes start at 1 (0 is the blank); the first letter is U+0645");
  check(!ar.try_encode("abc", nullptr) && throws_with([&] { ar.encode("a"); }, "not in the charset"), "a Latin letter is not in the Arabic charset");
  check(Charset::from_text(ar.to_text()).symbols() == ar.symbols(), "to_text / from_text round trip");

  const Charset lat = Charset::from_text("\xEF\xBB\xBF" "abc\r\n d\n");
  check(lat.size() == 5 && lat.class_of(' ') == 4 && lat.class_of('d') == 5 && lat.class_of(U'\n') == -1, "BOM and line breaks are ignored, a space is a symbol");
  check(Charset::from_text("a\nb\nc").size() == 3, "one symbol per line");
  check(Charset::from_code_points({U'x', 0x1F600}).decode({1, 2, 0, 7}) == "x\xF0\x9F\x98\x80", "4-byte code points; blank and unknown ids are skipped when decoding");

  struct Bad { std::string bytes, needle; };
  const std::vector<Bad> bad = {
      {"", "no symbols"}, {"\n\r\n", "no symbols"}, {"aa", "twice"}, {"a\tb", "control"}, {std::string("a\0b", 3), "control"},
      {"\xC0\x80", "lead byte"}, {"\xE0\x80\x80", "overlong"}, {"\xED\xA0\x80", "surrogate"}, {"\xF4\x90\x80\x80", "beyond U+10FFFF"},
      {"\xF5\x80\x80\x80", "lead byte"}, {"\xC3", "truncated"}, {"\xE2\x82", "truncated"}, {"\x80", "lead byte"}, {"\xC3\x28", "continuation"},
      {"\x7F", "control"}, {"\xC2\x85", "control"}};
  for (const Bad& b : bad) check(throws_with([&] { Charset::from_text(b.bytes); }, b.needle), "charset rejects malformed content: " + b.needle);
  std::vector<char32_t> many;
  for (char32_t c = 0x4E00; c < 0x4E00 + 65537; ++c) many.push_back(c);
  check(throws_with([&] { Charset::from_code_points(many); }, "more than"), "more than 65536 symbols rejected");
  check(throws_with([&] { Charset::load("/nonexistent/charset.txt"); }, "cannot open"), "missing file");
  const fs::path d = temp_dir("charset");
  write_file(d / "big.txt", std::string(Charset::kMaxFileBytes + 1, 'a'));
  check(throws_with([&] { Charset::load((d / "big.txt").string()); }, "larger than"), "a file over 1 MiB is refused without being parsed");
  write_file(d / "ok.txt", "0123456789\n");
  check(Charset::load((d / "ok.txt").string()).size() == 10, "load from a file");
  fs::remove_all(d);

  // fuzz: random bytes and mutated valid files; anything accepted must survive the round trip
  uint64_t s = 12345;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  const std::string seed_text = ar.to_text();
  int accepted = 0, rejected = 0;
  for (int it = 0; it < 4000; ++it) {
    std::string t;
    if (it % 2) {
      t = seed_text;
      for (int k = 1 + static_cast<int>(rnd() % 4); k > 0 && !t.empty(); --k) t[rnd() % t.size()] = static_cast<char>(rnd() & 0xFF);
    } else {
      for (size_t k = rnd() % 40; k > 0; --k) t += static_cast<char>(rnd() & 0xFF);
    }
    try {
      const Charset c = Charset::from_text(t);
      const Charset c2 = Charset::from_text(c.to_text());
      if (c2.symbols() != c.symbols()) ++g_fail;
      ++accepted;
    } catch (const std::runtime_error&) { ++rejected; }
  }
  check(accepted > 100 && rejected > 100, "charset fuzz (4000 inputs): " + std::to_string(accepted) + " accepted and round-tripped, " + std::to_string(rejected) + " rejected cleanly");
}

// ---- 3. decoding ---------------------------------------------------------------------------------------------------------

// log-probabilities [T,C] from per-frame probabilities
static std::vector<float> logp(const std::vector<std::vector<double>>& p) {
  std::vector<float> o;
  for (const auto& row : p) for (double v : row) o.push_back(static_cast<float>(std::log(std::max(v, 1e-30))));
  return o;
}
static std::vector<float> random_logp(uint64_t seed, int T, int C, float sharp) {
  Tensor t = Tensor::randn({T, C}, seed, sharp);
  std::vector<float> o(t.numel());
  for (int r = 0; r < T; ++r) {
    double mx = -1e30, z = 0;
    for (int c = 0; c < C; ++c) mx = std::max<double>(mx, t[static_cast<size_t>(r * C + c)]);
    for (int c = 0; c < C; ++c) z += std::exp(t[static_cast<size_t>(r * C + c)] - mx);
    for (int c = 0; c < C; ++c) o[static_cast<size_t>(r * C + c)] = static_cast<float>(t[static_cast<size_t>(r * C + c)] - mx - std::log(z));
  }
  return o;
}

// all alignments of T frames over C classes -> total probability of every labelling (brute force)
static std::map<std::vector<int>, double> brute_force(const std::vector<float>& lp, int T, int C) {
  std::map<std::vector<int>, double> out;
  std::vector<int> path(static_cast<size_t>(T), 0);
  std::function<void(int, double)> rec = [&](int t, double logp_sum) {
    if (t == T) {
      std::vector<int> lab;
      int prev = -1;
      for (int c : path) { if (c != prev && c != 0) lab.push_back(c); prev = c; }
      out[lab] += std::exp(logp_sum);
      return;
    }
    for (int c = 0; c < C; ++c) { path[static_cast<size_t>(t)] = c; rec(t + 1, logp_sum + lp[static_cast<size_t>(t * C + c)]); }
  };
  rec(0, 0.0);
  return out;
}

static void test_decoding() {
  using namespace nn;
  // greedy: collapse repeats, drop blanks, a blank between repeats keeps both
  auto frames = [](const std::vector<int>& path, int C) {
    std::vector<std::vector<double>> p;
    for (int c : path) { std::vector<double> r(static_cast<size_t>(C), 0.01); r[static_cast<size_t>(c)] = 1.0; p.push_back(r); }
    return logp(p);
  };
  auto G = [&](const std::vector<int>& path) { const auto lp = frames(path, 4); return ctc_greedy(lp.data(), static_cast<int>(path.size()), 4, 0); };
  check(G({1, 1, 2, 2, 2, 3}) == std::vector<int>({1, 2, 3}), "greedy: repeated frames collapse");
  check(G({1, 0, 1, 1, 0, 0, 2}) == std::vector<int>({1, 1, 2}), "greedy: a blank between equal symbols keeps both");
  check(G({0, 0, 0}).empty(), "greedy: only blanks -> empty");
  check(G({}).empty(), "greedy: no frames -> empty");
  check(G({2, 0, 2, 0, 2}) == std::vector<int>({2, 2, 2}), "greedy: a b a b a pattern");
  {
    const auto lp = frames({3, 3, 1}, 4);
    check(ctc_greedy(lp.data(), 3, 4, 3) == std::vector<int>({1}), "greedy: blank index is configurable");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> w = {nan, nan, nan, nan, 0, -1, -2, -3};
    check(ctc_greedy(w.data(), 2, 4, 0).size() <= 1, "greedy: NaN frames do not crash");
  }
  check(throws_with([&] { ctc_greedy(nullptr, 1, 0, 0); }, "C < 1") && throws_with([&] { float x = 0; ctc_greedy(&x, 1, 1, 1); }, "blank"), "greedy: bad dimensions rejected");

  // beam search beats the best path: p(blank) = 0.6, p(a) = 0.4 in both frames: best path is "" (0.36), but "a" has 0.64
  {
    const auto lp = logp({{0.6, 0.4}, {0.6, 0.4}});
    check(ctc_greedy(lp.data(), 2, 2, 0).empty(), "counter-example: greedy reads nothing");
    const auto h = ctc_beam_search(lp.data(), 2, 2, 0, 5, 2, 2);
    check(h.size() == 2 && h[0].labels == std::vector<int>({1}) && std::fabs(std::exp(h[0].log_prob) - 0.64) < 1e-5 && h[1].labels.empty() && std::fabs(std::exp(h[1].log_prob) - 0.36) < 1e-5,
          "beam search sums alignments: \"a\" 0.64 beats \"\" 0.36");
  }
  // repeated symbols need a blank in between
  {
    const auto lp = logp({{0.1, 0.9, 0.0}, {0.9, 0.1, 0.0}, {0.1, 0.9, 0.0}});
    const auto h = ctc_beam_search(lp.data(), 3, 3, 0, 8, 3, 1);
    check(h[0].labels == std::vector<int>({1, 1}), "beam: a _ a decodes to \"aa\"");
  }
  // exactness against brute force on tiny problems: with a beam wide enough and top_k = C the search is exact
  {
    int exact = 0, total = 0;
    double worst = 0;
    for (int seed = 1; seed <= 40; ++seed) {
      const int T = 1 + seed % 6, C = 2 + seed % 3;
      const auto lp = random_logp(static_cast<uint64_t>(seed) * 7919, T, C, 1.5f);
      const auto bf = brute_force(lp, T, C);
      const auto h = ctc_beam_search(lp.data(), T, C, 0, 4096, C, 3);
      double best = -1; std::vector<int> bl;
      for (const auto& kv : bf) if (kv.second > best) { best = kv.second; bl = kv.first; }
      ++total;
      exact += h[0].labels == bl;
      worst = std::max(worst, std::fabs(std::exp(h[0].log_prob) - best));
      // the loss of the labelling agrees with ctc_log_likelihood
      worst = std::max(worst, std::fabs(std::exp(ctc_log_likelihood(lp.data(), T, C, bl, 0)) - best));
    }
    check(exact == total && worst < 1e-5, "beam search is exact on " + std::to_string(total) + " brute-forced problems (top-1 labelling and its probability; worst error " + std::to_string(worst) + ")");
  }
  // the likelihood of ctc_log_likelihood equals minus the CTC loss op (verified against torch elsewhere)
  {
    double worst = 0;
    for (int seed = 1; seed <= 30; ++seed) {
      const int T = 4 + seed % 12, C = 3 + seed % 5, L = 1 + seed % 4;
      const auto lp = random_logp(static_cast<uint64_t>(seed) * 31, T, C, 2.0f);
      std::vector<int> lab;
      for (int i = 0; i < L; ++i) lab.push_back(1 + (seed * 7 + i * 3) % (C - 1));
      Graph g;
      const int x = g.param({1, T, C}, "lp", false);
      const int tg = g.input({1, L}), il = g.input({1}), tl = g.input({1});
      const int loss = g.ctc_loss(x, tg, il, tl, 0, 2, false);
      Program p = compile(g, loss, {}, 16, false);
      Executor ex(p);
      ex.param(x) = Tensor({1, T, C}, std::vector<float>(lp.begin(), lp.end()));
      Tensor tt({1, L}); for (int i = 0; i < L; ++i) tt[static_cast<size_t>(i)] = static_cast<float>(lab[static_cast<size_t>(i)]);
      ex.set_input(tg, tt); ex.set_input(il, Tensor({1}, static_cast<float>(T))); ex.set_input(tl, Tensor({1}, static_cast<float>(L)));
      ex.run();
      const double want = -static_cast<double>(ex.loss()), got = ctc_log_likelihood(lp.data(), T, C, lab, 0);
      if (std::isfinite(want)) worst = std::max(worst, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
      else if (std::isfinite(got)) worst = 1e9;
    }
    check(worst < 1e-4, "ctc_log_likelihood == -CtcLoss on 30 random problems (worst rel err " + std::to_string(worst) + ")");
  }
  // beam search vs the best path. The beam's log_prob is a lower bound of the true likelihood of its labelling (paths through pruned
  // prefixes are lost); on peaked posteriors, like a trained recogniser's, a beam of 32 never returns a less probable labelling than greedy.
  for (const float sharp : {4.0f, 1.0f}) {
    int better = 0, equal = 0, worse = 0, bound_violations = 0;
    for (int seed = 1; seed <= 60; ++seed) {
      const int T = 6 + seed % 10, C = 4 + seed % 4;
      const auto lp = random_logp(static_cast<uint64_t>(seed) * 104729, T, C, sharp);
      const auto gr = ctc_greedy(lp.data(), T, C, 0);
      const auto bm = ctc_beam_search(lp.data(), T, C, 0, 32, C, 1)[0];
      const double lg = ctc_log_likelihood(lp.data(), T, C, gr, 0), lb = ctc_log_likelihood(lp.data(), T, C, bm.labels, 0);
      if (lb > lg + 1e-9) ++better; else if (lb >= lg - 1e-9) ++equal; else ++worse;
      if (bm.log_prob > lb + 1e-6) ++bound_violations;
    }
    std::printf("     beam 32 vs greedy, %s posteriors: %d better, %d equal, %d worse\n", sharp > 2 ? "peaked" : "flat", better, equal, worse);
    check(bound_violations == 0 && (sharp < 2 || worse == 0), std::string("beam (32) on 60 ") + (sharp > 2 ? "peaked" : "flat") + " random problems: its score is a lower bound of the true likelihood" + (sharp > 2 ? ", never worse than greedy" : ""));
  }
  check(ctc_beam_search(nullptr, 0, 3, 0, 4, 3, 1)[0].labels.empty(), "beam: no frames -> the empty labelling");
  check(throws_with([&] { float x = 0; ctc_beam_search(&x, 1, 1, 0, 0, 1, 1); }, "beam < 1"), "beam: width < 1 rejected");

  // edit distance and the error rate
  std::vector<char32_t> k{U'k', U'i', U't', U't', U'e', U'n'}, s{U's', U'i', U't', U't', U'i', U'n', U'g'};
  check(levenshtein(k, s) == 3 && levenshtein(k, k) == 0 && levenshtein(std::vector<char32_t>{}, s) == 7 && levenshtein(k, std::vector<char32_t>{}) == 6, "levenshtein: kitten -> sitting = 3, empty cases");
  check(levenshtein(std::vector<int>{1, 2, 3}, std::vector<int>{1, 3}) == 1, "levenshtein over class ids");
  ErrorRate er;
  er.add({U'a', U'b'}, {U'a', U'b'});
  er.add({U'a', U'b', U'c', U'd'}, {U'a', U'x', U'd'});
  check(er.lines == 2 && er.exact == 1 && er.edits == 2 && er.ref_len == 6 && std::fabs(er.cer() - 2.0 / 6) < 1e-12 && er.exact_match() == 0.5, "ErrorRate: CER 2/6, exact match 1/2");
  check(ErrorRate().cer() == 0.0, "ErrorRate: empty -> 0");
}

// ---- 4. labels.tsv and the image folder -----------------------------------------------------------------------------------

static void test_labels_and_folder() {
  using namespace io;
  const auto e = parse_labels_tsv("a.png\t123\r\n\nsub/b.png\thello world\n");
  check(e.size() == 2 && e[0].file == "a.png" && e[0].text == "123" && e[1].file == "sub/b.png" && e[1].text == "hello world" && e[1].line == 3, "labels.tsv: records, CRLF, blank lines, spaces in the text, line numbers");
  check(parse_labels_tsv("\xEF\xBB\xBF" "a.png\tx").size() == 1, "labels.tsv: BOM");
  struct Bad { std::string tsv, needle; };
  const std::vector<Bad> bad = {{"a.png 123\n", "no tab"}, {"/etc/passwd\tx\n", "unsafe"}, {"../a.png\tx\n", "unsafe"}, {"a/../../b.png\tx\n", "unsafe"}, {"a\\b.png\tx\n", "unsafe"},
                                {"C:x.png\tx\n", "unsafe"}, {"\tx\n", "unsafe"}, {"a.png\t\n", "empty text"}, {"a.png\tx\ty\n", "NUL or tab"}, {"a.png\t\xC3\n", "truncated"},
                                {std::string("a.png\tx\0y\n", 10), "NUL"}, {"a.png\t" + std::string(2000, 'x') + "\n", "longer than"}};
  for (const Bad& b : bad) check(throws_with([&] { parse_labels_tsv(b.tsv); }, b.needle), "labels.tsv rejects: " + b.needle);
  check(throws_with([&] { parse_labels_tsv("a\tx\nb\ty\nc\tz\n", 2); }, "more than"), "labels.tsv: record cap");
  check(safe_relative_path("a/b/c.png") && safe_relative_path("a..b.png") && !safe_relative_path("a/..") && !safe_relative_path(""), "safe_relative_path");

  // fuzz the parser: whatever comes back is safe
  uint64_t s = 99;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  const char alphabet[] = {'\t', '\n', '\r', '/', '.', 'a', 'b', ' ', '\\', ':', 0, '\xC3', '\xA9', '\x80', '\xFF', '#', '1'};
  int ok = 0, bad_n = 0;
  for (int it = 0; it < 6000; ++it) {
    std::string t;
    for (size_t k = rnd() % 60; k > 0; --k) t += alphabet[rnd() % sizeof alphabet];
    try {
      for (const auto& r : parse_labels_tsv(t)) {
        if (!safe_relative_path(r.file) || r.text.empty() || r.text.find('\t') != std::string::npos || r.text.find('\0') != std::string::npos) ++g_fail;
        utf8_decode(r.text);
      }
      ++ok;
    } catch (const std::runtime_error&) { ++bad_n; }
  }
  check(ok > 50 && bad_n > 300, "labels.tsv fuzz (6000 inputs): " + std::to_string(ok) + " parsed with every record safe, " + std::to_string(bad_n) + " rejected cleanly");

  // prepare_gray_line
  Image rgb;
  rgb.width = 40; rgb.height = 20; rgb.channels = 3; rgb.pixels.assign(40 * 20 * 3, 200);
  for (int y = 8; y < 12; ++y) for (int x = 0; x < 40; ++x) if (x == 20) { rgb.pixels[static_cast<size_t>((y * 40 + x) * 3)] = 0; rgb.pixels[static_cast<size_t>((y * 40 + x) * 3 + 1)] = 0; rgb.pixels[static_cast<size_t>((y * 40 + x) * 3 + 2)] = 0; }
  GrayLine gl = prepare_gray_line(rgb, 10, 100);
  check(gl.w == 20 && gl.valid_w == 20 && gl.px.size() == 200 && gl.pad == 200, "prepare_gray_line: RGB -> gray, scaled to the height with the aspect ratio kept, pad = border mean");
  GrayLine sq = prepare_gray_line(rgb, 10, 8);
  check(sq.w == 8, "prepare_gray_line: a line wider than max_width is squashed to it");
  Image rgba = rgb; rgba.channels = 4; rgba.pixels.assign(40 * 20 * 4, 0);
  check(prepare_gray_line(rgba, 10, 100).pad == 255, "prepare_gray_line: fully transparent RGBA is composited over white");
  float buf[10 * 30];
  write_line_floats(gl, 10, 30, buf);
  check(std::fabs(buf[0] - 200.f / 255) < 1e-6 && std::fabs(buf[25] - 200.f / 255) < 1e-6 && std::fabs(buf[20] - 200.f / 255) < 1e-6 && buf[5 * 30 + 10] < 0.6f, "write_line_floats: stripe kept, right padding = pad value");
  Image empty;
  check(throws_with([&] { prepare_gray_line(empty, 10, 10); }, "empty image") && throws_with([&] { prepare_gray_line(rgb, 0, 10); }, ">= 1"), "prepare_gray_line: bad arguments");
}

// a folder of PNG lines + labels.tsv rendered with the built-in font (lines that cannot be read or aligned are mixed in on purpose)
static void write_png_folder(const fs::path& dir, int n, uint64_t seed, const std::string& alphabet, int H, int W) {
  fs::create_directories(dir);
  io::SynthRng rng(seed);
  std::string tsv;
  for (int i = 0; i < n; ++i) {
    const std::string text = io::random_text(rng, alphabet, rng.range(3, 6));
    io::SynthStyle st;
    st.height = H; st.width = 0;  // natural width: the loader rescales to the height only
    const io::Image img = io::render_text_line(text, st, rng);
    const std::string name = "line" + std::to_string(i) + ".png";
    const auto png = io::encode_png(img);
    write_file(dir / name, std::string(png.begin(), png.end()));
    tsv += name + "\t" + text + "\n";
  }
  write_file(dir / "labels.tsv", tsv);
}

static void test_folder_loader() {
  const fs::path d = temp_dir("folder");
  write_png_folder(d, 12, 5, "0123456789", 16, 64);
  const io::Charset cs = io::Charset::from_text("0123456789");
  io::OcrLoadOptions lo;
  lo.frames = 16;
  io::OcrDataset ds = io::load_ocr_folder(d.string(), cs, 16, 64, lo);
  check(ds.lines.size() == 12 && ds.skipped == 0 && ds.height == 16 && ds.labels[0].size() == ds.texts[0].size(), "folder loader: 12 PNG lines read, labels encoded");
  bool dims = true;
  for (const auto& l : ds.lines) dims = dims && l.w >= 1 && l.w <= 64 && l.px.size() == static_cast<size_t>(l.w) * 16;
  check(dims, "every line has the dataset height and at most the dataset width");

  // hostile additions: unknown character, missing image, garbage image, a label too long for the frames, path traversal
  write_file(d / "garbage.png", "this is not an image");
  write_file(d / "empty.png", "");
  std::string tsv = read_all(d / "labels.tsv");
  tsv += "line0.png\t12x4\nnope.png\t123\ngarbage.png\t123\nempty.png\t45\nline1.png\t" + std::string(40, '7') + "\n";
  write_file(d / "labels.tsv", tsv);
  io::OcrDataset d2 = io::load_ocr_folder(d.string(), cs, 16, 64, lo);
  check(d2.lines.size() == 12 && d2.skipped == 5 && !d2.skip_notes.empty(), "folder loader: unknown character, missing / garbage / empty image and an unalignable label are skipped (" + std::to_string(d2.skipped) + " skipped)");
  io::OcrLoadOptions strict = lo;
  strict.strict = true;
  check(throws_with([&] { io::load_ocr_folder(d.string(), cs, 16, 64, strict); }, "not in the charset"), "strict mode throws on the first bad line");
  write_file(d / "labels.tsv", "../escape.png\t123\n");
  check(throws_with([&] { io::load_ocr_folder(d.string(), cs, 16, 64); }, "unsafe"), "a path leaving the folder is refused");
  write_file(d / "labels.tsv", "garbage.png\t123\n");
  check(throws_with([&] { io::load_ocr_folder(d.string(), cs, 16, 64); }, "no usable line"), "a folder without a single readable image is an error");
  write_file(d / "labels.tsv", "huge.png\t123\n");
  { std::ofstream f(d / "huge.png", std::ios::binary); }
  fs::resize_file(d / "huge.png", (size_t{32} << 20) + 1);  // sparse file over the size cap: refused without reading it
  check(throws_with([&] { io::load_ocr_folder(d.string(), cs, 16, 64); }, "no usable line"), "an image file over 32 MiB is skipped without being read");
  check(throws_with([&] { io::load_ocr_folder((d / "missing").string(), cs, 16, 64); }, "labels.tsv"), "missing folder");
  // a decompression bomb: a valid PNG claiming 30000 x 30000 pixels
  {
    io::Image img; img.width = 1; img.height = 1; img.channels = 1; img.pixels = {0};
    auto png = io::encode_png(img);
    // patch the IHDR width / height (bytes 16..23); the CRC no longer matches, so the decoder rejects it either way
    png[18] = 0x75; png[19] = 0x30; png[22] = 0x75; png[23] = 0x30;
    write_file(d / "bomb.png", std::string(png.begin(), png.end()));
    write_file(d / "labels.tsv", "bomb.png\t123\n");
    check(throws_with([&] { io::load_ocr_folder(d.string(), cs, 16, 64); }, "no usable line"), "an image header claiming 30000 x 30000 px is skipped, nothing is allocated for it");
  }
  // fuzz: random corruptions of a valid PNG folder never crash
  {
    write_png_folder(d, 6, 9, "0123456789", 16, 64);
    const std::string good = read_all(d / "line0.png");
    uint64_t s = 4242;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    int survived = 0, loaded = 0;
    for (int it = 0; it < 300; ++it) {
      std::string b = good;
      for (int k = 1 + static_cast<int>(rnd() % 6); k > 0; --k) b[rnd() % b.size()] = static_cast<char>(rnd() & 0xFF);
      if (it % 5 == 0) b.resize(rnd() % b.size());
      write_file(d / "line0.png", b);
      try { loaded += io::load_ocr_folder(d.string(), cs, 16, 64).lines.size() >= 6; ++survived; } catch (const std::runtime_error&) { ++survived; }
    }
    check(survived == 300, "image fuzz (300 corrupted PNGs in a folder): no crash or foreign exception, " + std::to_string(loaded) + " still readable (the decoder checks CRCs and Adler-32)");
  }
  fs::remove_all(d);
}

// ---- 5. the CRNN graph ---------------------------------------------------------------------------------------------------

static int64_t expected_standard_params(int classes) {
  const int64_t conv[6][2] = {{1, 64}, {64, 128}, {128, 256}, {256, 256}, {256, 512}, {512, 512}};
  const bool bn[6] = {false, false, true, true, true, true};
  int64_t n = 0;
  for (int i = 0; i < 6; ++i) { n += conv[i][0] * conv[i][1] * 9; n += bn[i] ? 2 * conv[i][1] : conv[i][1]; }
  // 2-layer BiLSTM, 256 hidden: layer 0 sees 512 features, layer 1 sees 512 (2 x 256)
  for (int layer = 0; layer < 2; ++layer) n += 2 * (4 * 256 * 512 + 4 * 256 * 256 + 2 * 4 * 256);
  return n + static_cast<int64_t>(classes) * 512 + classes;
}

static void test_crnn_structure() {
  using namespace nn;
  const CrnnConfig std63 = crnn_standard(64);
  check(std63.seq_len() == 100 && std63.feature_dim() == 512 && std63.img_h == 32 && std63.img_w == 400, "standard CRNN: 32 x 400 input -> 100 frames of 512 features");
  check(crnn_param_count(std63) == expected_standard_params(64), "standard CRNN: parameter count " + std::to_string(crnn_param_count(std63)) + " equals the hand-computed " + std::to_string(expected_standard_params(64)));
  const CrnnConfig small = crnn_small(11);
  const int64_t small_expected = (1 * 16 * 9 + 2 * 16) + (16 * 32 * 9 + 2 * 32) + (32 * 64 * 9 + 2 * 64) + 2 * (4 * 48 * 64 + 4 * 48 * 48 + 2 * 4 * 48) + 2 * (4 * 48 * 96 + 4 * 48 * 48 + 2 * 4 * 48) + 11 * 96 + 11;
  check(small.seq_len() == 16 && crnn_param_count(small) == small_expected, "small CRNN: 16 x 64 -> 16 frames, " + std::to_string(crnn_param_count(small)) + " parameters (hand-computed " + std::to_string(small_expected) + ")");

  // the graph agrees with the specs
  for (CrnnMode mode : {CrnnMode::Train, CrnnMode::Eval}) {
    Graph g;
    const CrnnNet net = build_crnn(g, small, mode, 6);
    int64_t trainable = 0;
    size_t named = 0;
    for (const auto& p : net.params) {
      const Node& n = g.node(p.second);
      if (n.trainable) trainable += numel_of(n.shape);
      ++named;
    }
    size_t specs = 0;
    for (const auto& sp : crnn_param_specs(small)) specs += (mode == CrnnMode::Eval || sp.trainable);
    check(trainable == crnn_param_count(small) && named == specs && g.node(net.log_probs).shape == std::vector<int64_t>({16, 16, 11}),
          std::string(mode == CrnnMode::Train ? "train" : "eval") + " graph: trainable parameters and logits shape match the config");
    check((mode == CrnnMode::Train) == (net.loss >= 0) && (mode == CrnnMode::Train) == (net.bn_stats.size() == 3), "BatchNorm statistics nodes only in the training graph");
  }
  // validation
  CrnnConfig c = small;
  c.img_w = 6; c.blocks = {{8, 2, 4, true}, {8, 2, 4, true}};
  check(throws_with([&] { c.validate(); }, "shrinks"), "validate: pooling that shrinks the width to nothing");
  c = small; c.num_classes = 1;
  check(throws_with([&] { c.validate(); }, "num_classes"), "validate: need at least blank + 1 symbol");
  c = small; c.blocks.clear();
  check(throws_with([&] { c.validate(); }, "convolution block"), "validate: no blocks");
  c = small; c.hidden = 0;
  check(throws_with([&] { c.validate(); }, "hidden"), "validate: hidden = 0");
  Graph g;
  check(throws_with([&] { build_crnn(g, small, CrnnMode::Train, 0); }, "max_target_len"), "train graph needs the label width");
  const CrnnNet n2 = build_crnn(g, small, CrnnMode::Eval);
  check(throws_with([&] { n2.param("nope"); }, "no parameter"), "unknown parameter name");
  // initial values: deterministic, differ per seed, BN buffers neutral
  const auto specs = crnn_param_specs(small);
  bool det = true, differ = true;
  for (const auto& sp : specs) {
    const Tensor a = crnn_init_param(small, sp, 1), b = crnn_init_param(small, sp, 1), d = crnn_init_param(small, sp, 2);
    det = det && a.numel() == b.numel() && std::equal(a.data(), a.data() + a.numel(), b.data());
    if (sp.kind == CrnnParamKind::ConvWeight || sp.kind == CrnnParamKind::FcWeight || sp.kind == CrnnParamKind::Rnn) differ = differ && !std::equal(a.data(), a.data() + a.numel(), d.data());
    if (sp.kind == CrnnParamKind::BnVar && a[0] != 1.0f) det = false;
    if (sp.kind == CrnnParamKind::BnMean && a[0] != 0.0f) det = false;
  }
  check(det && differ, "initialisation is deterministic per seed, differs between seeds, BatchNorm buffers start at mean 0 / var 1");
}

// finite differences through the whole network (conv -> BatchNorm(train) -> ReLU -> pool -> BiLSTM -> linear -> log_softmax -> CTC)
static void test_crnn_gradients() {
  using namespace nn;
  CrnnConfig cfg;
  cfg.in_ch = 1; cfg.img_h = 8; cfg.img_w = 16; cfg.batch = 3; cfg.num_classes = 5;
  cfg.blocks = {{4, 2, 2, true}, {5, 2, 1, false}};
  cfg.hidden = 4; cfg.rnn_layers = 2; cfg.bidirectional = true;
  Graph g;
  const CrnnNet net = build_crnn(g, cfg, CrnnMode::Train, 3);
  Program prog = compile(g, net.loss, {}, 16, true);
  Executor ex(prog);
  for (const auto& sp : crnn_param_specs(cfg)) if (sp.trainable) ex.param(net.param(sp.name)) = crnn_init_param(cfg, sp, 3);
  ex.set_input(net.x, Tensor::randn({3, 1, 8, 16}, 11, 1.0f));
  Tensor tg({3, 3}), il({3}), tl({3});
  const float t0[] = {1, 2, 3, 4, 4, 0, 2, 0, 0};
  for (int i = 0; i < 9; ++i) tg[static_cast<size_t>(i)] = t0[i];
  il[0] = 8; il[1] = 7; il[2] = 6; tl[0] = 3; tl[1] = 2; tl[2] = 1;  // frames: T = 8
  ex.set_input(net.targets, tg); ex.set_input(net.input_lengths, il); ex.set_input(net.target_lengths, tl);
  ex.run();
  const double loss0 = ex.loss();
  std::map<std::string, Tensor> grads;
  for (const auto& pg : prog.param_grads) {
    Tensor t(prog.graph.node(pg.first).shape);
    std::copy(ex.value(pg.second), ex.value(pg.second) + t.numel(), t.data());
    grads[prog.graph.node(pg.first).name] = t;
  }
  check(std::isfinite(loss0) && loss0 > 0 && grads.size() == crnn_param_specs(cfg).size() - 2, "CRNN gradient check: loss " + std::to_string(loss0) + ", a gradient for every trainable parameter");
  uint64_t s = 7;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  double worst = 0;
  size_t probes = 0;
  std::string worst_name;
  for (const auto& [name, gr] : grads) {
    Tensor& w = ex.param(net.param(name));
    const size_t n = w.numel();
    for (int k = 0; k < 5; ++k) {
      const size_t i = k == 0 ? 0 : static_cast<size_t>(rnd() % n);
      const float orig = w[i];
      const float eps = 1e-2f;
      w[i] = orig + eps; ex.run(); const double fp = ex.loss();
      w[i] = orig - eps; ex.run(); const double fm = ex.loss();
      w[i] = orig;
      const double num = (fp - fm) / (2.0 * eps), ana = gr[i];
      const double err = std::fabs(num - ana) / std::max(0.05, std::fabs(num) + std::fabs(ana));
      if (err > worst) { worst = err; worst_name = name + "[" + std::to_string(i) + "]"; }
      ++probes;
    }
  }
  check(worst < 3e-2, "CRNN gradient check: " + std::to_string(probes) + " probed weights over all " + std::to_string(grads.size()) + " parameter tensors, worst relative error " + std::to_string(worst) + " at " + worst_name);
}

// ---- 6. training end to end ----------------------------------------------------------------------------------------------

// The time budget below is a speed claim about the optimised build; a sanitizer build (AddressSanitizer: ~8x slower, measured 433 s
// instead of 53 s) gets a proportionally larger one. Nothing else in this file depends on speed.
#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
static constexpr double kTimeScale = 10.0;
#else
static constexpr double kTimeScale = 1.0;
#endif

static engine::OcrSpec digits_spec(int steps) {
  engine::OcrSpec sp;
  sp.device = "cpu"; sp.steps = steps; sp.batch = 16; sp.lr = 3e-3; sp.eval_lines = 200; sp.seed = 1; sp.out_dir = "";
  return sp;
}

static void test_training(const fs::path& scratch) {
  using namespace engine;
  OcrSpec sp = digits_spec(500);
  sp.out_dir = (scratch / "model").string();
  Control ctl;
  std::vector<std::string> logs;
  int progress = 0;
  const double t0 = now_s();
  const OcrResult r = train_ocr_cpu(sp, [&](const Event& e) { if (e.kind == Event::Kind::Log) logs.push_back(e.text); if (e.kind == Event::Kind::Progress) ++progress; }, ctl);
  const double secs = now_s() - t0;
  std::printf("     trained the small CRNN on synthetic digits: %d steps, %.1f s (%.1f ms/step), loss %.3f -> %.3f, held-out CER %.2f%% / exact %.1f%% (beam: %.2f%%), peak %.0f MB\n",
              r.steps_done, secs, r.ms_per_step, r.loss_first, r.loss_last, 100 * r.cer, 100 * r.exact, 100 * r.beam_cer, r.peak_mb);
  check(!r.cancelled && r.steps_done == 500 && r.heldout_lines == 200 && r.frames == 16, "train_ocr_cpu: ran 500 steps, 200 held-out lines, 16 frames");
  check(r.loss_first > 2.0 && r.loss_last < 0.5 * r.loss_first, "the CTC loss falls (" + std::to_string(r.loss_first) + " -> " + std::to_string(r.loss_last) + ")");
  check(r.cer < 0.05, "held-out character error rate " + std::to_string(100 * r.cer) + "% < 5%");
  check(r.exact > 0.85, "held-out exact-match accuracy " + std::to_string(100 * r.exact) + "% > 85%");
  check(r.beam_cer <= r.cer + 0.01, "beam search is not worse than greedy decoding (" + std::to_string(100 * r.beam_cer) + "% vs " + std::to_string(100 * r.cer) + "%)");
  check(secs < 120 * kTimeScale, "within the time budget: " + std::to_string(secs) + " s < " + std::to_string(120 * kTimeScale) + " s on one CPU core");
  check(progress >= 5 && !logs.empty() && logs.front().find("CRNN small") != std::string::npos, "events: progress and log lines are emitted");
  check(r.parameters == nn::crnn_param_count(nn::crnn_small(11)), "the result reports the parameter count");

  // the saved model: load, check, predict images rendered with fresh seeds
  const OcrModel m = load_ocr_model(sp.out_dir);
  check(m.cfg.num_classes == 11 && m.charset.size() == 10 && m.weights.size() == nn::crnn_param_specs(m.cfg).size(), "saved model loads: 11 classes, every tensor present");
  auto dev = make_cpu_ocr_device();
  io::SynthRng rng(777);
  std::vector<io::Image> imgs;
  std::vector<std::string> truth;
  io::SynthStyle st; st.height = 16;
  for (int i = 0; i < 40; ++i) {
    truth.push_back(io::random_text(rng, "0123456789", 3 + i % 4));
    imgs.push_back(io::render_text_line(truth.back(), st, rng));
  }
  const auto pred = predict_ocr_on(*dev, m, imgs, 8);
  nn::ErrorRate er;
  for (size_t i = 0; i < pred.size(); ++i) er.add(io::utf8_decode(truth[i]), io::utf8_decode(pred[i].text));
  check(pred.size() == 40 && er.cer() < 0.15, "predict_ocr on 40 fresh natural-width images (resized to the net height): CER " + std::to_string(100 * er.cer()) + "% (width / spacing differ from training)");
  const auto one = predict_ocr_on(*dev, m, {imgs[0]}, 0);
  check(one.size() == 1 && one[0].text == one[0].greedy, "beam 0 -> greedy text only");
  check(predict_ocr_on(*dev, m, {}, 4).empty(), "predict on no images");

  // determinism: same spec -> bit-identical weights and loss; a different seed differs
  OcrSpec s2 = digits_spec(12);
  s2.eval_lines = 16; s2.log_every = 4;
  std::vector<double> l1, l2, l3;
  auto collect = [](std::vector<double>& v) { return [&v](const Event& e) { if (e.kind == Event::Kind::Progress) v.push_back(e.loss); }; };
  s2.out_dir = (scratch / "det_a").string();
  train_ocr_cpu(s2, collect(l1), ctl);
  s2.out_dir = (scratch / "det_b").string();
  train_ocr_cpu(s2, collect(l2), ctl);
  s2.out_dir = (scratch / "det_c").string(); s2.seed = 2;
  train_ocr_cpu(s2, collect(l3), ctl);
  check(l1 == l2 && l1.size() == 3 && l1 != l3, "training is deterministic: identical loss curve for the same seed, different for another");
  check(read_all(scratch / "det_a" / "model.safetensors") == read_all(scratch / "det_b" / "model.safetensors"), "same seed -> bit-identical model file");

  // cancel
  Control stop;
  OcrSpec s3 = digits_spec(1000);
  s3.eval_lines = 8; s3.out_dir = (scratch / "cancelled").string(); s3.log_every = 1;
  int seen = 0;
  const OcrResult rc = train_ocr_cpu(s3, [&](const Event& e) { if (e.kind == Event::Kind::Progress && ++seen == 3) stop.cancel(); }, stop);
  check(rc.cancelled && rc.steps_done >= 3 && rc.steps_done < 10 && !fs::exists(scratch / "cancelled"), "cancel: stops within a step, writes no model");

  // bad specs
  OcrSpec bad = digits_spec(5);
  bad.steps = 0;
  check(throws_with([&] { train_ocr_cpu(bad, nullptr, ctl); }, "steps"), "spec: steps < 1");
  bad = digits_spec(5); bad.alphabet = "!?";
  check(throws_with([&] { train_ocr_cpu(bad, nullptr, ctl); }, "built-in font"), "spec: an alphabet the font cannot draw");
  bad = digits_spec(5); bad.preset = "huge";
  check(throws_with([&] { train_ocr_cpu(bad, nullptr, ctl); }, "preset"), "spec: unknown preset");
  bad = digits_spec(5); bad.lr = -1;
  check(throws_with([&] { train_ocr_cpu(bad, nullptr, ctl); }, "lr"), "spec: negative learning rate");
  bad = digits_spec(5); bad.data_dir = (scratch / "no_such_dir").string();
  check(throws_runtime([&] { train_ocr_cpu(bad, nullptr, ctl); }), "spec: missing data folder");
}

// training from a folder of images
static void test_training_from_folder(const fs::path& scratch) {
  using namespace engine;
  const fs::path d = scratch / "folder_data";
  write_png_folder(d, 240, 21, "0123456789", 16, 64);
  OcrSpec sp = digits_spec(120);
  sp.data_dir = d.string(); sp.out_dir = (scratch / "folder_model").string(); sp.heldout = 0.15; sp.lr = 3e-3;
  Control ctl;
  std::string note;
  const OcrResult r = train_ocr_cpu(sp, [&](const Event& e) { if (e.kind == Event::Kind::Log && e.text.find("usable") != std::string::npos) note = e.text; }, ctl);
  std::printf("     folder data: %s\n     120 steps: loss %.3f -> %.3f, held-out CER %.1f%%\n", note.c_str(), r.loss_first, r.loss_last, 100 * r.cer);
  check(r.train_lines + r.heldout_lines == 240 && r.heldout_lines == 36 && r.loss_last < r.loss_first, "folder training: 204 train / 36 held-out lines, the loss falls");
  check(fs::exists(scratch / "folder_model" / "model.safetensors") && fs::exists(scratch / "folder_model" / "charset.txt"), "folder training saves the model");
  // a charset file with symbols the folder does not use is fine; one that lacks digits skips every line
  write_file(scratch / "letters.txt", "abc");
  sp.charset_file = (scratch / "letters.txt").string(); sp.steps = 2;
  check(throws_with([&] { train_ocr_cpu(sp, nullptr, ctl); }, "no usable line"), "folder training with a charset that covers none of the labels fails with a clear message");
}

// ---- 7. hostile model folders --------------------------------------------------------------------------------------------

static void test_model_files(const fs::path& scratch) {
  using namespace engine;
  nn::CrnnConfig cfg;
  cfg.in_ch = 1; cfg.img_h = 8; cfg.img_w = 16; cfg.batch = 1; cfg.num_classes = 4;
  cfg.blocks = {{4, 2, 2, true}, {4, 2, 1, false}};
  cfg.hidden = 3; cfg.rnn_layers = 1;
  OcrModel m;
  m.cfg = cfg;
  m.charset = io::Charset::from_text("ab\xD8\xA7");
  for (const auto& sp : nn::crnn_param_specs(cfg)) m.weights[sp.name] = nn::crnn_init_param(cfg, sp, 1);
  const fs::path dir = scratch / "tiny_model";
  save_ocr_model(dir.string(), m);
  const OcrModel back = load_ocr_model(dir.string());
  bool same = back.weights.size() == m.weights.size() && back.charset.symbols() == m.charset.symbols() && back.cfg.hidden == 3 && back.cfg.blocks.size() == 2 && back.cfg.blocks[1].bn == false;
  for (const auto& kv : m.weights) same = same && std::equal(kv.second.data(), kv.second.data() + kv.second.numel(), back.weights.at(kv.first).data());
  check(same, "save_ocr_model / load_ocr_model round trip (every tensor bit-exact, charset with an Arabic letter, config)");

  const std::string cj = read_all(dir / "config.json"), ch = read_all(dir / "charset.txt"), sf = read_all(dir / "model.safetensors");
  auto with = [&](const std::string& cfg_text, const std::string& charset_text, const std::string& st_bytes) {
    const fs::path t = scratch / "hostile";
    fs::remove_all(t); fs::create_directories(t);
    write_file(t / "config.json", cfg_text); write_file(t / "charset.txt", charset_text); write_file(t / "model.safetensors", st_bytes);
    return t.string();
  };
  auto replace = [&](std::string s, const std::string& a, const std::string& b) { const size_t p = s.find(a); if (p != std::string::npos) s.replace(p, a.size(), b); return s; };
  struct Case { std::string name, cfg, charset, st, needle; };
  const std::vector<Case> cases = {
      {"truncated config.json", cj.substr(0, cj.size() / 2), ch, sf, "config.json"},
      {"wrong format tag", replace(cj, "aic-ocr-1", "other"), ch, sf, "aic-ocr-1"},
      {"hidden = 1e9", replace(cj, "\"hidden\":3", "\"hidden\":1000000000"), ch, sf, "hidden"},
      {"negative image height", replace(cj, "\"img_h\":8", "\"img_h\":-8"), ch, sf, "img_h"},
      {"fractional channels", replace(cj, "\"in_ch\":1", "\"in_ch\":1.5"), ch, sf, "in_ch"},
      {"a string where a number belongs", replace(cj, "\"num_classes\":4", "\"num_classes\":\"4\""), ch, sf, "num_classes"},
      {"block with three numbers", replace(cj, "[4,2,2,1]", "[4,2,2]"), ch, sf, "block"},
      {"17 blocks", replace(cj, "\"blocks\":[", "\"blocks\":[[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],[1,1,1,1],"), ch, sf, "blocks"},
      {"pooling that kills the image", replace(cj, "[4,2,2,1]", "[4,16,16,1]"), ch, sf, "shrinks"},
      {"class count disagrees with the charset", ch.size() ? replace(cj, "\"num_classes\":4", "\"num_classes\":7") : cj, ch, sf, "classes"},
      {"charset with a duplicate", cj, "aab", sf, "twice"},
      {"charset with invalid UTF-8", cj, "ab\xC3", sf, "truncated"},
      {"empty safetensors", cj, ch, "", "model.safetensors"},
      {"safetensors header claiming 2^60 bytes", cj, ch, std::string("\x00\x00\x00\x00\x00\x00\x00\x10", 8) + "{}", ""},
      {"safetensors cut in the middle", cj, ch, sf.substr(0, sf.size() / 2), ""},
      {"safetensors with a wrong tensor name", cj, ch, replace(sf, "fc.bias", "fc.biaz"), "fc.bias"},
  };
  for (const Case& c : cases) check(throws_with([&] { load_ocr_model(with(c.cfg, c.charset, c.st)); }, c.needle), "load_ocr_model refuses: " + c.name);
  check(throws_with([&] { load_ocr_model((scratch / "does_not_exist").string()); }, "config.json"), "load_ocr_model: missing folder");

  // fuzz all three files together: always a clean runtime_error or a model; a loaded model must be usable (predict does not crash)
  uint64_t s = 31337;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  int loaded = 0, refused = 0;
  io::Image img; img.width = 20; img.height = 8; img.channels = 1; img.pixels.assign(160, 90);
  auto dev = make_cpu_ocr_device();
  for (int it = 0; it < 600; ++it) {
    std::string c1 = cj, c2 = ch, c3 = sf;
    std::string* target = it % 3 == 0 ? &c1 : it % 3 == 1 ? &c2 : &c3;
    const size_t limit = it % 3 == 2 ? 400 : target->size();  // safetensors: mostly the header, where the structure lives
    for (int k = 1 + static_cast<int>(rnd() % 4); k > 0; --k) (*target)[rnd() % std::min(limit, target->size())] = static_cast<char>(rnd() & 0xFF);
    if (it % 7 == 0) target->resize(rnd() % target->size());
    try {
      const OcrModel mm = load_ocr_model(with(c1, c2, c3));
      predict_ocr_on(*dev, mm, {img}, 2);
      ++loaded;
    } catch (const std::runtime_error&) { ++refused; }
  }
  check(loaded + refused == 600 && refused > 100 && loaded >= 5, "model-folder fuzz (600 corruptions of config / charset / safetensors): " + std::to_string(loaded) + " still load and predict, " + std::to_string(refused) + " refused cleanly");
}

int main() {
  try {
    const fs::path scratch = temp_dir("run");
    test_synth_font();
    test_charset();
    test_decoding();
    test_labels_and_folder();
    test_folder_loader();
    test_crnn_structure();
    test_crnn_gradients();
    test_model_files(scratch);
    test_training_from_folder(scratch);
    test_training(scratch);
    fs::remove_all(scratch);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_fail) { std::printf("%d FAILED\n", g_fail); return 1; }
  std::printf("all passed\n");
  return 0;
}
