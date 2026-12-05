// Audio classifiers on the engine, CPU reference backend (engine/audio_train, audio_data, audio_synth, audio_cli):
//  1. data parsing: TSV / trials / model JSON, with malformed and fuzzed input (always a std::runtime_error, never a crash)
//  2. metrics against scikit-learn / SciPy (average precision, mAP, EER by interpolating the ROC, minDCF)
//  3. SpecAugment (seeded, structure of the masks), mixup coefficients, stratified split
//  4. SoftCE loss == hard cross entropy for one-hot targets, and linear in the targets
//  5. synthetic data: deterministic WAVs, and the whole training pipeline learns them: MatchboxNet (accuracy), PANNs CNN6 /
//     MobileNetV1 (multi-label mAP), ECAPA-TDNN speaker classifier (closed-set accuracy, EER on trials of UNSEEN speakers,
//     better than the same network untrained), bit-identical weights for a seed (also across thread counts)
//  6. inference API: predict / embed / verify_trials, odd inputs (stereo 44.1 kHz, 8-bit, float, too short, too long, silence,
//     corrupt files), cancellation, error messages
//  7. the command line (audio_cli) end to end with --device cpu
// Reference metric values are committed under tests/data/audionets/metrics.json (scripts/make_audio_metrics_fixture.py).
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>

#include "engine/audio_cli.h"
#include "engine/audio_rng.h"
#include "engine/audio_synth.h"
#include "engine/audio_train.h"
#include "io/audio.h"
#include "io/json.h"
#include "runtime/executor.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_fail;
}
static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}
// "" when f did not throw; "<other>" for an exception that is not a std::runtime_error (a bug: bad input must be a runtime_error)
template <class F>
static std::string error_of(F&& f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); } catch (...) { return "<other exception>"; }
  return "";
}
static bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

static fs::path g_tmp;
static fs::path tmp(const std::string& name) { return g_tmp / name; }

static std::string read_bytes(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static void write_text(const std::string& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

// ---- 1. parsing -------------------------------------------------------------------------------------------------------------------

static void test_tsv() {
  const std::string text = "a.wav\tdog\r\nsub/b.wav\tcat\n\n# comment\n/abs/c.wav\tdog  \nspace name.wav\tbird\n";
  const AudioDataset ds = parse_audio_tsv(text, "base", false);
  check(ds.items.size() == 4 && ds.classes == std::vector<std::string>({"bird", "cat", "dog"}), "TSV: 4 examples, sorted classes, comments / blank lines / CRLF skipped");
  check(ds.items[0].path == "base/a.wav" && ds.items[2].path == "/abs/c.wav" && ds.items[3].path == "base/space name.wav", "TSV: relative paths join the TSV folder, absolute stay, spaces kept");
  check(ds.items[0].labels == std::vector<int>({2}) && ds.items[1].labels == std::vector<int>({1}), "TSV: label ids follow the sorted class list");
  const AudioDataset bom = parse_audio_tsv("\xEF\xBB\xBF" "a.wav\tx\nb.wav\ty\n", "", false);
  check(bom.items.size() == 2 && bom.items[0].path == "a.wav", "TSV: UTF-8 byte order mark ignored");
  const AudioDataset ml = parse_audio_tsv("a.wav\tdog, cat,,dog\nb.wav\tbird\n", "", true);
  check(ml.items[0].labels.size() == 2 && ml.classes.size() == 3, "multi-label TSV: comma lists, duplicates and empty entries dropped");
  const AudioDataset fx = parse_audio_tsv("a.wav\tcat\n", "", false, {"dog", "cat"});
  check(fx.classes == std::vector<std::string>({"dog", "cat"}) && fx.items[0].labels[0] == 1, "TSV: fixed class list keeps its order");

  struct Bad { const char* text; const char* needle; bool multi; };
  const Bad bad[] = {
      {"a.wav dog\n", "line 1", false},          {"a.wav\tdog\nb.wav\n", "line 2", false}, {"\tdog\n", "line 1", false},
      {"a.wav\t\n", "line 1", false},            {"", "no examples", false},               {"# only a comment\n\n", "no examples", false},
      {"a.wav\t, ,\n", "no label", true},
  };
  for (const Bad& b : bad) {
    const std::string e = error_of([&] { parse_audio_tsv(b.text, "", b.multi); });
    check(contains(e, b.needle), fmt("TSV error for %zu bytes names \"%s\": \"%s\"", std::strlen(b.text), b.needle, e.c_str()));
  }
  check(contains(error_of([&] { parse_audio_tsv("a.wav\tcow\n", "", false, {"dog"}); }), "cow"), "TSV: a label outside the fixed class list is named in the error");
  check(contains(error_of([&] { parse_audio_tsv("a.wav\t" + std::string(300, 'x') + "\n", "", false); }), "overlong"), "TSV: overlong label rejected");
  check(contains(error_of([&] { load_audio_tsv((g_tmp / "does_not_exist.tsv").string(), false); }), "does_not_exist"), "TSV: missing file named in the error");

  // fuzz: random byte edits of a valid file never crash and only ever throw std::runtime_error
  audio::Rng rng(99);
  const std::string base = "a.wav\tdog\nsub/b.wav\tcat,bird\n# c\nc.wav\tdog\n";
  int parsed = 0, rejected = 0, other = 0;
  for (int it = 0; it < 4000; ++it) {
    std::string s = base;
    const int edits = 1 + static_cast<int>(rng.below(6));
    for (int e = 0; e < edits; ++e) {
      const size_t at = rng.below(static_cast<uint32_t>(s.size() + 1));
      switch (rng.below(4)) {
        case 0: s.insert(s.begin() + static_cast<std::ptrdiff_t>(at), static_cast<char>(rng.below(256))); break;
        case 1: if (at < s.size()) s.erase(at, 1); break;
        case 2: if (at < s.size()) s[at] = "\t\n\r, #\xEF"[rng.below(7)]; break;
        default: s.resize(at); break;
      }
    }
    const bool multi = it % 2 == 0;
    const std::string e = error_of([&] { parse_audio_tsv(s, "dir", multi); });
    if (e.empty()) ++parsed; else if (e == "<other exception>") ++other; else ++rejected;
  }
  check(other == 0 && parsed > 100 && rejected > 100, fmt("TSV fuzz: 4000 mutations, %d parsed, %d rejected with runtime_error, %d other exceptions", parsed, rejected, other));
}

static void test_trials_and_spec() {
  const auto t = parse_trials("# c\n1 a.wav b.wav\n0\tc.wav\td.wav\ntarget e.wav f.wav\nNONTARGET\tg.wav\th.wav\n", "dir");
  check(t.size() == 4 && t[0].target == 1 && t[1].target == 0 && t[2].target == 1 && t[3].target == 0, "trials: 1/0/target/nontarget, tabs or spaces");
  check(t[0].enrol == "dir/a.wav" && t[1].test == "dir/d.wav", "trials: paths relative to the trial list's folder");
  for (const char* bad : {"1 a.wav\n", "2 a.wav b.wav\n", "1 a b c\n", "maybe a.wav b.wav\n"})
    check(!error_of([&] { parse_trials(bad, ""); }).empty() && error_of([&] { parse_trials(bad, ""); }) != "<other exception>", fmt("trials: \"%.12s...\" rejected", bad));
  check(contains(error_of([&] { parse_trials("# nothing\n", ""); }), "no trials"), "trials: a list without any trial is an error");
  audio::Rng rng(5);
  int other = 0;
  for (int it = 0; it < 3000; ++it) {
    std::string s = "1 a.wav b.wav\n0\tc.wav\td.wav\n";
    for (int e = 0, n = 1 + static_cast<int>(rng.below(5)); e < n; ++e) {
      const size_t at = rng.below(static_cast<uint32_t>(s.size()));
      if (rng.below(2)) s[at] = static_cast<char>(rng.below(256)); else s.erase(at, 1 + rng.below(3));
    }
    if (error_of([&] { parse_trials(s, ""); }) == "<other exception>") ++other;
  }
  check(other == 0, "trials fuzz: 3000 mutations, only runtime_error");

  // model description
  AudioModelSpec m;
  m.arch = "ecapa"; m.width = 32; m.embedding = 24; m.cosine_head = true; m.classes = 3;
  m.labels = {"a \"quoted\"", "b\\c", "caf\xC3\xA9"};
  const AudioModelSpec r = AudioModelSpec::from_json(m.to_json());
  check(r.arch == "ecapa" && r.width == 32 && r.embedding == 24 && r.cosine_head && r.labels == m.labels && r.classes == 3, "model JSON: round trip keeps spec and awkward labels");
  const char* bad_json[] = {"", "[]", "{", "{\"arch\":\"gpt\"}", "{\"arch\":5}", "{\"width\":-3}", "{\"width\":1e99}", "{\"classes\":2,\"labels\":[\"a\"]}",
                            "{\"labels\":[1,2]}", "{\"pad\":\"mirror\"}", "{\"features\":\"mfcc13\"}", "{\"seconds\":\"1\"}", "{\"seconds\":1e12}"};
  int rejected = 0;
  for (const char* j : bad_json) rejected += !error_of([&] { AudioModelSpec::from_json(j); }).empty() && error_of([&] { AudioModelSpec::from_json(j); }) != "<other exception>";
  check(rejected == static_cast<int>(sizeof bad_json / sizeof *bad_json), fmt("model JSON: %d of %zu malformed descriptions rejected with runtime_error", rejected, sizeof bad_json / sizeof *bad_json));
  const std::string good = m.to_json();
  int o2 = 0, ok2 = 0;
  for (int it = 0; it < 3000; ++it) {
    std::string s = good;
    for (int e = 0, n = 1 + static_cast<int>(rng.below(4)); e < n; ++e) {
      const size_t at = rng.below(static_cast<uint32_t>(s.size()));
      if (rng.below(3) == 0) s.erase(at, 1); else s[at] = static_cast<char>(32 + rng.below(95));
    }
    const std::string e = error_of([&] { AudioModelSpec::from_json(s); });
    if (e == "<other exception>") ++o2; else if (e.empty()) ++ok2;
  }
  check(o2 == 0, fmt("model JSON fuzz: 3000 mutations (%d still valid), only runtime_error", ok2));

  // feature presets: the shapes of the published front ends
  AudioModelSpec mb; mb.arch = "matchboxnet";
  const AudioFeatureSpec f1 = audio_feature_spec(mb);
  check(f1.name == "kws40" && f1.rows == 40 && f1.frames == 51 && f1.sample_rate == 16000 && !f1.transpose, "features: MatchboxNet default = kws40, 40 x 51 for 1 s");
  AudioModelSpec ec; ec.arch = "ecapa";
  const AudioFeatureSpec f2 = audio_feature_spec(ec);
  check(f2.name == "fbank80" && f2.rows == 80 && f2.frames == 301 && f2.wrap_pad, "features: ECAPA default = fbank80, 80 x 301 for 3 s, wrap padding");
  AudioModelSpec cn; cn.arch = "cnn6";
  const AudioFeatureSpec f3 = audio_feature_spec(cn);
  check(f3.name == "panns64" && f3.rows == 64 && f3.frames == 1001 && f3.sample_rate == 32000 && f3.transpose, "features: PANNs default = panns64, 1001 x 64 for 10 s at 32 kHz");
  AudioModelSpec bad = mb; bad.seconds = 0.001;
  check(contains(error_of([&] { audio_feature_spec(bad); }), "too short"), "features: a clip too short for one hop is an error");
}

// ---- 2. metrics -------------------------------------------------------------------------------------------------------------------

static void test_metrics() {
  const io::Json j = io::parse_json(io::read_file("tests/data/audionets/metrics.json"));
  auto floats = [](const io::Json& a) { std::vector<float> v; for (const io::Json& e : a.a) v.push_back(static_cast<float>(e.n)); return v; };
  auto bytes = [](const io::Json& a) { std::vector<uint8_t> v; for (const io::Json& e : a.a) v.push_back(static_cast<uint8_t>(e.n)); return v; };
  double worst_ap = 0, worst_map = 0, worst_eer = 0, worst_dcf = 0;
  for (const io::Json& c : j.get("ap")->a) worst_ap = std::max(worst_ap, std::fabs(average_precision(floats(*c.get("scores")), bytes(*c.get("truth"))) - c.num("ap", -1)));
  for (const io::Json& c : j.get("map")->a)
    worst_map = std::max(worst_map, std::fabs(mean_average_precision(floats(*c.get("scores")), bytes(*c.get("truth")), static_cast<size_t>(c.num("n", 0)), static_cast<size_t>(c.num("classes", 0))) - c.num("map", -1)));
  for (const io::Json& c : j.get("eer")->a) {
    const EqualErrorRate e = equal_error_rate(floats(*c.get("scores")), bytes(*c.get("target")));
    worst_eer = std::max(worst_eer, std::fabs(e.eer - c.num("eer", -1)));
    worst_dcf = std::max(worst_dcf, std::fabs(e.min_dcf - c.num("min_dcf", -1)));
  }
  check(worst_ap < 1e-9, fmt("average precision == sklearn on %zu cases (max diff %.2e; includes the documented 0.8333 example, ties)", j.get("ap")->a.size(), worst_ap));
  check(worst_map < 1e-9, fmt("mean average precision == mean of sklearn per-class AP on %zu multi-label cases (max diff %.2e)", j.get("map")->a.size(), worst_map));
  check(worst_eer < 1e-9, fmt("EER == brentq(interp1d(roc_curve)) on %zu cases incl. ties / perfect / reversed / all-equal (max diff %.2e)", j.get("eer")->a.size(), worst_eer));
  check(worst_dcf < 1e-9, fmt("minDCF(p_target 0.01) == reference on the same cases (max diff %.2e)", worst_dcf));

  check(average_precision({0.5f, 0.2f}, {0, 0}) == 0.0, "AP without a positive is 0");
  check(mean_average_precision({0.9f, 0.1f, 0.2f, 0.8f}, {1, 0, 0, 0}, 2, 2) == 1.0, "mAP skips classes without positives");
  check(contains(error_of([&] { equal_error_rate({0.1f, 0.2f}, {1, 1}); }), "non-target"), "EER needs targets and non-targets");
  check(contains(error_of([&] { equal_error_rate({0.1f}, {1, 0}); }), "length"), "EER: length mismatch is an error");
  check(std::fabs(cosine_similarity({1, 0}, {0, 1})) < 1e-12 && std::fabs(cosine_similarity({1, 2, 3}, {2, 4, 6}) - 1) < 1e-12 && cosine_similarity({0, 0}, {1, 1}) == 0.0, "cosine similarity: orthogonal 0, parallel 1, zero vector 0");
}

// ---- 3. augmentation, mixup, split ------------------------------------------------------------------------------------------------

static io::AudioFeatures random_features(int rows, int frames, uint64_t seed) {
  io::AudioFeatures f;
  f.rows = rows; f.frames = frames;
  audio::Rng r(seed);
  for (int i = 0; i < rows * frames; ++i) f.data.push_back(static_cast<float>(r.normal()));
  return f;
}

static void test_augmentation() {
  const SpecAugment cfg{2, 2, 0.2, 0.2};
  const io::AudioFeatures base = random_features(8, 20, 1);
  io::AudioFeatures a = base, b = base;
  const size_t na = spec_augment(a, cfg, 42), nb = spec_augment(b, cfg, 42);
  check(na == nb && a.data == b.data && na > 0, fmt("SpecAugment: same (features, seed) -> identical masks (%zu cells masked)", na));
  std::set<std::vector<float>> distinct;
  size_t masked_total = 0;
  bool structure_ok = true, outside_ok = true;
  for (uint64_t s = 0; s < 60; ++s) {
    io::AudioFeatures f = base;
    const size_t n = spec_augment(f, cfg, s);
    distinct.insert(f.data);
    masked_total += n;
    double mean = 0;
    for (float v : base.data) mean += v;
    mean /= static_cast<double>(base.data.size());
    size_t changed = 0;
    std::vector<int> full_rows, full_cols;
    for (int r = 0; r < f.rows; ++r) { bool all = true; for (int t = 0; t < f.frames; ++t) all = all && f.at(r, t) == static_cast<float>(mean); if (all) full_rows.push_back(r); }
    for (int t = 0; t < f.frames; ++t) { bool all = true; for (int r = 0; r < f.rows; ++r) all = all && f.at(r, t) == static_cast<float>(mean); if (all) full_cols.push_back(t); }
    for (int r = 0; r < f.rows; ++r)
      for (int t = 0; t < f.frames; ++t) {
        const bool differs = f.at(r, t) != base.at(r, t);
        changed += differs;
        const bool in_mask = std::count(full_rows.begin(), full_rows.end(), r) || std::count(full_cols.begin(), full_cols.end(), t);
        if (differs && !in_mask) structure_ok = false;                                 // every changed cell lies in a masked row or column
        if (!differs && in_mask && f.at(r, t) != static_cast<float>(mean)) outside_ok = false;
        if (!differs && !in_mask && f.at(r, t) != base.at(r, t)) outside_ok = false;
      }
    if (changed != n || full_cols.size() > 10 || full_rows.size() > 8) structure_ok = false;
  }
  check(structure_ok && outside_ok, "SpecAugment: masks are whole time columns / mel rows filled with the clip mean, the rest is untouched, the returned count is exact");
  check(distinct.size() >= 50, fmt("SpecAugment: 60 seeds give %zu different masks", distinct.size()));
  io::AudioFeatures z = base;
  check(spec_augment(z, SpecAugment{0, 0, 0.2, 0.2}, 7) == 0 && z.data == base.data, "SpecAugment: zero masks leave the features alone");
  io::AudioFeatures empty;
  check(spec_augment(empty, cfg, 1) == 0, "SpecAugment: empty features are a no-op");

  double sum = 0, sq = 0;
  bool in_range = true, det = true;
  const int N = 4000;
  for (int i = 0; i < N; ++i) { const double l = mixup_lambda(1.0, static_cast<uint64_t>(i)); sum += l; sq += l * l; in_range = in_range && l >= 0 && l <= 1; det = det && l == mixup_lambda(1.0, static_cast<uint64_t>(i)); }
  const double mean = sum / N, var = sq / N - mean * mean;
  check(in_range && det && std::fabs(mean - 0.5) < 0.02 && std::fabs(var - 1.0 / 12) < 0.01, fmt("mixup alpha 1: Beta(1,1) = uniform: mean %.3f (0.5), variance %.4f (0.0833), deterministic per seed", mean, var));
  int extreme = 0;
  double s2 = 0, q2 = 0;
  for (int i = 0; i < N; ++i) { const double l = mixup_lambda(0.2, static_cast<uint64_t>(i)); extreme += l < 0.1 || l > 0.9; }
  for (int i = 0; i < N; ++i) { const double l = mixup_lambda(50.0, static_cast<uint64_t>(i)); s2 += l; q2 += l * l; }
  const double m2 = s2 / N, v2 = q2 / N - m2 * m2;
  check(extreme > N / 2 && std::fabs(v2 - 1.0 / (4 * 101)) < 0.0006 && mixup_lambda(0, 1) == 1.0 && mixup_lambda(-1, 1) == 1.0,
        fmt("mixup: alpha 0.2 is U-shaped (%d of %d outside [0.1, 0.9]), alpha 50 concentrates (variance %.5f vs 0.00248), alpha <= 0 gives 1", extreme, N, v2));

  AudioDataset d;
  d.classes = {"a", "b", "c"};
  for (int i = 0; i < 30; ++i) d.items.push_back({"f" + std::to_string(i), {i % 3}});
  d.items.push_back({"lonely", {2}});
  std::vector<size_t> tr, va, tr2, va2;
  split_dataset(d, 0.2, 7, tr, va);
  split_dataset(d, 0.2, 7, tr2, va2);
  std::map<int, int> per_val, per_train;
  for (size_t i : va) ++per_val[d.items[i].labels[0]];
  for (size_t i : tr) ++per_train[d.items[i].labels[0]];
  check(tr == tr2 && va == va2 && tr.size() + va.size() == 31 && per_val[0] == 2 && per_val[1] == 2 && per_val[2] >= 2 && per_train[0] >= 8 && per_train[2] >= 8,
        fmt("split: deterministic, partition of all 31 clips, stratified (held-out per class %d/%d/%d)", per_val[0], per_val[1], per_val[2]));
  std::vector<size_t> tr3, va3;
  split_dataset(d, 0.2, 8, tr3, va3);
  check(va3 != va, "split: another seed picks other clips");
  AudioDataset one;
  one.classes = {"a", "b"};
  one.items = {{"x", {0}}, {"y", {1}}};
  split_dataset(one, 0.5, 1, tr, va);
  check(tr.size() == 2 && va.empty(), "split: classes with a single example stay in training");
}

// ---- 4. SoftCE ------------------------------------------------------------------------------------------------------------------------

struct Pass { double loss = 0; std::map<std::string, Tensor> grads; };

static Pass run_loss(const AudioModelSpec& spec, nn::AudioLoss kind, const nn::AudioWeights& w, const Tensor& x, const Tensor& labels, int B) {
  nn::AudioNet net = build_audio_net(spec, B, true, kind);
  Executor ex(compile(net.g, net.loss, net.keep(), 16, true));
  for (const auto& [name, id] : net.params) ex.param(id) = w.at(name);
  ex.set_input(net.x, x);
  ex.set_input(net.labels, labels);
  ex.run();
  Pass p;
  p.loss = ex.loss();
  std::map<int, std::string> name_of;
  for (const auto& kv : net.params) name_of[kv.second] = kv.first;
  for (const auto& pg : ex.program().param_grads) {
    Tensor t(ex.program().graph.node(pg.second).shape);
    std::copy(ex.value(pg.second), ex.value(pg.second) + t.numel(), t.data());
    p.grads[name_of.at(pg.first)] = t;
  }
  return p;
}

static void test_softce() {
  AudioModelSpec spec;
  spec.arch = "matchboxnet"; spec.width = 8; spec.blocks = 1; spec.classes = 4; spec.seconds = 0.5;
  const AudioFeatureSpec fs = audio_feature_spec(spec);
  const int B = 4, K = 4;
  nn::AudioNet probe = build_audio_net(spec, B, true, nn::AudioLoss::SoftmaxCE);
  nn::AudioWeights w = nn::init_weights(probe, 3);
  Tensor x({B, fs.rows, fs.frames});
  audio::Rng r(11);
  for (size_t i = 0; i < x.numel(); ++i) x[i] = static_cast<float>(r.normal());
  Tensor ids({B}), onehot({B, K}), mix({B, K}), onehot2({B, K});
  const int cls[B] = {0, 1, 3, 2}, cls2[B] = {2, 1, 0, 3};
  for (int b = 0; b < B; ++b) { ids[static_cast<size_t>(b)] = static_cast<float>(cls[b]); onehot[static_cast<size_t>(b * K + cls[b])] = 1; onehot2[static_cast<size_t>(b * K + cls2[b])] = 1; }
  const float lam = 0.7f;
  for (size_t i = 0; i < mix.numel(); ++i) mix[i] = lam * onehot[i] + (1 - lam) * onehot2[i];
  const Pass hard = run_loss(spec, nn::AudioLoss::SoftmaxCE, w, x, ids, B);
  const Pass soft = run_loss(spec, nn::AudioLoss::SoftCE, w, x, onehot, B);
  Tensor ids2({B});
  for (int b = 0; b < B; ++b) ids2[static_cast<size_t>(b)] = static_cast<float>(cls2[b]);
  const Pass hard2 = run_loss(spec, nn::AudioLoss::SoftmaxCE, w, x, ids2, B);
  const Pass mixed = run_loss(spec, nn::AudioLoss::SoftCE, w, x, mix, B);
  double worst_eq = 0, worst_lin = 0, scale = 0;
  for (const auto& kv : hard.grads) for (size_t i = 0; i < kv.second.numel(); ++i) scale = std::max(scale, static_cast<double>(std::fabs(kv.second[i])));
  for (const auto& kv : hard.grads) {
    const Tensor& a = kv.second;
    const Tensor& b = soft.grads.at(kv.first);
    const Tensor& c = hard2.grads.at(kv.first);
    const Tensor& m = mixed.grads.at(kv.first);
    for (size_t i = 0; i < a.numel(); ++i) {
      worst_eq = std::max(worst_eq, std::fabs(static_cast<double>(a[i]) - b[i]) / scale);
      worst_lin = std::max(worst_lin, std::fabs(static_cast<double>(m[i]) - (lam * a[i] + (1 - lam) * c[i])) / scale);
    }
  }
  check(std::fabs(hard.loss - soft.loss) < 1e-5 * std::fabs(hard.loss) && worst_eq < 1e-4, fmt("SoftCE with one-hot targets == integer cross entropy: loss %.6f vs %.6f, max gradient diff %.1e of the largest gradient", soft.loss, hard.loss, worst_eq));
  double entropy = 0;  // SoftCE is KL(target || softmax): the cross entropy minus the entropy of the (mixed) target rows
  for (int b = 0; b < B; ++b) {
    if (cls[b] == cls2[b]) continue;
    entropy -= (lam * std::log(static_cast<double>(lam)) + (1 - lam) * std::log(static_cast<double>(1 - lam))) / B;
  }
  const double want = lam * hard.loss + (1 - lam) * hard2.loss - entropy;
  check(std::fabs(mixed.loss - want) < 1e-5 * std::fabs(want) + 1e-6 && worst_lin < 1e-4,
        fmt("SoftCE is linear in the targets (mixup): loss %.6f vs CE mix - H(target) %.6f, max gradient diff %.1e", mixed.loss, want, worst_lin));
}

// ---- 5. training --------------------------------------------------------------------------------------------------------------------

struct Run {
  AudioTrainResult r;
  std::vector<Event> events;
};
static Run train(const AudioTrainSpec& sp, const AudioBackend& be = cpu_audio_backend()) {
  Run run;
  Control c;
  run.r = train_audio_classifier(be, sp, [&](const Event& e) { run.events.push_back(e); }, c);
  return run;
}

static SynthResult synth(const std::string& name, const std::string& kind, int classes, int per, int test_per, double seconds, int sr, uint64_t seed = 1) {
  SynthSpec s;
  s.kind = kind; s.out_dir = tmp(name).string(); s.classes = classes; s.per_class = per; s.test_per_class = test_per; s.seconds = seconds; s.sample_rate = sr; s.seed = seed;
  s.eval_speakers = 10; s.eval_utterances = 4; s.trials = 300;
  return make_synthetic_audio(s);
}

static double predict_accuracy(AudioModel& m, const std::string& tsv) {
  const AudioDataset d = load_audio_tsv(tsv, m.spec().multilabel, m.spec().labels);
  std::vector<std::string> files;
  for (const AudioItem& it : d.items) files.push_back(it.path);
  const auto preds = m.predict(files, 1);
  size_t ok = 0;
  for (size_t i = 0; i < files.size(); ++i) ok += preds[i].top[0].label == m.spec().labels[static_cast<size_t>(d.items[i].labels[0])];
  return static_cast<double>(ok) / static_cast<double>(files.size());
}

static void test_synthetic_data() {
  const SynthResult a = synth("syn_a", "events", 6, 3, 2, 0.5, 16000, 5);
  const SynthResult b = synth("syn_b", "events", 6, 3, 2, 0.5, 16000, 5);
  const SynthResult c = synth("syn_c", "events", 6, 3, 2, 0.5, 16000, 6);
  const std::string f0 = "wav/train/000000.wav", f7 = "wav/train/000007.wav";
  check(read_bytes(tmp("syn_a/" + f0).string()) == read_bytes(tmp("syn_b/" + f0).string()) && read_bytes(tmp("syn_a/train.tsv").string()) == read_bytes(tmp("syn_b/train.tsv").string()), "synthetic data: same seed -> byte-identical WAVs and TSV");
  check(read_bytes(tmp("syn_a/" + f7).string()) != read_bytes(tmp("syn_c/" + f7).string()), "synthetic data: another seed -> other audio");
  check(a.train_files == 18 && a.test_files == 12 && a.labels.size() == 6 && a.labels[0] == "tone" && a.labels[5] == "chord", "synthetic data: counts and class names");
  const io::Wav w = io::read_wav(tmp("syn_a/" + f0).string());
  float peak = 0;
  for (float v : w.samples) peak = std::max(peak, std::fabs(v));
  check(w.sample_rate == 16000 && w.channels == 1 && w.frames() == 8000 && peak > 0.05f && peak <= 0.96f, fmt("synthetic WAV: 16 kHz mono, 8000 samples, peak %.2f", static_cast<double>(peak)));
  // distinct classes are acoustically different: mean spectra of two classes differ much more than two clips of one class
  const AudioDataset d = load_audio_tsv(a.train_tsv, false);
  io::MelSpectrogram mel(audio_feature_spec(AudioModelSpec{}).mel);
  auto spectrum = [&](size_t i) {
    const io::Wav ww = io::read_wav(d.items[i].path);
    const io::AudioFeatures f = mel.compute(io::mixdown_mono(ww));
    std::vector<double> m(static_cast<size_t>(f.rows), 0.0);
    for (int r = 0; r < f.rows; ++r) { for (int t = 0; t < f.frames; ++t) m[static_cast<size_t>(r)] += f.at(r, t); m[static_cast<size_t>(r)] /= f.frames; }
    return m;
  };
  auto dist = [](const std::vector<double>& x, const std::vector<double>& y) { double s = 0; for (size_t i = 0; i < x.size(); ++i) s += (x[i] - y[i]) * (x[i] - y[i]); return std::sqrt(s); };
  const auto s00 = spectrum(0), s06 = spectrum(6), s01 = spectrum(1);  // clips 0 and 6 are both "tone", 1 is "chirp_up"
  check(dist(s00, s06) < 0.6 * dist(s00, s01), fmt("synthetic classes differ: same class spectrum distance %.1f, different class %.1f", dist(s00, s06), dist(s00, s01)));
  check(!error_of([&] { SynthSpec s; s.kind = "birds"; s.out_dir = tmp("x").string(); make_synthetic_audio(s); }).empty(), "synthetic data: unknown kind rejected");
  for (const auto& bad : std::vector<std::function<void(SynthSpec&)>>{[](SynthSpec& s) { s.classes = 1; }, [](SynthSpec& s) { s.seconds = 0; }, [](SynthSpec& s) { s.sample_rate = 100; },
                                                                       [](SynthSpec& s) { s.per_class = 1 << 30; }, [](SynthSpec& s) { s.out_dir.clear(); }, [](SynthSpec& s) { s.noise = -1; }}) {
    SynthSpec s;
    s.out_dir = tmp("x").string();
    bad(s);
    check(error_of([&] { make_synthetic_audio(s); }) != "" && error_of([&] { make_synthetic_audio(s); }) != "<other exception>", "synthetic data: out-of-range setting rejected with a message");
  }
}

static AudioTrainSpec matchbox_spec(const SynthResult& s) {
  AudioTrainSpec sp;
  sp.model.arch = "matchboxnet"; sp.model.width = 16; sp.model.blocks = 2;
  sp.data_file = s.train_tsv; sp.val_file = s.test_tsv;
  sp.epochs = 8; sp.batch = 16; sp.lr = 0.01; sp.seed = 3; sp.threads = 2;
  return sp;
}

static void test_train_matchbox() {
  const SynthResult s = synth("ev5", "events", 5, 24, 8, 1.0, 16000);
  AudioTrainSpec sp = matchbox_spec(s);
  sp.out_dir = tmp("mb1").string();
  const Run a = train(sp);
  check(a.r.val_accuracy >= 0.95 && !a.r.cancelled && a.r.steps_done == 64 && a.r.epochs_done == 8,
        fmt("MatchboxNet (kws40, 1 s) on 5 synthetic sound classes: held-out accuracy %.1f%% (%zu clips), %lld parameters, %d steps, %.0f ms/step, peak %.0f MB", 100 * a.r.val_accuracy, a.r.val_examples,
            static_cast<long long>(a.r.parameters), a.r.steps_done, a.r.ms_per_step, a.r.peak_mb));
  // the event stream: prepare -> train -> evaluate ... -> save -> done, Progress with steps, one Result at the end
  std::vector<std::string> stages;
  int progress = 0, results = 0, last_step = 0;
  bool monotone = true;
  for (const Event& e : a.events) {
    if (e.kind == Event::Kind::Stage && (stages.empty() || stages.back() != e.text)) stages.push_back(e.text);
    if (e.kind == Event::Kind::Progress) { ++progress; monotone = monotone && e.step > last_step && std::isfinite(e.loss); last_step = e.step; }
    results += e.kind == Event::Kind::Result;
  }
  check(stages.front() == "prepare" && stages.back() == "done" && std::count(stages.begin(), stages.end(), "save") == 1 && progress >= 10 && monotone && results == 1 && last_step == 64,
        fmt("events: %zu stage changes (prepare ... save, done), %d progress events with increasing steps, 1 result", stages.size(), progress));
  check(fs::exists(tmp("mb1/model.safetensors")) && fs::exists(tmp("mb1/audio_model.json")), "training saved model.safetensors and audio_model.json");

  // the saved model gives the accuracy the trainer reported (same centre crops, frozen statistics), and the labels come with it
  AudioModel m(sp.out_dir, cpu_audio_backend(), 8);
  const double acc = predict_accuracy(m, s.test_tsv);
  std::vector<std::string> sorted_labels = s.labels;
  std::sort(sorted_labels.begin(), sorted_labels.end());
  check(m.spec().labels == sorted_labels, "audio_model.json carries the (sorted) class names");
  check(std::fabs(acc - a.r.val_accuracy) < 1e-12, fmt("predict() on the held-out clips reproduces the trainer's accuracy: %.4f vs %.4f", acc, a.r.val_accuracy));
  const auto pred = m.predict({s.test_tsv.substr(0, s.test_tsv.rfind('/')) + "/wav/test/000000.wav"}, 3);
  double psum = 0;
  for (const ClassScore& c : pred[0].top) psum += c.probability;
  check(pred[0].top.size() == 3 && pred[0].top[0].label == "tone" && pred[0].top[0].probability > 0.8 && pred[0].top[0].probability >= pred[0].top[1].probability && psum <= 1.0 + 1e-9,
        fmt("predict top-3 of a tone clip: %s %.1f%%, %s %.1f%%", pred[0].top[0].label.c_str(), 100 * pred[0].top[0].probability, pred[0].top[1].label.c_str(), 100 * pred[0].top[1].probability));

  // determinism: same seed -> identical weights; thread count does not matter; another seed does
  AudioTrainSpec sp2 = sp;
  sp2.out_dir = tmp("mb2").string();
  sp2.threads = 1;
  const Run b = train(sp2);
  AudioTrainSpec sp3 = sp;
  sp3.out_dir = tmp("mb3").string();
  sp3.seed = 4;
  sp3.epochs = 2;
  const Run c = train(sp3);
  check(read_bytes(tmp("mb1/model.safetensors").string()) == read_bytes(tmp("mb2/model.safetensors").string()) && b.r.val_accuracy == a.r.val_accuracy,
        "training is deterministic: same seed gives byte-identical weights, with 2 or 1 feature threads");
  check(read_bytes(tmp("mb1/model.safetensors").string()) != read_bytes(tmp("mb3/model.safetensors").string()), "another seed gives other weights");

  // continue from the saved model: the held-out loss does not get worse in two more epochs at a small learning rate
  AudioTrainSpec sp4 = sp;
  sp4.out_dir = tmp("mb4").string(); sp4.init_dir = sp.out_dir; sp4.epochs = 2; sp4.lr = 0.001;
  const Run d = train(sp4);
  check(d.r.val_accuracy >= a.r.val_accuracy - 0.03 && d.r.val_loss < 2 * a.r.val_loss + 0.05, fmt("--init continues from a saved model: held-out loss %.4f -> %.4f, accuracy %.3f -> %.3f", a.r.val_loss, d.r.val_loss, a.r.val_accuracy, d.r.val_accuracy));

  // SpecAugment is really applied (off -> different weights); mixup trains too
  AudioTrainSpec sp5 = sp;
  sp5.out_dir = tmp("mb5").string(); sp5.epochs = 2; sp5.specaugment = false;
  AudioTrainSpec sp6 = sp5;
  sp6.out_dir = tmp("mb6").string(); sp6.specaugment = true;
  train(sp5); train(sp6);
  check(read_bytes(tmp("mb5/model.safetensors").string()) != read_bytes(tmp("mb6/model.safetensors").string()), "SpecAugment on / off changes the training");
  AudioTrainSpec sp7 = sp;
  sp7.out_dir = tmp("mb7").string(); sp7.mixup = 0.4;
  const Run e = train(sp7);
  check(e.r.val_accuracy >= 0.9, fmt("MatchboxNet with mixup (alpha 0.4, SoftCE targets): held-out accuracy %.1f%%", 100 * e.r.val_accuracy));
  // a held-out part split off the training file works too (val_fraction), and the labels are the sorted names
  AudioTrainSpec sp8 = sp;
  sp8.val_file.clear(); sp8.val_fraction = 0.25; sp8.out_dir = tmp("mb8").string(); sp8.epochs = 6;
  const Run f = train(sp8);
  check(f.r.val_examples == 30 && f.r.train_examples == 90 && f.r.val_accuracy >= 0.9, fmt("--val-fraction 0.25: %zu train / %zu held-out clips, accuracy %.1f%%", f.r.train_examples, f.r.val_examples, 100 * f.r.val_accuracy));

  // --init-weights: the backbone of a reference-layout checkpoint is loaded, the head (another class count) starts fresh
  {
    AudioModelSpec a5 = sp.model, a3 = sp.model;
    a5.classes = 5; a3.classes = 3;
    nn::AudioNet n5 = build_audio_net(a5, 4, false, nn::AudioLoss::None), n3 = build_audio_net(a3, 4, false, nn::AudioLoss::None);
    nn::save_weights(n5, nn::init_weights(n5, 1), tmp("ref5.safetensors").string());
    std::vector<std::string> unused;
    const nn::AudioWeights w3 = nn::load_weights(n3, tmp("ref5.safetensors").string(), &unused, audio_head_prefixes(a3));
    const nn::AudioWeights w5 = nn::load_weights(n5, tmp("ref5.safetensors").string());
    bool backbone_same = true;
    for (const auto& kv : w3) if (kv.first.rfind("decoder.decoder_layers.0.", 0) != 0) backbone_same = backbone_same && kv.second.same_shape(w5.at(kv.first)) && std::equal(kv.second.data(), kv.second.data() + kv.second.numel(), w5.at(kv.first).data());
    check(backbone_same && unused.size() == 2 && contains(error_of([&] { nn::load_weights(n3, tmp("ref5.safetensors").string()); }), "decoder.decoder_layers.0"),
          "load_weights with skip prefixes: backbone copied, the 5-class head ignored (2 unused tensors); without the skip the head shape mismatch is named");
    AudioTrainSpec both = sp;
    both.init_weights = tmp("ref5.safetensors").string(); both.init_dir = sp.out_dir; both.out_dir = tmp("mb_both").string();
    check(contains(error_of([&] { train(both); }), "not both"), "--init and --init-weights together are refused");
    // fine-tune from the trained backbone (mb1 saved with reference names) vs from scratch, same short schedule
    AudioTrainSpec ft = sp;
    ft.init_weights = tmp("mb1/model.safetensors").string(); ft.out_dir = tmp("mb_ft").string(); ft.epochs = 2; ft.lr = 0.003;
    AudioTrainSpec scratch = ft;
    scratch.init_weights.clear(); scratch.out_dir = tmp("mb_scratch").string();
    const Run rf = train(ft), rs = train(scratch);
    bool announced = false;
    for (const Event& e : rf.events) announced = announced || (e.kind == Event::Kind::Log && contains(e.text, "head starts fresh"));
    check(announced && rf.r.val_accuracy >= 0.9 && rf.r.val_accuracy > rs.r.val_accuracy + 0.1,
          fmt("--init-weights: 2 epochs from a trained backbone with a fresh head reach %.1f%% held-out accuracy, from scratch %.1f%%", 100 * rf.r.val_accuracy, 100 * rs.r.val_accuracy));
  }

  // mismatching data for --init (another label set) is refused with a message
  const SynthResult other = synth("ev4", "events", 4, 8, 2, 1.0, 16000);
  write_text(tmp("zebra.tsv").string(), other.train_tsv.substr(0, other.train_tsv.rfind('/')) + "/wav/train/000000.wav\ttone\n" + other.train_tsv.substr(0, other.train_tsv.rfind('/')) + "/wav/train/000001.wav\tzebra\n");
  AudioTrainSpec sp9 = sp;
  sp9.data_file = tmp("zebra.tsv").string(); sp9.val_file.clear(); sp9.init_dir = sp.out_dir; sp9.out_dir = tmp("mb9").string(); sp9.epochs = 1;
  check(contains(error_of([&] { train(sp9); }), "zebra"), "--init: a label the saved model does not know is named in the error");
}

static void test_train_cnn() {
  const SynthResult s = synth("ml4", "multilabel", 4, 40, 10, 0.5, 32000);
  for (const char* arch : {"cnn6", "mobilenet"}) {
    AudioTrainSpec sp;
    sp.model.arch = arch; sp.model.multilabel = true; sp.model.seconds = 0.5; sp.model.width = 8; sp.model.mobile_width = 0.25;
    sp.data_file = s.train_tsv; sp.val_file = s.test_tsv; sp.out_dir = tmp(std::string("cnn_") + arch).string();
    sp.epochs = 14; sp.batch = 16; sp.lr = 0.01; sp.seed = 2; sp.threads = 2;
    const Run r = train(sp);
    // MobileNetV1 (depthwise stacks, no residuals) learns much slower than CNN6 from 160 clips: the bar is lower, chance is about 0.4
    const double need = std::strcmp(arch, "mobilenet") == 0 ? 0.75 : 0.85;
    check(r.r.val_map >= need && std::isfinite(r.r.val_loss), fmt("PANNs %s (panns64, multi-label BCE) on mixed synthetic sounds: held-out mAP %.3f (need %.2f), %lld parameters, %.0f ms/step", arch, r.r.val_map, need, static_cast<long long>(r.r.parameters), r.r.ms_per_step));
    AudioModel m(sp.out_dir, cpu_audio_backend(), 4);
    const auto p = m.predict({s.train_tsv.substr(0, s.train_tsv.rfind('/')) + "/wav/train/000000.wav"}, 4);
    check(p[0].top.size() == 4 && p[0].top[0].probability >= p[0].top[3].probability && p[0].top[0].probability <= 1.0, fmt("%s predict: sigmoid scores, best first (%s %.2f)", arch, p[0].top[0].label.c_str(), p[0].top[0].probability));
  }
}

static void test_train_speakers() {
  const SynthResult s = synth("spk", "speakers", 8, 20, 6, 1.0, 16000);
  AudioTrainSpec sp;
  sp.model.arch = "ecapa"; sp.model.width = 16; sp.model.embedding = 16; sp.model.seconds = 1.0;
  sp.data_file = s.train_tsv; sp.val_file = s.test_tsv; sp.out_dir = tmp("ecapa").string(); sp.trials_file = s.trials_tsv;
  sp.epochs = 16; sp.batch = 16; sp.lr = 0.01; sp.seed = 5; sp.threads = 2;
  const Run r = train(sp);
  check(r.r.val_accuracy >= 0.85, fmt("ECAPA-TDNN (C=16, 80-mel) speaker classifier on 8 synthetic speakers: held-out accuracy %.1f%%, %lld parameters, %.0f ms/step", 100 * r.r.val_accuracy, static_cast<long long>(r.r.parameters), r.r.ms_per_step));
  check(std::isfinite(r.r.val_eer) && r.r.val_eer < 0.2, fmt("ECAPA: pair EER of the held-out clips of the training speakers %.1f%%", 100 * r.r.val_eer));
  // verification of UNSEEN speakers: the embedding generalises, and clearly beats the same network untrained
  AudioModel trained(sp.out_dir, cpu_audio_backend(), 8);
  const VerificationReport rep = verify_trials(trained, load_trials(s.trials_tsv));
  AudioModelSpec ms = trained.spec();
  AudioModel untrained(ms, "", cpu_audio_backend(), 8);
  const VerificationReport base = verify_trials(untrained, load_trials(s.trials_tsv));
  check(rep.trials == 300 && rep.targets == 150 && rep.nontargets == 150 && rep.skipped == 0 && rep.scores.size() == 300, fmt("verification: %zu trials (%zu target / %zu non-target) over unseen speakers scored", rep.trials, rep.targets, rep.nontargets));
  check(rep.eer.eer < 0.25 && rep.eer.eer < base.eer.eer - 0.05, fmt("EER of unseen speakers: trained %.1f%% (minDCF %.3f) vs untrained network %.1f%%; chance is 50%%", 100 * rep.eer.eer, rep.eer.min_dcf, 100 * base.eer.eer));
  check(std::fabs(r.r.trials_eer - rep.eer.eer) < 1e-12, "the trainer's trials EER is the same number verify_trials gives for the saved model");
  // scores separate the two groups: mean target score above mean non-target score
  const auto trials = load_trials(s.trials_tsv);
  double st = 0, sn = 0;
  for (size_t i = 0; i < trials.size(); ++i) (trials[i].target ? st : sn) += rep.scores[i];
  check(st / 150 > sn / 150 + 0.1, fmt("mean cosine: same speaker %.3f, different speakers %.3f", st / 150, sn / 150));

  // the scaled-cosine head (the AAM-softmax stand-in) with the paper's final BatchNorm trains too, and the saved description remembers both
  AudioTrainSpec cs = sp;
  cs.model.cosine_head = true; cs.model.final_bn = true; cs.out_dir = tmp("ecapa_cos").string(); cs.trials_file.clear(); cs.epochs = 12;
  const Run rc = train(cs);
  AudioModel cm(cs.out_dir, cpu_audio_backend(), 8);
  check(rc.r.val_accuracy >= 0.85 && cm.spec().cosine_head && cm.spec().final_bn, fmt("ECAPA with cosine head (scale 30) and final BatchNorm: held-out accuracy %.1f%%, spec saved with both options", 100 * rc.r.val_accuracy));

  // embedding API
  const std::string dir = s.train_tsv.substr(0, s.train_tsv.rfind('/'));
  const std::string f1 = dir + "/wav/eval/000000.wav", f2 = dir + "/wav/eval/000001.wav";
  const auto e = trained.embed({f1, f2}, true, 4);
  double n0 = 0;
  for (float v : e[0]) n0 += static_cast<double>(v) * v;
  const auto raw = trained.embed({f1}, false, 4);
  double nr = 0;
  for (float v : raw[0]) nr += static_cast<double>(v) * v;
  check(e.size() == 2 && e[0].size() == 16 && std::fabs(n0 - 1) < 1e-5 && std::fabs(nr - 1) > 1e-3, fmt("embed: dimension 16, unit length when normalised (%.6f), raw norm %.3f otherwise", n0, std::sqrt(nr)));
  const io::Wav w1 = io::read_wav(f1);
  const auto ew = trained.embed_waveforms({io::mixdown_mono(w1)}, true, 4);
  double dmax = 0;
  for (size_t i = 0; i < ew[0].size(); ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(ew[0][i] - e[0][i])));
  check(dmax < 1e-6, fmt("embed_waveforms == embed of the file (max diff %.1e)", dmax));
  // a 4 s recording is embedded as up to 4 one-second windows; 1 window = the centre only
  std::vector<float> long_wave;
  for (int k = 0; k < 4; ++k) { const auto u = synth_speaker_utterance(1, 2, k, 16000, 1.0, 0.02); long_wave.insert(long_wave.end(), u.begin(), u.end()); }
  const auto l4 = trained.embed_waveforms({long_wave}, true, 4)[0], l1 = trained.embed_waveforms({long_wave}, true, 1)[0], l4b = trained.embed_waveforms({long_wave}, true, 4)[0];
  double diff = 0;
  for (size_t i = 0; i < l4.size(); ++i) diff += std::fabs(l4[i] - l1[i]);
  check(l4 == l4b && diff > 1e-4, "embed: windows are averaged for long recordings, deterministic across calls");
  // lenient mode: unreadable files give empty vectors and messages
  std::vector<std::string> errs;
  const auto le = trained.embed({f1, (g_tmp / "nope.wav").string(), f2}, true, 1, &errs);
  check(le.size() == 3 && !le[0].empty() && le[1].empty() && !le[2].empty() && errs.size() == 1 && contains(errs[0], "nope.wav"), "embed (lenient): a missing file gives an empty embedding and a message naming it");
  check(contains(error_of([&] { trained.embed({(g_tmp / "nope.wav").string()}); }), "nope.wav"), "embed (strict): a missing file throws naming it");
  // trials with an unreadable file are skipped and counted; unusable lists fail clearly
  std::vector<Trial> tt = {{1, f1, f2}, {0, f1, (g_tmp / "gone.wav").string()}, {0, f2, dir + "/wav/eval/000005.wav"}};
  const VerificationReport sk = verify_trials(trained, tt);
  check(sk.trials == 2 && sk.skipped == 1 && sk.targets == 1 && sk.nontargets == 1, "verify_trials: a trial whose file is unreadable is skipped and counted");
  check(contains(error_of([&] { verify_trials(trained, {{1, f1, f2}}); }), "non-target") && contains(error_of([&] { verify_trials(trained, {}); }), "non-target"), "verify_trials: needs both kinds of trial");
  check(trained.predict({f1}, 3)[0].top.size() == 3 && trained.predict({f1}, 2)[0].top[0].label.rfind("spk", 0) == 0, "ECAPA with a speaker head also predicts speaker ids");
  // an embedding-only model refuses predict
  AudioModelSpec emb_only;
  emb_only.arch = "ecapa"; emb_only.width = 16; emb_only.embedding = 8;
  AudioModel eo(emb_only, "", cpu_audio_backend(), 2);
  check(contains(error_of([&] { eo.predict({f1}); }), "embed") && eo.embed({f1}, true, 1)[0].size() == 8, "embedding-only ECAPA: predict is refused, embed works");
}

// ---- 6. odd inputs and errors ------------------------------------------------------------------------------------------------------

static std::vector<float> tone(double hz, double seconds, int sr, double amp = 0.5) {
  std::vector<float> x(static_cast<size_t>(seconds * sr));
  for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(amp * std::sin(6.283185307179586 * hz * static_cast<double>(i) / sr));
  return x;
}

static void test_odd_inputs() {
  AudioModelSpec spec;
  spec.arch = "matchboxnet"; spec.width = 8; spec.blocks = 1; spec.classes = 3; spec.labels = {"a", "b", "c"};
  AudioModel m(spec, "", cpu_audio_backend(), 4);
  const fs::path d = tmp("odd");
  fs::create_directories(d);
  const std::vector<float> base = tone(440, 1.0, 16000);
  io::write_wav16((d / "mono16.wav").string(), base, 16000);
  io::write_wav16((d / "short.wav").string(), tone(440, 0.2, 16000), 16000);
  io::write_wav16((d / "long.wav").string(), tone(440, 7.0, 16000), 16000);
  io::write_wav16((d / "silence.wav").string(), std::vector<float>(16000, 0.0f), 16000);
  io::write_wav16((d / "empty.wav").string(), std::vector<float>(), 16000);
  io::write_wav16((d / "sr44.wav").string(), tone(440, 1.0, 44100), 44100);
  io::write_wav16((d / "sr8k.wav").string(), tone(440, 1.0, 8000), 8000);
  std::vector<float> stereo;
  const std::vector<float> t44 = tone(440, 1.0, 44100);
  for (float v : t44) { stereo.push_back(v); stereo.push_back(-v * 0.5f); }
  io::write_wav16((d / "stereo44.wav").string(), stereo, 44100, 2);
  {  // 8-bit unsigned PCM and 32-bit float WAVs, written by hand
    auto put32 = [](std::string& s, uint32_t v) { for (int i = 0; i < 4; ++i) s += static_cast<char>((v >> (8 * i)) & 255); };
    auto put16 = [](std::string& s, uint16_t v) { for (int i = 0; i < 2; ++i) s += static_cast<char>((v >> (8 * i)) & 255); };
    auto make = [&](bool is_float, const std::vector<float>& x) {
      std::string data;
      for (float v : x) {
        if (is_float) { uint32_t u; std::memcpy(&u, &v, 4); put32(data, u); }
        else data += static_cast<char>(static_cast<int>(std::lround(128 + 127 * v)));
      }
      std::string s = "RIFF";
      put32(s, static_cast<uint32_t>(36 + data.size()));
      s += "WAVEfmt ";
      put32(s, 16); put16(s, is_float ? 3 : 1); put16(s, 1); put32(s, 16000); put32(s, static_cast<uint32_t>(16000 * (is_float ? 4 : 1))); put16(s, is_float ? 4 : 1); put16(s, is_float ? 32 : 8);
      s += "data";
      put32(s, static_cast<uint32_t>(data.size()));
      return s + data;
    };
    write_text((d / "pcm8.wav").string(), make(false, base));
    write_text((d / "float32.wav").string(), make(true, base));
  }
  std::vector<std::string> ok_files;
  for (const char* n : {"mono16", "short", "long", "silence", "empty", "sr44", "sr8k", "stereo44", "pcm8", "float32"}) ok_files.push_back((d / (std::string(n) + ".wav")).string());
  std::vector<AudioPrediction> p;
  const std::string e = error_of([&] { p = m.predict(ok_files, 3); });
  bool finite = e.empty();
  for (const auto& pr : p) for (const ClassScore& c : pr.top) finite = finite && std::isfinite(c.probability) && c.probability >= 0 && c.probability <= 1;
  check(finite && p.size() == ok_files.size(), "predict: mono 16-bit, 8-bit, float32, stereo 44.1 kHz, 8 / 44.1 kHz, 0.2 s, 7 s, silent and EMPTY files all give finite probabilities (" + e + ")");
  // the same 440 Hz tone as 44.1 kHz, 8 kHz, 8-bit or float32 gives (nearly) the same pooled features as the 16 kHz file, a different
  // tone or silence does not: the resampler, the bit depths and the mono mixdown work
  const std::vector<std::string> names = {"mono16", "sr44", "sr8k", "pcm8", "float32", "stereo44"};
  io::write_wav16((d / "tone880.wav").string(), tone(880, 1.0, 16000), 16000);
  std::vector<std::string> paths;
  for (const std::string& n : names) paths.push_back((d / (n + ".wav")).string());
  paths.push_back((d / "tone880.wav").string());
  paths.push_back((d / "silence.wav").string());
  const auto emb = m.embed(paths, true, 1);
  auto cosv = [&](size_t i) { return cosine_similarity(emb[0], emb[i]); };
  double worst_same = 1;
  for (size_t i = 1; i < names.size(); ++i) worst_same = std::min(worst_same, cosv(i));
  check(worst_same > 0.98 && cosv(names.size()) < worst_same, fmt("pooled features of the same tone at 44.1 kHz / 8 kHz / 8-bit / float32 / stereo: cosine >= %.4f to the 16 kHz file; 880 Hz tone %.4f, silence %.4f", worst_same, cosv(names.size()), cosv(names.size() + 1)));

  // corrupt / hostile files: a runtime_error naming the file, never a crash
  const std::string good = read_bytes((d / "mono16.wav").string());
  audio::Rng rng(77);
  int rejected = 0, accepted = 0, other = 0;
  for (int it = 0; it < 120; ++it) {
    std::string s = good;
    if (it % 3 == 0) s.resize(rng.below(static_cast<uint32_t>(s.size())));                                                                       // truncated
    else if (it % 3 == 1) for (int k = 0, n = 1 + static_cast<int>(rng.below(4)); k < n; ++k) s[rng.below(48)] = static_cast<char>(rng.below(256));    // damaged header
    else for (int k = 0, n = 1 + static_cast<int>(rng.below(8)); k < n; ++k) s[rng.below(static_cast<uint32_t>(s.size()))] = static_cast<char>(rng.below(256));
    write_text((d / "bad.wav").string(), s);
    const std::string err = error_of([&] { m.predict({(d / "bad.wav").string()}, 1); });
    if (err == "<other exception>") ++other; else if (err.empty()) ++accepted; else { ++rejected; if (!contains(err, "bad.wav")) ++other; }
  }
  check(other == 0 && rejected > 10, fmt("predict on 120 corrupted / truncated WAVs: %d rejected with an error naming the file, %d decodable, %d other failures", rejected, accepted, other));
  write_text((d / "notwav.wav").string(), "this is not audio");
  check(contains(error_of([&] { m.predict({(d / "notwav.wav").string()}); }), "notwav.wav"), "predict: a text file named .wav is rejected with its name");
  check(contains(error_of([&] { m.predict({(d / "missing.wav").string()}); }), "missing.wav"), "predict: a missing file is rejected with its name");
}

static void test_train_errors() {
  const SynthResult s = synth("err", "events", 3, 6, 2, 0.5, 16000);
  AudioTrainSpec base;
  base.model.arch = "matchboxnet"; base.model.width = 8; base.model.blocks = 1; base.model.seconds = 0.5;
  base.data_file = s.train_tsv; base.out_dir = tmp("err_out").string(); base.epochs = 1; base.batch = 4; base.val_fraction = 0;
  auto err = [&](const std::function<void(AudioTrainSpec&)>& f) { AudioTrainSpec sp = base; f(sp); return error_of([&] { train(sp); }); };
  check(contains(err([](AudioTrainSpec& sp) { sp.data_file.clear(); }), "data file"), "train: no data file -> message");
  check(contains(err([](AudioTrainSpec& sp) { sp.batch = 0; }), "batch"), "train: batch 0 -> message");
  check(contains(err([](AudioTrainSpec& sp) { sp.batch = 1; }), "batch"), "train: batch 1 with batch statistics -> message");
  check(contains(err([](AudioTrainSpec& sp) { sp.lr = -1; }), "lr"), "train: negative learning rate -> message");
  check(contains(err([](AudioTrainSpec& sp) { sp.mixup = -1; }), "mixup"), "train: negative mixup -> message");
  check(contains(err([](AudioTrainSpec& sp) { sp.model.arch = "ecapa"; sp.model.multilabel = true; sp.model.width = 16; }), "single-label"), "train: multi-label ECAPA -> message");
  check(contains(err([&](AudioTrainSpec& sp) { sp.data_file = (g_tmp / "nope.tsv").string(); }), "nope.tsv"), "train: missing TSV named in the error");
  const std::string wdir = s.train_tsv.substr(0, s.train_tsv.rfind('/')) + "/wav/train/";
  write_text(tmp("one_class.tsv").string(), wdir + "000000.wav\tx\n" + wdir + "000001.wav\tx\n");
  check(contains(err([&](AudioTrainSpec& sp) { sp.data_file = tmp("one_class.tsv").string(); }), "2 classes"), "train: a single class -> message");
  write_text(tmp("missing_files.tsv").string(), "gone1.wav\tx\ngone2.wav\ty\n");
  check(contains(err([&](AudioTrainSpec& sp) { sp.data_file = tmp("missing_files.tsv").string(); }), "gone1.wav"), "train: audio files that do not exist are listed before training starts");
  write_text(tmp("badwav.tsv").string(), "badwav_0.wav\tx\nbadwav_1.wav\ty\n");
  write_text(tmp("badwav_0.wav").string(), "RIFF....garbage");
  write_text(tmp("badwav_1.wav").string(), "RIFF....garbage");
  check(contains(err([&](AudioTrainSpec& sp) { sp.data_file = tmp("badwav.tsv").string(); }), "badwav_"), "train: an undecodable WAV in the data stops training with its name");
  check(!err([](AudioTrainSpec& sp) { sp.lr = 1e30; sp.epochs = 2; }).empty(), "train: an exploding learning rate stops with a message instead of saving NaN weights");
  AudioTrainSpec cancelled = base;
  cancelled.out_dir = tmp("cancelled").string();
  Control c;
  c.cancel();
  const AudioTrainResult cr = train_audio_classifier(cpu_audio_backend(), cancelled, nullptr, c);
  check(cr.cancelled && cr.steps_done == 0 && !fs::exists(tmp("cancelled")), "cancel: stops before the first step, saves nothing");
  AudioTrainSpec fz = base;
  fz.freeze_bn = true; fz.batch = 1; fz.out_dir = tmp("frozen").string(); fz.max_steps = 6;
  const Run r = train(fz);
  check(r.r.steps_done == 6 && std::isfinite(r.r.train_loss), "freeze-bn: batch 1 trains with the stored running statistics");
}

// ---- 6b. size limits of a model description ---------------------------------------------------------------------------------------

static void test_limits() {
  // a hostile / mistyped description must end in a message before any weight is allocated (the checks only look at node shapes)
  auto big = [](const char* arch, auto&& f) { AudioModelSpec s; s.arch = arch; s.classes = 10; f(s); return error_of([&] { build_audio_net(s, 4, false, nn::AudioLoss::None); }); };
  check(contains(big("cnn6", [](AudioModelSpec& s) { s.width = 4096; }), "too large"), "model size: CNN6 with width 4096 (53 GB of weights) is refused with a message");
  check(contains(big("ecapa", [](AudioModelSpec& s) { s.width = 4096; }), "too large"), "model size: ECAPA with C = 4096 is refused with a message");
  check(contains(big("matchboxnet", [](AudioModelSpec& s) { s.width = 4096; s.blocks = 16; s.repeat = 8; }), "too large"), "model size: MatchboxNet 16x8x4096 is refused with a message");
  check(contains(big("ecapa", [](AudioModelSpec& s) { s.classes = 100000; s.width = 16; s.embedding = 4096; }), "too large"), "model size: a 100000-class head on a 4096-dimensional embedding is refused with a message");
  check(contains(error_of([&] { AudioModelSpec s; s.arch = "matchboxnet"; s.seconds = 120; s.classes = 5; build_audio_net(s, 1024, false, nn::AudioLoss::None); }), "too large"),
        "model size: a 120 s clip at batch 1024 (40 G activation values) is refused with a message");
  // beyond that the graph builder's own 32-bit index check answers first; either way it is a runtime_error with a message
  check(contains(error_of([&] { AudioModelSpec s; s.arch = "matchboxnet"; s.seconds = 120; s.classes = 5; build_audio_net(s, 4096, false, nn::AudioLoss::None); }), "2^31"),
        "model size: a 120 s clip at batch 4096 is stopped by the 32-bit index check with a message");
  check(error_of([&] { AudioModelSpec s; s.arch = "ecapa"; s.width = 1024; s.classes = 1000; build_audio_net(s, 8, true, nn::AudioLoss::SoftmaxCE); }).empty(), "model size: the published ECAPA-TDNN C = 1024 (20.8M parameters) is accepted");
  // an impossible geometry is a runtime_error too (the nn builders throw invalid_argument; error_of reports any other type as a bug)
  check(contains(error_of([&] { AudioModelSpec s; s.arch = "cnn6"; s.classes = 3; s.seconds = 0.07; build_audio_net(s, 2, false, nn::AudioLoss::None); }), "larger than the padded input"),
        "model size: a clip too short for four 2x2 poolings gives a runtime_error naming the pooling and its input shape");
  // the same through a model folder: audio_model.json claims a huge network
  const fs::path d = tmp("hostile_model");
  fs::create_directories(d);
  write_text((d / "audio_model.json").string(), "{\"format\":\"aic-audio-1\",\"arch\":\"cnn6\",\"width\":4096,\"classes\":3}\n");
  write_text((d / "model.safetensors").string(), "not a checkpoint");
  check(contains(error_of([&] { AudioModel m(d.string(), cpu_audio_backend(), 2); }), "too large"), "model size: a model folder whose JSON claims CNN6 with width 4096 is refused before its weights are read");

  // embed() decodes in chunks of 64 files: the results do not depend on where a chunk ends, and the order is kept
  const SynthResult s = synth("limits_spk", "speakers", 3, 4, 1, 1.0, 16000);
  AudioModelSpec es;
  es.arch = "ecapa"; es.width = 16; es.embedding = 8; es.seconds = 1.0;
  AudioModel m(es, "", cpu_audio_backend(), 8);
  const std::string dir = s.train_tsv.substr(0, s.train_tsv.rfind('/'));
  std::vector<std::string> files;
  for (int i = 0; i < 150; ++i) files.push_back(dir + "/wav/train/" + fmt("%06d.wav", i % 12));
  const auto all = m.embed(files, true, 2);
  bool same = all.size() == 150;
  for (size_t i = 0; same && i < files.size(); ++i) {
    const auto one = m.embed({files[i]}, true, 2);
    same = one[0].size() == all[i].size();
    for (size_t k = 0; same && k < one[0].size(); ++k) same = std::fabs(one[0][k] - all[i][k]) < 1e-5f;
  }
  check(same, "embed: 150 files (three chunks of up to 64) give the same embeddings as one file at a time, in order");
  // a file that fails in the middle of a later chunk is reported in lenient mode and the others still come back
  std::vector<std::string> bad = files;
  bad[100] = (g_tmp / "absent.wav").string();
  std::vector<std::string> errs;
  const auto le = m.embed(bad, true, 2, &errs);
  check(le.size() == 150 && le[100].empty() && !le[99].empty() && !le[101].empty() && errs.size() == 1 && contains(errs[0], "absent.wav"), "embed (lenient): a missing file in the second chunk gives an empty slot and one message");
}

// ---- 7. command line -----------------------------------------------------------------------------------------------------------

static void test_cli() {
  using KV = std::map<std::string, std::string>;
  const std::string out = tmp("cli").string();
  int rc = -1;
  check(audio_cli("make-synthetic-audio", KV{{"out", out + "/ev"}, {"classes", "4"}, {"per-class", "12"}, {"test-per-class", "4"}, {"seconds", "1"}}, &rc) && rc == 0 && fs::exists(out + "/ev/train.tsv"), "CLI make-synthetic-audio writes train.tsv / test.tsv");
  check(audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"val", out + "/ev/test.tsv"}, {"out", out + "/model"}, {"device", "cpu"}, {"arch", "matchboxnet"}, {"width", "16"}, {"blocks", "2"},
                                    {"epochs", "8"}, {"batch", "12"}, {"lr", "0.01"}, {"threads", "2"}}, &rc) && rc == 0 && fs::exists(out + "/model/model.safetensors"), "CLI train-audio --device cpu trains and saves");
  check(audio_cli("predict-audio", KV{{"model", out + "/model"}, {"wav", out + "/ev/wav/test/000000.wav"}, {"device", "cpu"}, {"top", "2"}}, &rc) && rc == 0, "CLI predict-audio");
  write_text(out + "/list.txt", "# files\nev/wav/test/000000.wav\nev/wav/test/000001.wav\n");
  check(audio_cli("embed-audio", KV{{"model", out + "/model"}, {"list", out + "/list.txt"}, {"device", "cpu"}, {"out", out + "/emb.json"}}, &rc) && rc == 0, "CLI embed-audio --list writes vectors");
  const io::Json ej = io::parse_json(io::read_file(out + "/emb.json"));
  check(ej.get("files")->a.size() == 2 && ej.get("embeddings")->a.size() == 2 && ej.get("embeddings")->a[0].a.size() == static_cast<size_t>(ej.num("dim", -1)), "embed-audio JSON: files, dim, embeddings");
  check(audio_cli("make-synthetic-audio", KV{{"out", out + "/spk"}, {"kind", "speakers"}, {"classes", "4"}, {"per-class", "4"}, {"test-per-class", "1"}, {"seconds", "1"}, {"eval-speakers", "4"}, {"eval-utterances", "3"}, {"trials", "40"}}, &rc) && rc == 0 && fs::exists(out + "/spk/trials.tsv"), "CLI make-synthetic-audio --kind speakers writes trials.tsv");
  {  // a checkpoint in the reference layout (here: random weights written as safetensors) used through --weights, scored on trials
    AudioModelSpec es;
    es.arch = "ecapa"; es.width = 16; es.embedding = 8;
    nn::AudioNet net = build_audio_net(es, 1, false, nn::AudioLoss::None);
    nn::save_weights(net, nn::init_weights(net, 9), out + "/ecapa_random.safetensors");
    check(audio_cli("embed-audio", KV{{"weights", out + "/ecapa_random.safetensors"}, {"arch", "ecapa"}, {"width", "16"}, {"embedding", "8"}, {"trials", out + "/spk/trials.tsv"}, {"device", "cpu"}}, &rc) && rc == 0,
          "CLI embed-audio --weights FILE --arch ecapa --trials: EER of a checkpoint in the reference layout");
    check(contains(error_of([&] { audio_cli("embed-audio", KV{{"wav", "x.wav"}, {"device", "cpu"}}, &rc); }), "--model"), "CLI embed-audio without model or weights says so");
  }
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"nonsense", "1"}, {"device", "cpu"}}, &rc); }), "unknown option --nonsense"), "CLI: a misspelt option is an error, not a silent default");
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"epochs", "many"}, {"device", "cpu"}}, &rc); }), "--epochs"), "CLI: a malformed number names the option");
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"epochs", "2.5"}, {"device", "cpu"}}, &rc); }), "--epochs"), "CLI: a fractional epoch count is refused");
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"multilabel", "maybe"}, {"device", "cpu"}}, &rc); }), "--multilabel"), "CLI: a malformed flag names the option");
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"seed", "-1"}, {"device", "cpu"}}, &rc); }), "--seed") &&
            contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"epochs", "1e300"}, {"device", "cpu"}}, &rc); }), "--epochs") &&
            contains(error_of([&] { audio_cli("train-audio", KV{{"data", out + "/ev/train.tsv"}, {"lr", "nan"}, {"device", "cpu"}}, &rc); }), "--lr"),
        "CLI: negative seed, absurd epoch count and NaN learning rate are refused naming the option");
  check(contains(error_of([&] { audio_cli("train-audio", KV{{"device", "cpu"}}, &rc); }), "--data"), "CLI: train-audio without --data says so");
  check(audio_cli("predict-audio", KV{{"model", out + "/model"}, {"wav", "x.wav"}}, &rc) && rc == 2, "CLI: --device gpu without an OpenCL opener exits with code 2");
  check(!audio_cli("train", KV{}, &rc) && !audio_cli("embed", KV{}, &rc), "CLI: other commands are left to the main tool");
}

int main() {
  try {
    g_tmp = fs::temp_directory_path() / ("aic_audio_train_" + std::to_string(getpid()));
    fs::remove_all(g_tmp);
    fs::create_directories(g_tmp);
    test_tsv();
    test_trials_and_spec();
    test_metrics();
    test_augmentation();
    test_softce();
    test_synthetic_data();
    test_train_matchbox();
    test_train_cnn();
    test_train_speakers();
    test_odd_inputs();
    test_train_errors();
    test_limits();
    test_cli();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    fs::remove_all(g_tmp);
    return 1;
  }
  fs::remove_all(g_tmp);
  if (g_fail) { std::printf("\n%d FAILED\n", g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
