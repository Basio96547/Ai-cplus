// aic:gpu
// Whisper on the OpenCL backend (PoCL on a PC, Adreno on the phone) and through the engine (engine/whisper.cpp) and the command line
// (engine/whisper_cli.cpp). Everything that does not need a GPU runs on the CPU reference executor too (--cpu-only skips the GPU parts:
// that is how the sanitizer build runs this file).
//   1. GPU == CPU == transformers on the fixture checkpoint (tests/data/whisper): encoder, cross K / V, teacher-forced decoder logits,
//      and the greedy generations through the GPU KV-cache decoder (the GPU keeps frozen matrix weights in fp16, so tokens may differ
//      from fp32 only where the best two logits are nearly tied: such a difference is accepted, any other one fails).
//   2. transcribe() on a random tiny checkpoint (engine::make_tiny_whisper_model): the tokens equal an independent reference built
//      from the graphs (mel of the whole padded recording, window slicing, language detection, prefix, rules) on the CPU executor;
//      on the GPU they equal it up to the same near-tie rule. Windows (1, 2, 3), resampling / stereo WAV input, language and task
//      options, English-only checkpoints, events, cancel / pause, determinism and every error path.
//   3. The command line in-process (`transcribe`, `make-tiny-whisper`): a synthetic WAV and --tone, JSON output, errors and exit codes.
//      The text of a random checkpoint is meaningless; only structure, determinism and agreement between devices are checked.
//   4. Fuzzing: 150 mutated WAV files through transcribe(): a readable error or a result, never a crash.
//   5. Real sizes (whisper-tiny: d 384, 4 + 4 layers, 6 heads, 1500 frames; base: 512, 6 + 6, 8; small: 768, 12 + 12, 12; vocabulary
//      51865), random weights: encoder time, cross K / V time, decode ms per step and peak memory (VmHWM) on the CPU executor and on
//      OpenCL, each in a child process of this test so that the peak memory of one does not hide in the other; the GPU encoder output
//      must agree with the CPU one. Timings on a PC with PoCL say nothing about an Adreno phone.
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "engine/runner.h"
#include "engine/whisper.h"
#include "io/audio.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "io/whisper_tokenizer.h"
#include "nn/whisper.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/whisper_fixture.h"

using namespace aic;
using namespace aic::test;
namespace fs = std::filesystem;
namespace eng = aic::engine;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}
static std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0) {
  char buf[400];
  std::snprintf(buf, sizeof buf, f, a, b, c, d);
  return buf;
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static cl::Device* g_dev = nullptr;               // null with --cpu-only
static eng::Session* g_session = nullptr;

// ---- one graph on the CPU reference executor or on OpenCL ----------------------------------------------------------------------
class Ex {
 public:
  Ex(Graph g, int main_node, std::vector<int> keep, cl::Device* dev) {
    if (dev) gpu_ = std::make_unique<AdrenoExecutor>(compile(std::move(g), main_node, std::move(keep), AdrenoExecutor::program_alignment_floats(*dev), false), *dev);
    else cpu_ = std::make_unique<Executor>(compile(std::move(g), main_node, std::move(keep), 16, false));
  }
  void param(int n, Tensor&& t) { if (gpu_) gpu_->set_param(n, t); else cpu_->param(n) = std::move(t); }
  void input(int n, const Tensor& t) { if (gpu_) gpu_->set_input(n, t); else cpu_->set_input(n, t); }
  void run() { if (gpu_) gpu_->run(); else cpu_->run(); }
  Tensor read(int n) {
    if (gpu_) return gpu_->read(n);
    Tensor t(cpu_->program().graph.node(n).shape);
    std::copy(cpu_->value(n), cpu_->value(n) + t.numel(), t.data());
    return t;
  }
 private:
  std::unique_ptr<AdrenoExecutor> gpu_;
  std::unique_ptr<Executor> cpu_;
};

using SetParam = std::function<void(int, Tensor&&)>;
using Loader = std::function<void(const nn::WhisperConfig&, const Graph&, const std::map<std::string, int>&, const SetParam&)>;

static Loader safetensors_loader(const io::SafetensorsFile& st) {
  return [&st](const nn::WhisperConfig& c, const Graph& g, const std::map<std::string, int>& params, const SetParam& set) { nn::load_whisper_params(st, c, g, params, set); };
}

// Deterministic random weights with the hub names (the real-size runs): matrices N(0, 1/sqrt(fan_in)), embeddings N(0, 0.3), LayerNorm weights 1.
static uint64_t fnv(const std::string& s) { uint64_t h = 1469598103934665603ull; for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }
static Loader random_loader(uint64_t seed) {
  return [seed](const nn::WhisperConfig&, const Graph& g, const std::map<std::string, int>& params, const SetParam& set) {
    for (const auto& [name, node] : params) {
      const std::vector<int64_t>& shape = g.node(node).shape;
      Tensor t(shape);
      if (name == "model.encoder.embed_positions.weight") {
        t = nn::whisper_sinusoids(static_cast<int>(shape[0]), static_cast<int>(shape[1]));
      } else if (shape.size() == 1 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
        for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f;
      } else {
        std::mt19937_64 rng(seed ^ fnv(name));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const double fan_in = static_cast<double>(t.numel()) / static_cast<double>(shape[0]);
        const float sd = shape.size() == 1 ? 0.02f : static_cast<float>(name.find("embed_") != std::string::npos ? 0.3 : 1.0 / std::sqrt(fan_in));
        for (size_t i = 0; i < t.numel(); ++i) t[i] = sd * nd(rng);
      }
      set(node, std::move(t));
    }
  };
}

// encoder + cross K / V + KV-cache decoder of one checkpoint on one backend (batch 1)
class Pipe {
 public:
  Pipe(nn::WhisperConfig cfg, int ctx, cl::Device* dev, const Loader& load) : c_(cfg) {
    c_.batch = 1;
    c_.decode_ctx = ctx;
    enc_ = nn::build_whisper_encoder(c_);
    kv_ = nn::build_whisper_cross_kv(c_);
    ds_ = nn::build_whisper_decode_step(c_);
    xe_ = std::make_unique<Ex>(enc_.g, enc_.out, std::vector<int>{}, dev);
    load(c_, enc_.g, enc_.params, [&](int n, Tensor&& t) { xe_->param(n, std::move(t)); });
    std::vector<int> keep(kv_.v);
    keep.insert(keep.end(), kv_.k.begin() + 1, kv_.k.end());
    xk_ = std::make_unique<Ex>(kv_.g, kv_.k[0], keep, dev);
    load(c_, kv_.g, kv_.params, [&](int n, Tensor&& t) { xk_->param(n, std::move(t)); });
    xd_ = std::make_unique<Ex>(ds_.g, ds_.logits, std::vector<int>{}, dev);
    load(c_, ds_.g, ds_.params, [&](int n, Tensor&& t) { xd_->param(n, std::move(t)); });
  }
  Tensor encode(const Tensor& mel) { xe_->input(enc_.mel, mel); xe_->run(); return xe_->read(enc_.out); }
  void cross(const Tensor& h) {
    xk_->input(kv_.enc, h);
    xk_->run();
    for (int l = 0; l < c_.dec_layers; ++l) {
      xd_->input(ds_.xk[static_cast<size_t>(l)], xk_->read(kv_.k[static_cast<size_t>(l)]));
      xd_->input(ds_.xv[static_cast<size_t>(l)], xk_->read(kv_.v[static_cast<size_t>(l)]));
    }
  }
  const float* step(int tok, int pos) {
    xd_->input(ds_.ids, Tensor({1}, static_cast<float>(tok)));
    xd_->input(ds_.pos, Tensor({1}, static_cast<float>(pos)));
    xd_->run();
    logits_ = xd_->read(ds_.logits);
    return logits_.data();
  }
  const nn::WhisperConfig& cfg() const { return c_; }
 private:
  nn::WhisperConfig c_;
  nn::WhisperEncoder enc_;
  nn::WhisperCrossKv kv_;
  nn::WhisperDecodeStep ds_;
  std::unique_ptr<Ex> xe_, xk_, xd_;
  Tensor logits_;
};

// (best - second best) / max |logit| among the tokens the rules leave: how close a pick is to flipping
static double norm_margin(const float* lg, const nn::WhisperRules& r, bool first) {
  double b1 = -1e30, b2 = -1e30, mx = 1e-6;
  for (int v = 0; v < r.vocab; ++v) {
    if (r.suppress[static_cast<size_t>(v)] || (first && r.begin_suppress[static_cast<size_t>(v)])) continue;
    const double x = lg[v];
    mx = std::max(mx, std::fabs(x));
    if (x > b1) { b2 = b1; b1 = x; } else if (x > b2) { b2 = x; }
  }
  return (b1 - b2) / mx;
}

static Tensor rows_of(const Tensor& t, int64_t r0, int64_t n) {
  const int64_t w = t.shape()[1];
  Tensor r({n, w});
  std::copy(t.data() + r0 * w, t.data() + (r0 + n) * w, r.data());
  return r;
}

// ================================================================================================================================
// 1. GPU == CPU == transformers on the fixture
// ================================================================================================================================
static void test_fixture_parity(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  const double kTol = 3e-2;  // fp16 weights: measured values are printed and are about 10x lower
  nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  c.batch = 2;
  nn::WhisperEncoder enc = nn::build_whisper_encoder(c);
  Ex ec(enc.g, enc.out, {}, nullptr), eg(enc.g, enc.out, {}, g_dev);
  nn::load_whisper_params(st, c, enc.g, enc.params, [&](int n, Tensor&& t) { Tensor u = t; ec.param(n, std::move(t)); eg.param(n, std::move(u)); });
  ec.input(enc.mel, gold.tensor("mel"));
  eg.input(enc.mel, gold.tensor("mel"));
  ec.run();
  eg.run();
  const Tensor hc = ec.read(enc.out), hg = eg.read(enc.out), ref = gold.tensor("encoder_out");
  const double e_gc = wfx::scaled_err(hg.data(), hc.data(), hc.numel()), e_gt = wfx::scaled_err(hg.data(), ref.data(), ref.numel());
  check(e_gc < kTol && e_gt < kTol, fmt("encoder hidden states (batch 2): GPU vs CPU %.1e, GPU vs transformers %.1e", e_gc, e_gt));

  nn::WhisperCrossKv kv = nn::build_whisper_cross_kv(c);
  std::vector<int> keep(kv.v);
  keep.insert(keep.end(), kv.k.begin() + 1, kv.k.end());
  Ex kc(kv.g, kv.k[0], keep, nullptr), kg(kv.g, kv.k[0], keep, g_dev);
  nn::load_whisper_params(st, c, kv.g, kv.params, [&](int n, Tensor&& t) { Tensor u = t; kc.param(n, std::move(t)); kg.param(n, std::move(u)); });
  kc.input(kv.enc, ref);
  kg.input(kv.enc, ref);
  kc.run();
  kg.run();
  double wk = 0, wt = 0;
  for (int l = 0; l < c.dec_layers; ++l) {
    for (int which = 0; which < 2; ++which) {
      const int node = which == 0 ? kv.k[static_cast<size_t>(l)] : kv.v[static_cast<size_t>(l)];
      const Tensor a = kc.read(node), b = kg.read(node), t = gold.tensor((which == 0 ? "cross_k." : "cross_v.") + std::to_string(l));
      wk = std::max(wk, wfx::scaled_err(b.data(), a.data(), a.numel()));
      wt = std::max(wt, wfx::scaled_err(b.data(), t.data(), t.numel()));
    }
  }
  check(wk < kTol && wt < kTol, fmt("cross-attention K / V of every layer: GPU vs CPU %.1e, GPU vs transformers %.1e", wk, wt));

  nn::WhisperConfig dcfg = c;
  dcfg.dec_len = 10;
  nn::WhisperDecoder dec = nn::build_whisper_decoder(dcfg);
  Ex dc(dec.g, dec.logits, {}, nullptr), dg(dec.g, dec.logits, {}, g_dev);
  nn::load_whisper_params(st, dcfg, dec.g, dec.params, [&](int n, Tensor&& t) { Tensor u = t; dc.param(n, std::move(t)); dg.param(n, std::move(u)); });
  const Tensor ids = gold.tensor("dec_ids");
  Tensor ids20({20});
  std::copy(ids.data(), ids.data() + 20, ids20.data());
  for (Ex* e : {&dc, &dg}) { e->input(dec.enc, ref); e->input(dec.ids, ids20); e->run(); }
  const Tensor lc = dc.read(dec.logits), lg = dg.read(dec.logits), lt = gold.tensor("dec_logits");
  const double d_gc = wfx::scaled_err(lg.data(), lc.data(), lc.numel()), d_gt = wfx::scaled_err(lg.data(), lt.data(), lt.numel());
  check(d_gc < kTol && d_gt < kTol, fmt("teacher-forced decoder logits (batch 2, 10 tokens): GPU vs CPU %.1e, GPU vs transformers %.1e", d_gc, d_gt));
}

// the generations of the fixture through the GPU pipeline (the executors and the caches are reused, so stale entries are exercised)
static void test_fixture_greedy(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  const nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  const nn::WhisperTokens tokens = nn::read_whisper_tokens(gold.model_dir(), c);
  const nn::WhisperRules rules = nn::make_whisper_rules(tokens, c.vocab);
  Pipe gpu(c, c.max_target, g_dev, safetensors_loader(st)), cpu(c, c.max_target, nullptr, safetensors_loader(st));
  int strict = 0, tolerated = 0, bad = 0, picks = 0;
  double worst_logits = 0, worst_tol_margin = 0;
  for (const wfx::Gen& g : gold.gens) {
    const Tensor mel = gold.tensor(g.mel);
    gpu.cross(gpu.encode(mel));
    cpu.cross(cpu.encode(mel));
    std::vector<int> expect = g.tokens;
    if (g.stopped_by_eos) expect.push_back(tokens.eos);
    std::vector<int> fed = g.prompt;
    fed.insert(fed.end(), g.tokens.begin(), g.tokens.end());
    for (size_t i = 0; i < fed.size(); ++i) {
      const float* a = gpu.step(fed[i], static_cast<int>(i));
      const float* b = cpu.step(fed[i], static_cast<int>(i));
      if (i + 1 < g.prompt.size()) continue;  // no pick before the whole prompt is fed
      const size_t n = i + 1 - g.prompt.size();
      worst_logits = std::max(worst_logits, wfx::scaled_err(a, b, static_cast<size_t>(c.vocab)));
      if (n >= expect.size()) continue;
      const int pg = nn::whisper_pick(a, rules, n == 0), pc = nn::whisper_pick(b, rules, n == 0);
      ++picks;
      if (pc != expect[n]) { ++bad; continue; }  // the CPU path must reproduce transformers exactly (fp32): a failure here is a bug of the test data
      if (pg == pc) { ++strict; continue; }
      const double m = norm_margin(b, rules, n == 0);
      if (m < 0.05) { ++tolerated; worst_tol_margin = std::max(worst_tol_margin, m); } else { ++bad; }
    }
  }
  check(bad == 0 && picks > 30, fmt("greedy picks of the %.0f fixture generations on the GPU: %.0f", static_cast<double>(gold.gens.size()), picks) +
                                    fmt(" (%.0f identical to transformers, ", strict) + fmt("%.0f flipped only where the top two logits differ by < 5%%, ", tolerated) + fmt("%.0f wrong)", bad));
  check(worst_logits < 3e-2, fmt("decode-step logits GPU vs CPU over all generations: scaled max error %.1e", worst_logits));
}

// ================================================================================================================================
// 2. transcribe() on a random checkpoint
// ================================================================================================================================
static std::vector<float> synth(double seconds, double f0 = 150.0) {
  const size_t n = static_cast<size_t>(seconds * 16000);
  std::vector<float> x(n);
  double ph = 0;
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / 16000;
    ph += 2 * 3.14159265358979 * (f0 + 40 * std::sin(2 * 3.14159265358979 * 0.9 * t)) / 16000;
    x[i] = static_cast<float>(0.35 * (0.5 + 0.5 * std::sin(2 * 3.14159265358979 * 2.5 * t)) * (std::sin(ph) + 0.4 * std::sin(3 * ph)));
  }
  return x;
}

struct RefWin { std::vector<int> tokens; bool eos = false; std::vector<double> margin; };
struct Ref { std::string language; std::vector<RefWin> wins; };

// What the engine must produce, computed from the graphs directly (CPU executor, fp32): the mel of the whole recording + 30 s of silence,
// 30 s windows, language detection on the first window, prompt, rules; the cache holds max_target positions (the engine sizes it smaller).
static Ref reference(const std::string& dir, const std::vector<float>& pcm, std::string language, const std::string& task, int max_new) {
  const nn::WhisperConfig c = nn::read_whisper_config(dir);
  const io::WhisperTokenizer tok = io::WhisperTokenizer::from_dir(dir);
  const nn::WhisperTokens tokens = nn::read_whisper_tokens(dir, c, [&](const std::string& t) { return tok.token_id(t); });
  const nn::WhisperRules rules = nn::make_whisper_rules(tokens, c.vocab);
  const io::SafetensorsFile st(dir + "/model.safetensors");
  Pipe p(c, c.max_target, nullptr, safetensors_loader(st));
  const int F = c.mel_frames();
  const int content = static_cast<int>(pcm.size() / 160);
  const int windows = std::max(1, (content + F - 1) / F);
  std::vector<float> padded = pcm;
  padded.resize(pcm.size() + 480000, 0.0f);
  const io::AudioFeatures mel = io::MelSpectrogram(c.n_mels == 128 ? io::MelConfig::whisper128() : io::MelConfig::whisper80()).compute(padded);
  Ref ref;
  if (!tokens.multilingual) language.clear();
  for (int w = 0; w < windows; ++w) {
    Tensor m({1, c.n_mels, F});
    for (int r = 0; r < c.n_mels; ++r)
      for (int t = 0; t < F; ++t) m[static_cast<size_t>(r) * F + t] = mel.at(r, w * F + t);
    p.cross(p.encode(m));
    if (w == 0 && tokens.multilingual && language.empty()) language = nn::whisper_detect_language(p.step(tokens.sot, 0), tokens, c.vocab);
    const std::vector<int> prefix = nn::whisper_prefix(tokens, language, task);
    std::vector<double> step_margin;
    auto step = [&](int tk, int pos) -> const float* {
      const float* lg = p.step(tk, pos);
      step_margin.push_back(norm_margin(lg, rules, static_cast<size_t>(pos) + 1 == prefix.size()));
      return lg;
    };
    const nn::WhisperDecodeResult r = nn::whisper_greedy_decode(rules, prefix, max_new, c.max_target, step);
    RefWin rw;
    rw.tokens = r.tokens;
    rw.eos = r.stopped_by_eos;
    for (size_t i = prefix.size() - 1; i < step_margin.size(); ++i) rw.margin.push_back(step_margin[i]);
    ref.wins.push_back(std::move(rw));
  }
  ref.language = language;
  return ref;
}

struct Run {
  eng::WhisperResult r;
  std::vector<eng::Event> events;
  std::string streamed, error;
  bool ok() const { return error.empty(); }
};
static Run run_engine(eng::Session* s, const eng::WhisperSpec& sp, eng::Control* ctl = nullptr, const std::function<void(const eng::Event&)>& hook = {}) {
  Run run;
  eng::Control local;
  eng::Control& c = ctl ? *ctl : local;
  try {
    run.r = eng::transcribe(s, sp, [&](const eng::Event& e) {
      run.events.push_back(e);
      if (e.kind == eng::Event::Kind::Token) run.streamed += e.text;
      if (hook) hook(e);
    }, c);
  } catch (const std::exception& e) {
    run.error = e.what();
  }
  return run;
}

// compares the tokens of an engine run with the reference: identical, or (tolerance > 0) different only after a near tie
static bool same_tokens(const eng::WhisperResult& r, const Ref& ref, double tolerance, std::string* why = nullptr) {
  if (r.windows.size() != ref.wins.size()) { if (why) *why = "window count " + std::to_string(r.windows.size()) + " vs " + std::to_string(ref.wins.size()); return false; }
  for (size_t w = 0; w < ref.wins.size(); ++w) {
    std::vector<int> a = r.windows[w].tokens, b = ref.wins[w].tokens;
    if (r.windows[w].stopped_by_eos) a.push_back(-2);
    if (ref.wins[w].eos) b.push_back(-2);
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    if (i == n && a.size() == b.size()) continue;
    if (tolerance > 0 && i < n && i < ref.wins[w].margin.size() && ref.wins[w].margin[i] < tolerance) continue;  // a near tie flipped: what follows is a different text
    if (why) *why = "window " + std::to_string(w) + " differs at token " + std::to_string(i) + (i < ref.wins[w].margin.size() ? fmt(" (reference margin %.3f)", ref.wins[w].margin[i]) : "");
    return false;
  }
  return true;
}

static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void spit(const std::string& path, const std::string& body) {
  std::ofstream f(path, std::ios::binary);
  f << body;
}
static void copy_model(const std::string& from, const std::string& to) {
  fs::create_directories(to);
  for (const auto& e : fs::directory_iterator(from)) fs::copy_file(e.path(), fs::path(to) / e.path().filename(), fs::copy_options::overwrite_existing);
}
static bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

static void test_engine(const std::string& model, const std::string& tmp, eng::Session* sess, const char* label) {
  std::printf("-- transcribe() on %s\n", label);
  const double tol = sess ? 0.05 : 0.0;  // the GPU keeps weights in fp16: a flipped near tie is accepted there
  auto name = [&](const std::string& s) { return std::string(label) + ": " + s; };
  const std::vector<float> pcm7 = synth(7.0);

  // --- one window, language given, with all events
  eng::WhisperSpec sp;
  sp.model_dir = model;
  sp.pcm = pcm7;
  sp.language = "ar";
  sp.max_new_tokens = 12;
  Run a = run_engine(sess, sp);
  check(a.ok(), name("transcribe runs: " + a.error));
  if (!a.ok()) return;
  const Ref ref_ar = reference(model, pcm7, "ar", "transcribe", 12);
  std::string why;
  check(same_tokens(a.r, ref_ar, tol, &why), name("tokens equal the reference (graphs, mel of the whole padded recording, prompt, rules)" + (why.empty() ? "" : ": " + why)));
  check(a.r.windows.size() == 1 && a.r.language == "ar" && a.r.windows[0].start_s == 0.0 && std::fabs(a.r.windows[0].end_s - 7.0) < 1e-9 && std::fabs(a.r.audio_s - 7.0) < 1e-9,
        name(fmt("one window of the 7 s recording: [%.2f, %.2f] s", a.r.windows[0].start_s, a.r.windows[0].end_s)));
  const io::WhisperTokenizer tok = io::WhisperTokenizer::from_dir(model);
  size_t a0 = 0, b0 = 0;
  const std::string win_text = a.r.windows[0].text;
  check(win_text == tok.decode(a.r.windows[0].tokens, true), name("window text == tokenizer.decode(tokens, skip_special_tokens)"));
  b0 = win_text.size();
  while (a0 < b0 && std::isspace(static_cast<unsigned char>(win_text[a0]))) ++a0;
  while (b0 > a0 && std::isspace(static_cast<unsigned char>(win_text[b0 - 1]))) --b0;
  check(a.r.text == win_text.substr(a0, b0 - a0), name("result text = the window text without leading / trailing whitespace"));
  check(a.r.windows[0].tokens.size() <= 12 && (a.r.windows[0].hit_limit != a.r.windows[0].stopped_by_eos) && a.r.tokens == static_cast<int>(a.r.windows[0].tokens.size()),
        name(fmt("%.0f tokens, hit_limit xor stopped_by_eos", static_cast<double>(a.r.windows[0].tokens.size()))));
  // the begin-suppress rule: the first generated token is never the end token, and nothing from suppress_tokens ever appears
  bool allowed = true;
  for (int t : a.r.windows[0].tokens) allowed = allowed && t >= 0 && t < 256;
  check(allowed && !a.r.windows[0].tokens.empty(), name("generated tokens are byte tokens only (specials and timestamps are suppressed by generation_config.json)"));
  // steps: the prompt (4 tokens) + all generated tokens but the last (it is never fed back)
  const int want_steps = 4 + static_cast<int>(a.r.windows[0].tokens.size()) - (a.r.windows[0].stopped_by_eos ? 0 : 1);
  check(a.r.decode_steps == want_steps, name(fmt("decode steps %.0f == prompt 4 + generated tokens - 1 (the last token is never fed back; an end token is not a generated token)", a.r.decode_steps)));
  check(a.r.encoder_ms > 0 && a.r.decode_ms > 0 && a.r.ms_per_step > 0 && a.r.load_s >= 0 && a.r.peak_mb > 0, name(fmt("timings: encoder %.1f ms, decode %.2f ms/step, peak %.0f MB", a.r.encoder_ms, a.r.ms_per_step, a.r.peak_mb)));
  // events
  std::vector<std::string> stages;
  int progress = 0, results = 0, logs = 0;
  for (const eng::Event& e : a.events) {
    if (e.kind == eng::Event::Kind::Stage) stages.push_back(e.text);
    if (e.kind == eng::Event::Kind::Progress) { ++progress; if (e.step != 1 || e.steps != 1) progress += 100; }
    if (e.kind == eng::Event::Kind::Result) { ++results; if (e.text != a.r.text) results += 100; }
    if (e.kind == eng::Event::Kind::Log) ++logs;
  }
  check(stages == std::vector<std::string>({"load", "transcribe", "done"}) && progress == 1 && results == 1 && logs >= 2, name("events: stages load, transcribe, done; one Progress (1 of 1); one Result with the text; log lines"));
  check(a.streamed == win_text, name("the Token events add up to the window text"));
  // determinism
  Run a2 = run_engine(sess, sp);
  check(a2.ok() && a2.r.text == a.r.text && a2.r.windows[0].tokens == a.r.windows[0].tokens, name("a second run gives the same tokens (deterministic)"));

  // --- language detection and the names of languages
  eng::WhisperSpec dsp = sp;
  dsp.language.clear();
  Run d = run_engine(sess, dsp);
  const Ref ref_auto = reference(model, pcm7, "", "transcribe", 12);
  check(d.ok() && (sess ? true : d.r.language == ref_auto.language) && !d.r.language.empty(), name("language detected on the first window: \"" + d.r.language + "\" (reference \"" + ref_auto.language + "\")"));
  if (!sess) check(same_tokens(d.r, ref_auto, 0, &why), name("tokens with a detected language equal the reference" + (why.empty() ? "" : ": " + why)));
  bool log_detected = false;
  for (const eng::Event& e : d.events) log_detected = log_detected || (e.kind == eng::Event::Kind::Log && contains(e.text, "detected language: " + d.r.language));
  check(log_detected, name("the detected language is logged"));
  eng::WhisperSpec nsp = sp;
  nsp.language = "Arabic";
  Run nm = run_engine(sess, nsp);
  check(nm.ok() && nm.r.language == "ar" && nm.r.windows[0].tokens == a.r.windows[0].tokens, name("language given by name (\"Arabic\") == by code"));
  eng::WhisperSpec tsp = sp;
  tsp.task = "translate";
  Run tr = run_engine(sess, tsp);
  const Ref ref_tr = reference(model, pcm7, "ar", "translate", 12);
  check(tr.ok() && same_tokens(tr.r, ref_tr, tol, &why), name("task translate: tokens equal the reference" + (why.empty() ? "" : ": " + why)));

  // --- windows: 65 s -> 3 windows, 30 s exactly -> 1, 30 s + 10 ms -> 2
  const std::vector<float> pcm65 = synth(65.0, 130.0);
  eng::WhisperSpec lsp = sp;
  lsp.pcm = pcm65;
  lsp.max_new_tokens = 6;
  Run lg = run_engine(sess, lsp);
  const Ref ref_lg = reference(model, pcm65, "ar", "transcribe", 6);
  check(lg.ok() && lg.r.windows.size() == 3 && ref_lg.wins.size() == 3, name("65 s of audio -> 3 windows"));
  check(lg.ok() && same_tokens(lg.r, ref_lg, tol, &why), name("tokens of all 3 windows equal the reference" + (why.empty() ? "" : ": " + why)));
  if (lg.ok() && lg.r.windows.size() == 3) {
    check(lg.r.windows[1].start_s == 30.0 && lg.r.windows[1].end_s == 60.0 && lg.r.windows[2].start_s == 60.0 && std::fabs(lg.r.windows[2].end_s - 65.0) < 1e-9, name("window times: [0,30] [30,60] [60,65]: no overlap"));
    int prog = 0;
    for (const eng::Event& e : lg.events) if (e.kind == eng::Event::Kind::Progress && e.step == prog + 1 && e.steps == 3) ++prog;
    check(prog == 3, name("Progress events 1/3, 2/3, 3/3"));
    std::string joined;
    for (const auto& w : lg.r.windows) joined += w.text;
    size_t i0 = 0, i1 = joined.size();
    while (i0 < i1 && std::isspace(static_cast<unsigned char>(joined[i0]))) ++i0;
    while (i1 > i0 && std::isspace(static_cast<unsigned char>(joined[i1 - 1]))) --i1;
    check(lg.r.text == joined.substr(i0, i1 - i0), name("result text = the window texts joined"));
  }
  eng::WhisperSpec e30 = sp;
  e30.pcm = synth(30.0);
  e30.max_new_tokens = 3;
  Run r30 = run_engine(sess, e30);
  e30.pcm.resize(480000 + 160, 0.01f);
  Run r30b = run_engine(sess, e30);
  check(r30.ok() && r30.r.windows.size() == 1 && r30b.ok() && r30b.r.windows.size() == 2, name("exactly 30 s -> 1 window, 30 s + 10 ms -> 2 windows"));

  // --- WAV input: stereo 44.1 kHz is mixed down and resampled; the same samples as 16 kHz mono give the same tokens
  std::vector<float> st(44100 * 2 * 2);
  for (size_t i = 0; i < 44100 * 2; ++i) {
    const double t = static_cast<double>(i) / 44100;
    const float v = static_cast<float>(0.3 * std::sin(2 * 3.14159265 * 220 * t) * (0.6 + 0.4 * std::sin(2 * 3.14159265 * 3 * t)));
    st[2 * i] = v;
    st[2 * i + 1] = v;
  }
  const std::string wav = tmp + "/stereo44.wav";
  io::write_wav16(wav, st, 44100, 2);
  eng::WhisperSpec wsp;
  wsp.model_dir = model;
  wsp.wav = wav;
  wsp.language = "en";
  wsp.max_new_tokens = 6;
  Run w = run_engine(sess, wsp);
  io::Wav rd = io::read_wav(wav);
  const std::vector<float> mono16 = io::resample(io::mixdown_mono(rd), rd.sample_rate, 16000);
  eng::WhisperSpec psp = wsp;
  psp.wav.clear();
  psp.pcm = mono16;
  Run pw = run_engine(sess, psp);
  check(w.ok() && pw.ok() && std::fabs(w.r.audio_s - 2.0) < 1e-3 && w.r.windows[0].tokens == pw.r.windows[0].tokens, name("stereo 44.1 kHz WAV (2 s) == the same samples mixed to mono and resampled to 16 kHz"));
  eng::WhisperSpec p8 = psp;
  p8.pcm.assign(8000, 0.0f);
  p8.pcm_rate = 8000;
  Run r8 = run_engine(sess, p8);
  check(r8.ok() && std::fabs(r8.r.audio_s - 1.0) < 1e-3, name("pcm at 8 kHz is resampled (1 s)"));
  eng::WhisperSpec nan_sp = psp;
  nan_sp.pcm = synth(1.0);
  nan_sp.pcm[100] = NAN;
  nan_sp.pcm[200] = INFINITY;
  Run rn = run_engine(sess, nan_sp);
  check(rn.ok() && rn.r.windows.size() == 1, name("NaN / Inf samples are replaced by silence, not propagated"));

  // --- cancel and pause
  {
    eng::Control c;
    c.cancel();
    Run rc = run_engine(sess, sp, &c);
    check(rc.ok() && rc.r.cancelled && rc.r.windows.empty() && rc.r.text.empty(), name("cancelled before the first window: no windows, no text"));
    eng::Control c2;
    Run rc2 = run_engine(sess, sp, &c2, [&](const eng::Event& e) { if (e.kind == eng::Event::Kind::Token) c2.cancel(); });
    check(rc2.ok() && rc2.r.cancelled && rc2.r.windows.size() == 1 && rc2.r.windows[0].tokens.size() < 12 && !rc2.r.windows[0].tokens.empty(), name(fmt("cancelled on the first streamed token: %.0f tokens kept", static_cast<double>(rc2.r.windows[0].tokens.size()))));
    eng::Control c3;
    c3.pause();
    const double t0 = now_ms();
    bool resumed = false;
    Run rc3 = run_engine(sess, sp, &c3, [&](const eng::Event& e) {
      if (e.kind == eng::Event::Kind::Stage && e.text == "transcribe" && !resumed) {
        resumed = true;
        std::thread([&c3] { std::this_thread::sleep_for(std::chrono::milliseconds(350)); c3.resume(); }).detach();
      }
    });
    check(rc3.ok() && !rc3.r.cancelled && rc3.r.windows[0].tokens == a.r.windows[0].tokens && now_ms() - t0 >= 300, name("paused until resumed from another thread, then finished with the same tokens"));
  }

  // --- limits and options
  eng::WhisperSpec m1 = sp;
  m1.max_new_tokens = 1;
  Run r1 = run_engine(sess, m1);
  check(r1.ok() && r1.r.windows[0].tokens.size() == 1 && r1.r.decode_steps == 4, name("max_new_tokens 1: one token after the 4 prompt steps"));
  eng::WhisperSpec big = sp;
  big.max_new_tokens = 100000;
  big.pcm = synth(1.0);
  Run rb = run_engine(sess, big);
  bool clamped = false;
  for (const eng::Event& e : rb.events) clamped = clamped || (e.kind == eng::Event::Kind::Log && contains(e.text, "max_new_tokens"));
  check(rb.ok() && clamped && rb.r.windows[0].tokens.size() <= 445, name(fmt("max_new_tokens above the checkpoint's limit is clamped and logged (%.0f tokens)", static_cast<double>(rb.r.windows[0].tokens.size()))));

  // --- English-only checkpoint: no language, no task token
  const std::string en_dir = tmp + "/model_en";
  copy_model(model, en_dir);
  {
    std::string suppress;
    for (int i = 257; i < 1864; ++i) suppress += (i > 257 ? "," : "") + std::to_string(i);
    spit(en_dir + "/generation_config.json", "{\"decoder_start_token_id\":257,\"eos_token_id\":256,\"no_timestamps_token_id\":362,\"is_multilingual\":false,\"suppress_tokens\":[" + suppress + "],\"begin_suppress_tokens\":[256]}");
  }
  eng::WhisperSpec esp = sp;
  esp.model_dir = en_dir;
  esp.language.clear();
  Run re = run_engine(sess, esp);
  const Ref ref_en = reference(en_dir, pcm7, "", "transcribe", 12);
  check(re.ok() && re.r.language.empty() && same_tokens(re.r, ref_en, tol, &why), name("English-only checkpoint: prompt <|startoftranscript|> <|notimestamps|>, no language" + (why.empty() ? "" : ": " + why)));
  check(re.ok() && re.r.decode_steps == 2 + static_cast<int>(re.r.windows[0].tokens.size()) - (re.r.windows[0].stopped_by_eos ? 0 : 1), name(fmt("English-only: %.0f decode steps (prompt of 2)", re.r.decode_steps)));
  eng::WhisperSpec esp2 = esp;
  esp2.language = "ar";
  Run re2 = run_engine(sess, esp2);
  check(!re2.ok(), name("English-only checkpoint with --language ar is refused: " + re2.error));
  eng::WhisperSpec esp3 = esp;
  esp3.task = "translate";
  check(!run_engine(sess, esp3).ok(), name("English-only checkpoint with task translate is refused"));

  // --- errors (each a readable runtime_error before any heavy work, nothing printed, nothing left behind)
  auto expect_error = [&](const std::string& what, const eng::WhisperSpec& s, const std::string& needle) {
    Run r = run_engine(sess, s);
    check(!r.ok() && contains(r.error, needle), name("error: " + what + (r.ok() ? " (no error!)" : " -> " + r.error.substr(0, 110))));
  };
  { eng::WhisperSpec s = sp; s.model_dir.clear(); expect_error("no model folder", s, "model folder"); }
  { eng::WhisperSpec s = sp; s.pcm.clear(); expect_error("no audio", s, "audio"); }
  { eng::WhisperSpec s = sp; s.max_new_tokens = 0; expect_error("max_new_tokens 0", s, "max_new_tokens"); }
  { eng::WhisperSpec s = sp; s.max_audio_s = 0; expect_error("max_audio_s 0", s, "max_audio_s"); }
  { eng::WhisperSpec s = sp; s.max_audio_s = 5; expect_error("audio above the limit", s, "limit"); }
  { eng::WhisperSpec s = sp; s.language = "klingon"; expect_error("unknown language", s, "unknown language"); }
  { eng::WhisperSpec s = sp; s.task = "dance"; expect_error("unknown task", s, "task"); }
  { eng::WhisperSpec s = sp; s.pcm_rate = 0; expect_error("sample rate 0", s, "sample rate"); }
  { eng::WhisperSpec s = sp; s.pcm.clear(); s.wav = tmp + "/does_not_exist.wav"; expect_error("missing WAV", s, "does_not_exist"); }
  { eng::WhisperSpec s = sp; s.model_dir = tmp + "/no_such_model"; expect_error("missing model folder", s, "no_such_model"); }
  {
    spit(tmp + "/garbage.wav", "RIFF this is not a wave file at all");
    eng::WhisperSpec s = sp; s.pcm.clear(); s.wav = tmp + "/garbage.wav"; expect_error("garbage WAV", s, "garbage.wav");
    io::write_wav16(tmp + "/empty.wav", std::vector<float>{}, 16000, 1);
    s.wav = tmp + "/empty.wav"; expect_error("WAV without samples", s, "");
  }
  {
    const std::string bad = tmp + "/model_bad";
    copy_model(model, bad);
    eng::WhisperSpec s = sp;
    s.model_dir = bad;
    std::string cfg = slurp(bad + "/config.json");
    std::string c100 = cfg;
    c100.replace(c100.find("\"num_mel_bins\":80"), 17, "\"num_mel_bins\":100");
    spit(bad + "/config.json", c100);
    expect_error("100 mel bins (no such front end)", s, "mel");
    std::string small_vocab = cfg;
    const size_t at = small_vocab.find("\"vocab_size\":");
    small_vocab.replace(at, small_vocab.find(',', at) - at, "\"vocab_size\":300");
    spit(bad + "/config.json", small_vocab);
    expect_error("tokenizer larger than the model's vocabulary", s, "tokenizer");
    spit(bad + "/config.json", cfg);
    fs::remove(bad + "/model.safetensors");
    expect_error("missing model.safetensors", s, "model.safetensors");
    copy_model(model, bad);
    fs::remove(bad + "/vocab.json");
    expect_error("missing tokenizer files", s, "vocab");
    copy_model(model, bad);
    std::string weights = slurp(bad + "/model.safetensors");
    spit(bad + "/model.safetensors", weights.substr(0, weights.size() / 2));
    expect_error("truncated model.safetensors", s, "");
  }
}

// ================================================================================================================================
// 3. the command line, in-process
// ================================================================================================================================
struct Cli { int code = -1; std::string out, err; };
static Cli cli(const std::vector<std::string>& args) {
  std::ostringstream o, e;
  Cli r;
  r.code = eng::whisper_cli(args, o, e);
  r.out = o.str();
  r.err = e.str();
  return r;
}
static std::string line_after(const std::string& s, const std::string& key) {
  const size_t p = s.find(key);
  if (p == std::string::npos) return "";
  const size_t from = p + key.size(), e = s.find('\n', from);
  return s.substr(from, e == std::string::npos ? std::string::npos : e - from);
}

static void test_cli(const std::string& tmp, bool gpu) {
  std::printf("-- command line\n");
  const std::string m = tmp + "/cli_model";
  Cli mk = cli({"make-tiny-whisper", "--out", m, "--seed", "7", "--d-model", "32", "--layers", "1", "--heads", "2"});
  check(mk.code == 0 && contains(mk.out, "wrote a random Whisper checkpoint") && fs::exists(m + "/model.safetensors") && fs::exists(m + "/vocab.json") && fs::exists(m + "/generation_config.json"), "make-tiny-whisper writes a checkpoint");
  Cli mk2 = cli({"make-tiny-whisper", "--out", tmp + "/cli_model2", "--seed", "7", "--d-model", "32", "--layers", "1", "--heads", "2"});
  Cli mk3 = cli({"make-tiny-whisper", "--out", tmp + "/cli_model3", "--seed", "8", "--d-model", "32", "--layers", "1", "--heads", "2"});
  check(slurp(m + "/model.safetensors") == slurp(tmp + "/cli_model2/model.safetensors") && slurp(m + "/model.safetensors") != slurp(tmp + "/cli_model3/model.safetensors") && mk2.code == 0 && mk3.code == 0,
        "make-tiny-whisper: the same seed gives the same file, another seed another one");
  {
    const nn::WhisperConfig c = nn::read_whisper_config(m);
    check(c.d_model == 32 && c.enc_layers == 1 && c.enc_heads == 2 && c.vocab == 1864 && c.n_mels == 80, "the written config.json is read back by the loader");
    const io::SafetensorsFile st(m + "/model.safetensors");
    nn::WhisperEncoder enc = nn::build_whisper_encoder(c);
    bool all = true;
    nn::load_whisper_params(st, c, enc.g, enc.params, [&](int, Tensor&& t) { for (size_t i = 0; i < t.numel(); ++i) all = all && std::isfinite(t[i]); });
    check(all, "every written weight is finite and the encoder graph loads");
  }

  const std::string dev_flag = gpu ? "gpu" : "cpu";
  Cli t = cli({"transcribe", "--model", m, "--tone", "4", "--device", dev_flag, "--max-new", "8"});
  check(t.code == 0 && contains(t.out, "device: ") && contains(t.out, "audio: 4.0 s in 1 window of 30 s") && contains(t.out, "transcript:") && contains(t.out, "windows: 1") &&
            contains(t.out, " ms per window") && contains(t.out, " ms per step (") && contains(t.out, "peak memory: ") && t.err.empty(),
        "transcribe --tone 4 --device " + dev_flag + ": prints device, audio, language, transcript, windows, encoder and decode timing, peak memory");
  std::printf("      (output of a random checkpoint: the text is meaningless)\n");
  {
    std::istringstream is(t.out);
    std::string l;
    while (std::getline(is, l)) std::printf("      | %s\n", l.c_str());
  }
  Cli t2 = cli({"transcribe", "--model", m, "--tone", "4", "--device", dev_flag, "--max-new", "8"});
  check(t2.code == 0 && line_after(t.out, "transcript:\n") == line_after(t2.out, "transcript:\n") && line_after(t.out, "language: ") == line_after(t2.out, "language: "), "the same command twice gives the same language and text");

  // a stereo 22.05 kHz WAV written by this test, language given, translate, JSON and streaming
  std::vector<float> st(22050 * 3 * 2);
  for (size_t i = 0; i < 22050 * 3; ++i) {
    const double tt = static_cast<double>(i) / 22050;
    st[2 * i] = static_cast<float>(0.3 * std::sin(2 * 3.14159265 * 300 * tt) * (0.5 + 0.5 * std::sin(2 * 3.14159265 * 2 * tt)));
    st[2 * i + 1] = st[2 * i] * 0.5f;
  }
  const std::string wav = tmp + "/cli.wav", json = tmp + "/cli.json";
  io::write_wav16(wav, st, 22050, 2);
  Cli w = cli({"transcribe", "--model", m, "--wav", wav, "--language", "ar", "--task", "translate", "--max-new", "10", "--device", dev_flag, "--stream", "1", "--json", json});
  check(w.code == 0 && contains(w.out, "audio: 3.0 s in 1 window") && contains(w.out, "language: ar"), "transcribe --wav (stereo 22.05 kHz) --language ar --task translate --stream 1");
  const io::Json j = io::parse_json(slurp(json));
  const io::Json* toks = j.get("windows") && !j.get("windows")->a.empty() ? j.get("windows")->a[0].get("tokens") : nullptr;
  check(j.get("text") && j.get("language") && j.get("language")->s == "ar" && toks && static_cast<int>(toks->a.size()) == static_cast<int>(j.num("tokens", -1)) && j.num("audio_s", 0) > 2.99 && j.num("audio_s", 0) < 3.01 &&
            j.num("peak_mb", 0) > 0 && j.num("ms_per_step", 0) > 0,
        "--json: text, language, tokens, audio_s, peak_mb, ms_per_step are written and parse back");
  if (j.get("text")) check(contains(w.out, j.get("text")->s) || j.get("text")->s.empty(), "the JSON text is what the console printed");
  Cli lw = cli({"transcribe", "--model", m, "--tone", "65", "--device", "cpu", "--max-new", "4", "--language", "en"});
  check(lw.code == 0 && contains(lw.out, "in 3 windows") && contains(lw.out, "windows: 3"), "a 65 s recording is 3 windows");

  // errors and exit codes
  auto fails = [&](const std::string& what, const std::vector<std::string>& args, const std::string& needle) {
    Cli r = cli(args);
    check(r.code == 1 && contains(r.err, "error:") && contains(r.err, needle) && !contains(r.out, "transcript:"), "CLI error: " + what + (r.code == 1 ? "" : " (exit " + std::to_string(r.code) + ")") + " -> " + r.err.substr(0, std::min<size_t>(r.err.size(), 90)));
  };
  fails("no arguments", {}, "usage");
  fails("unknown command", {"transcribe-all"}, "unknown command");
  fails("no --model", {"transcribe", "--tone", "1"}, "--model");
  fails("neither --wav nor --tone", {"transcribe", "--model", m}, "exactly one");
  fails("both --wav and --tone", {"transcribe", "--model", m, "--wav", wav, "--tone", "1"}, "exactly one");
  fails("unknown option", {"transcribe", "--model", m, "--tone", "1", "--turbo", "1"}, "--turbo");
  fails("option without value", {"transcribe", "--model", m, "--tone"}, "missing value");
  fails("bare word", {"transcribe", "--model", m, "tone"}, "unexpected argument");
  fails("--max-new abc", {"transcribe", "--model", m, "--tone", "1", "--max-new", "abc"}, "--max-new");
  fails("--max-new 0", {"transcribe", "--model", m, "--tone", "1", "--max-new", "0"}, "--max-new");
  fails("--max-new 1.5", {"transcribe", "--model", m, "--tone", "1", "--max-new", "1.5"}, "whole number");
  fails("--tone nan", {"transcribe", "--model", m, "--tone", "nan"}, "--tone");
  fails("--tone 0", {"transcribe", "--model", m, "--tone", "0"}, "--tone");
  fails("--device tpu", {"transcribe", "--model", m, "--tone", "1", "--device", "tpu"}, "--device");
  fails("--task dance", {"transcribe", "--model", m, "--tone", "1", "--task", "dance"}, "--task");
  fails("--language klingon", {"transcribe", "--model", m, "--tone", "1", "--device", "cpu", "--language", "klingon"}, "unknown language");
  fails("missing wav", {"transcribe", "--model", m, "--wav", tmp + "/nope.wav", "--device", "cpu"}, "nope.wav");
  fails("missing model", {"transcribe", "--model", tmp + "/nope", "--tone", "1", "--device", "cpu"}, "nope");
  fails("make-tiny-whisper without --out", {"make-tiny-whisper"}, "--out");
  fails("make-tiny-whisper heads", {"make-tiny-whisper", "--out", tmp + "/x", "--d-model", "30", "--heads", "4"}, "multiple");
  fails("make-tiny-whisper mels", {"make-tiny-whisper", "--out", tmp + "/x", "--mels", "100"}, "--mels");
}

// ================================================================================================================================
// 4. fuzzing the WAV reader through transcribe()
// ================================================================================================================================
static void test_wav_fuzz(const std::string& model, const std::string& tmp) {
  std::printf("-- fuzz: mutated WAV files through transcribe()\n");
  std::vector<float> base(8000 * 2);
  for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<float>(0.3 * std::sin(0.05 * static_cast<double>(i)));
  const std::vector<uint8_t> good = io::wav16_bytes(base.data(), base.size(), 16000, 2);
  std::mt19937 rng(20240229);
  const std::string path = tmp + "/fuzz.wav";
  int ran = 0, refused = 0, other = 0;
  double worst_s = 0;
  const int iters = std::getenv("AIC_FUZZ_ITERS") ? std::max(1, std::atoi(std::getenv("AIC_FUZZ_ITERS")) / 20) : 150;
  for (int it = 0; it < iters; ++it) {
    std::vector<uint8_t> b = good;
    const int kind = static_cast<int>(rng() % 6);
    if (kind == 0) { for (int k = 0, n = 1 + static_cast<int>(rng() % 4); k < n; ++k) b[rng() % 44] = static_cast<uint8_t>(rng()); }          // header bytes
    else if (kind == 1) { b.resize(rng() % b.size()); }                                                                                       // truncation
    else if (kind == 2) { for (int k = 0, n = 1 + static_cast<int>(rng() % 20); k < n; ++k) b[rng() % b.size()] = static_cast<uint8_t>(rng()); }  // anywhere
    else if (kind == 3) { const uint32_t rate = (rng() % 3 == 0) ? static_cast<uint32_t>(rng()) : 1 + static_cast<uint32_t>(rng() % 2000000); std::memcpy(&b[24], &rate, 4); }  // sample rate
    else if (kind == 4) { const uint16_t ch = static_cast<uint16_t>(rng() % 70000); std::memcpy(&b[22], &ch, 2); }                           // channels
    else { b.insert(b.begin() + 36, {'L', 'I', 'S', 'T', static_cast<uint8_t>(rng()), static_cast<uint8_t>(rng()), 0, 0}); }                 // odd chunk
    { std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size())); }
    eng::WhisperSpec s;
    s.model_dir = model;
    s.wav = path;
    s.language = "en";
    s.max_new_tokens = 2;
    s.max_audio_s = 120;
    const double t0 = now_ms();
    try {
      eng::Control c;
      const eng::WhisperResult r = eng::transcribe(nullptr, s, {}, c);
      if (std::isfinite(r.audio_s) && r.audio_s > 0 && !r.windows.empty()) ++ran; else ++other;
    } catch (const std::runtime_error&) {
      ++refused;
    } catch (...) {
      ++other;
    }
    worst_s = std::max(worst_s, (now_ms() - t0) / 1000);
  }
  check(other == 0, fmt("%.0f mutated WAV files: ", iters) + fmt("%.0f transcribed, ", ran) + fmt("%.0f refused with a readable error, ", refused) + fmt("%.0f anything else; slowest %.1f s", other, worst_s));
}

// ================================================================================================================================
// 5. real sizes (children of this test)
// ================================================================================================================================
struct Size { const char* name; int d, layers, heads; };
static const Size kSizes[] = {{"tiny", 384, 4, 6}, {"base", 512, 6, 8}, {"small", 768, 12, 12}};

static nn::WhisperConfig size_config(const Size& s) {
  nn::WhisperConfig c;
  c.vocab = 51865; c.n_mels = 80; c.d_model = s.d; c.enc_layers = s.layers; c.dec_layers = s.layers; c.enc_heads = s.heads; c.dec_heads = s.heads;
  c.enc_ffn = 4 * s.d; c.dec_ffn = 4 * s.d; c.max_source = 1500; c.max_target = 448;
  nn::validate_whisper_config(c);
  return c;
}

// prints one RESULT line: timings, VmHWM and a 16-value fingerprint of the encoder output
static int child_main(const std::string& kind, const std::string& size) {
  const Size* sz = nullptr;
  for (const Size& s : kSizes) if (size == s.name) sz = &s;
  if (!sz || (kind != "cpu" && kind != "gpu")) { std::fprintf(stderr, "bad child arguments\n"); return 3; }
  std::unique_ptr<cl::Device> dev;
  if (kind == "gpu") dev = std::make_unique<cl::Device>();
  nn::WhisperConfig c = size_config(*sz);
  if (const char* src = std::getenv("AIC_WHISPER_SRC")) { c.max_source = std::atoi(src); nn::validate_whisper_config(c); }  // experiments: another number of encoder frames (the GPU GEMM fast path needs a multiple of 8)
  const int ctx = 32;
  double t0 = now_ms();
  Pipe p(c, ctx, dev.get(), random_loader(5));
  const double load_ms = now_ms() - t0;
  const int frames = c.mel_frames();
  Tensor mel({1, 80, frames});
  for (int r = 0; r < 80; ++r)
    for (int t = 0; t < frames; ++t) mel[static_cast<size_t>(r) * static_cast<size_t>(frames) + static_cast<size_t>(t)] = 0.8f * std::sin(0.013f * static_cast<float>(r * 7 + 1) * static_cast<float>(t % 400)) - 0.2f;
  t0 = now_ms();
  Tensor h = p.encode(mel);
  const double enc_first = now_ms() - t0;
  const int reps = sz->d <= 384 ? (kind == "gpu" ? 3 : 2) : 0;  // more runs after the first one only where they are cheap
  double enc_mean = enc_first;
  if (reps > 0) {
    t0 = now_ms();
    for (int i = 0; i < reps; ++i) h = p.encode(mel);
    enc_mean = (now_ms() - t0) / reps;
  }
  size_t nonfinite = 0;
  for (size_t i = 0; i < h.numel(); ++i) nonfinite += !std::isfinite(h[i]);
  t0 = now_ms();
  p.cross(h);
  const double cross_ms = now_ms() - t0;
  std::vector<double> steps;
  for (int i = 0; i < 24; ++i) {
    t0 = now_ms();
    const float* lg = p.step((i * 977 + 13) % 50000, i);
    for (int v = 0; v < 8; ++v) nonfinite += !std::isfinite(lg[v * 1000]);
    steps.push_back(now_ms() - t0);
  }
  double step_mean = 0;
  for (size_t i = 4; i < steps.size(); ++i) step_mean += steps[i];
  step_mean /= static_cast<double>(steps.size() - 4);
  std::printf("RESULT size=%s kind=%s load_ms=%.0f enc_first_ms=%.0f enc_ms=%.0f cross_ms=%.0f step_first_ms=%.1f step_ms=%.2f hwm_mb=%.0f nonfinite=%zu sig=", sz->name, kind.c_str(), load_ms, enc_first, enc_mean,
              cross_ms, steps[0], step_mean, eng::peak_rss_mb(), nonfinite);
  for (int i = 0; i < 16; ++i) std::printf("%s%.6g", i ? "," : "", h[(h.numel() / 16) * static_cast<size_t>(i) + 7]);
  std::printf("\n");
  return nonfinite == 0 ? 0 : 4;
}

struct ChildResult { bool ok = false; std::map<std::string, std::string> kv; std::vector<float> sig; };
static ChildResult run_child(const std::string& kind, const std::string& size) {
  ChildResult r;
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n <= 0) return r;
  self[n] = 0;
  const std::string cmd = std::string("\"") + self + "\" --child " + kind + " " + size + " 2>&1";
  FILE* f = popen(cmd.c_str(), "r");
  if (!f) return r;
  std::string all;
  char buf[4096];
  while (std::fgets(buf, sizeof buf, f)) all += buf;
  const int status = pclose(f);
  const size_t p = all.find("RESULT ");
  if (status != 0 || p == std::string::npos) { std::printf("      child %s %s failed (status %d): %s\n", kind.c_str(), size.c_str(), status, all.substr(0, 300).c_str()); return r; }
  std::istringstream is(all.substr(p + 7, all.find('\n', p) - p - 7));
  std::string tok;
  while (is >> tok) {
    const size_t eq = tok.find('=');
    if (eq != std::string::npos) r.kv[tok.substr(0, eq)] = tok.substr(eq + 1);
  }
  std::istringstream ss(r.kv["sig"]);
  std::string v;
  while (std::getline(ss, v, ',')) r.sig.push_back(std::strtof(v.c_str(), nullptr));
  r.ok = r.sig.size() == 16;
  return r;
}

static void test_real_size(bool gpu_available) {
  std::printf("-- real sizes (random weights, 1500 frames, vocabulary 51865; each run in its own process)\n");
  const bool big = std::getenv("AIC_WHISPER_BIG") != nullptr;  // base and small: minutes per encoder run on a PC (PoCL, CPU executor)
  std::printf("      %-6s %-4s %9s %10s %9s %9s %10s %8s %8s\n", "size", "dev", "load ms", "enc 1st ms", "enc ms", "cross ms", "step ms", "VmHWM MB", "");
  for (const Size& s : kSizes) {
    ChildResult cpu, gpu;
    const bool run_cpu = s.d <= 384 || big;
    const bool run_gpu = gpu_available && (s.d <= 384 || big);
    if (run_cpu) cpu = run_child("cpu", s.name);
    if (run_gpu) gpu = run_child("gpu", s.name);
    for (const auto& [k, r] : {std::make_pair("cpu", &cpu), std::make_pair("gpu", &gpu)}) {
      if (!r->ok) continue;
      std::printf("      %-6s %-4s %9s %10s %9s %9s %10s %8s\n", s.name, k, r->kv["load_ms"].c_str(), r->kv["enc_first_ms"].c_str(), r->kv["enc_ms"].c_str(), r->kv["cross_ms"].c_str(), r->kv["step_ms"].c_str(), r->kv["hwm_mb"].c_str());
    }
    if (run_cpu) check(cpu.ok && cpu.kv["nonfinite"] == "0", std::string(s.name) + " encoder + decoder on the CPU executor: finite outputs");
    if (run_gpu) check(gpu.ok && gpu.kv["nonfinite"] == "0", std::string(s.name) + " encoder + decoder on OpenCL: finite outputs");
    if (cpu.ok && gpu.ok) {
      const double e = wfx::scaled_err(gpu.sig.data(), cpu.sig.data(), 16);
      check(e < 5e-2, std::string(s.name) + fmt(" encoder (1500 frames): OpenCL vs CPU on 16 sampled outputs: scaled error %.1e", e));
    }
    if (!run_cpu || !run_gpu) std::printf("      (%s skipped on %s: minutes of work; set AIC_WHISPER_BIG=1 to run base and small)\n", s.name, !run_cpu && !run_gpu ? "both" : !run_cpu ? "the CPU executor" : "OpenCL");
  }
}

int main(int argc, char** argv) {
  if (argc >= 4 && std::strcmp(argv[1], "--child") == 0) {
    try { return child_main(argv[2], argv[3]); } catch (const std::exception& e) { std::fprintf(stderr, "child: %s\n", e.what()); return 3; }
  }
  const bool cpu_only = argc >= 2 && std::strcmp(argv[1], "--cpu-only") == 0;
  const bool real_only = argc >= 2 && std::strcmp(argv[1], "--real-size") == 0;  // only section 5 (AIC_WHISPER_BIG=1 adds base and small)
  std::unique_ptr<eng::Session> session;
  if (!cpu_only) {
    try { session = std::make_unique<eng::Session>(eng::open_session(1.0, 6.0)); }
    catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
    g_session = session.get();
    g_dev = session->dev.get();
    std::printf("device: %s\n", g_dev->name().c_str());
  } else {
    std::printf("--cpu-only: the OpenCL parts are skipped\n");
  }
  if (real_only) {
    test_real_size(g_dev != nullptr);
    std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
    return g_failures ? 1 : 0;
  }
  const fs::path tmp = fs::temp_directory_path() / ("aic_whisper_test_" + std::to_string(getpid()));
  fs::create_directories(tmp);
  try {
    if (g_dev) {
      const wfx::Golden gold = wfx::load();
      const io::SafetensorsFile st(gold.model_dir() + "/model.safetensors");
      test_fixture_parity(gold, st);
      test_fixture_greedy(gold, st);
    }
    const std::string model = (tmp / "model").string();
    eng::make_tiny_whisper_model(model, 64, 2, 4, 80, 1);
    test_engine(model, tmp.string(), nullptr, "CPU executor");
    if (g_session) test_engine(model, tmp.string(), g_session, "OpenCL");
    test_cli(tmp.string(), g_dev != nullptr);
    {
      const std::string small = (tmp / "fuzz_model").string();
      eng::make_tiny_whisper_model(small, 16, 1, 2, 80, 3);
      test_wav_fuzz(small, tmp.string());
    }
  } catch (const std::exception& e) {
    check(false, std::string("whisper gpu test: ") + e.what());
  }
  std::error_code ec;
  fs::remove_all(tmp, ec);
  if (!cpu_only) test_real_size(g_dev != nullptr);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
