// aic:cpu-only (no OpenCL: linked into the CPU test suite)
// Training, evaluation, prediction and embedding of the audio classifiers on a pluggable backend (see engine/audio_train.h).
#include "engine/audio_train.h"

#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "engine/audio_rng.h"
#include "io/json.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;
using audio::Rng;
using Clock = std::chrono::steady_clock;

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

double peak_mb() {  // VmHWM (peak resident set) of this process; falls back to getrusage
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) == 0) return static_cast<double>(ru.ru_maxrss) / 1024.0;
  return 0.0;
}

struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

// Runs fn(0..n-1) on up to `threads` threads; the first exception is rethrown after all workers stopped.
void parallel_for(size_t n, int threads, const std::function<void(size_t)>& fn) {
  const size_t T = std::min<size_t>(static_cast<size_t>(std::max(1, threads)), n);
  if (T <= 1) { for (size_t i = 0; i < n; ++i) fn(i); return; }
  std::atomic<size_t> next{0};
  std::exception_ptr err;
  std::mutex mu;
  auto worker = [&] {
    for (;;) {
      const size_t i = next.fetch_add(1);
      if (i >= n) return;
      try { fn(i); } catch (...) { std::lock_guard<std::mutex> l(mu); if (!err) err = std::current_exception(); next.store(n); return; }
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 1; t < T; ++t) pool.emplace_back(worker);
  worker();
  for (auto& t : pool) t.join();
  if (err) std::rethrow_exception(err);
}

// ---- the CPU backend ---------------------------------------------------------------------------------------------------------

class CpuExec final : public AudioExec {
 public:
  explicit CpuExec(Program p) : ex_(std::move(p)) {
    for (const auto& pg : ex_.program().param_grads) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      m_.emplace_back(n, 0.0f);
      v_.emplace_back(n, 0.0f);
    }
  }
  void set_param(int node, const Tensor& t) override {
    Tensor& p = ex_.param(node);
    if (!p.same_shape(t)) fail("set_param: shape mismatch for " + ex_.program().graph.node(node).name);
    p = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  double loss() override { return ex_.loss(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::copy(ex_.value(node), ex_.value(node) + t.numel(), t.data());
    return t;
  }
  void use_adamw(float lr, float wd) override { lr_ = lr; wd_ = wd; }
  void set_lr(float lr) override { lr_ = lr; }
  double train_step(double clip, double* grad_norm) override {
    ex_.run();
    const double loss = ex_.loss();
    const auto& pgs = ex_.program().param_grads;
    double scale = 1.0;
    if (clip > 0) {
      double ss = 0;
      for (const auto& pg : pgs) {
        const float* g = ex_.value(pg.second);
        const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
        for (size_t i = 0; i < n; ++i) ss += static_cast<double>(g[i]) * g[i];
      }
      const double norm = std::sqrt(ss);
      if (grad_norm) *grad_norm = norm;
      if (norm > clip) scale = clip / norm;
    }
    ++t_;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(t_)), bc2 = 1.0f - std::pow(b2, static_cast<float>(t_));
    for (size_t s = 0; s < pgs.size(); ++s) {
      Tensor& w = ex_.param(pgs[s].first);
      const float* g = ex_.value(pgs[s].second);
      float* m = m_[s].data();
      float* v = v_[s].data();
      for (size_t i = 0; i < w.numel(); ++i) {
        const float gi = g[i] * static_cast<float>(scale);
        m[i] = b1 * m[i] + (1.0f - b1) * gi;
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        w[i] -= lr_ * (m[i] / bc1 / (std::sqrt(v[i] / bc2) + eps) + wd_ * w[i]);  // decoupled weight decay, like the GPU optimiser
      }
    }
    return loss;
  }

 private:
  Executor ex_;
  std::vector<std::vector<float>> m_, v_;
  float lr_ = 1e-3f, wd_ = 0.0f;
  long t_ = 0;
};

// ---- data pipeline -------------------------------------------------------------------------------------------------------------

// A decoded file: mono at the file's own sample rate.
struct Decoded {
  std::vector<float> mono;
  int sr = 0;
};

constexpr size_t kMaxWavBytes = size_t(1) << 26;  // 64 MB per file (about half an hour of 16 kHz mono): the decoded floats take up to 4x that

Decoded decode_file(const std::string& path) {
  io::Wav w;
  try { w = io::read_wav(path, kMaxWavBytes); }
  catch (const std::exception& e) { fail(path + ": " + e.what()); }
  Decoded d;
  d.mono = io::mixdown_mono(w);
  d.sr = w.sample_rate;
  return d;
}

// Where a window starts among `count` possible positions: random when training (rng), the middle one when evaluating.
size_t pick_start(Rng* rng, size_t count) { return rng ? static_cast<size_t>(rng->next() % count) : (count - 1) / 2; }

class Pipeline {
 public:
  Pipeline(const AudioModelSpec& m, int threads) : fs_(audio_feature_spec(m)), mel_(fs_.mel), threads_(threads > 0 ? threads : static_cast<int>(std::max(1u, std::min(4u, std::thread::hardware_concurrency())))) {}
  const AudioFeatureSpec& fs() const { return fs_; }
  int threads() const { return threads_; }
  size_t input_floats() const { return static_cast<size_t>(fs_.rows) * static_cast<size_t>(fs_.frames); }

  // A fixed-length waveform at the preset's rate from a decoded file. rng != nullptr: random crop (or random placement of a short
  // clip inside the zero padding) for training; nullptr: deterministic (centre crop; short clips start at 0).
  std::vector<float> clip(const Decoded& d, Rng* rng) const {
    const size_t need_src = static_cast<size_t>(std::ceil(static_cast<double>(fs_.samples) * d.sr / fs_.sample_rate)) + 1;
    std::vector<float> x;
    if (d.mono.size() > need_src) {  // crop before resampling: the work per clip stays bounded whatever the file length
      const size_t start = pick_start(rng, d.mono.size() - need_src + 1);
      x.assign(d.mono.begin() + static_cast<std::ptrdiff_t>(start), d.mono.begin() + static_cast<std::ptrdiff_t>(start + need_src));
    } else {
      x = d.mono;
    }
    if (d.sr != fs_.sample_rate) x = io::resample(x, d.sr, fs_.sample_rate);
    return fit(x, rng);
  }
  // Exactly fs().samples samples: cut, or pad by repeating the clip (wrap) or with zeros.
  std::vector<float> fit(const std::vector<float>& x, Rng* rng) const {
    const size_t n = fs_.samples;
    std::vector<float> out(n, 0.0f);
    if (x.empty()) return out;
    if (x.size() >= n) {
      const size_t start = pick_start(rng, x.size() - n + 1);
      std::copy(x.begin() + static_cast<std::ptrdiff_t>(start), x.begin() + static_cast<std::ptrdiff_t>(start + n), out.begin());
    } else if (fs_.wrap_pad) {
      for (size_t i = 0; i < n; ++i) out[i] = x[i % x.size()];
    } else {
      const size_t off = rng ? pick_start(rng, n - x.size() + 1) : 0;
      std::copy(x.begin(), x.end(), out.begin() + static_cast<std::ptrdiff_t>(off));
    }
    return out;
  }
  io::AudioFeatures features(const std::vector<float>& wave) const {
    io::AudioFeatures f = mel_.compute(wave);
    if (f.rows != fs_.rows || f.frames != fs_.frames) fail("internal error: feature shape " + std::to_string(f.rows) + "x" + std::to_string(f.frames) + " differs from the model's");
    if (fs_.norm != AudioFeatureSpec::Norm::None) {
      for (int r = 0; r < f.rows; ++r) {
        float* row = &f.data[static_cast<size_t>(r) * f.frames];
        double mean = 0;
        for (int t = 0; t < f.frames; ++t) mean += row[t];
        mean /= f.frames;
        double var = 0;
        for (int t = 0; t < f.frames; ++t) var += (row[t] - mean) * (row[t] - mean);
        const double inv = fs_.norm == AudioFeatureSpec::Norm::MeanStd ? 1.0 / std::sqrt(var / f.frames + 1e-5) : 1.0;
        for (int t = 0; t < f.frames; ++t) row[t] = static_cast<float>((row[t] - mean) * inv);
      }
    }
    return f;
  }
  // The network's input layout: [rows, frames], or [frames, rows] for the PANNs CNNs.
  void store(const io::AudioFeatures& f, float* dst) const {
    if (!fs_.transpose) { std::copy(f.data.begin(), f.data.end(), dst); return; }
    for (int r = 0; r < f.rows; ++r) for (int t = 0; t < f.frames; ++t) dst[static_cast<size_t>(t) * f.rows + r] = f.data[static_cast<size_t>(r) * f.frames + t];
  }
  std::vector<int64_t> input_shape(int batch) const {
    return fs_.transpose ? std::vector<int64_t>{batch, 1, fs_.frames, fs_.rows} : std::vector<int64_t>{batch, fs_.rows, fs_.frames};
  }

 private:
  AudioFeatureSpec fs_;
  io::MelSpectrogram mel_;
  int threads_;
};

Program compile_net(const nn::AudioNet& net, const AudioBackend& be, bool backward) {
  return compile(net.g, backward ? net.loss : net.root(), net.keep(), be.align_floats, backward);
}

void push_params(AudioExec& ex, const nn::AudioNet& net, const nn::AudioWeights& w) {
  for (const auto& [name, id] : net.params) ex.set_param(id, w.at(name));
}

// Copies the trained parameters of a training executor into `w` (BatchNorm running statistics are kept host-side in `w`).
void pull_params(AudioExec& ex, const nn::AudioNet& net, nn::AudioWeights& w) {
  for (const auto& [name, id] : net.params) if (net.g.node(id).trainable) w[name] = ex.get_param(id);
}

void softmax_row(const float* z, size_t k, std::vector<double>& p) {
  p.resize(k);
  double mx = -1e300;
  for (size_t i = 0; i < k; ++i) mx = std::max(mx, static_cast<double>(z[i]));
  double s = 0;
  for (size_t i = 0; i < k; ++i) { p[i] = std::exp(static_cast<double>(z[i]) - mx); s += p[i]; }
  for (size_t i = 0; i < k; ++i) p[i] /= s;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- evaluation ----------------------------------------------------------------------------------------------------------------

struct EvalOut {
  double loss = kNaN, accuracy = kNaN, map = kNaN, eer = kNaN;
  size_t n = 0;
};

// Runs the evaluation graph over items `idx` of `ds` (batches padded by repeating the last example) and scores the logits.
// `cache` (optional) keeps the held-out features between calls.
EvalOut evaluate(AudioExec& ex, const nn::AudioNet& net, const Pipeline& pipe, const AudioModelSpec& spec, const AudioDataset& ds,
                 const std::vector<size_t>& idx, std::vector<std::vector<float>>* cache, size_t cache_floats) {
  EvalOut out;
  const int B = static_cast<int>(net.batch);
  const size_t K = static_cast<size_t>(net.classes), N = idx.size(), per = pipe.input_floats();
  if (N == 0) return out;
  std::vector<float> logits(N * K, 0.0f), emb;
  size_t emb_dim = 0;
  Tensor x(pipe.input_shape(B));
  size_t cached = 0;
  if (cache) { if (cache->size() != N) { cache->assign(N, {}); } for (const auto& c : *cache) cached += c.size(); }
  for (size_t b0 = 0; b0 < N; b0 += static_cast<size_t>(B)) {
    const size_t nb = std::min<size_t>(static_cast<size_t>(B), N - b0);
    parallel_for(nb, pipe.threads(), [&](size_t b) {
      const size_t j = b0 + b;
      float* dst = x.data() + b * per;
      if (cache && !(*cache)[j].empty()) { std::copy((*cache)[j].begin(), (*cache)[j].end(), dst); return; }
      const Decoded d = decode_file(ds.items[idx[j]].path);
      pipe.store(pipe.features(pipe.clip(d, nullptr)), dst);
      if (cache && cached + per <= cache_floats) (*cache)[j].assign(dst, dst + per);  // each j is written by one worker only
    });
    for (size_t b = nb; b < static_cast<size_t>(B); ++b) std::copy(x.data() + (nb - 1) * per, x.data() + nb * per, x.data() + b * per);  // pad with the last example
    ex.set_input(net.x, x);
    ex.run();
    const Tensor lg = ex.read(net.logits);
    for (size_t b = 0; b < nb; ++b) std::copy(lg.data() + b * K, lg.data() + (b + 1) * K, logits.begin() + static_cast<std::ptrdiff_t>((b0 + b) * K));
    const Tensor em = ex.read(net.embedding);
    emb_dim = em.numel() / static_cast<size_t>(B);
    if (emb.empty()) emb.assign(N * emb_dim, 0.0f);
    for (size_t b = 0; b < nb; ++b) std::copy(em.data() + b * emb_dim, em.data() + (b + 1) * emb_dim, emb.begin() + static_cast<std::ptrdiff_t>((b0 + b) * emb_dim));
    if (cache) { cached = 0; for (const auto& c : *cache) cached += c.size(); }
  }
  out.n = N;
  std::vector<double> p;
  if (spec.multilabel) {
    std::vector<float> scores(N * K);
    std::vector<uint8_t> truth(N * K, 0);
    double loss = 0;
    for (size_t i = 0; i < N; ++i) {
      for (int l : ds.items[idx[i]].labels) truth[i * K + static_cast<size_t>(l)] = 1;
      for (size_t c = 0; c < K; ++c) {
        const double z = logits[i * K + c];
        loss += std::max(z, 0.0) - z * truth[i * K + c] + std::log1p(std::exp(-std::fabs(z)));
        scores[i * K + c] = static_cast<float>(sigmoid(z));
      }
    }
    out.loss = loss / static_cast<double>(N * K);
    out.map = mean_average_precision(scores, truth, N, K);
  } else {
    double loss = 0;
    size_t ok = 0;
    for (size_t i = 0; i < N; ++i) {
      softmax_row(&logits[i * K], K, p);
      const size_t y = static_cast<size_t>(ds.items[idx[i]].labels[0]);
      loss -= std::log(std::max(p[y], 1e-300));
      size_t best = 0;
      for (size_t c = 1; c < K; ++c) if (logits[i * K + c] > logits[i * K + best]) best = c;
      ok += best == y;
    }
    out.loss = loss / static_cast<double>(N);
    out.accuracy = static_cast<double>(ok) / static_cast<double>(N);
    if (spec.arch == "ecapa" && N >= 4 && emb_dim > 0) {  // closed-set clips as verification trials: same class = target
      std::vector<float> sc;
      std::vector<uint8_t> tg;
      auto add = [&](size_t a, size_t b) {
        std::vector<float> va(emb.begin() + static_cast<std::ptrdiff_t>(a * emb_dim), emb.begin() + static_cast<std::ptrdiff_t>((a + 1) * emb_dim)), vb(emb.begin() + static_cast<std::ptrdiff_t>(b * emb_dim), emb.begin() + static_cast<std::ptrdiff_t>((b + 1) * emb_dim));
        sc.push_back(static_cast<float>(cosine_similarity(va, vb)));
        tg.push_back(ds.items[idx[a]].labels[0] == ds.items[idx[b]].labels[0]);
      };
      if (N <= 300) { for (size_t a = 0; a < N; ++a) for (size_t b = a + 1; b < N; ++b) add(a, b); }
      else { Rng r(1234); for (int k = 0; k < 40000; ++k) { const size_t a = r.below(static_cast<uint32_t>(N)), b = r.below(static_cast<uint32_t>(N)); if (a != b) add(a, b); } }
      const size_t T = static_cast<size_t>(std::count(tg.begin(), tg.end(), 1));
      if (T > 0 && T < tg.size()) out.eer = equal_error_rate(sc, tg).eer;
    }
  }
  return out;
}

double lr_at(const AudioTrainSpec& sp, int step, int total) {
  const int warm = std::max(1, static_cast<int>(sp.warmup * total));
  if (step < warm) return sp.lr * (step + 1) / warm;
  const double t = static_cast<double>(step - warm) / std::max(1, total - warm);
  return sp.lr * 0.5 * (1.0 + std::cos(3.141592653589793 * std::min(1.0, t)));
}

}  // namespace

AudioBackend cpu_audio_backend() {
  AudioBackend b;
  b.name = "cpu (reference executor)";
  b.align_floats = 16;
  b.make = [](Program p) { return std::unique_ptr<AudioExec>(new CpuExec(std::move(p))); };
  return b;
}

// ---- training ---------------------------------------------------------------------------------------------------------------------

AudioTrainResult train_audio_classifier(const AudioBackend& be, const AudioTrainSpec& sp, const EventSink& sink, Control& ctl) {
  const Emit em{sink};
  const auto t_start = Clock::now();
  AudioTrainResult R;
  R.backend = be.name;
  R.out_dir = sp.out_dir;
  em.stage("prepare");
  if (sp.data_file.empty()) fail("train-audio needs a data file (lines: path<TAB>label)");
  if (sp.batch < 1 || sp.epochs < 1 || sp.max_steps < 0) fail("batch and epochs must be >= 1");
  if (!(sp.lr > 0) || sp.weight_decay < 0 || sp.warmup < 0 || sp.warmup >= 1) fail("lr must be > 0, weight decay >= 0, warm-up in [0, 1)");
  if (sp.mixup < 0 || sp.val_fraction < 0 || sp.val_fraction >= 1) fail("mixup must be >= 0 and the validation fraction in [0, 1)");
  if (!sp.init_dir.empty() && !sp.init_weights.empty()) fail("give --init (a saved model folder) or --init-weights (a reference checkpoint), not both");

  AudioModelSpec ms = sp.model;
  if (!sp.init_dir.empty()) {
    const AudioModelSpec saved = AudioModelSpec::from_json(io::read_file(sp.init_dir + "/audio_model.json"));
    ms = saved;
  }
  // ---- data
  AudioDataset ds = load_audio_tsv(sp.data_file, ms.multilabel, !sp.init_dir.empty() ? ms.labels : std::vector<std::string>{});
  std::vector<size_t> train_idx, val_idx;
  if (!sp.val_file.empty()) {
    AudioDataset v = load_audio_tsv(sp.val_file, ms.multilabel, ds.classes);
    for (size_t i = 0; i < ds.items.size(); ++i) train_idx.push_back(i);
    for (auto& it : v.items) { val_idx.push_back(ds.items.size()); ds.items.push_back(std::move(it)); }
  } else {
    split_dataset(ds, sp.val_fraction, sp.seed, train_idx, val_idx);
  }
  if (train_idx.empty()) fail("no training examples");
  std::vector<std::string> missing;
  size_t n_missing = 0;
  for (const auto* list : {&train_idx, &val_idx})
    for (size_t i : *list) if (!fs::exists(ds.items[i].path)) { if (missing.size() < 3) missing.push_back(ds.items[i].path); ++n_missing; }
  if (n_missing) fail(std::to_string(n_missing) + " audio files named in the data file do not exist, e.g. " + missing[0]);
  ms.labels = ds.classes;
  ms.classes = static_cast<int>(ds.classes.size());
  if (!ms.multilabel && ms.classes < 2) fail("single-label training needs at least 2 classes (found " + std::to_string(ms.classes) + ")");
  if (ms.arch == "ecapa" && ms.multilabel) fail("ecapa is trained as a speaker classifier: use single-label data");
  R.train_examples = train_idx.size();
  R.val_examples = val_idx.size();
  R.labels = ms.labels;

  Pipeline pipe(ms, sp.threads);
  const AudioFeatureSpec& fs = pipe.fs();
  const int B = sp.batch;
  const bool mixup = sp.mixup > 0;
  const nn::AudioLoss loss_kind = audio_loss_kind(ms, mixup);
  const bool batch_stats = !sp.freeze_bn;
  if (batch_stats && B < 2) fail("batch statistics need a batch of at least 2 (use --freeze-bn 1 for batch 1)");
  nn::AudioNet net = build_audio_net(ms, B, batch_stats, loss_kind);
  R.parameters = nn::count_trainable(net);

  // ---- weights
  nn::AudioWeights w = nn::init_weights(net, sp.seed);
  if (!sp.init_dir.empty()) {
    w = nn::load_weights(net, sp.init_dir + "/model.safetensors");
  } else if (!sp.init_weights.empty()) {
    std::vector<std::string> unused;
    const nn::AudioWeights pre = nn::load_weights(net, sp.init_weights, &unused, audio_head_prefixes(ms));
    for (const auto& kv : pre) w[kv.first] = kv.second;
    em.log(fmt("loaded %zu tensors from %s (%zu tensors of the file unused); the classifier head starts fresh", pre.size(), sp.init_weights.c_str(), unused.size()));
  }
  std::unique_ptr<AudioExec> ex = be.make(compile_net(net, be, true));
  push_params(*ex, net, w);
  ex->use_adamw(static_cast<float>(sp.lr), static_cast<float>(sp.weight_decay));

  const int steps_per_epoch = static_cast<int>((train_idx.size() + static_cast<size_t>(B) - 1) / static_cast<size_t>(B));
  const int total = sp.max_steps > 0 ? sp.max_steps : sp.epochs * steps_per_epoch;
  const int log_every = sp.log_every > 0 ? sp.log_every : std::max(1, total / 20);
  em.log(fmt("%s: %s, %lld trainable parameters, features %s %dx%d (%.1f s at %d Hz)", be.name.c_str(), ms.arch.c_str(), static_cast<long long>(R.parameters), fs.name.c_str(), fs.rows, fs.frames,
             static_cast<double>(fs.samples) / fs.sample_rate, fs.sample_rate));
  em.log(fmt("%zu training / %zu held-out clips, %d classes%s, batch %d, %d steps (%d per epoch), lr %.2g%s%s", train_idx.size(), val_idx.size(), ms.classes, ms.multilabel ? " (multi-label)" : "", B, total,
             steps_per_epoch, sp.lr, sp.specaugment ? ", SpecAugment" : "", mixup ? fmt(", mixup alpha %.2g", sp.mixup).c_str() : ""));

  // ---- decoded-file cache (source-rate mono, only for clips up to 4x the model's clip length)
  const size_t cache_floats = static_cast<size_t>(std::max(0, sp.cache_mb)) * (size_t(1) << 20) / sizeof(float);
  std::vector<Decoded> decoded(ds.items.size());
  std::vector<uint8_t> have(ds.items.size(), 0);
  std::atomic<size_t> cached_floats{0};
  std::vector<std::vector<float>> val_cache;
  std::unique_ptr<AudioExec> eval_ex;
  nn::AudioNet eval_net;
  auto run_eval = [&]() -> EvalOut {
    if (val_idx.empty()) return {};
    if (!eval_ex) {
      eval_net = build_audio_net(ms, B, false, nn::AudioLoss::None);
      eval_ex = be.make(compile_net(eval_net, be, false));
    }
    pull_params(*ex, net, w);
    push_params(*eval_ex, eval_net, w);
    return evaluate(*eval_ex, eval_net, pipe, ms, ds, val_idx, &val_cache, cache_floats / 2);
  };

  // ---- training loop
  em.stage("train");
  const size_t per = pipe.input_floats();
  Tensor x(pipe.input_shape(B)), y;
  const size_t K = static_cast<size_t>(ms.classes);
  y = loss_kind == nn::AudioLoss::SoftmaxCE ? Tensor({B}) : Tensor({B, static_cast<int64_t>(K)});
  int step = 0;
  double run_loss = 0, run_gn = 0, run_step_ms = 0, run_total_ms = 0, all_step_ms = 0, all_compute_ms = 0;
  int run_n = 0;
  const SpecAugment aug = sp.aug;
  bool cancelled = false;
  EvalOut last_eval;
  bool evaluated_last = false;
  for (int epoch = 0; step < total && !cancelled; ++epoch) {
    std::vector<size_t> order = train_idx;
    {
      Rng sh(audio::mix(sp.seed, static_cast<uint64_t>(epoch), 77));
      for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[sh.below(static_cast<uint32_t>(i))]);
    }
    for (int bi = 0; bi < steps_per_epoch && step < total; ++bi, ++step) {
      for (;;) {  // pause / cancel
        if (ctl.cancelled()) { cancelled = true; break; }
        if (!ctl.paused()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
      if (cancelled) break;
      const auto t_step = Clock::now();
      // plan the batch sequentially (all randomness), then decode / featurize in parallel
      struct Slot { size_t item = 0, partner = 0; double lam = 1.0; uint64_t clip_seed = 0, clip_seed2 = 0, aug_seed = 0; };
      std::vector<Slot> slots(static_cast<size_t>(B));
      std::set<size_t> need;
      for (int b = 0; b < B; ++b) {
        Slot& s = slots[static_cast<size_t>(b)];
        const size_t pos = static_cast<size_t>(bi) * static_cast<size_t>(B) + static_cast<size_t>(b);
        s.item = order[pos % order.size()];
        const uint64_t base = audio::mix(sp.seed, static_cast<uint64_t>(epoch), pos);
        s.clip_seed = audio::mix(base, 1); s.aug_seed = audio::mix(base, 2); s.clip_seed2 = audio::mix(base, 3);
        if (mixup) {
          Rng r(audio::mix(base, 4));
          s.partner = order[r.below(static_cast<uint32_t>(order.size()))];
          s.lam = mixup_lambda(sp.mixup, audio::mix(base, 5));
          need.insert(s.partner);
        }
        need.insert(s.item);
      }
      const std::vector<size_t> unique(need.begin(), need.end());
      std::vector<Decoded> temp(unique.size());
      std::vector<const Decoded*> at(unique.size());
      parallel_for(unique.size(), pipe.threads(), [&](size_t u) {
        const size_t it = unique[u];
        if (have[it]) { at[u] = &decoded[it]; return; }
        Decoded d = decode_file(ds.items[it].path);
        const size_t limit = 4 * fs.samples * static_cast<size_t>(std::max(1, d.sr)) / static_cast<size_t>(fs.sample_rate) + 1;
        if (d.mono.size() <= limit && cached_floats.load() + d.mono.size() <= cache_floats) {
          cached_floats.fetch_add(d.mono.size());
          decoded[it] = std::move(d);
          have[it] = 1;
          at[u] = &decoded[it];
        } else {
          temp[u] = std::move(d);
          at[u] = &temp[u];
        }
      });
      auto find = [&](size_t item) { return at[static_cast<size_t>(std::lower_bound(unique.begin(), unique.end(), item) - unique.begin())]; };
      std::fill(y.data(), y.data() + y.numel(), 0.0f);
      std::vector<size_t> aug_counts(static_cast<size_t>(B), 0);
      parallel_for(static_cast<size_t>(B), pipe.threads(), [&](size_t b) {
        const Slot& s = slots[b];
        Rng r1(s.clip_seed);
        io::AudioFeatures f = pipe.features(pipe.clip(*find(s.item), &r1));
        if (mixup) {
          Rng r2(s.clip_seed2);
          const io::AudioFeatures g = pipe.features(pipe.clip(*find(s.partner), &r2));
          for (size_t i = 0; i < f.data.size(); ++i) f.data[i] = static_cast<float>(s.lam * f.data[i] + (1.0 - s.lam) * g.data[i]);
        }
        if (sp.specaugment) aug_counts[b] = spec_augment(f, aug, s.aug_seed);
        pipe.store(f, x.data() + b * per);
        const AudioItem& a = ds.items[s.item];
        if (loss_kind == nn::AudioLoss::SoftmaxCE) {
          y[b] = static_cast<float>(a.labels[0]);
        } else {
          for (int l : a.labels) y[b * K + static_cast<size_t>(l)] += static_cast<float>(s.lam);
          if (mixup) for (int l : ds.items[s.partner].labels) y[b * K + static_cast<size_t>(l)] += static_cast<float>(1.0 - s.lam);
          if (loss_kind == nn::AudioLoss::Bce) for (size_t c = 0; c < K; ++c) y[b * K + c] = std::min(1.0f, y[b * K + c]);
        }
      });
      ex->set_input(net.x, x);
      ex->set_input(net.labels, y);
      const double lr = lr_at(sp, step, total);
      ex->set_lr(static_cast<float>(lr));
      const auto t_compute = Clock::now();
      double gn = kNaN;
      const double loss = ex->train_step(sp.clip, &gn);
      const double compute_ms = 1000 * secs_since(t_compute);
      if (!std::isfinite(loss)) fail(fmt("the loss became %f at step %d: lower --lr or add --clip", loss, step + 1));
      if (net.stats >= 0) {
        const Tensor st = ex->read(net.stats);
        nn::update_bn_stats(net, w, st.data(), sp.bn_momentum);
      }
      run_loss += loss; if (std::isfinite(gn)) run_gn += gn;
      const double total_ms = 1000 * secs_since(t_step);
      run_step_ms += compute_ms; run_total_ms += total_ms; ++run_n;
      all_step_ms += total_ms; all_compute_ms += compute_ms;
      if ((step + 1) % log_every == 0 || step + 1 == total) {
        Event e;
        e.kind = Event::Kind::Progress;
        e.step = step + 1; e.steps = total; e.loss = run_loss / run_n; e.lr = lr;
        e.ms_per_step = run_total_ms / run_n; e.compute_ms = run_step_ms / run_n; e.peak_mb = peak_mb();
        if (sp.clip > 0) e.grad_norm = run_gn / run_n;
        em.progress(e);
        em.log(fmt("step %d/%d  loss %.4f  lr %.2e  %.1f ms/step (%.1f compute)%s", e.step, e.steps, e.loss, lr, e.ms_per_step, e.compute_ms, sp.clip > 0 ? fmt("  gnorm %.2f", e.grad_norm).c_str() : ""));
        R.train_loss = e.loss;
        run_loss = run_gn = run_step_ms = run_total_ms = 0; run_n = 0;
      }
    }
    if (cancelled) break;
    R.epochs_done = epoch + 1;
    const bool last = step >= total;
    if (!val_idx.empty() && ((epoch + 1) % std::max(1, sp.eval_every) == 0 || last)) {
      em.stage("evaluate");
      last_eval = run_eval();
      evaluated_last = true;
      std::string line = fmt("epoch %d: held-out loss %.4f", epoch + 1, last_eval.loss);
      if (ms.multilabel) line += fmt("  mAP %.4f", last_eval.map); else line += fmt("  accuracy %.2f%%", 100 * last_eval.accuracy);
      if (std::isfinite(last_eval.eer)) line += fmt("  pair EER %.2f%%", 100 * last_eval.eer);
      em.log(line);
      em.stage("train");
    }
  }
  R.steps_done = step;
  R.cancelled = cancelled;
  R.seconds = secs_since(t_start);
  R.peak_mb = peak_mb();
  if (cancelled) { em.log("cancelled: nothing saved"); return R; }
  if (evaluated_last) { R.val_loss = last_eval.loss; R.val_accuracy = last_eval.accuracy; R.val_map = last_eval.map; R.val_eer = last_eval.eer; }
  R.ms_per_step = step > 0 ? all_step_ms / step : kNaN;  // training steps only: held-out evaluation, saving and start-up are not in it
  R.compute_ms_per_step = step > 0 ? all_compute_ms / step : kNaN;

  // ---- save
  em.stage("save");
  pull_params(*ex, net, w);
  fs::create_directories(sp.out_dir);
  nn::save_weights(net, w, sp.out_dir + "/model.safetensors");
  {
    std::ofstream f(sp.out_dir + "/audio_model.json");
    f << ms.to_json();
    if (!f) fail("cannot write " + sp.out_dir + "/audio_model.json");
  }
  em.log("saved " + sp.out_dir + "/model.safetensors and audio_model.json");
  ex.reset();
  eval_ex.reset();

  if (!sp.trials_file.empty()) {
    em.stage("evaluate");
    AudioModel model(sp.out_dir, be, std::max(2, std::min(B, 16)));
    const VerificationReport vr = verify_trials(model, load_trials(sp.trials_file));
    R.trials_eer = vr.eer.eer;
    em.log(fmt("trials %s: %zu scored (%zu target / %zu non-target, %zu skipped), EER %.2f%%, minDCF(0.01) %.3f", sp.trials_file.c_str(), vr.trials, vr.targets, vr.nontargets, vr.skipped, 100 * vr.eer.eer, vr.eer.min_dcf));
  }
  R.seconds = secs_since(t_start);
  em.stage("done");
  {
    Event e;
    e.kind = Event::Kind::Result;
    e.step = step; e.steps = total; e.loss = R.train_loss; e.peak_mb = R.peak_mb;
    e.text = ms.multilabel ? fmt("held-out mAP %.4f", R.val_map) : fmt("held-out accuracy %.4f", R.val_accuracy);
    em.progress(e);
  }
  return R;
}

// ---- inference --------------------------------------------------------------------------------------------------------------------

struct AudioModel::Impl {
  AudioModelSpec spec;
  std::unique_ptr<Pipeline> pipe;
  int B = 8;
  nn::AudioNet net;
  std::unique_ptr<AudioExec> ex;

  void init(const AudioModelSpec& s, const std::string& weights_file, const std::string& model_weights, const AudioBackend& be, int batch) {
    spec = s;
    B = std::max(1, batch);
    if (spec.arch == "ecapa" && spec.classes == 0) { /* embedding only */ }
    pipe = std::make_unique<Pipeline>(spec, 0);
    net = build_audio_net(spec, B, false, nn::AudioLoss::None);
    nn::AudioWeights w;
    if (!model_weights.empty()) w = nn::load_weights(net, model_weights);
    else if (!weights_file.empty()) {
      w = nn::init_weights(net, 1);
      const nn::AudioWeights pre = nn::load_weights(net, weights_file, nullptr, audio_head_prefixes(spec));
      for (const auto& kv : pre) w[kv.first] = kv.second;
    } else w = nn::init_weights(net, 1);
    ex = be.make(compile_net(net, be, false));
    push_params(*ex, net, w);
  }

  // Runs up to B prepared feature rows; returns the (logits, embedding) tensors.
  void run_rows(const std::vector<std::vector<float>>& rows, Tensor& logits, Tensor& emb) {
    Tensor x(pipe->input_shape(B));
    const size_t per = pipe->input_floats();
    for (int b = 0; b < B; ++b) {
      const auto& r = rows[std::min(static_cast<size_t>(b), rows.size() - 1)];
      std::copy(r.begin(), r.end(), x.data() + static_cast<size_t>(b) * per);
    }
    ex->set_input(net.x, x);
    ex->run();
    if (net.logits >= 0) logits = ex->read(net.logits);
    emb = ex->read(net.embedding);
  }

  std::vector<float> features_row(const std::vector<float>& wave) {
    std::vector<float> row(pipe->input_floats());
    pipe->store(pipe->features(wave), row.data());
    return row;
  }

  // The windows embed() averages: a recording longer than the clip length gives up to max_windows evenly spaced windows (one
  // window = the centre); a shorter one gives its (padded) single clip. Only these samples are kept, so a long file costs
  // max_windows clips of memory whatever its length.
  std::vector<std::vector<float>> windows_of(const std::vector<float>& w, int max_windows) const {
    const size_t n = pipe->fs().samples;
    const int windows = w.size() > n ? static_cast<int>(std::min<size_t>(static_cast<size_t>(std::max(1, max_windows)), (w.size() + n - 1) / n)) : 1;
    std::vector<std::vector<float>> out;
    for (int k = 0; k < windows; ++k) {
      if (w.size() > n) {
        const size_t start = windows == 1 ? (w.size() - n) / 2 : static_cast<size_t>(static_cast<double>(w.size() - n) * k / (windows - 1));
        out.emplace_back(w.begin() + static_cast<std::ptrdiff_t>(start), w.begin() + static_cast<std::ptrdiff_t>(start + n));
      } else {
        out.push_back(pipe->fit(w, nullptr));
      }
    }
    return out;
  }

  // Embeddings of files given as their windows: each window is normalised (when asked), the file's windows averaged, and the mean
  // normalised again. A file without windows (it could not be read) gives an empty vector.
  std::vector<std::vector<float>> embed_windows(const std::vector<std::vector<std::vector<float>>>& segs, bool normalize) {
    struct Win { size_t file; const std::vector<float>* seg; };
    std::vector<Win> all;
    for (size_t f = 0; f < segs.size(); ++f) for (const auto& s : segs[f]) all.push_back({f, &s});
    std::vector<std::vector<double>> acc(segs.size());
    std::vector<int> count(segs.size(), 0);
    for (size_t b0 = 0; b0 < all.size(); b0 += static_cast<size_t>(B)) {
      const size_t nb = std::min<size_t>(static_cast<size_t>(B), all.size() - b0);
      std::vector<std::vector<float>> rows(nb);
      parallel_for(nb, pipe->threads(), [&](size_t i) { rows[i] = features_row(*all[b0 + i].seg); });
      Tensor lg, em;
      run_rows(rows, lg, em);
      const size_t dim = em.numel() / static_cast<size_t>(B);
      for (size_t b = 0; b < nb; ++b) {
        std::vector<double> v(em.data() + b * dim, em.data() + (b + 1) * dim);
        if (normalize) { double s = 0; for (double e : v) s += e * e; s = std::sqrt(s); if (s > 0) for (double& e : v) e /= s; }
        auto& a = acc[all[b0 + b].file];
        if (a.empty()) a.assign(dim, 0.0);
        for (size_t i = 0; i < dim; ++i) a[i] += v[i];
        ++count[all[b0 + b].file];
      }
    }
    std::vector<std::vector<float>> out(segs.size());
    for (size_t f = 0; f < segs.size(); ++f) {
      std::vector<double>& a = acc[f];
      if (a.empty()) continue;
      for (double& e : a) e /= count[f];
      if (normalize) { double s = 0; for (double e : a) s += e * e; s = std::sqrt(s); if (s > 0) for (double& e : a) e /= s; }
      out[f].assign(a.begin(), a.end());
    }
    return out;
  }
};

AudioModel::AudioModel(const std::string& dir, const AudioBackend& be, int batch) : p_(std::make_unique<Impl>()) {
  p_->init(AudioModelSpec::from_json(io::read_file(dir + "/audio_model.json")), "", dir + "/model.safetensors", be, batch);
}
AudioModel::AudioModel(const AudioModelSpec& spec, const std::string& weights_file, const AudioBackend& be, int batch) : p_(std::make_unique<Impl>()) {
  p_->init(spec, weights_file, "", be, batch);
}
AudioModel::~AudioModel() = default;
const AudioModelSpec& AudioModel::spec() const { return p_->spec; }
const AudioFeatureSpec& AudioModel::features() const { return p_->pipe->fs(); }

std::vector<AudioPrediction> AudioModel::predict(const std::vector<std::string>& wavs, int top_k) {
  Impl& m = *p_;
  if (m.net.logits < 0) fail("this model has no classifier head (embedding-only): use embed");
  const size_t K = static_cast<size_t>(m.net.classes);
  std::vector<AudioPrediction> out(wavs.size());
  for (size_t b0 = 0; b0 < wavs.size(); b0 += static_cast<size_t>(m.B)) {
    const size_t nb = std::min<size_t>(static_cast<size_t>(m.B), wavs.size() - b0);
    std::vector<std::vector<float>> rows(nb);
    parallel_for(nb, m.pipe->threads(), [&](size_t b) { rows[b] = m.features_row(m.pipe->clip(decode_file(wavs[b0 + b]), nullptr)); });
    Tensor lg, em;
    m.run_rows(rows, lg, em);
    std::vector<double> p;
    for (size_t b = 0; b < nb; ++b) {
      if (m.spec.multilabel) { p.resize(K); for (size_t c = 0; c < K; ++c) p[c] = sigmoid(lg[b * K + c]); }
      else softmax_row(lg.data() + b * K, K, p);
      std::vector<size_t> order(K);
      for (size_t c = 0; c < K; ++c) order[c] = c;
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t c) { return p[a] > p[c]; });
      for (size_t r = 0; r < order.size() && static_cast<int>(r) < std::max(1, top_k); ++r)
        out[b0 + b].top.push_back({order[r] < m.spec.labels.size() ? m.spec.labels[order[r]] : std::to_string(order[r]), p[order[r]]});
    }
  }
  return out;
}

std::vector<std::vector<float>> AudioModel::embed_waveforms(const std::vector<std::vector<float>>& waves, bool normalize, int max_windows) {
  Impl& m = *p_;
  std::vector<std::vector<std::vector<float>>> segs(waves.size());
  for (size_t f = 0; f < waves.size(); ++f) segs[f] = m.windows_of(waves[f], max_windows);
  return m.embed_windows(segs, normalize);
}

std::vector<std::vector<float>> AudioModel::embed(const std::vector<std::string>& wavs, bool normalize, int max_windows, std::vector<std::string>* errors) {
  Impl& m = *p_;
  const int sr = m.pipe->fs().sample_rate;
  constexpr size_t kMaxSeconds = 600;  // longer recordings are cut after ten minutes
  constexpr size_t kChunk = 64;        // files decoded at a time: a trial list of 100k files must not sit in memory as waveforms
  std::vector<std::vector<float>> out(wavs.size());
  for (size_t c0 = 0; c0 < wavs.size(); c0 += kChunk) {
    const size_t nc = std::min(kChunk, wavs.size() - c0);
    std::vector<std::vector<std::vector<float>>> segs(nc);
    std::vector<std::string> err(nc);
    parallel_for(nc, m.pipe->threads(), [&](size_t i) {
      try {
        Decoded d = decode_file(wavs[c0 + i]);
        if (d.mono.size() > kMaxSeconds * static_cast<size_t>(std::max(1, d.sr))) d.mono.resize(kMaxSeconds * static_cast<size_t>(d.sr));
        const std::vector<float> wave = d.sr == sr ? std::move(d.mono) : io::resample(d.mono, d.sr, sr);
        segs[i] = m.windows_of(wave, max_windows);
      } catch (const std::exception& e) { err[i] = e.what(); }
    });
    for (size_t i = 0; i < nc; ++i) {
      if (err[i].empty()) continue;
      if (!errors) fail(err[i]);
      errors->push_back(err[i]);
    }
    std::vector<std::vector<float>> emb = m.embed_windows(segs, normalize);
    for (size_t i = 0; i < nc; ++i) out[c0 + i] = std::move(emb[i]);
  }
  return out;
}

VerificationReport verify_trials(AudioModel& model, const std::vector<Trial>& trials) {
  const auto t0 = Clock::now();
  VerificationReport R;
  std::map<std::string, size_t> index;
  std::vector<std::string> files;
  for (const Trial& t : trials) for (const std::string* f : {&t.enrol, &t.test}) if (index.emplace(*f, files.size()).second) files.push_back(*f);
  std::vector<std::string> errors;
  const auto emb = model.embed(files, true, 4, &errors);
  std::vector<float> scores;
  std::vector<uint8_t> target;
  for (const Trial& t : trials) {
    const auto& a = emb[index[t.enrol]];
    const auto& b = emb[index[t.test]];
    if (a.empty() || b.empty()) { ++R.skipped; continue; }
    scores.push_back(static_cast<float>(cosine_similarity(a, b)));
    target.push_back(static_cast<uint8_t>(t.target));
  }
  R.trials = scores.size();
  for (uint8_t t : target) (t ? R.targets : R.nontargets) += 1;
  if (R.targets == 0 || R.nontargets == 0) fail("the trials need at least one target and one non-target trial that could be scored" + (errors.empty() ? std::string() : " (first error: " + errors[0] + ")"));
  R.eer = equal_error_rate(scores, target);
  R.scores = std::move(scores);
  R.seconds = secs_since(t0);
  return R;
}

}  // namespace aic::engine
