// aic:cpu-only (no OpenCL here: the OpenCL backend arrives through the AudioGpuOpener argument)
// Command-line front end of the audio classifiers, see engine/audio_cli.h for the option list.
#include "engine/audio_cli.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <memory>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <stdexcept>

#include "engine/audio_synth.h"
#include "engine/json_out.h"

namespace aic::engine {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

// Option reader that remembers what was asked for: whatever is left over at the end is a typo.
class Opts {
 public:
  explicit Opts(const std::map<std::string, std::string>& kv) : kv_(kv) {}
  bool has(const std::string& k) const { used_.insert(k); return kv_.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const {
    used_.insert(k);
    const auto it = kv_.find(k);
    return it == kv_.end() ? d : it->second;
  }
  double num(const std::string& k, double d) const {
    used_.insert(k);
    const auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(it->second.c_str(), &end);
    if (it->second.empty() || end != it->second.c_str() + it->second.size() || errno == ERANGE || !(v == v) || v > 1e300 || v < -1e300)
      fail("--" + k + " needs a number, got \"" + it->second + "\"");
    return v;
  }
  int integer(const std::string& k, int d, int lo = -2147483647, int hi = 2147483647) const {
    const double v = num(k, d);
    if (!(v >= lo && v <= hi) || v != std::floor(v)) fail("--" + k + " needs a whole number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got \"" + str(k) + "\"");
    return static_cast<int>(v);
  }
  uint64_t seed(const std::string& k, uint64_t d) const {
    const double v = num(k, static_cast<double>(d));
    if (!(v >= 0 && v <= 9007199254740992.0) || v != std::floor(v)) fail("--" + k + " needs a whole number between 0 and 2^53, got \"" + str(k) + "\"");
    return static_cast<uint64_t>(v);
  }
  bool flag(const std::string& k, bool d = false) const {
    used_.insert(k);
    const auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const std::string& v = it->second;
    if (v == "1" || v == "on" || v == "true" || v == "yes") return true;
    if (v == "0" || v == "off" || v == "false" || v == "no") return false;
    fail("--" + k + " is 1 or 0, got \"" + v + "\"");
  }
  void expect_all_used() const {
    for (const auto& kv : kv_) if (!used_.count(kv.first)) fail("unknown option --" + kv.first + " (see engine/audio_cli.h or the usage text)");
  }

 private:
  const std::map<std::string, std::string>& kv_;
  mutable std::set<std::string> used_;
};

Control g_control;  // Ctrl-C stops a training run cleanly (nothing is saved); the second Ctrl-C ends the process
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

std::vector<std::string> read_list(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("cannot open " + path);
  std::vector<std::string> out;
  std::string l;
  while (std::getline(f, l)) {
    while (!l.empty() && (l.back() == '\r' || l.back() == ' ' || l.back() == '\t')) l.pop_back();
    size_t a = 0;
    while (a < l.size() && (l[a] == ' ' || l[a] == '\t')) ++a;
    l.erase(0, a);
    if (!l.empty() && l[0] != '#') out.push_back(l);
    if (out.size() > 10000000) fail(path + ": too many lines");
  }
  return out;
}

std::string list_dir(const std::string& file) {
  const size_t s = file.find_last_of('/');
  return s == std::string::npos ? std::string() : file.substr(0, s + 1);
}

// Backend from --device / --gpu-share / --slice-ms. nullopt-like: *no_device is set when --device gpu found no OpenCL device.
bool pick_backend(const Opts& o, const AudioGpuOpener& open_gpu, AudioBackend& be, std::string* why) {
  const std::string dev = o.str("device", "gpu");
  const double share = o.num("gpu-share", 0.75), slice = o.num("slice-ms", 6.0);
  if (dev != "gpu" && dev != "cpu" && dev != "auto") fail("--device is gpu, cpu or auto");
  if (share < 0.2 || share > 1.0 || slice <= 0 || slice > 1000) fail("--gpu-share is 0.2..1 and --slice-ms 0..1000");
  if (dev == "cpu") { be = cpu_audio_backend(); return true; }
  try {
    if (!open_gpu) fail("this build has no OpenCL backend");
    be = open_gpu(share, slice);
    return true;
  } catch (const std::exception& e) {
    if (dev == "auto") { be = cpu_audio_backend(); std::printf("no OpenCL device (%s): using the CPU\n", e.what()); return true; }
    *why = e.what();
    return false;
  }
}

AudioModelSpec spec_from(const Opts& o) {
  AudioModelSpec m;
  m.arch = o.str("arch", "matchboxnet");
  m.features = o.str("features", "");
  m.seconds = o.num("seconds", 0);
  m.pad = o.str("pad", "");
  m.multilabel = o.flag("multilabel", false);
  m.width = o.integer("width", 0, 0, 4096);
  m.mobile_width = o.num("mobile-width", 1.0);
  m.blocks = o.integer("blocks", 3, 1, 64);
  m.repeat = o.integer("repeat", 1, 1, 16);
  m.embedding = o.integer("embedding", 192, 2, 4096);
  m.cosine_head = o.flag("cosine-head", false);
  m.final_bn = o.flag("final-bn", false);
  m.classes = o.integer("classes", 0, 0, 100000);
  return m;
}

void print_result(const AudioTrainResult& r, bool multilabel) {
  std::printf("result: backend=\"%s\" steps=%d epochs=%d params=%lld train_loss=%.4f val_loss=%.4f ", r.backend.c_str(), r.steps_done, r.epochs_done,
              static_cast<long long>(r.parameters), r.train_loss, r.val_loss);
  if (multilabel) std::printf("val_map=%.4f ", r.val_map); else std::printf("val_accuracy=%.4f ", r.val_accuracy);
  if (std::isfinite(r.val_eer)) std::printf("val_pair_eer=%.4f ", r.val_eer);
  if (std::isfinite(r.trials_eer)) std::printf("trials_eer=%.4f ", r.trials_eer);
  std::printf("ms_per_step=%.1f compute_ms_per_step=%.1f peak_mb=%.0f seconds=%.1f\n", r.ms_per_step, r.compute_ms_per_step, r.peak_mb, r.seconds);
}

int cmd_make_synthetic(const Opts& o) {
  SynthSpec s;
  s.kind = o.str("kind", "events");
  s.out_dir = o.str("out");
  s.classes = o.integer("classes", 6, 2, 512);
  s.per_class = o.integer("per-class", 40, 1, 100000);
  s.test_per_class = o.integer("test-per-class", 10, 0, 100000);
  s.seconds = o.num("seconds", 1.0);
  s.sample_rate = o.integer("sr", 16000, 8000, 48000);
  s.seed = o.seed("seed", 1);
  s.noise = o.num("noise", 0.03);
  s.eval_speakers = o.integer("eval-speakers", 12, 2, 512);
  s.eval_utterances = o.integer("eval-utterances", 5, 2, 1000);
  s.trials = o.integer("trials", 600, 2, 1000000);
  o.expect_all_used();
  const auto t0 = std::chrono::steady_clock::now();
  const SynthResult r = make_synthetic_audio(s);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("wrote %zu training and %zu test clips (%d classes, %.2f s each at %d Hz) in %.1f s\n", r.train_files, r.test_files, s.classes, s.seconds, s.sample_rate, secs);
  std::printf("  train: %s\n  test:  %s\n", r.train_tsv.c_str(), r.test_tsv.c_str());
  if (!r.trials_tsv.empty()) std::printf("  trials: %s (%zu trials over %zu clips of %d unseen speakers)\n", r.trials_tsv.c_str(), r.trial_count, r.eval_files, s.eval_speakers);
  return 0;
}

int cmd_train(const Opts& o, const AudioGpuOpener& open_gpu) {
  AudioTrainSpec t;
  t.model = spec_from(o);
  t.data_file = o.str("data");
  t.val_file = o.str("val");
  t.out_dir = o.str("out", "audio_model");
  t.init_dir = o.str("init");
  t.init_weights = o.str("init-weights");
  t.val_fraction = o.num("val-fraction", 0.2);
  t.epochs = o.integer("epochs", 20, 1, 100000);
  t.max_steps = o.integer("steps", 0, 0, 100000000);
  t.batch = o.integer("batch", 32, 1, 4096);
  t.lr = o.num("lr", 3e-3);
  t.weight_decay = o.num("wd", 1e-4);
  t.warmup = o.num("warmup", 0.05);
  t.clip = o.num("clip", 0);
  t.bn_momentum = static_cast<float>(o.num("bn-momentum", 0.1));
  t.freeze_bn = o.flag("freeze-bn", false);
  t.seed = o.seed("seed", 1);
  t.specaugment = o.flag("specaugment", true);
  t.aug.time_masks = o.integer("time-masks", 2, 0, 64);
  t.aug.freq_masks = o.integer("freq-masks", 2, 0, 64);
  t.aug.time_frac = o.num("time-frac", 0.15);
  t.aug.freq_frac = o.num("freq-frac", 0.15);
  t.mixup = o.num("mixup", 0);
  t.log_every = o.integer("log", 0, 0, 1000000);
  t.eval_every = o.integer("eval-every", 1, 1, 100000);
  t.cache_mb = o.integer("cache-mb", 512, 0, 1 << 20);
  t.threads = o.integer("threads", 0, 0, 256);
  t.trials_file = o.str("trials");
  AudioBackend be;
  std::string why;
  const bool ok = pick_backend(o, open_gpu, be, &why);
  o.expect_all_used();
  if (!ok) { std::fprintf(stderr, "no OpenCL device: %s\n", why.c_str()); return 2; }
  if (t.data_file.empty()) fail("train-audio needs --data FILE.tsv (lines: path<TAB>label)");
  std::printf("backend: %s\n", be.name.c_str());
  std::signal(SIGINT, on_sigint);
  const AudioTrainResult r = train_audio_classifier(be, t, console_sink(), g_control);
  std::signal(SIGINT, SIG_DFL);
  if (r.cancelled) { std::printf("cancelled after %d steps\n", r.steps_done); return 130; }
  print_result(r, t.model.multilabel);
  return 0;
}

AudioModelSpec open_spec_or_dir(const Opts& o, std::string* weights) {
  *weights = o.str("weights");
  if (o.has("model")) return AudioModelSpec();  // the directory holds the spec
  if (weights->empty()) fail("needs --model DIR (a folder written by train-audio) or --weights FILE.safetensors with --arch ...");
  AudioModelSpec m = spec_from(o);
  if (m.arch != "ecapa" && m.classes == 0) m.classes = 2;  // the head of a feature extractor is not read from the file
  return AudioModelSpec::from_json(m.to_json());  // range checks
}

std::vector<std::string> files_from(const Opts& o) {
  std::vector<std::string> f;
  if (o.has("wav")) f.push_back(o.str("wav"));
  if (o.has("list")) {
    const std::string list = o.str("list"), dir = list_dir(list);
    for (const std::string& l : read_list(list)) f.push_back(!l.empty() && l[0] != '/' ? dir + l : l);
  }
  return f;
}

int cmd_predict(const Opts& o, const AudioGpuOpener& open_gpu) {
  const std::string dir = o.str("model");
  const std::vector<std::string> files = files_from(o);
  const int top = o.integer("top", 3, 1, 1000), batch = o.integer("batch", 8, 1, 256);
  AudioBackend be;
  std::string why;
  const bool ok = pick_backend(o, open_gpu, be, &why);
  o.expect_all_used();
  if (dir.empty()) fail("predict-audio needs --model DIR");
  if (files.empty()) fail("predict-audio needs --wav FILE or --list FILE");
  if (!ok) { std::fprintf(stderr, "no OpenCL device: %s\n", why.c_str()); return 2; }
  AudioModel m(dir, be, batch);
  const auto t0 = std::chrono::steady_clock::now();
  const auto preds = m.predict(files, top);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  for (size_t i = 0; i < files.size(); ++i) {
    std::printf("%s:", files[i].c_str());
    for (const ClassScore& c : preds[i].top) std::printf("  %s %.1f%%", c.label.c_str(), 100 * c.probability);
    std::printf("\n");
  }
  std::printf("%zu files in %.2f s (%s)\n", files.size(), secs, be.name.c_str());
  return 0;
}

int cmd_embed(const Opts& o, const AudioGpuOpener& open_gpu) {
  std::string weights;
  const AudioModelSpec spec = open_spec_or_dir(o, &weights);
  const std::string dir = o.str("model");
  std::vector<std::string> files = files_from(o);
  const std::string trials_file = o.str("trials"), out = o.str("out");
  const bool normalize = o.flag("normalize", true);
  const int windows = o.integer("windows", 4, 1, 64), batch = o.integer("batch", 8, 1, 256);
  AudioBackend be;
  std::string why;
  const bool ok = pick_backend(o, open_gpu, be, &why);
  o.expect_all_used();
  if (files.empty() && trials_file.empty()) fail("embed-audio needs --wav FILE, --list FILE or --trials FILE");
  if (!ok) { std::fprintf(stderr, "no OpenCL device: %s\n", why.c_str()); return 2; }
  std::unique_ptr<AudioModel> m = dir.empty() ? std::make_unique<AudioModel>(spec, weights, be, batch) : std::make_unique<AudioModel>(dir, be, batch);
  std::printf("backend: %s, %s, embedding of the %s, clips of %.1f s (%s features)\n", be.name.c_str(), m->spec().arch.c_str(),
              m->spec().arch == "ecapa" ? "speaker layer" : "pooled features", static_cast<double>(m->features().samples) / m->features().sample_rate, m->features().name.c_str());
  if (!trials_file.empty()) {
    const auto trials = load_trials(trials_file);
    const VerificationReport r = verify_trials(*m, trials);
    std::printf("trials %s: %zu scored (%zu target, %zu non-target, %zu skipped) in %.2f s\n", trials_file.c_str(), r.trials, r.targets, r.nontargets, r.skipped, r.seconds);
    std::printf("EER %.2f%% at cosine threshold %.4f, minDCF(p_target 0.01) %.3f\n", 100 * r.eer.eer, r.eer.threshold, r.eer.min_dcf);
    if (!files.empty()) std::printf("(--wav / --list ignored with --trials)\n");
    return 0;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto emb = m->embed(files, normalize, windows);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const size_t dim = emb.empty() ? 0 : emb[0].size();
  for (size_t i = 0; i < files.size(); ++i) {
    std::printf("%s: dim %zu [", files[i].c_str(), dim);
    for (size_t k = 0; k < std::min<size_t>(6, dim); ++k) std::printf("%s%.4f", k ? ", " : "", static_cast<double>(emb[i][k]));
    std::printf("%s]\n", dim > 6 ? ", ..." : "");
  }
  if (files.size() >= 2 && files.size() <= 12) {
    std::printf("cosine similarity:\n");
    for (size_t i = 0; i < files.size(); ++i) {
      for (size_t k = 0; k < files.size(); ++k) std::printf(" %6.3f", cosine_similarity(emb[i], emb[k]));
      std::printf("\n");
    }
  }
  std::printf("%zu embeddings in %.2f s\n", files.size(), secs);
  if (!out.empty()) {
    std::string js = "{\"dim\":" + std::to_string(dim) + ",\"files\":" + JsonOut::array_of_strings(files) + ",\"embeddings\":[";
    for (size_t i = 0; i < emb.size(); ++i) {
      js += i ? ",[" : "[";
      for (size_t k = 0; k < emb[i].size(); ++k) { char b[32]; std::snprintf(b, sizeof b, "%s%.8g", k ? "," : "", static_cast<double>(emb[i][k])); js += b; }
      js += "]";
    }
    js += "]}\n";
    std::ofstream f(out, std::ios::binary);
    f << js;
    if (!f) fail("cannot write " + out);
    std::printf("wrote %s\n", out.c_str());
  }
  return 0;
}

}  // namespace

bool audio_cli(const std::string& mode, const std::map<std::string, std::string>& args, int* exit_code, const AudioGpuOpener& open_gpu) {
  int rc = 0;
  const Opts o(args);
  if (mode == "make-synthetic-audio") rc = cmd_make_synthetic(o);
  else if (mode == "train-audio") rc = cmd_train(o, open_gpu);
  else if (mode == "predict-audio") rc = cmd_predict(o, open_gpu);
  else if (mode == "embed-audio") rc = cmd_embed(o, open_gpu);
  else return false;
  if (exit_code) *exit_code = rc;
  return true;
}

}  // namespace aic::engine
