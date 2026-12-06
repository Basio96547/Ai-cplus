// Command line of the PointNet engine: make-synthetic-points, train-points, predict-points (options: engine/points_cli.h).
// aic_lora forwards the three modes here before it opens any device, so make-synthetic-points and --backend cpu need no OpenCL.
#include "engine/points_cli.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

#include "engine/points_train.h"

namespace aic::engine {

namespace {

namespace fs = std::filesystem;

// Ctrl-C stops a running command cleanly at the next step (a training run saves nothing); the second Ctrl-C ends the process.
// The Control lives in the command, so one process can run several commands (the tests do) without a sticky cancel.
std::atomic<Control*> g_active{nullptr};
void on_sigint(int) {
  if (Control* c = g_active.load()) c->cancel();
  std::signal(SIGINT, SIG_DFL);
}
struct SigintGuard {
  Control ctl;
  void (*prev)(int);
  SigintGuard() : prev(nullptr) {
    g_active.store(&ctl);
    prev = std::signal(SIGINT, on_sigint);
  }
  ~SigintGuard() {
    std::signal(SIGINT, prev == SIG_ERR ? SIG_DFL : prev);
    g_active.store(nullptr);
  }
  SigintGuard(const SigintGuard&) = delete;
  SigintGuard& operator=(const SigintGuard&) = delete;
};

std::string lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

// Strict option access: unknown names, non-numbers and out-of-range values are errors (a typo must not silently train something else).
class Opts {
 public:
  Opts(const std::string& mode, const std::map<std::string, std::string>& kv, const std::set<std::string>& allowed) : kv_(kv) {
    for (const auto& [k, v] : kv_)
      if (!allowed.count(k)) throw std::runtime_error(mode + ": unknown option --" + k + " (the options are listed in engine/points_cli.h)");
  }
  bool has(const std::string& k) const { return kv_.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const {
    auto it = kv_.find(k);
    return it == kv_.end() ? d : it->second;
  }
  std::string req(const std::string& k, const std::string& what) const {
    auto it = kv_.find(k);
    if (it == kv_.end() || it->second.empty()) throw std::runtime_error("--" + k + " is required: " + what);
    return it->second;
  }
  double num(const std::string& k, double d, double lo = std::numeric_limits<double>::lowest(), double hi = std::numeric_limits<double>::max()) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const std::string& s = it->second;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (s.empty() || end != s.c_str() + s.size() || errno == ERANGE || !std::isfinite(v)) throw std::runtime_error("--" + k + ": \"" + s + "\" is not a number");
    if (v < lo || v > hi) throw std::runtime_error("--" + k + " must be in [" + shortnum(lo) + ", " + shortnum(hi) + "] (got " + s + ")");
    return v;
  }
  long long integer(const std::string& k, long long d, long long lo, long long hi) const {
    const double v = num(k, static_cast<double>(d), static_cast<double>(lo), static_cast<double>(hi));
    if (v != std::floor(v)) throw std::runtime_error("--" + k + " must be a whole number (got " + str(k) + ")");
    return static_cast<long long>(v);
  }
  bool flag(const std::string& k, bool d) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const std::string v = lower_ascii(it->second);
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    throw std::runtime_error("--" + k + ": \"" + it->second + "\" is not 0 / 1");
  }

 private:
  static std::string shortnum(double v) {
    char b[48];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
  }
  const std::map<std::string, std::string>& kv_;
};

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind != Event::Kind::Log) return;
    std::printf("%s\n", e.text.c_str());
    std::fflush(stdout);  // progress must show up when the output is a pipe (phone script, Termux)
  };
}

// ---- small text files -----------------------------------------------------------------------------------------------------------

std::vector<std::string> read_lines_limited(const std::string& path, const char* what) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error(path + ": cannot open the " + what);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(f, line)) {
    if (out.empty() && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);  // a UTF-8 byte-order mark (Excel, Notepad) is not part of the first name
    if (out.size() >= (1u << 20)) throw std::runtime_error(path + ": more than 1048576 lines in the " + what);
    out.push_back(line);
  }
  return out;
}

// One class name per line (empty lines ignored), e.g. ModelNet40's modelnet40_shape_names.txt.
std::vector<std::string> read_class_names(const std::string& path) {
  std::vector<std::string> names;
  for (const std::string& l : read_lines_limited(path, "class name list")) {
    const std::string t = trim(l);
    if (!t.empty()) names.push_back(t);
  }
  if (names.empty()) throw std::runtime_error(path + ": no class names");
  return names;
}

// "checkpoint tensor name<TAB>our tensor name" per line; '#' starts a comment. The names ours are listed by `predict-points --inspect 1`.
std::map<std::string, std::string> read_rename_map(const std::string& path) {
  std::map<std::string, std::string> out;
  int ln = 0;
  for (const std::string& raw : read_lines_limited(path, "rename map")) {
    ++ln;
    const std::string line = trim(raw);
    if (line.empty() || line[0] == '#') continue;
    size_t cut = line.find('\t');
    if (cut == std::string::npos) cut = line.find_first_of(" \t");
    const std::string from = cut == std::string::npos ? "" : trim(line.substr(0, cut)), to = cut == std::string::npos ? "" : trim(line.substr(cut + 1));
    if (from.empty() || to.empty() || to.find_first_of(" \t") != std::string::npos)
      throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected \"checkpoint name<TAB>our name\", got \"" + line.substr(0, 80) + "\"");
    if (!out.emplace(from, to).second) throw std::runtime_error(path + ":" + std::to_string(ln) + ": \"" + from + "\" is renamed twice");
  }
  return out;
}

std::vector<std::string> split_commas(const std::string& s) {
  std::vector<std::string> out;
  size_t a = 0;
  while (a <= s.size()) {
    const size_t b = s.find(',', a);
    const std::string part = trim(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (!part.empty()) out.push_back(part);
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return out;
}

// ---- backend ------------------------------------------------------------------------------------------------------------------------

struct Backend {
  bool gpu = false;
  Session session;
};

// false: --backend gpu was asked for and there is no OpenCL device (exit code 2, like the other aic_lora modes).
bool open_backend(const Opts& o, Backend& b) {
  const std::string want = o.str("backend", "auto");
  if (want != "auto" && want != "gpu" && want != "cpu") throw std::runtime_error("--backend must be auto, gpu or cpu (got \"" + want + "\")");
  const double share = o.num("gpu-share", 0.75, 0.05, 1.0), slice = o.num("slice-ms", 6.0, 0.5, 1000.0);  // checked for every backend
  if (want == "cpu") {
    std::printf("device: cpu (reference executor)\n");
    return true;
  }
  try {
    b.session = open_session(share, slice);
    b.gpu = true;
  } catch (const std::exception& e) {
    if (want == "gpu") {
      std::fprintf(stderr, "no OpenCL device: %s\n", e.what());
      return false;
    }
    std::printf("no OpenCL device (%s): using the CPU reference executor\ndevice: cpu (reference executor)\n", e.what());
    return true;
  }
  std::printf("device: %s\n", b.session.dev->name().c_str());
  if (share < 0.999) std::printf("graphics-friendly mode: GPU kept ~%.0f%% busy in ~%.0f ms bursts, GPU priority: %s (--gpu-share 1 = full speed)\n", 100 * std::max(0.2, share), slice, b.session.dev->priority_status().c_str());
  else std::printf("graphics-friendly mode: off (full speed), GPU priority: %s\n", b.session.dev->priority_status().c_str());
  return true;
}

// ---- make-synthetic-points ----------------------------------------------------------------------------------------------------------

int cmd_make_synthetic(const std::map<std::string, std::string>& kv) {
  const Opts o("make-synthetic-points", kv, {"out", "task", "per-class", "points", "format", "layout", "noise", "seed"});
  const std::string out = o.req("out", "the folder to write the synthetic point clouds to");
  const std::string task = o.str("task", "cls");
  if (task != "cls" && task != "seg") throw std::runtime_error("--task must be cls or seg (got \"" + task + "\")");
  const bool seg = task == "seg";
  const int per_class = static_cast<int>(o.integer("per-class", 40, 1, 100000));
  const int points = static_cast<int>(o.integer("points", 1024, 16, 1 << 20));
  const std::string format = o.str("format", "mix"), layout = o.str("layout", "shapenet");
  const float noise = static_cast<float>(o.num("noise", 0.01, 0.0, 1.0));
  const uint64_t seed = static_cast<uint64_t>(o.integer("seed", 1, 0, 1ll << 52));
  if (seg == false && o.has("layout")) throw std::runtime_error("--layout applies to --task seg only");
  const size_t files = write_synthetic_points(out, seg, per_class, points, seed, format, layout, noise);
  if (!seg) {
    std::printf("wrote %zu point clouds (%d each of %d shapes: ", files, per_class, kSynthShapes);
    for (int c = 0; c < kSynthShapes; ++c) std::printf("%s%s", c ? " " : "", synth_shape_name(c));
    std::printf(") with %d points each to %s/<shape>/ (format %s)\n", points, out.c_str(), format.c_str());
    std::printf("train on them: aic_lora train-points --data %s --task cls --points %d\n", out.c_str(), std::min(points, 1024));
  } else if (layout == "shapenet") {
    std::printf("wrote %d objects (parts:", per_class * kSynthShapes);
    for (int p = 0; p < kSynthParts; ++p) std::printf(" %s", synth_part_name(p));
    std::printf(") with %d points each: clouds in %s/points/ (format %s), labels in %s/points_label/*.seg (one integer per point, 0-based)\n", points, out.c_str(), format.c_str(), out.c_str());
    std::printf("train on them: aic_lora train-points --data %s --task seg --points %d\n", out.c_str(), std::min(points, 1024));
  } else {
    std::printf("wrote %d objects with %d points each to %s/*.txt (x y z label per line)\n", per_class * kSynthShapes, points, out.c_str());
    std::printf("train on them: aic_lora train-points --data %s --task seg --label-column 1 --points %d\n", out.c_str(), std::min(points, 1024));
  }
  return 0;
}

// ---- train-points ------------------------------------------------------------------------------------------------------------------

int cmd_train(const std::map<std::string, std::string>& kv) {
  const Opts o("train-points", kv,
               {"data", "task", "out", "points", "batch", "steps", "epochs", "size", "optimizer", "lr", "wd", "momentum", "seed", "input-transform", "feature-transform", "reg-weight", "freeze-bn", "augment",
                "rotate", "jitter", "jitter-clip", "scale-min", "scale-max", "resample", "mesh-points", "test-fraction", "max-per-class", "max-clouds", "label-column", "label-offset", "classes",
                "per-class", "noise", "init", "reset-head", "rename", "log", "eval-every", "warmup", "lr-final", "backend", "gpu-share", "slice-ms"});
  PointsSpec s;
  s.data = o.req("data", "a dataset folder, a list file (path<TAB>label), or the word synthetic");
  s.task = o.str("task", "cls");
  s.out_dir = o.str("out", "points_out");
  s.points = static_cast<int>(o.integer("points", s.points, 0, 1 << 24));
  s.batch = static_cast<int>(o.integer("batch", s.batch, 0, 1 << 20));
  s.steps = static_cast<int>(o.integer("steps", 0, 0, 100000000));
  s.epochs = static_cast<int>(o.integer("epochs", 0, 0, 1000000));
  s.size = o.str("size", s.size);
  s.optimizer = o.str("optimizer", s.optimizer);
  s.lr = o.num("lr", s.lr);
  s.weight_decay = o.num("wd", s.weight_decay);
  s.momentum = o.num("momentum", s.momentum);
  s.warmup = o.num("warmup", s.warmup);
  s.lr_final = o.num("lr-final", s.lr_final);
  s.seed = static_cast<uint64_t>(o.integer("seed", 1, 0, 1ll << 52));
  s.input_transform = o.flag("input-transform", true);
  s.feature_transform = o.flag("feature-transform", true);
  s.reg_weight = o.num("reg-weight", s.reg_weight);
  s.freeze_bn = o.flag("freeze-bn", false);
  s.augment = o.flag("augment", true);
  s.rotate_deg = static_cast<float>(o.num("rotate", s.rotate_deg, 0.0, 360.0));
  s.jitter = static_cast<float>(o.num("jitter", s.jitter, 0.0, 1.0));
  s.jitter_clip = static_cast<float>(o.num("jitter-clip", s.jitter_clip, 0.0, 1.0));
  s.scale_lo = static_cast<float>(o.num("scale-min", s.scale_lo, 0.01, 100.0));
  s.scale_hi = static_cast<float>(o.num("scale-max", s.scale_hi, 0.01, 100.0));
  if (s.scale_lo > s.scale_hi) throw std::runtime_error("--scale-min must not exceed --scale-max");
  s.resample = o.str("resample", s.resample);
  s.mesh_points = static_cast<size_t>(o.integer("mesh-points", static_cast<long long>(s.mesh_points), 16, 1 << 24));
  s.test_fraction = o.num("test-fraction", s.test_fraction, 0.0, 0.9);
  s.max_per_class = static_cast<size_t>(o.integer("max-per-class", 0, 0, 1 << 30));
  s.max_clouds = static_cast<size_t>(o.integer("max-clouds", 0, 0, 1 << 30));
  s.label_column = o.flag("label-column", false);
  s.label_offset = static_cast<int>(o.integer("label-offset", 0, -1000000, 1000000));
  s.classes = static_cast<int>(o.integer("classes", 0, 0, 1 << 20));
  s.synth_per_class = static_cast<int>(o.integer("per-class", s.synth_per_class, 0, 1 << 20));
  s.synth_noise = static_cast<float>(o.num("noise", s.synth_noise, 0.0, 1.0));
  if (s.data != "synthetic" && (o.has("per-class") || o.has("noise"))) std::fprintf(stderr, "warning: --per-class and --noise only apply to --data synthetic (ignored)\n");
  s.init = o.str("init");
  s.reset_head = o.flag("reset-head", false);
  if (o.has("rename")) s.rename = read_rename_map(o.str("rename"));
  s.log_every = static_cast<int>(o.integer("log", 0, 0, 100000000));
  s.eval_every = static_cast<int>(o.integer("eval-every", 0, 0, 100000000));

  Backend be;
  if (!open_backend(o, be)) return 2;
  SigintGuard guard;
  const PointsResult r = be.gpu ? train_points(be.session, s, console_sink(), guard.ctl) : train_points_cpu(s, console_sink(), guard.ctl);
  if (r.cancelled) {
    std::printf("cancelled after %d steps\n", r.steps_done);
    return 130;
  }
  // One stable line for scripts (scripts/pointnet_phone.sh reads it): key=value pairs without spaces, then out= and device= (free text) last.
  const char* eval_set = r.held_out ? "held_out" : "train";
  if (r.seg) {
    std::printf("result: task=seg eval=%s point_accuracy=%.1f%% miou=%.3f point_accuracy_before=%.1f%% miou_before=%.3f steps=%d ms_per_step=%.0f peak_mb=%.0f seconds=%.1f out=%s device=%s\n", eval_set, 100 * r.accuracy_after,
                r.miou_after, 100 * r.accuracy_before, r.miou_before, r.steps_done, r.ms_per_step, r.peak_mb, r.seconds, r.out_dir.c_str(), r.device.c_str());
  } else {
    std::printf("result: task=cls eval=%s accuracy=%.1f%% mean_class_accuracy=%.1f%% accuracy_before=%.1f%% steps=%d ms_per_step=%.0f peak_mb=%.0f seconds=%.1f out=%s device=%s\n", eval_set, 100 * r.accuracy_after,
                100 * r.class_accuracy_after, 100 * r.accuracy_before, r.steps_done, r.ms_per_step, r.peak_mb, r.seconds, r.out_dir.c_str(), r.device.c_str());
  }
  return 0;
}

// ---- predict-points ------------------------------------------------------------------------------------------------------------------

int cmd_predict(const std::map<std::string, std::string>& kv) {
  const Opts o("predict-points", kv,
               {"model", "weights", "config", "task", "classes", "size", "points", "input-transform", "feature-transform", "input", "top", "batch", "class-names", "out", "label-column", "label-offset", "rename",
                "inspect", "resample", "mesh-points", "seed", "backend", "gpu-share", "slice-ms"});
  PointsPredictSpec p;
  p.model_dir = o.str("model");
  p.weights = o.str("weights");
  p.config = o.str("config");
  if (p.model_dir.empty() && p.weights.empty()) throw std::runtime_error("give --model DIR (a train-points output folder) or --weights FILE (a safetensors checkpoint)");
  p.inspect = o.flag("inspect", false);
  p.task = o.str("task", p.task);
  if (p.task != "cls" && p.task != "seg") throw std::runtime_error("--task must be cls or seg (got \"" + p.task + "\")");
  p.points = static_cast<int>(o.integer("points", p.points, 16, 1 << 16));
  p.classes = static_cast<int>(o.integer("classes", p.classes, 1, 1 << 20));
  p.size = o.str("size", p.size);
  p.input_transform = o.flag("input-transform", true);
  p.feature_transform = o.flag("feature-transform", true);
  p.top_k = static_cast<int>(o.integer("top", p.top_k, 1, 1000));
  p.batch = static_cast<int>(o.integer("batch", p.batch, 1, 1024));
  p.resample = o.str("resample", p.resample);
  if (p.resample != "random" && p.resample != "fps") throw std::runtime_error("--resample must be random or fps");
  p.mesh_points = static_cast<size_t>(o.integer("mesh-points", static_cast<long long>(p.mesh_points), 16, 1 << 24));
  p.label_column = o.flag("label-column", false);
  p.label_offset = static_cast<int>(o.integer("label-offset", 0, -1000000, 1000000));
  p.out_dir = o.str("out");
  p.seed = static_cast<uint64_t>(o.integer("seed", 1, 0, 1ll << 52));
  if (o.has("class-names")) p.class_names = read_class_names(o.str("class-names"));
  if (o.has("rename")) p.rename = read_rename_map(o.str("rename"));
  p.inputs = split_commas(o.str("input"));
  if (!p.inspect && p.inputs.empty()) throw std::runtime_error("--input FILE|DIR[,FILE|DIR...] is required (a point cloud file, or a folder of them)");

  if (p.inspect) {  // lists the checkpoint, never runs a graph: no device
    Control unused;
    predict_points_cpu(p, console_sink(), unused);
    return 0;
  }
  Backend be;
  if (!open_backend(o, be)) return 2;
  SigintGuard guard;
  const std::vector<PointsPrediction> preds = be.gpu ? predict_points(be.session, p, console_sink(), guard.ctl) : predict_points_cpu(p, console_sink(), guard.ctl);
  if (guard.ctl.cancelled()) {
    std::printf("cancelled\n");
    return 130;
  }

  std::vector<std::string> names = p.class_names;
  if (names.empty() && !p.model_dir.empty()) names = read_points_model_info(p.model_dir + "/pointnet.json").class_names;
  double acc_sum = 0;
  size_t acc_n = 0;
  for (const PointsPrediction& pr : preds) {
    if (!pr.top.empty()) {
      std::printf("%s: %s (%.1f%%)", pr.input.c_str(), pr.top[0].first.c_str(), 100 * pr.top[0].second);
      if (pr.top.size() > 1) {
        std::printf("   next:");
        for (size_t i = 1; i < pr.top.size(); ++i) std::printf(" %s %.1f%%%s", pr.top[i].first.c_str(), 100 * pr.top[i].second, i + 1 < pr.top.size() ? "," : "");
      }
      std::printf("\n");
    } else {
      std::printf("%s: %zu points, per part:", pr.input.c_str(), pr.part.size());
      for (size_t k = 0; k < pr.part_counts.size(); ++k)
        if (pr.part_counts[k] > 0) std::printf(" %s %d", k < names.size() ? names[k].c_str() : ("part " + std::to_string(k)).c_str(), pr.part_counts[k]);
      if (!std::isnan(pr.accuracy)) {
        std::printf("   point accuracy %.1f%%", 100 * pr.accuracy);
        acc_sum += pr.accuracy;
        ++acc_n;
      }
      if (!pr.seg_file.empty()) std::printf("   -> %s", pr.seg_file.c_str());
      std::printf("\n");
    }
  }
  if (acc_n > 1) std::printf("mean point accuracy over %zu clouds: %.1f%%\n", acc_n, 100 * acc_sum / static_cast<double>(acc_n));
  if (!p.out_dir.empty() && !preds.empty() && !preds[0].part.empty())
    std::printf("predicted labels written to %s/<name>.seg: one integer per input point, in the order of the input (the network sees at most %zu points per cloud; every other point takes the label of its nearest sampled point)\n", p.out_dir.c_str(), preds[0].sampled);
  std::printf("peak memory: %.0f MB\n", peak_rss_mb());
  return 0;
}

}  // namespace

int points_cli(const std::string& mode, const std::map<std::string, std::string>& options) {
  if (mode == "make-synthetic-points") return cmd_make_synthetic(options);
  if (mode == "train-points") return cmd_train(options);
  if (mode == "predict-points") return cmd_predict(options);
  throw std::runtime_error("unknown points mode \"" + mode + "\" (make-synthetic-points, train-points, predict-points)");
}

}  // namespace aic::engine
