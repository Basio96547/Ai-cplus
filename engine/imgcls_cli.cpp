// Command line of the image classifier (see engine/imgcls_cli.h). Needs OpenCL for --device gpu / auto.
#include "engine/imgcls_cli.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/imgcls.h"
#include "engine/json_out.h"
#include "engine/runner.h"

namespace aic::engine {

namespace {

Control g_ctl;  // Ctrl-C stops the run cleanly (nothing is saved); the second Ctrl-C ends the process
void on_sigint(int) { g_ctl.cancel(); std::signal(SIGINT, SIG_DFL); }

struct Opts {
  std::map<std::string, std::vector<std::string>> kv;
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second.back(); }
  double num(const std::string& k, double d) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.back().c_str(), &end);
    if (end == it->second.back().c_str() || *end) throw std::runtime_error("--" + k + " expects a number, got \"" + it->second.back() + "\"");
    return v;
  }
  bool flag(const std::string& k, bool d) const {
    if (!has(k)) return d;
    const std::string v = str(k);
    if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    throw std::runtime_error("--" + k + " expects 1 or 0, got \"" + v + "\"");
  }
  int integer(const std::string& k, int d) const {
    const double v = num(k, d);
    if (v != static_cast<double>(static_cast<long long>(v)) || v < -2e9 || v > 2e9) throw std::runtime_error("--" + k + " expects a whole number");
    return static_cast<int>(v);
  }
};

Opts parse(int argc, char** argv, const std::set<std::string>& known) {
  Opts o;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0 || a.size() < 3) throw std::runtime_error("unexpected argument: " + a);
    std::string key = a.substr(2), val;
    const size_t eq = key.find('=');
    if (eq != std::string::npos) { val = key.substr(eq + 1); key.resize(eq); }
    else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) val = argv[++i];
    else val = "1";
    if (!known.count(key)) throw std::runtime_error("unknown option --" + key);
    o.kv[key].push_back(val);
  }
  return o;
}

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

// GPU session or the CPU reference executor. Returns false when no OpenCL device exists (exit code 2).
struct Device {
  Session session;
  ImgExecFactory factory;
};
bool open_device(const Opts& o, Device* d) {
  const std::string which = o.str("device", "auto");
  if (which != "auto" && which != "gpu" && which != "cpu") throw std::runtime_error("--device must be auto, gpu or cpu");
  if (which == "cpu") {
    d->factory = cpu_img_exec_factory();
    std::printf("device: CPU reference executor (slow: meant for tests and PCs without OpenCL)\n");
    return true;
  }
  const double share = o.num("gpu-share", 0.75), slice = o.num("slice-ms", 6.0);
  try {
    d->session = open_session(share, slice);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "no OpenCL device: %s\n", e.what());
    return false;
  }
  d->factory = gpu_img_exec_factory(d->session);
  std::printf("device: %s\n", d->session.dev->name().c_str());
  if (share < 0.999) std::printf("graphics-friendly mode: GPU kept ~%.0f%% busy in ~%.0f ms bursts (--gpu-share 1 = full speed)\n", 100 * std::max(0.2, share), slice);
  return true;
}

int cmd_train(int argc, char** argv) {
  static const std::set<std::string> known = {"model", "data", "out", "mode", "steps", "batch", "image", "lr", "freeze-bn", "bn-affine", "aug-copies", "augment", "holdout", "weight-decay",
                                              "label-smoothing", "head-lr", "head-l2", "cache-mb", "fast-jpeg", "threads", "seed", "log", "device", "gpu-share", "slice-ms", "thermal", "temp-soft",
                                              "temp-hard", "cpu-soft", "cpu-hard", "min-duty", "power", "pause-above", "min-battery"};
  const Opts o = parse(argc, argv, known);
  if (!o.has("model")) throw std::runtime_error("--model DIR is required (a timm hub folder, e.g. timm/mobilenetv3_large_100.ra_in1k)");
  if (!o.has("data")) throw std::runtime_error("--data TSV|FOLDER is required (lines path<TAB>label, or a folder with one sub-folder per class)");
  ImgClsSpec s;
  s.model_dir = o.str("model");
  s.data = o.str("data");
  s.out_dir = o.str("out", "imgcls_out");
  const std::string mode = o.str("mode", "head");
  if (mode != "head" && mode != "full") throw std::runtime_error("--mode must be head or full");
  s.mode = mode == "full" ? TrainMode::Full : TrainMode::HeadOnly;
  s.freeze_bn = o.flag("freeze-bn", true);
  s.train_bn_affine = o.flag("bn-affine", true);
  s.image = o.integer("image", 0);
  s.batch = o.integer("batch", 8);
  s.steps = o.integer("steps", 0);
  s.aug_copies = o.integer("aug-copies", 1);
  s.augment = o.flag("augment", true);
  s.lr = o.num("lr", 3e-4);
  s.weight_decay = o.num("weight-decay", 0.0);
  s.label_smoothing = o.num("label-smoothing", 0.0);
  s.head_lr = o.num("head-lr", 0.05);
  s.head_l2 = o.num("head-l2", 1e-3);
  s.holdout = o.num("holdout", 0.1);
  s.log_every = o.integer("log", 0);
  s.cache_mb = static_cast<size_t>(std::max(0.0, o.num("cache-mb", 0)));  // 0 = automatic (kImgCacheMbHead / kImgCacheMbFull)
  s.fast_jpeg = o.flag("fast-jpeg", false);
  s.threads = o.integer("threads", 0);
  s.seed = static_cast<uint64_t>(o.num("seed", 1));
  s.thermal = o.str("thermal", "auto");
  if (s.thermal != "auto" && s.thermal != "off" && s.thermal != "log") throw std::runtime_error("--thermal must be auto, off or log");
  auto opt = [&](const char* k) { return o.has(k) ? o.num(k, 0) : kNaN; };
  s.temp_soft = opt("temp-soft"); s.temp_hard = opt("temp-hard"); s.cpu_soft = opt("cpu-soft"); s.cpu_hard = opt("cpu-hard"); s.min_duty = opt("min-duty");
  const std::string power = o.str("power", "any");
  if (power != "any" && power != "plugged") throw std::runtime_error("--power must be any or plugged");
  s.plugged_only = power == "plugged";
  s.pause_above_c = o.num("pause-above", 0);
  s.min_battery_pct = o.integer("min-battery", 0);
  Device dev;
  if (!open_device(o, &dev)) return 2;
  std::signal(SIGINT, on_sigint);
  const ImgClsResult r = train_image_classifier(dev.factory, s, console_sink(), g_ctl);
  if (r.cancelled) return 130;
  std::printf("\nresult: %s accuracy %.1f%% (chance %.1f%%), loss %.4f, %d training / %d held-out images, %d steps, %.1fs, peak %.0f MB\n", r.held_out ? "held-out" : "training-set",
              100 * r.accuracy_after, 100 * r.accuracy_before, r.loss_after, r.train_images, r.heldout_images, r.steps_done, r.seconds, r.peak_mb);
  if (r.labels.size() <= 12 && !r.confusion.empty()) {
    std::printf("confusion (rows = true class, columns = predicted):\n");
    for (size_t i = 0; i < r.confusion.size(); ++i) {
      std::printf("  %-14.14s", r.labels[i].c_str());
      for (int v : r.confusion[i]) std::printf(" %4d", v);
      std::printf("\n");
    }
  }
  std::printf("saved to %s/\n", r.out_dir.c_str());
  return 0;
}

int cmd_predict(int argc, char** argv) {
  static const std::set<std::string> known = {"model", "image", "dir", "list", "head", "labels", "topk", "batch", "json", "device", "gpu-share", "slice-ms", "fast-jpeg"};
  const Opts o = parse(argc, argv, known);
  if (!o.has("model")) throw std::runtime_error("--model DIR is required");
  ImgPredictSpec p;
  p.model_dir = o.str("model");
  p.head = o.str("head");
  p.labels_file = o.str("labels");
  p.topk = o.integer("topk", 5);
  p.batch = o.integer("batch", 8);
  p.fast_jpeg = o.flag("fast-jpeg", false);
  if (o.has("image")) p.images = o.kv.at("image");
  if (o.has("dir")) { const auto f = list_image_files(o.str("dir")); p.images.insert(p.images.end(), f.begin(), f.end()); }
  if (o.has("list")) {
    std::ifstream f(o.str("list"));
    if (!f) throw std::runtime_error("cannot open " + o.str("list"));
    std::string line;
    while (std::getline(f, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty() && line[0] != '#') p.images.push_back(line);
    }
  }
  if (p.images.empty()) throw std::runtime_error("no images: give --image FILE (repeatable), --dir FOLDER or --list FILE");
  const bool json = o.flag("json", false);
  Device dev;
  if (!open_device(o, &dev)) return 2;
  ImgPredictStats st;
  const std::vector<ImgPrediction> out = predict_images(dev.factory, p, &st);
  int failed = 0;
  for (const ImgPrediction& r : out) {
    if (!r.error.empty()) ++failed;
    if (json) {
      std::string tops = "[";
      for (size_t i = 0; i < r.top.size(); ++i) {
        JsonOut t;
        t.str("label", r.top[i].label).num("probability", r.top[i].probability);
        tops += (i ? "," : "") + t.done();
      }
      tops += "]";
      JsonOut j;
      j.str("path", r.path).raw("top", tops);
      if (!r.error.empty()) j.str("error", r.error);
      std::printf("%s\n", j.done().c_str());
      continue;
    }
    std::printf("%s\n", r.path.c_str());
    if (!r.error.empty()) { std::printf("  error: %s\n", r.error.c_str()); continue; }
    for (size_t i = 0; i < r.top.size(); ++i) std::printf("  %zu. %-32.32s %5.1f%%\n", i + 1, r.top[i].label.c_str(), 100 * r.top[i].probability);
  }
  std::fprintf(json ? stderr : stdout, "%zu image(s), %d class(es), %.0f ms per image on %s (model load %.2fs), peak memory %.0f MB%s\n", out.size() - static_cast<size_t>(failed), st.classes, st.ms_per_image,
               st.device.c_str(), st.load_s, peak_rss_mb(), failed ? " (some images could not be read)" : "");
  return failed == static_cast<int>(out.size()) ? 1 : 0;
}

}  // namespace

int imgcls_cli(int argc, char** argv) {
  const std::string mode = argc >= 2 ? argv[1] : "";
  if (mode == "imgcls-train") return cmd_train(argc, argv);
  if (mode == "imgcls-predict") return cmd_predict(argc, argv);
  throw std::runtime_error("unknown image classifier command: " + mode);
}

}  // namespace aic::engine
