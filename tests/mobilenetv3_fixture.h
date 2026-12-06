#pragma once
// Helpers shared by tests/test_mobilenetv3.cpp (CPU) and tests/test_mobilenetv3_gpu.cpp: fixture lookup, the fixture cases
// (tests/data/mobilenetv3/<case>: config.json, model.safetensors, expected.safetensors from scripts/make_mobilenetv3_fixture.py),
// error metrics, process peak memory.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <sstream>
#include <unistd.h>

#include "core/tensor.h"
#include "engine/imgcls.h"
#include "io/image.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "nn/mobilenetv3.h"
#include "runtime/executor.h"
#include "tests/imgcls_synth.h"

using namespace aic;
using namespace aic::nn;
namespace fs = std::filesystem;

static inline double vm_hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}
static inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static inline fs::path find_data(const char* name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  return {};
}

// max |got - ref| / max(max |ref|, 1e-6): an error relative to the scale of the tensor
// `floor` raises the denominator for tensors that are mathematically ~0 (the bias of a BatchNorm directly followed by a conv + BatchNorm
// has an exactly vanishing gradient in batch-statistics mode: 1e-15 in float64, round-off noise in float32).
static inline double rel_err(const float* got, const Tensor& ref, double floor = 0.0) {
  double mx = 0, ms = std::max(1e-6, floor);
  for (size_t i = 0; i < ref.numel(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(got[i]) - ref[i]));
    ms = std::max(ms, std::fabs(static_cast<double>(ref[i])));
  }
  return mx / ms;
}

struct Case {
  std::string name;
  fs::path dir;
  MobileNetV3Config cfg;
  int batch = 0;
  std::unique_ptr<io::SafetensorsFile> exp, weights;
};

static inline Case open_case(const std::string& name) {
  Case c;
  c.name = name;
  c.dir = find_data(("mobilenetv3/" + name).c_str());
  if (c.dir.empty()) throw std::runtime_error("fixture tests/data/mobilenetv3/" + name + " not found (run from the repo root or set AIC_TEST_DATA)");
  c.cfg = read_mobilenetv3_config(c.dir.string());
  c.exp = std::make_unique<io::SafetensorsFile>((c.dir / "expected.safetensors").string());
  c.weights = std::make_unique<io::SafetensorsFile>((c.dir / "model.safetensors").string());
  const Tensor in = c.exp->load("input");
  c.batch = static_cast<int>(in.dim(0));
  c.cfg.batch = c.batch;
  c.cfg.image = static_cast<int>(in.dim(2));
  return c;
}

static inline double max_abs_of(const io::SafetensorsFile& f, const std::string& prefix) {
  double g = 0;
  for (const auto& [name, info] : f.tensors()) {
    if (name.rfind(prefix, 0) != 0) continue;
    const Tensor t = f.load(name);
    for (size_t i = 0; i < t.numel(); ++i) g = std::max(g, std::fabs(static_cast<double>(t[i])));
  }
  return g;
}

// PyTorch's own float32 forward differs from its float64 forward by up to 3.7e-5 (relative to the largest value) on these random models
// (measured: scripts / the generator's note); the engine has to stay within the same noise, not beat it.
static constexpr double kEvalTol = 6e-5, kLossTol = 5e-5, kGradTol = 1e-3;

static inline std::map<int, int> grad_of(const Program& p) {
  std::map<int, int> m;
  for (const auto& [param, grad] : p.param_grads) m[param] = grad;
  return m;
}


// ---- image classifier pipeline tests: helpers shared by the CPU and the OpenCL test ------------------------------------------
namespace eng = aic::engine;
namespace synth = imgcls_synth;

struct Logs {
  std::vector<std::string> lines;
  eng::EventSink sink() {
    static const bool verbose = std::getenv("AIC_TEST_VERBOSE") != nullptr;
    return [this](const eng::Event& e) { if (e.kind == eng::Event::Kind::Log) { lines.push_back(e.text); if (verbose) std::cout << "    | " << e.text << "\n"; } };
  }
  bool has(const std::string& s) const { for (const auto& l : lines) if (l.find(s) != std::string::npos) return true; return false; }
};

static inline std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static inline void spit(const std::string& path, const std::string& s) { std::ofstream(path, std::ios::binary | std::ios::trunc).write(s.data(), static_cast<std::streamsize>(s.size())); }

static inline void write_png(const std::string& path, const io::Image& im) {
  const auto b = io::encode_png(im);
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}

// message of the std::runtime_error a callable throws, "" when it does not throw one
template <class F> static inline std::string error_of(F f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); } catch (const std::exception& e) { return std::string("NOT runtime_error: ") + e.what(); }
  return "";
}

struct Work {
  fs::path root;
  Work() {
    const char* t = std::getenv("TMPDIR");
    root = fs::path(t && *t ? t : "/tmp") / ("aic_mnv3_imgcls_" + std::to_string(getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
  }
  ~Work() { std::error_code ec; fs::remove_all(root, ec); }
  std::string dir(const std::string& n) const { return (root / n).string(); }
};

static inline std::vector<std::string> jpeg_lines() {
  const fs::path jd = find_data("mobilenetv3/jpeg");
  std::vector<std::string> v;
  if (jd.empty()) return v;
  for (int c = 0; c < 3; ++c)
    for (int k = 0; k < 2; ++k) v.push_back(fs::absolute(jd / (std::string(synth::class_name(c)) + "_" + std::to_string(k) + ".jpg")).string() + "\t" + synth::class_name(c));
  return v;
}

static inline eng::ImgClsSpec base_spec(const std::string& model_dir, const std::string& data, const std::string& out) {
  eng::ImgClsSpec s;
  s.model_dir = model_dir; s.data = data; s.out_dir = out;
  s.thermal = "off"; s.cache_mb = 64; s.threads = 2; s.seed = 1;
  s.batch = 8; s.holdout = 0.25;
  return s;
}

// accuracy of predict_images (class names are the folder / TSV labels) on a fresh set of photos of the three classes
static inline double predict_accuracy(const std::string& model_dir, const std::string& head, const std::vector<std::string>& files, const std::vector<int>& truth, std::vector<eng::ImgPrediction>* out = nullptr) {
  eng::ImgPredictSpec ps;
  ps.model_dir = model_dir; ps.head = head; ps.images = files; ps.topk = 3; ps.batch = 4;
  const std::string names = (fs::path(files[0]).parent_path() / "class_names.txt").string();
  if (!head.empty()) { spit(names, "disc\nsquare\ntriangle\n"); ps.labels_file = names; }  // a base model + head file carries no class names
  const auto r = eng::predict_images(eng::cpu_img_exec_factory(), ps);
  int ok = 0;
  for (size_t i = 0; i < r.size(); ++i) ok += !r[i].top.empty() && r[i].top[0].label == synth::class_name(truth[i]);
  if (out) *out = r;
  return static_cast<double>(ok) / static_cast<double>(r.size());
}

static inline std::vector<std::string> fresh_photos(const Work& w, const std::string& tag, uint64_t seed, int n, std::vector<int>* truth) {
  std::vector<std::string> files;
  for (int i = 0; i < n; ++i) {
    const int c = i % 3;
    const std::string p = w.dir(tag + std::to_string(i) + ".png");
    write_png(p, synth::make_image(c, seed + static_cast<uint64_t>(i), 60 + (i * 5) % 40, 90 - (i * 3) % 30));
    files.push_back(p);
    truth->push_back(c);
  }
  return files;
}

