#pragma once
// Shared by tests/test_pointnet.cpp (CPU) and tests/test_pointnet_gpu.cpp (OpenCL): the PyTorch fixtures of
// tests/data/pointnet (scripts/make_pointnet_fixture.py), the CPU reference run of a PointNet graph, and the comparison helpers.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "io/json.h"
#include "io/safetensors.h"
#include "nn/batchnorm_stats.h"
#include "nn/pointnet.h"
#include "runtime/executor.h"

namespace aic::test::pn {

namespace fs = std::filesystem;

struct Case {
  std::string name, dir;
  nn::PointNetConfig cfg;
};

inline std::string data_root() {
  std::vector<std::string> cand;
  if (const char* e = std::getenv("AIC_POINTNET_DATA")) cand.push_back(e);
  for (const char* d : {"tests/data/pointnet", "../tests/data/pointnet", "../../tests/data/pointnet"}) cand.push_back(d);
  for (const auto& c : cand) if (fs::is_directory(c)) return c;
  throw std::runtime_error("tests/data/pointnet not found (run the tests from the repository root)");
}

inline std::vector<int> int_list(const io::Json* j) {
  std::vector<int> v;
  if (j) for (const io::Json& e : j->a) v.push_back(static_cast<int>(e.n));
  return v;
}

inline nn::PointNetConfig read_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/config.json"));
  nn::PointNetConfig c;
  c.task = j.get("task")->s == "seg" ? nn::PointNetTask::Seg : nn::PointNetTask::Cls;
  c.batch = static_cast<int>(j.num("batch", 0));
  c.points = static_cast<int>(j.num("points", 0));
  c.classes = static_cast<int>(j.num("classes", 0));
  c.input_transform = j.get("input_transform")->b;
  c.feature_transform = j.get("feature_transform")->b;
  c.mlp1 = int_list(j.get("mlp1"));
  c.mlp2 = int_list(j.get("mlp2"));
  c.tnet_local = int_list(j.get("tnet_local"));
  c.tnet_global = int_list(j.get("tnet_global"));
  c.head = int_list(j.get("head"));
  c.seg_head = int_list(j.get("seg_head"));
  c.reg_weight = static_cast<float>(j.num("reg_weight", 0.001));
  return c;
}

inline std::vector<Case> load_cases(const std::string& root = data_root()) {
  std::vector<Case> out;
  for (const auto& e : fs::directory_iterator(root))
    if (e.is_directory() && fs::exists(e.path() / "config.json")) out.push_back({e.path().filename().string(), e.path().string(), read_config(e.path().string())});
  std::sort(out.begin(), out.end(), [](const Case& a, const Case& b) { return a.name < b.name; });
  return out;
}

// Largest |a - ref| over the tensor / max(largest |ref|, floor). 1e9 when the shapes differ or a value is not finite.
inline double norm_err(const Tensor& a, const Tensor& ref, double floor = 1e-6) {
  if (a.numel() != ref.numel()) return 1e9;
  double mx = 0, diff = 0;
  for (size_t i = 0; i < a.numel(); ++i) {
    if (!std::isfinite(a[i])) return 1e9;
    mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
    diff = std::max(diff, static_cast<double>(std::fabs(a[i] - ref[i])));
  }
  return diff / std::max(mx, floor);
}

inline Tensor with_shape(const Tensor& t, std::vector<int64_t> shape) {  // same data, other shape
  Tensor r(std::move(shape));
  std::copy(t.data(), t.data() + t.numel(), r.data());
  return r;
}

// Everything one forward (+ backward) run produces, whichever executor made it.
struct Run {
  Tensor logits, trans, trans_feat, global;
  float loss = 0, ce = 0, reg = 0;
  std::map<std::string, Tensor> grads;  // by parameter name (trainable parameters only)
  std::map<std::string, Tensor> stats;  // by BatchNorm name: [2,C] batch mean / unbiased variance (Batch mode)
};

// Reads a run's values through `value(node) -> Tensor` (and loss) of any executor.
template <class ReadFn>
Run collect(const nn::PointNetModel& m, const Program& prog, ReadFn read, bool backward) {
  Run r;
  if (m.logits >= 0) r.logits = read(m.logits);
  if (m.trans >= 0) r.trans = read(m.trans);
  if (m.trans_feat >= 0) r.trans_feat = read(m.trans_feat);
  if (m.global_feat >= 0) r.global = read(m.global_feat);
  if (backward) {
    r.loss = read(m.loss)[0];
    r.ce = read(m.ce)[0];
    if (m.reg >= 0) r.reg = read(m.reg)[0];
    std::map<int, std::string> by_node;
    for (const auto& [name, id] : m.params) by_node[id] = name;
    for (const auto& [pn, gn] : prog.param_grads) r.grads[by_node.at(pn)] = read(gn);
  }
  for (const nn::PointNetBn& b : m.bns) if (b.stats >= 0) r.stats[b.name] = read(b.stats);
  return r;
}

// CPU reference executor: forward + backward (train graph) or forward only (eval graph).
inline Run run_cpu(const nn::PointNetModel& m, const nn::PointNetWeights& w, const Tensor& points, const Tensor& labels, bool backward) {
  Program p = compile(m.g, backward ? m.loss : m.logits, m.keep(), 16, backward);
  Executor ex(std::move(p));
  for (const auto& [name, t] : w) ex.param(m.params.at(name)) = t;
  for (const auto& [id, t] : m.constants) ex.set_input(id, t);
  ex.set_input(m.points, points);
  if (m.labels >= 0) ex.set_input(m.labels, labels);
  ex.run();
  auto read = [&](int node) {
    const Node& n = ex.program().graph.node(node);
    Tensor t(n.shape);
    std::copy(ex.value(node), ex.value(node) + t.numel(), t.data());
    return t;
  };
  return collect(m, ex.program(), read, backward);
}

// Gradient comparison. A weight / bias in front of a batch-statistics BatchNorm (and the shift of the pooled feature) has a
// mathematically zero gradient: every implementation returns float32 rounding noise there (about 1e-7 of the largest
// gradient). So the criterion is |diff| <= atol + 1e-4 max|ref| with atol = 1e-5 * (largest |gradient| of the whole network):
// `bound` is the worst diff / that allowance (pass: <= 1), `rel` the worst plain normalised error among the gradients that
// carry signal (more than 1% of the largest).
struct GradCmp {
  double bound = 0, rel = 0;
  std::string worst;
  bool same_set = true;
};
inline GradCmp compare_grads(const std::map<std::string, Tensor>& got, const std::map<std::string, Tensor>& ref) {
  GradCmp c;
  double gmax = 0;
  for (const auto& kv : ref) for (size_t i = 0; i < kv.second.numel(); ++i) gmax = std::max(gmax, static_cast<double>(std::fabs(kv.second[i])));
  const double atol = 1e-5 * gmax;
  c.same_set = got.size() == ref.size();
  for (const auto& [name, r] : ref) {
    const auto it = got.find(name);
    if (it == got.end() || it->second.numel() != r.numel()) { c.same_set = false; c.bound = 1e9; c.worst = name; continue; }
    double mr = 0, diff = 0;
    for (size_t i = 0; i < r.numel(); ++i) {
      mr = std::max(mr, static_cast<double>(std::fabs(r[i])));
      const double d = std::fabs(static_cast<double>(it->second[i]) - r[i]);
      diff = std::isfinite(d) ? std::max(diff, d) : 1e9;
    }
    const double e = diff / (atol + 1e-4 * mr);
    if (e > c.bound) { c.bound = e; c.worst = name; }
    if (mr > 0.01 * gmax) c.rel = std::max(c.rel, diff / mr);
  }
  return c;
}

// Gradients against a float64 reference at the published widths (fixtures made with --full): there PyTorch's own float32
// gradient is far off the exact one (a BatchNorm over a few pooled features is ill-conditioned), and `tol` holds, per parameter,
// that distance. A C++ float32 implementation passes when every parameter is within 5x PyTorch's own float32 error, plus a
// floor of 1e-6 of the largest gradient for tensors where PyTorch happens to be (almost) exact.
// `ratio` = worst |got - ref| / (5 tol + floor); pass: <= 1. `torch_ratio` = the worst tol / (5 tol + floor) is only for show.
struct TolCmp {
  double ratio = 0, torch_err = 0;  // torch_err: largest tol / gmax
  double err = 0;                   // largest |got - ref| / gmax
  std::string worst;
  bool same_set = true;
};
inline TolCmp compare_grads_tol(const std::map<std::string, Tensor>& got, const std::map<std::string, Tensor>& ref, const std::map<std::string, Tensor>& tol) {
  TolCmp c;
  double gmax = 0;
  for (const auto& kv : ref) for (size_t i = 0; i < kv.second.numel(); ++i) gmax = std::max(gmax, static_cast<double>(std::fabs(kv.second[i])));
  c.same_set = got.size() == ref.size() && tol.size() == ref.size();
  for (const auto& [name, r] : ref) {
    const auto it = got.find(name);
    const auto tt = tol.find(name);
    if (it == got.end() || tt == tol.end() || it->second.numel() != r.numel()) { c.same_set = false; c.ratio = 1e9; c.worst = name; continue; }
    double diff = 0;
    for (size_t i = 0; i < r.numel(); ++i) {
      const double d = std::fabs(static_cast<double>(it->second[i]) - r[i]);
      diff = std::isfinite(d) ? std::max(diff, d) : 1e9;
    }
    const double e = diff / (5.0 * tt->second[0] + 1e-6 * gmax);
    c.err = std::max(c.err, diff / std::max(gmax, 1e-30));
    if (std::getenv("AIC_PN_VERBOSE")) std::printf("   %-28s |ref| %.2e diff %.2e torch-fp32 diff %.2e ratio %.2f\n", name.c_str(), [&] { double m = 0; for (size_t i = 0; i < r.numel(); ++i) m = std::max(m, (double)std::fabs(r[i])); return m; }(), diff, (double)tt->second[0], diff / (5.0 * tt->second[0] + 1e-6 * gmax));
    if (e > c.ratio) { c.ratio = e; c.worst = name; }
    c.torch_err = std::max(c.torch_err, tt->second[0] / std::max(gmax, 1e-30));
  }
  return c;
}
// "grad.<n>" / "tol.<n>" entries of io.safetensors by parameter name.
inline std::map<std::string, Tensor> prefixed(const std::map<std::string, Tensor>& io, const std::string& prefix) {
  std::map<std::string, Tensor> out;
  for (const auto& kv : io) if (kv.first.rfind(prefix, 0) == 0) out[kv.first.substr(prefix.size())] = kv.second;
  return out;
}

// Peak resident memory of this process in MB (VmHWM), 0 when /proc is not readable.
inline double vm_hwm_mb() {
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  double mb = 0;
  while (std::fgets(line, sizeof line, f)) {
    long kb = 0;
    if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) mb = static_cast<double>(kb) / 1024.0;
  }
  std::fclose(f);
  return mb;
}

// Random points on a few shapes + random labels for the big-model runs (no fixture file): [B,3,1,N] and ids.
inline Tensor random_points(int64_t B, int64_t N, uint64_t seed) { return Tensor::randn({B, 3, 1, N}, seed, 0.5f); }
inline Tensor random_labels(int64_t n, int classes) {
  Tensor t({n});
  for (int64_t i = 0; i < n; ++i) t[static_cast<size_t>(i)] = static_cast<float>((i * 7 + 3) % classes);
  return t;
}

struct Fixture {
  nn::PointNetWeights weights;
  std::map<std::string, Tensor> io;  // io.safetensors
  Tensor points, labels;             // [B,3,1,N], [B] or [B*N]
};

inline Fixture load_fixture(const Case& c, const nn::PointNetModel& model) {
  Fixture f;
  f.weights = nn::load_pointnet_weights(model, c.dir + "/model.safetensors");
  const io::SafetensorsFile s(c.dir + "/io.safetensors");
  for (const auto& kv : s.tensors()) f.io[kv.first] = s.load(kv.first);
  f.points = with_shape(f.io.at("points"), {c.cfg.batch, 3, 1, c.cfg.points});
  f.labels = f.io.at("labels");
  return f;
}

// Weights after the host-side running-statistics update that follows a training step (momentum 0.1, like torch).
inline nn::PointNetWeights updated_running(const nn::PointNetModel& m, nn::PointNetWeights w, const Run& r) {
  for (const nn::PointNetBn& b : m.bns) {
    Tensor& rm = w.at(b.name + ".running_mean");
    Tensor& rv = w.at(b.name + ".running_var");
    nn::update_running_stats(rm, rv, r.stats.at(b.name).data(), 0.1f);
  }
  return w;
}

}  // namespace aic::test::pn
