#pragma once
// Shared by tests/test_vision.cpp (CPU, PyTorch goldens) and tests/test_vision_gpu.cpp (OpenCL vs CPU): loads the
// golden cases written by scripts/make_vision_golden.py and builds the graph of one case:
//   params (x, gamma, beta, mean, var; trainable iff the golden holds a gradient for them) -> op -> Mse(y, target)
// so forward, loss and every gradient go through the real AOT autodiff.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "io/json.h"
#include "runtime/executor.h"

namespace vt {

using aic::Graph;
using aic::Tensor;

struct Tens { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name, op;
  aic::io::Json attrs;
  std::map<std::string, Tens> t;
  double loss = 0;
  bool has(const std::string& k) const { return t.count(k) != 0; }
  int i(const char* k) const {
    const aic::io::Json* v = attrs.get(k);
    if (!v) throw std::runtime_error("golden case " + name + ": missing attr " + k);
    return static_cast<int>(std::lround(v->n));
  }
  double f(const char* k) const {
    const aic::io::Json* v = attrs.get(k);
    if (!v) throw std::runtime_error("golden case " + name + ": missing attr " + k);
    return v->n;
  }
  std::string s(const char* k) const {
    const aic::io::Json* v = attrs.get(k);
    if (!v) throw std::runtime_error("golden case " + name + ": missing attr " + k);
    return v->s;
  }
};
struct ErrCase { std::string name, op; aic::io::Json attrs; std::vector<int64_t> x_shape; };

struct Golden {
  std::vector<float> blob;
  std::vector<Case> cases;
  std::vector<ErrCase> errors;
  Tensor get(const Case& c, const std::string& k) const {
    const auto it = c.t.find(k);
    if (it == c.t.end()) throw std::runtime_error("golden case " + c.name + ": no tensor " + k);
    Tensor t(it->second.shape);
    if (it->second.off + t.numel() > blob.size()) throw std::runtime_error("golden blob too short");
    std::memcpy(t.data(), blob.data() + it->second.off, t.numel() * sizeof(float));
    return t;
  }
};

inline std::string data_dir() {
  // tests run from the repository root (the scripts cd there); fall back to the source location
  std::vector<std::string> cand{"tests/data/vision"};
  std::string f = __FILE__;
  const size_t slash = f.find_last_of('/');
  if (slash != std::string::npos) cand.push_back(f.substr(0, slash) + "/data/vision");
  if (const char* e = std::getenv("AIC_VISION_DATA")) cand.insert(cand.begin(), e);
  for (const auto& d : cand) if (std::ifstream(d + "/index.json")) return d;
  throw std::runtime_error("tests/data/vision/index.json not found: run the tests from the repository root");
}

inline std::vector<int64_t> shape_of(const aic::io::Json& j) {
  std::vector<int64_t> s;
  for (const auto& e : j.a) s.push_back(static_cast<int64_t>(std::llround(e.n)));
  return s;
}

inline Golden load_golden() {
  const std::string d = data_dir();
  Golden g;
  const aic::io::Json idx = aic::io::parse_json(aic::io::read_file(d + "/index.json"));
  const std::string bin = aic::io::read_file(d + "/vision.bin");
  g.blob.resize(bin.size() / 4);
  std::memcpy(g.blob.data(), bin.data(), g.blob.size() * 4);
  for (const auto& cj : idx.get("cases")->a) {
    Case c;
    c.name = cj.get("name")->s;
    c.op = cj.get("op")->s;
    c.attrs = *cj.get("attrs");
    c.loss = cj.get("loss")->n;
    for (const auto& m : cj.get("tensors")->o) {
      Tens t;
      t.shape = shape_of(*m.second.get("shape"));
      t.off = static_cast<size_t>(m.second.get("off")->n);
      c.t[m.first] = t;
    }
    g.cases.push_back(std::move(c));
  }
  for (const auto& ej : idx.get("errors")->a) {
    ErrCase e;
    e.name = ej.get("name")->s;
    e.op = ej.get("op")->s;
    e.attrs = *ej.get("attrs");
    e.x_shape = shape_of(*ej.get("x_shape"));
    g.errors.push_back(std::move(e));
  }
  return g;
}

inline aic::PadMode pad_mode(const std::string& s) {
  if (s == "constant") return aic::PadMode::Constant;
  if (s == "reflect") return aic::PadMode::Reflect;
  if (s == "replicate") return aic::PadMode::Replicate;
  throw std::runtime_error("unknown pad mode " + s);
}

struct Built {
  Graph g;
  int y = -1, stats = -1, loss = -1, target = -1;
  std::vector<std::pair<std::string, int>> params;  // golden tensor name -> Param node
};

// Calls the builder of case.op on node `x` (+ the other params); throws std::invalid_argument like the builders do.
inline int call_builder(Graph& g, const std::string& op, const Case* c, const std::map<std::string, int>& n, int* stats) {
  const auto at = [&](const char* k) { return n.at(k); };
  if (op == "maxpool2d") return g.maxpool2d(at("x"), c->i("kh"), c->i("kw"), c->i("sh"), c->i("sw"), c->i("ph"), c->i("pw"), c->i("dh"), c->i("dw"), c->i("ceil") != 0);
  if (op == "avgpool2d") return g.avgpool2d(at("x"), c->i("kh"), c->i("kw"), c->i("sh"), c->i("sw"), c->i("ph"), c->i("pw"), c->i("cip") != 0, c->i("ceil") != 0);
  if (op == "adaptive_avg_pool2d") return c->i("oh") == 1 && c->i("ow") == 1 ? g.global_avg_pool(at("x")) : g.adaptive_avg_pool2d(at("x"), c->i("oh"), c->i("ow"));
  if (op == "maxpool1d") return g.maxpool1d(at("x"), c->i("k"), c->i("s"), c->i("p"), c->i("d"), c->i("ceil") != 0);
  if (op == "avgpool1d") return g.avgpool1d(at("x"), c->i("k"), c->i("s"), c->i("p"), c->i("cip") != 0, c->i("ceil") != 0);
  if (op == "adaptive_avg_pool1d") return g.adaptive_avg_pool1d(at("x"), c->i("ol"));
  if (op == "batchnorm2d") return g.batchnorm2d(at("x"), at("gamma"), at("beta"), at("mean"), at("var"), static_cast<float>(c->f("eps")));
  if (op == "batchnorm2d_train") return g.batchnorm2d_train(at("x"), at("gamma"), at("beta"), static_cast<float>(c->f("eps")), stats);
  if (op == "groupnorm") return g.groupnorm(at("x"), at("gamma"), at("beta"), c->i("groups"), static_cast<float>(c->f("eps")));
  if (op == "upsample_bilinear2d") return g.upsample_bilinear2d(at("x"), c->i("oh"), c->i("ow"), c->i("ac") != 0);
  if (op == "upsample_bilinear2d_scale") return g.upsample_bilinear2d_scale(at("x"), c->f("sh"), c->f("sw"), c->i("ac") != 0);
  if (op == "upsample_nearest2d") return g.upsample_nearest2d(at("x"), c->i("oh"), c->i("ow"));
  if (op == "upsample_nearest2d_scale") return g.upsample_nearest2d_scale(at("x"), c->f("sh"), c->f("sw"));
  if (op == "upsample_nearest1d") return g.upsample_nearest1d(at("x"), c->i("ol"));
  if (op == "upsample_linear1d") return g.upsample_linear1d(at("x"), c->i("ol"), c->i("ac") != 0);
  if (op == "pixel_shuffle") return g.pixel_shuffle(at("x"), c->i("r"));
  if (op == "pixel_unshuffle") return g.pixel_unshuffle(at("x"), c->i("r"));
  if (op == "pad2d") return g.pad2d(at("x"), c->i("l"), c->i("r"), c->i("t"), c->i("b"), pad_mode(c->s("mode")), static_cast<float>(c->f("value")));
  if (op == "pad1d") return g.pad1d(at("x"), c->i("l"), c->i("r"), pad_mode(c->s("mode")), static_cast<float>(c->f("value")));
  throw std::runtime_error("test harness: unknown op " + op);
}

// name -> (shape, trainable)
using Inputs = std::map<std::string, std::pair<std::vector<int64_t>, bool>>;

inline Built build_from(const Case& c, const Inputs& in) {
  Built b;
  std::map<std::string, int> nodes;
  for (const char* k : {"x", "gamma", "beta", "mean", "var"}) {
    const auto it = in.find(k);
    if (it == in.end()) continue;
    nodes[k] = b.g.param(it->second.first, k, it->second.second);
    b.params.emplace_back(k, nodes[k]);
  }
  b.y = call_builder(b.g, c.op, &c, nodes, &b.stats);
  b.target = b.g.input(b.g.node(b.y).shape, "target");
  b.loss = b.g.mse(b.y, b.target);
  return b;
}

inline Built build(const Case& c) {
  Inputs in;
  for (const char* k : {"x", "gamma", "beta", "mean", "var"})
    if (c.has(k)) in[k] = {c.t.at(k).shape, c.has(std::string("g_") + k)};
  return build_from(c, in);
}

struct Result {
  Tensor y, stats;
  float loss = 0;
  std::map<std::string, Tensor> grads;  // by param name
};

inline std::vector<int> keep_list(const Built& b) {
  std::vector<int> k{b.y};
  if (b.stats >= 0) k.push_back(b.stats);
  return k;
}

// Parameter values by name plus "target".
using Values = std::map<std::string, Tensor>;

inline Values golden_values(const Built& b, const Golden& gold, const Case& c) {
  Values v;
  for (const auto& kv : b.params) v[kv.first] = gold.get(c, kv.first);
  v["target"] = gold.get(c, "target");
  return v;
}

inline Tensor read_node(const float* p, const std::vector<int64_t>& shape) {
  Tensor t(shape);
  std::memcpy(t.data(), p, t.numel() * sizeof(float));
  return t;
}

inline Result run_cpu_values(const Built& b, const Values& vals) {
  aic::Executor ex(aic::compile(b.g, b.loss, keep_list(b)));
  for (const auto& [name, node] : b.params) ex.param(node) = vals.at(name);
  ex.set_input(b.target, vals.at("target"));
  ex.run();
  Result r;
  r.y = read_node(ex.value(b.y), b.g.node(b.y).shape);
  if (b.stats >= 0) r.stats = read_node(ex.value(b.stats), b.g.node(b.stats).shape);
  r.loss = ex.loss();
  for (const auto& [pn, gn] : ex.program().param_grads)
    for (const auto& [name, node] : b.params)
      if (node == pn) r.grads[name] = read_node(ex.value(gn), b.g.node(pn).shape);
  return r;
}

inline Result run_cpu(const Built& b, const Golden& gold, const Case& c) { return run_cpu_values(b, golden_values(b, gold, c)); }

// Largest |a - b| over the tensor, divided by the largest |b| (scale-relative error; the reference may be tiny
// elementwise but never the whole tensor).
inline double norm_err(const Tensor& a, const Tensor& ref) {
  if (!a.same_shape(ref)) return 1e9;
  double mx = 0.0, diff = 0.0;
  for (size_t i = 0; i < a.numel(); ++i) {
    if (!std::isfinite(a[i])) return 1e9;
    mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
    diff = std::max(diff, static_cast<double>(std::fabs(a[i] - ref[i])));
  }
  return diff / std::max(mx, 1e-6);
}

// ---- random configurations (fuzzing on the CPU, GPU-vs-CPU parity) -------------------------------------------
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 2654435761u + 88172645463325252ull) {}
  uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<uint32_t>((s >> 11) & 0xFFFFFFFFu); }
  int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<uint32_t>(hi - lo + 1)); }
  bool coin(int pct) { return static_cast<int>(next() % 100) < pct; }
};

struct Spec { Case c; Inputs in; };

inline void set_attr(Case& c, const char* k, double v) {
  c.attrs.type = aic::io::Json::Type::Obj;
  aic::io::Json j; j.type = aic::io::Json::Type::Num; j.n = v;
  c.attrs.o.push_back(aic::io::Member{k, j});
}
inline void set_attr_str(Case& c, const char* k, const std::string& v) {
  c.attrs.type = aic::io::Json::Type::Obj;
  aic::io::Json j; j.type = aic::io::Json::Type::Str; j.s = v;
  c.attrs.o.push_back(aic::io::Member{k, j});
}

// A random op call with random shapes. Most are valid, some are not (the builder must reject those with
// std::invalid_argument and nothing else). `kind` picks the op, or -1 for any.
inline Spec random_spec(Rng& r, int kind = -1) {
  static const char* kOps[] = {"maxpool2d", "avgpool2d", "adaptive_avg_pool2d", "batchnorm2d", "batchnorm2d_train", "groupnorm",
                               "upsample_nearest2d", "upsample_nearest2d_scale", "upsample_bilinear2d", "upsample_bilinear2d_scale",
                               "pixel_shuffle", "pixel_unshuffle", "pad2d", "maxpool1d", "avgpool1d", "adaptive_avg_pool1d",
                               "upsample_nearest1d", "upsample_linear1d", "pad1d"};
  constexpr int kNum = sizeof(kOps) / sizeof(kOps[0]);
  if (kind < 0) kind = r.range(0, kNum - 1);
  Spec sp;
  sp.c.name = std::string("random ") + kOps[kind];
  sp.c.op = kOps[kind];
  Case& c = sp.c;
  const std::string op = c.op;
  const int N = r.range(1, 2), C = r.range(1, 4), H = r.range(1, 13), W = r.range(1, 13), L = r.range(1, 20);
  std::vector<int64_t> x4{N, C, H, W};
  const auto win = [&](int k) { return r.coin(85) ? r.range(0, k / 2) : r.range(0, 3); };
  if (op == "maxpool2d") {
    const int kh = r.range(1, 4), kw = r.range(1, 4);
    set_attr(c, "kh", kh); set_attr(c, "kw", kw); set_attr(c, "sh", r.range(1, 3)); set_attr(c, "sw", r.range(1, 3));
    set_attr(c, "ph", win(kh)); set_attr(c, "pw", win(kw)); set_attr(c, "dh", r.range(1, 3)); set_attr(c, "dw", r.range(1, 3));
    set_attr(c, "ceil", r.coin(50));
  } else if (op == "avgpool2d") {
    const int kh = r.range(1, 4), kw = r.range(1, 4);
    set_attr(c, "kh", kh); set_attr(c, "kw", kw); set_attr(c, "sh", r.range(1, 3)); set_attr(c, "sw", r.range(1, 3));
    set_attr(c, "ph", win(kh)); set_attr(c, "pw", win(kw)); set_attr(c, "cip", r.coin(50)); set_attr(c, "ceil", r.coin(50));
  } else if (op == "adaptive_avg_pool2d") {
    set_attr(c, "oh", r.range(1, 9)); set_attr(c, "ow", r.range(1, 9));
  } else if (op == "batchnorm2d" || op == "batchnorm2d_train") {
    set_attr(c, "eps", r.coin(50) ? 1e-5 : 1e-3);
    sp.in["gamma"] = {{C}, true}; sp.in["beta"] = {{C}, true};
    if (op == "batchnorm2d") { sp.in["mean"] = {{C}, false}; sp.in["var"] = {{C}, false}; }
    if (r.coin(8)) x4 = {1, C, 1, 1};  // the PyTorch error case of train mode
  } else if (op == "groupnorm") {
    const int G = r.range(1, 4), cg = r.range(1, 3);
    x4[1] = static_cast<int64_t>(G) * cg;
    set_attr(c, "groups", r.coin(5) ? G + 1 : G); set_attr(c, "eps", 1e-5);
    sp.in["gamma"] = {{x4[1]}, true}; sp.in["beta"] = {{x4[1]}, true};
  } else if (op == "upsample_nearest2d" || op == "upsample_bilinear2d") {
    set_attr(c, "oh", r.range(1, 14)); set_attr(c, "ow", r.range(1, 14)); set_attr(c, "ac", r.coin(50));
  } else if (op == "upsample_nearest2d_scale" || op == "upsample_bilinear2d_scale") {
    set_attr(c, "sh", r.range(30, 350) / 100.0); set_attr(c, "sw", r.range(30, 350) / 100.0); set_attr(c, "ac", r.coin(50));
  } else if (op == "pixel_shuffle") {
    const int rr = r.range(1, 3);
    set_attr(c, "r", rr);
    x4[1] = static_cast<int64_t>(r.range(1, 2)) * rr * rr + (r.coin(5) ? 1 : 0);
  } else if (op == "pixel_unshuffle") {
    const int rr = r.range(1, 3);
    set_attr(c, "r", rr);
    x4[2] = static_cast<int64_t>(r.range(1, 4)) * rr + (r.coin(5) ? 1 : 0); x4[3] = static_cast<int64_t>(r.range(1, 4)) * rr;
  } else if (op == "pad2d" || op == "pad1d") {
    const int mode = r.range(0, 2);
    const int mx = mode == 1 ? 3 : 4;
    const auto p = [&] { return mode == 0 && r.coin(15) ? -r.range(1, 2) : r.range(0, mx); };
    set_attr(c, "l", p()); set_attr(c, "r", p());
    set_attr(c, "t", op == "pad2d" ? p() : 0); set_attr(c, "b", op == "pad2d" ? p() : 0);
    set_attr_str(c, "mode", mode == 0 ? "constant" : mode == 1 ? "reflect" : "replicate");
    set_attr(c, "value", r.coin(50) ? 0.0 : 0.75);
  } else if (op == "maxpool1d") {
    const int k = r.range(1, 4);
    set_attr(c, "k", k); set_attr(c, "s", r.range(1, 3)); set_attr(c, "p", win(k)); set_attr(c, "d", r.range(1, 3)); set_attr(c, "ceil", r.coin(50));
  } else if (op == "avgpool1d") {
    const int k = r.range(1, 4);
    set_attr(c, "k", k); set_attr(c, "s", r.range(1, 3)); set_attr(c, "p", win(k)); set_attr(c, "cip", r.coin(50)); set_attr(c, "ceil", r.coin(50));
  } else if (op == "adaptive_avg_pool1d" || op == "upsample_nearest1d" || op == "upsample_linear1d") {
    set_attr(c, "ol", r.range(1, 14)); set_attr(c, "ac", r.coin(50));
  }
  const bool is1d = op.back() == 'd' && op.find("1d") != std::string::npos;
  sp.in["x"] = {is1d ? std::vector<int64_t>{N, C, L} : x4, true};
  return sp;
}

// Deterministic test values: every param gets random numbers, with the ranges the layers expect
// (positive running variance, gamma around one).
inline Tensor fill_tensor(const std::string& name, const std::vector<int64_t>& shape, uint64_t seed) {
  Tensor t = Tensor::randn(shape, seed, name == "target" ? 0.5f : 1.0f);
  for (size_t i = 0; i < t.numel(); ++i) {
    if (name == "var") t[i] = std::fabs(t[i]) + 0.1f;
    else if (name == "gamma") t[i] = 1.0f + 0.3f * t[i];
    else if (name == "mean") t[i] *= 0.5f;
  }
  return t;
}

// Random values for every param of a built spec (shapes come from the graph).
inline Values random_values(const Built& b, uint64_t seed) {
  Values v;
  uint64_t k = seed;
  for (const auto& [name, node] : b.params) v[name] = fill_tensor(name, b.g.node(node).shape, ++k * 7919);
  v["target"] = fill_tensor("target", b.g.node(b.target).shape, ++k * 7919);
  return v;
}

inline Result run_cpu_random(const Built& b, uint64_t seed) { return run_cpu_values(b, random_values(b, seed)); }

}  // namespace vt
