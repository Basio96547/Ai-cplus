#pragma once
// Shared by tests/test_tensor.cpp (CPU) and tests/test_tensor_gpu.cpp: loads the PyTorch goldens written by
// scripts/make_tensor_golden.py, builds the graph of one case and compares tensors.
//
// How a case is run: the op output y is reduced to one number  s = sum(y * dy)  (dy is the golden upstream gradient, bound as
// an input) and  loss = mse(s, t).  The gradient the loss sends into s is 2 (s - t), a plain number that is read back
// after the run (t is chosen so that it is about 2), and the gradient of every trainable input is that number times
// J^T dy. So one run of the real autodiff, memory planner and kernels yields J^T dy, with an accuracy limited by the
// op itself and not by the size of y.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"
#include "runtime/executor.h"
#include "tests/tensor_random.h"

namespace aic::test {

using io::Json;

struct Golden {
  std::vector<float> data;
  std::map<std::string, std::pair<size_t, std::vector<int64_t>>> arrays;
  Json index;

  Tensor get(const std::string& name) const {
    auto it = arrays.find(name);
    if (it == arrays.end()) throw std::runtime_error("golden: no array named " + name);
    const size_t n = static_cast<size_t>(numel_of(it->second.second));
    if (it->second.first + n > data.size()) throw std::runtime_error("golden: array " + name + " runs past the end of data.bin");
    return Tensor(it->second.second, std::vector<float>(data.begin() + static_cast<long>(it->second.first), data.begin() + static_cast<long>(it->second.first + n)));
  }
  const std::vector<Json>& cases() const { return index.get("cases")->a; }
};

inline bool file_exists(const std::string& p) { std::ifstream f(p, std::ios::binary); return f.good(); }

// Tests run from the repo root (scripts/run_tests.sh does `cd`); the other candidates cover running from build/ or tests/.
inline std::string golden_dir() {
  std::vector<std::string> cands;
  if (const char* e = std::getenv("AIC_TENSOR_DATA")) cands.push_back(e);
  for (const char* p : {"tests/data/tensor", "../tests/data/tensor", "../../tests/data/tensor", "data/tensor"}) cands.push_back(p);
  std::string here = __FILE__;
  const size_t slash = here.find_last_of('/');
  if (slash != std::string::npos) cands.push_back(here.substr(0, slash) + "/data/tensor");
  for (const std::string& c : cands) if (file_exists(c + "/index.json") && file_exists(c + "/data.bin")) return c;
  throw std::runtime_error("cannot find tests/data/tensor (run the tests from the repository root, or set AIC_TENSOR_DATA)");
}

inline Golden load_golden() {
  const std::string dir = golden_dir();
  Golden g;
  g.index = io::parse_json(io::read_file(dir + "/index.json"));
  std::ifstream f(dir + "/data.bin", std::ios::binary | std::ios::ate);
  const std::streamsize bytes = f.tellg();
  if (bytes < 0 || bytes % 4) throw std::runtime_error("golden: data.bin has a bad size");
  f.seekg(0);
  g.data.resize(static_cast<size_t>(bytes) / 4);
  f.read(reinterpret_cast<char*>(g.data.data()), bytes);
  if (!f) throw std::runtime_error("golden: cannot read data.bin");
  for (const auto& kv : g.index.get("arrays")->o) {
    std::vector<int64_t> shape;
    for (const Json& d : kv.second.a[1].a) shape.push_back(static_cast<int64_t>(d.n));
    g.arrays[kv.first] = {static_cast<size_t>(kv.second.a[0].n), shape};
  }
  return g;
}

// ---- building the graph of a case ----------------------------------------------------------------
inline std::vector<int> json_ints(const Json* j) {
  std::vector<int> v;
  if (j) for (const Json& e : j->a) v.push_back(static_cast<int>(e.n));
  return v;
}
inline std::vector<int64_t> json_i64(const Json* j) {
  std::vector<int64_t> v;
  if (j) for (const Json& e : j->a) v.push_back(static_cast<int64_t>(e.n));
  return v;
}

// The op named by `op` applied to graph nodes `in` with the case arguments `a` (the golden JSON "args").
inline int build_op(Graph& g, const std::string& op, const Json& a, const std::vector<int>& in) {
  auto F = [&](const char* k, double d) { return static_cast<float>(a.num(k, d)); };
  auto flag = [&](const char* k) { const Json* j = a.get(k); return j && j->b; };
  if (op == "sigmoid") return g.sigmoid(in[0]);
  if (op == "hardsigmoid") return g.hardsigmoid(in[0]);
  if (op == "hardswish") return g.hardswish(in[0]);
  if (op == "relu6") return g.relu6(in[0]);
  if (op == "leaky_relu") return g.leaky_relu(in[0], F("slope", 0.01));
  if (op == "gelu_tanh") return g.gelu_tanh(in[0]);
  if (op == "quick_gelu") return g.quick_gelu(in[0]);
  if (op == "softplus") return g.softplus(in[0], F("beta", 1.0), F("threshold", 20.0));
  if (op == "elu") return g.elu(in[0], F("alpha", 1.0));
  if (op == "mish") return g.mish(in[0]);
  if (op == "exp") return g.exp(in[0]);
  if (op == "log") return g.log(in[0]);
  if (op == "sqrt") return g.sqrt(in[0]);
  if (op == "rsqrt") return g.rsqrt(in[0]);
  if (op == "neg") return g.neg(in[0]);
  if (op == "abs") return g.abs(in[0]);
  if (op == "square") return g.square(in[0]);
  if (op == "pow_scalar") return g.pow_scalar(in[0], F("p", 1.0));
  if (op == "clamp") return g.clamp(in[0], F("lo", 0.0), F("hi", 1.0));
  if (op == "sub") return g.sub(in[0], in[1]);
  if (op == "div") return g.div(in[0], in[1]);
  if (op == "badd") return g.badd(in[0], in[1]);
  if (op == "bsub") return g.bsub(in[0], in[1]);
  if (op == "bmul") return g.bmul(in[0], in[1]);
  if (op == "bdiv") return g.bdiv(in[0], in[1]);
  if (op == "expand") return g.expand(in[0], json_i64(a.get("shape")));
  if (op == "permute") return g.permute(in[0], json_ints(a.get("perm")));
  if (op == "concat") return g.concat(in, static_cast<int>(a.num("axis", 0)));
  if (op == "slice") return g.slice(in[0], static_cast<int>(a.num("axis", 0)), static_cast<int64_t>(a.num("start", 0)), static_cast<int64_t>(a.num("length", 1)));
  if (op == "pad_const") {
    std::vector<std::pair<int64_t, int64_t>> pads;
    for (const Json& p : a.get("pads")->a) pads.emplace_back(static_cast<int64_t>(p.a[0].n), static_cast<int64_t>(p.a[1].n));
    return g.pad_const(in[0], pads, F("value", 0.0));
  }
  if (op == "flip") return g.flip(in[0], static_cast<int>(a.num("axis", 0)));
  if (op == "roll") return g.roll(in[0], static_cast<int>(a.num("shift", 0)), static_cast<int>(a.num("axis", 0)));
  if (op == "reduce_sum") return g.reduce_sum(in[0], json_ints(a.get("axes")), flag("keepdim"));
  if (op == "reduce_mean") return g.reduce_mean(in[0], json_ints(a.get("axes")), flag("keepdim"));
  if (op == "reduce_max") return g.reduce_max(in[0], json_ints(a.get("axes")), flag("keepdim"));
  if (op == "reduce_min") return g.reduce_min(in[0], json_ints(a.get("axes")), flag("keepdim"));
  if (op == "reduce_argmax") return g.reduce_argmax(in[0], json_ints(a.get("axes")), flag("keepdim"));
  if (op == "var") return g.var(in[0], json_ints(a.get("axes")), flag("keepdim"), flag("unbiased"));
  if (op == "softmax") return g.softmax(in[0]);
  if (op == "log_softmax") return g.log_softmax(in[0]);
  if (op == "masked_softmax") return g.softmax(g.badd(in[0], in[1]));  // scores + additive mask (finite, no -inf)
  if (op == "cumsum") return g.cumsum(in[0], static_cast<int>(a.num("axis", 0)), flag("reverse"));
  if (op == "se_block") {
    // squeeze-excitation: global mean over H,W -> fc -> relu -> fc -> hardsigmoid -> channel scaling
    const int64_t N = static_cast<int64_t>(a.num("n", 1)), C = static_cast<int64_t>(a.num("c", 1));
    const int pooled = g.reshape(g.reduce_mean(in[0], {2, 3}, true), {N, C});
    const int h = g.relu(g.add_bias(g.matmul(pooled, in[1]), in[2]));
    const int gate = g.hardsigmoid(g.add_bias(g.matmul(h, in[3]), in[4]));
    return g.bmul(in[0], g.reshape(gate, {N, C, 1, 1}));
  }
  if (op == "channel_shuffle") {
    const std::vector<int64_t> s = g.node(in[0]).shape;  // a copy: add_node reallocates the node vector
    const int64_t groups = static_cast<int64_t>(a.num("groups", 1));
    const int r = g.reshape(in[0], {s[0], groups, s[1] / groups, s[2], s[3]});
    return g.reshape(g.permute(r, {0, 2, 1, 3, 4}), s);
  }
  throw std::runtime_error("test harness: unknown op " + op);
}

// One case ready to run: params in input order (frozen when the golden has no gradient for them).
struct BuiltCase {
  Graph g;
  std::vector<int> params;       // node of each input
  std::vector<char> trainable;
  int y = -1, dyin = -1, s = -1, target = -1, loss = -1;
  bool has_grad = false;
};

inline BuiltCase build_case(const Golden& gd, const Json& c) {
  BuiltCase b;
  const auto& ins = c.get("in")->a;
  const auto& grads = c.get("grad")->a;
  for (size_t i = 0; i < ins.size(); ++i) {
    const bool tr = grads[i].type == Json::Type::Str;
    b.trainable.push_back(tr);
    b.has_grad = b.has_grad || tr;
    b.params.push_back(b.g.param(gd.get(ins[i].s).shape(), ins[i].s, tr));
  }
  b.y = build_op(b.g, c.get("op")->s, *c.get("args"), b.params);
  const std::vector<int64_t> yshape = b.g.node(b.y).shape;
  if (b.has_grad) {
    b.dyin = b.g.input(yshape, "dy");
    b.s = b.g.reduce_sum(b.g.mul(b.y, b.dyin));
    b.target = b.g.input({1}, "target");
    b.loss = b.g.mse(b.s, b.target);
  } else {
    b.loss = b.y;  // forward only: the "loss" is just a node that stays readable
  }
  return b;
}

// Largest |got - ref| / (|ref| + 1e-3 max|ref|): relative error with a floor, so values near zero are judged
// against the scale of the array instead of against themselves. `abs_floor` is a lower bound for that floor, for results
// that are zero by cancellation (x / x has the gradient 0 = dy/x - dy/x): there the array has no scale of its own, and one
// rounding step of a device whose division is not correctly rounded (Adreno) would be an infinite relative error.
inline double max_rel_err(const Tensor& got, const Tensor& ref, size_t* at = nullptr, double abs_floor = 1e-30) {
  if (got.shape() != ref.shape()) return INFINITY;
  double mx = 0.0;
  for (size_t i = 0; i < ref.numel(); ++i) mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
  const double floor = std::max(1e-3 * mx, abs_floor);
  double worst = 0.0;
  for (size_t i = 0; i < ref.numel(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
    double e = d / (std::fabs(static_cast<double>(ref[i])) + floor);
    if (std::isnan(e)) e = INFINITY;
    if (e > worst) { worst = e; if (at) *at = i; }
  }
  return worst;
}

inline Tensor copy_value(const Executor& ex, int node, const std::vector<int64_t>& shape) {
  Tensor t(shape);
  std::copy(ex.value(node), ex.value(node) + t.numel(), t.data());
  return t;
}

// A run: y, the gradients (normalised by the seed, see the header comment; empty Tensor for frozen inputs), s and the target used.
struct CaseResult { Tensor y; std::vector<Tensor> grads; float s = 0.0f, target = 0.0f; double seed = 1.0; };

inline void normalise_grads(CaseResult& r) {
  for (Tensor& t : r.grads)
    for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>(static_cast<double>(t[i]) / r.seed);
}

// CPU run of a built case.
inline CaseResult run_case_cpu(const Golden& gd, const Json& c, BuiltCase& b) {
  Executor ex(compile(b.g, b.loss, {b.y, b.s < 0 ? b.y : b.s}, 16, b.has_grad));
  const auto& ins = c.get("in")->a;
  for (size_t i = 0; i < ins.size(); ++i) ex.param(b.params[i]) = gd.get(ins[i].s);
  const std::vector<int64_t> yshape = b.g.node(b.y).shape;
  CaseResult r;
  r.grads.resize(ins.size());
  if (b.has_grad) {
    ex.set_input(b.dyin, gd.get(c.get("dy")->s));
    ex.set_input(b.target, Tensor({1}, 0.0f));
    ex.run();
    r.target = static_cast<float>(static_cast<double>(*ex.value(b.s)) - 1.0);  // seed 2 (s - t) ~ 2
    ex.set_input(b.target, Tensor({1}, r.target));
  }
  ex.run();
  r.y = copy_value(ex, b.y, yshape);
  if (b.has_grad) {
    r.s = *ex.value(b.s);
    r.seed = 2.0 * (static_cast<double>(r.s) - static_cast<double>(r.target));
    for (auto& [pn, gn] : ex.program().param_grads)
      for (size_t i = 0; i < b.params.size(); ++i)
        if (b.params[i] == pn) r.grads[i] = copy_value(ex, gn, b.g.node(pn).shape);
    normalise_grads(r);
  }
  return r;
}


// ---- the small classifier of the training tests (CPU and GPU) ----------------------------------------------
// conv -> hardswish -> squeeze-excitation (mean over H,W, fc, relu, fc, hardsigmoid, channel scaling) -> NHWC permute ->
// max over positions -> fc -> softmax cross entropy. The task: which quadrant of the image holds the bright blob.
struct SeNet {
  static constexpr int64_t B = 24, C = 6, S = 6, classes = 3;
  Graph g;
  int x = -1, y = -1, loss = -1;
  Tensor xs, ys;

  SeNet() {
    x = g.input({B, 2, S, S}, "x");
    y = g.input({B}, "labels");
    const int cw = g.param({C, 2, 3, 3}, "cw"), cb = g.param({C}, "cb");
    const int w1 = g.param({C, 3}, "w1"), b1 = g.param({3}, "b1"), w2 = g.param({3, C}, "w2"), b2 = g.param({C}, "b2");
    const int fw = g.param({C, classes}, "fw"), fb = g.param({classes}, "fb");
    int h = g.hardswish(g.conv2d(x, cw, cb, 1));                               // [B,C,S,S]
    const int pooled = g.reshape(g.reduce_mean(h, {2, 3}, true), {B, C});      // squeeze
    const int gate = g.hardsigmoid(g.add_bias(g.matmul(g.relu(g.add_bias(g.matmul(pooled, w1), b1)), w2), b2));
    h = g.bmul(h, g.reshape(gate, {B, C, 1, 1}));                              // excite
    h = g.permute(h, {0, 2, 3, 1});                                            // NHWC
    const int feat = g.reduce_max(g.reshape(h, {B, S * S, C}), {1});           // [B,C]
    const int logits = g.add_bias(g.matmul(feat, fw), fb);
    loss = g.softmax_ce(logits, y);
    xs = Tensor({B, 2, S, S});
    ys = Tensor({B});
    Rng r(5);
    for (int64_t b = 0; b < B; ++b) {  // class = which quadrant holds the bright blob
      ys[static_cast<size_t>(b)] = static_cast<float>(b % classes);
      for (int64_t i = 0; i < 2 * S * S; ++i) xs[static_cast<size_t>(b * 2 * S * S + i)] = 0.2f * (r.uni() - 0.5f);
      for (int64_t yy = 0; yy < 3; ++yy)
        for (int64_t xx = 0; xx < 3; ++xx) xs[static_cast<size_t>(((b * 2 + (b % classes) % 2) * S + yy + (b % classes) / 2 * 3) * S + xx)] += 1.0f;
    }
  }
  // starting value of parameter `node`: biases 0.05, weights N(0, 0.4)
  Tensor init(int node) const {
    const auto& shape = g.node(node).shape;
    return shape.size() == 1 ? Tensor(shape, 0.05f) : Tensor::randn(shape, 30 + static_cast<uint64_t>(node), 0.4f);
  }
};

}  // namespace aic::test
