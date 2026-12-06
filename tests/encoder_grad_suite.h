#pragma once
// Shared by tests/test_encoder_grad.cpp (CPU executor) and tests/test_encoder_grad_gpu.cpp (OpenCL): the PyTorch goldens of
// tests/data/encoder_grad (scripts/make_encoder_grad_fixture.py), the small graphs that put one encoder op under a weighted-sum
// loss, and a driver that runs every golden case through a "gradient function" (CPU or GPU executor) and reports the error.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"
#include "runtime/executor.h"
#include "tests/encoder_ref.h"

namespace aic::test::eg {

namespace fs = std::filesystem;

inline int g_fail = 0;
inline void check(bool ok, const std::string& what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

inline fs::path find_data(const std::string& name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c / "cases.json")) return c;
  throw std::runtime_error("fixture tests/data/" + name + " not found (run from the repo root or set AIC_TEST_DATA)");
}

// ---- goldens -----------------------------------------------------------------------------------------------------------------
struct Golden {
  io::Json meta;
  std::vector<float> data;
  Tensor tensor(const io::Json& tmap, const std::string& key) const {
    const io::Json* e = tmap.get(key);
    if (!e) throw std::runtime_error("golden has no tensor " + key);
    std::vector<int64_t> shape;
    for (const io::Json& d : e->get("shape")->a) shape.push_back(static_cast<int64_t>(d.n));
    const size_t off = static_cast<size_t>(e->get("offset")->n), n = static_cast<size_t>(numel_of(shape));
    if (off + n > data.size()) throw std::runtime_error("golden data.bin is shorter than its index");
    return Tensor(shape, std::vector<float>(data.begin() + static_cast<std::ptrdiff_t>(off), data.begin() + static_cast<std::ptrdiff_t>(off + n)));
  }
};
inline Golden load_golden(const std::string& name) {
  const fs::path dir = find_data(name);
  Golden g;
  g.meta = io::parse_json(io::read_file((dir / "cases.json").string()));
  std::ifstream f(dir / "data.bin", std::ios::binary);
  f.seekg(0, std::ios::end);
  const size_t bytes = static_cast<size_t>(f.tellg());
  f.seekg(0);
  g.data.resize(bytes / 4);
  f.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(g.data.size() * 4));
  return g;
}

// ---- one op under a weighted-sum loss: L = sum(w * y), so a single backward call with dy = w checks every output -------------------
// The root of a backward pass must be a loss op (Mse here), and sum(w * y) is not one. With s = 2^-20 and y2 = s * y,
// dMse/dy = s * 2 (y2 - t) / n, so the target t = s * y0 - w n / (2 s), y0 being the value of y at this very point, makes dy equal
// to w: t is dominated by the w term, so dy is exact to one float rounding whatever the size of y (a target y0 - w n / 2 would lose
// w completely for y ~ 1e30). y0 comes from a first run of the same program on the same executor (deterministic), so rows with
// w = 0 get dy = 0 exactly.
using Values = std::map<std::string, Tensor>;  // by node name: params and inputs
using Grads = std::map<std::string, Tensor>;   // by param name
// Compiles g with backward, binds the values by node name, runs one step and returns the gradient of every trainable param. When
// keep >= 0 the value of that node is returned through *kept.
using Exec = std::function<Grads(const Graph& g, int loss, const Values& values, int keep, Tensor* kept)>;
// The user-facing function of the drivers: gradients of sum(w * y) w.r.t. every trainable param of g.
using GradFn = std::function<Grads(const Graph& g, int y, const Values& values, const Tensor& w)>;

inline GradFn make_grad_fn(const Exec& exec) {
  return [exec](const Graph& g0, int y, const Values& values, const Tensor& w) {
    constexpr double s = 1.0 / 1048576.0;
    Graph g = g0;
    const std::vector<int64_t> shape = g.node(y).shape;
    const int t = g.input(shape, "t_target");
    const int y2 = g.scale(y, static_cast<float>(s));
    const int loss = g.mse(y2, t);
    Values v = values;
    v["t_target"] = Tensor(shape, 0.0f);
    Tensor y0;
    exec(g, loss, v, y, &y0);
    const double half_n = 0.5 * static_cast<double>(numel_of(shape));
    Tensor target(shape);
    for (size_t i = 0; i < target.numel(); ++i) target[i] = static_cast<float>(s * static_cast<double>(y0[i]) - static_cast<double>(w[i]) * half_n / s);
    v["t_target"] = target;
    return exec(g, loss, v, -1, nullptr);
  };
}

// ---- the CPU executor as an Exec ----------------------------------------------------------------------------------------------
inline Grads cpu_exec(const Graph& g, int loss, const Values& v, int keep, Tensor* kept) {
  std::vector<int> extra;
  if (keep >= 0) extra.push_back(keep);
  Executor ex(compile(g, loss, extra, 16));
  const Graph& pg = ex.program().graph;
  for (int i = 0; i < static_cast<int>(pg.size()); ++i) {
    const Node& n = pg.node(i);
    if (n.op == Op::Param) ex.param(i) = v.at(n.name);
    else if (n.op == Op::Input) ex.set_input(i, v.at(n.name));
  }
  ex.run();
  if (keep >= 0) {
    *kept = Tensor(pg.node(keep).shape);
    std::memcpy(kept->data(), ex.value(keep), kept->numel() * sizeof(float));
  }
  Grads out;
  for (const auto& [param, grad] : ex.program().param_grads) {
    Tensor t(pg.node(param).shape);
    std::memcpy(t.data(), ex.value(grad), t.numel() * sizeof(float));
    out[pg.node(param).name] = std::move(t);
  }
  return out;
}

struct OpGraph { Graph g; int y = -1; };

inline OpGraph ln_graph(int64_t R, int64_t H, float eps, bool train_x = true) {
  OpGraph o;
  Graph& g = o.g;
  const int x = g.param({R, H}, "x", train_x), gamma = g.param({H}, "gamma"), beta = g.param({H}, "beta");
  o.y = g.layer_norm(x, gamma, beta, eps);
  return o;
}
inline OpGraph gelu_graph(int64_t n) {
  OpGraph o;
  const int x = o.g.param({n}, "x");
  o.y = o.g.gelu(x);
  return o;
}
// q, k, v become [B*T, H*D] params; lens an input. train: which of q / k / v are trainable (bit 0, 1, 2).
inline OpGraph attn_graph(int B, int T, int H, int D, int train = 7) {
  OpGraph o;
  Graph& g = o.g;
  const int64_t R = static_cast<int64_t>(B) * T, W = static_cast<int64_t>(H) * D;
  const int q = g.param({R, W}, "q", train & 1), k = g.param({R, W}, "k", (train >> 1) & 1), v = g.param({R, W}, "v", (train >> 2) & 1);
  const int lens = g.input({B}, "lens");
  o.y = g.attn_bidir(q, k, v, lens, T, H, D);
  return o;
}

// The layer of tests/encoder_ref.h with every weight a trainable Param and x a trainable Param too.
struct LayerGraph { Graph g; int y = -1; };
inline LayerGraph layer_graph(const enc::BertCfg& c, const enc::BertW& w) {
  LayerGraph lg;
  Graph& g = lg.g;
  const int64_t H = c.hid();
  const int x = g.param({c.rows(), H}, "x"), lens = g.input({c.B}, "lens");
  auto p = [&](const Tensor& t, const char* n) { return g.param(t.shape(), n); };
  auto dense = [&](int in, const Tensor& W, const Tensor& b, const char* nw, const char* nb) { return g.add_bias(g.matmul(in, p(W, nw), false, true), p(b, nb)); };
  const int q = dense(x, w.Wq, w.bq, "Wq", "bq"), k = dense(x, w.Wk, w.bk, "Wk", "bk"), v = dense(x, w.Wv, w.bv, "Wv", "bv");
  const int ctx = g.attn_bidir(q, k, v, lens, c.T, c.nh, c.D);
  const int g1 = p(w.g1, "g1"), be1 = p(w.be1, "be1");
  const int ao = g.layer_norm(g.add(dense(ctx, w.Wo, w.bo, "Wo", "bo"), x), g1, be1, c.eps);
  const int h = g.gelu(dense(ao, w.W1, w.bi, "W1", "bi"));
  const int g2 = p(w.g2, "g2"), be2 = p(w.be2, "be2");
  const int out = g.layer_norm(g.add(dense(h, w.W2, w.bo2, "W2", "bo2"), ao), g2, be2, c.eps);
  lg.y = out;
  return lg;
}

inline double max_rel(const Tensor& got, const Tensor& ref, double floor) {
  if (!got.same_shape(ref)) return 1e300;
  return enc::max_err(got.data(), ref.data(), ref.numel(), floor);
}
inline bool all_finite(const Tensor& t) { return enc::all_finite(t.data(), t.numel()); }

// ---- the golden driver --------------------------------------------------------------------------------------------------------
struct Limits {
  // max |got - ref| / max(|ref|, 1). attn_huge: logits of +-300 (the saved log-sum-exp is a float: its ulp at 300 is 3e-5 of relative error in P)
  double ln = 1e-5, ln_extreme = 1e-3, gelu = 1e-5, attn = 1e-5, attn_huge = 5e-4;
  double gelu_floor = 1.0;
};

// Runs every case of tests/data/encoder_grad through `fn`. `tag` prefixes the printed lines.
inline void run_op_goldens(const Golden& gold, const GradFn& fn, const Limits& lim, const std::string& tag) {
  for (const io::Json& c : gold.meta.get("cases")->a) {
    const std::string kind = c.get("kind")->s, name = c.get("name")->s;
    const io::Json& t = *c.get("t");
    if (kind == "layernorm") {
      const int R = static_cast<int>(c.get("R")->n), H = static_cast<int>(c.get("H")->n);
      const float eps = static_cast<float>(c.get("eps")->n);
      OpGraph o = ln_graph(R, H, eps);
      const Grads got = fn(o.g, o.y, {{"x", gold.tensor(t, "x")}, {"gamma", gold.tensor(t, "gamma")}, {"beta", gold.tensor(t, "beta")}}, gold.tensor(t, "dy"));
      // rows with variance ~ eps amplify float rounding of the input into the row statistics: looser limit there
      const bool extreme = name.find("mixed") != std::string::npos;
      const double lx = max_rel(got.at("x"), gold.tensor(t, "dx"), 1.0), lg = max_rel(got.at("gamma"), gold.tensor(t, "dgamma"), 1.0), lb = max_rel(got.at("beta"), gold.tensor(t, "dbeta"), 1.0);
      const double lim_x = extreme ? lim.ln_extreme : lim.ln;
      char buf[200];
      std::snprintf(buf, sizeof buf, "%s layernorm %-22s dx %.1e  dgamma %.1e  dbeta %.1e (limit %.0e)", tag.c_str(), name.c_str(), lx, lg, lb, lim_x);
      check(lx < lim_x && lg < lim_x && lb < lim.ln && all_finite(got.at("x")), buf);
    } else if (kind == "gelu") {
      const int n = static_cast<int>(c.get("n")->n);
      OpGraph o = gelu_graph(n);
      const Grads got = fn(o.g, o.y, {{"x", gold.tensor(t, "x")}}, gold.tensor(t, "dy"));
      const double e = max_rel(got.at("x"), gold.tensor(t, "dx"), lim.gelu_floor);
      char buf[200];
      std::snprintf(buf, sizeof buf, "%s gelu %-26s dx %.1e (limit %.0e)", tag.c_str(), name.c_str(), e, lim.gelu);
      check(e < lim.gelu && all_finite(got.at("x")), buf);
    } else if (kind == "attn") {
      const int B = static_cast<int>(c.get("B")->n), T = static_cast<int>(c.get("T")->n), H = static_cast<int>(c.get("H")->n), D = static_cast<int>(c.get("D")->n);
      OpGraph o = attn_graph(B, T, H, D);
      const Tensor lens = gold.tensor(t, "lens");
      const Grads got = fn(o.g, o.y, {{"q", gold.tensor(t, "q")}, {"k", gold.tensor(t, "k")}, {"v", gold.tensor(t, "v")}, {"lens", lens}}, gold.tensor(t, "dO"));
      const double eq = max_rel(got.at("q"), gold.tensor(t, "dq"), 1.0), ek = max_rel(got.at("k"), gold.tensor(t, "dk"), 1.0), ev = max_rel(got.at("v"), gold.tensor(t, "dv"), 1.0);
      // padded key rows: exactly zero gradient of k and v
      bool pad_zero = true;
      for (int b = 0; b < B; ++b)
        for (int s = static_cast<int>(lens[static_cast<size_t>(b)]); s < T; ++s)
          for (int j = 0; j < H * D; ++j)
            pad_zero = pad_zero && got.at("k")[static_cast<size_t>((b * T + s) * H * D + j)] == 0.0f && got.at("v")[static_cast<size_t>((b * T + s) * H * D + j)] == 0.0f;
      char buf[200];
      const double la = name.find("huge") != std::string::npos ? lim.attn_huge : lim.attn;
      std::snprintf(buf, sizeof buf, "%s attn_bidir %-26s dq %.1e  dk %.1e  dv %.1e (limit %.0e) padded dk/dv exactly 0: %s", tag.c_str(), name.c_str(), eq, ek, ev, la, pad_zero ? "yes" : "NO");
      check(eq < la && ek < la && ev < la && pad_zero && all_finite(got.at("q")) && all_finite(got.at("k")) && all_finite(got.at("v")), buf);
    } else {
      check(false, "unknown golden kind " + kind);
    }
  }
}

}  // namespace aic::test::eg
