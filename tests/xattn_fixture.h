#pragma once
// Shared by tests/test_xattn.cpp (CPU) and tests/test_xattn_gpu.cpp: loads the PyTorch goldens written by
// scripts/make_xattn_golden.py (tests/data/xattn) and builds the graph of a case:  loss = mse(xattn(q, k, v), t)
// with q, k, v as parameters (so one run yields y and dq, dk, dv) and lens / t as inputs.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"

namespace xfx {

using namespace aic;

struct TRef { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name;
  int B = 0, Tq = 0, Tk = 0, H = 0, D = 0;
  bool causal = false, has_lens = false;
  float scale = 0.0f;
  std::map<std::string, TRef> t;
};
struct Golden {
  std::vector<float> data;
  std::vector<Case> cases;
  Tensor tensor(const Case& c, const std::string& k) const {
    const TRef& r = c.t.at(k);
    Tensor x(r.shape);
    std::copy(data.begin() + static_cast<std::ptrdiff_t>(r.off), data.begin() + static_cast<std::ptrdiff_t>(r.off + x.numel()), x.data());
    return x;
  }
};

inline Golden load() {
  std::string tried;
  for (const char* d : {"tests/data/xattn", "../tests/data/xattn", "../../tests/data/xattn", "data/xattn"}) {
    std::ifstream f(std::string(d) + "/cases.json");
    if (!f) { tried += std::string(" ") + d; continue; }
    const std::string base = d;
    io::Json j = io::parse_json(io::read_file(base + "/cases.json"));
    Golden g;
    std::ifstream bin(base + "/" + j.get("file")->s, std::ios::binary);
    const size_t n = static_cast<size_t>(j.num("floats", 0));
    g.data.resize(n);
    bin.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * 4));
    if (!bin || bin.gcount() != static_cast<std::streamsize>(n * 4)) throw std::runtime_error("xattn fixture: golden.bin is shorter than cases.json says");
    for (const io::Json& c : j.get("cases")->a) {
      Case k;
      k.name = c.get("name")->s;
      const io::Json& a = *c.get("attrs");
      k.B = static_cast<int>(a.num("B", 0)); k.Tq = static_cast<int>(a.num("Tq", 0)); k.Tk = static_cast<int>(a.num("Tk", 0));
      k.H = static_cast<int>(a.num("H", 0)); k.D = static_cast<int>(a.num("D", 0));
      k.causal = a.num("causal", 0) != 0; k.has_lens = a.num("lens", 0) != 0; k.scale = static_cast<float>(a.num("scale", 0));
      for (const auto& m : c.get("tensors")->o) {
        TRef r;
        for (const io::Json& d2 : m.second.get("shape")->a) r.shape.push_back(static_cast<int64_t>(d2.n));
        r.off = static_cast<size_t>(m.second.num("off", 0));
        if (r.off + static_cast<size_t>(numel_of(r.shape)) > n) throw std::runtime_error("xattn fixture: tensor outside golden.bin");
        k.t[m.first] = r;
      }
      g.cases.push_back(std::move(k));
    }
    return g;
  }
  throw std::runtime_error("xattn fixture: tests/data/xattn/cases.json not found (run from the repository root; tried:" + tried + ")");
}

struct Built {
  Graph g;
  int q = -1, k = -1, v = -1, lens = -1, t = -1, y = -1, loss = -1;
};

// q / k / v trainable or frozen (a frozen operand gets no gradient node); lens is an Input when the case has one.
inline Built build(int B, int Tq, int Tk, int H, int D, bool causal, bool has_lens, float scale, bool q_tr = true, bool k_tr = true, bool v_tr = true) {
  Built b;
  Graph& g = b.g;
  const int64_t hd = static_cast<int64_t>(H) * D;
  b.q = g.param({static_cast<int64_t>(B) * Tq, hd}, "q", q_tr);
  b.k = g.param({static_cast<int64_t>(B) * Tk, hd}, "k", k_tr);
  b.v = g.param({static_cast<int64_t>(B) * Tk, hd}, "v", v_tr);
  if (has_lens) b.lens = g.input({B}, "lens");
  b.y = g.xattn(b.q, b.k, b.v, b.lens, B, Tq, Tk, H, D, causal, scale);
  b.t = g.input(g.node(b.y).shape, "t");
  b.loss = g.mse(b.y, b.t);
  return b;
}
inline Built build(const Case& c, bool q_tr = true, bool k_tr = true, bool v_tr = true) {
  Built b = build(c.B, c.Tq, c.Tk, c.H, c.D, c.causal, c.has_lens, c.scale, q_tr, k_tr, v_tr);
  if (b.g.node(b.y).shape != c.t.at("y").shape) throw std::runtime_error("xattn fixture " + c.name + ": inferred output shape differs from PyTorch's");
  return b;
}

// max |a - ref| / max(max |ref|, 1e-8): error relative to the tensor's own scale (the floor keeps a gradient that is
// mathematically zero, e.g. the softmax of a single key, from dividing float rounding noise by 1e-17; callers comparing a
// gradient pass a floor proportional to the largest gradient of the set); a NaN gives infinity
inline double scaled_err(const float* a, const float* ref, size_t n, double floor = 1e-8) {
  double worst = 0.0, mx = floor;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - ref[i]));
    mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  }
  return worst / mx;
}

inline Tensor random_tensor(std::vector<int64_t> shape, std::mt19937& r, float scale = 1.0f) {
  Tensor t(std::move(shape));
  std::normal_distribution<float> nd(0.0f, scale);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = nd(r);
  return t;
}

}  // namespace xfx
