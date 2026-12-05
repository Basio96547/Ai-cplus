#pragma once
// Shared by tests/test_conv.cpp (CPU) and tests/test_conv_gpu.cpp: loads the PyTorch golden cases written by
// scripts/make_conv_golden.py (tests/data/conv/) and builds the engine graph of each case.
// Every case is  loss = mse(y, t)  where y is the op (or small network) under test; params are x and the weights, so
// one run yields y and the gradient of every one of them.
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

namespace convfx {

using namespace aic;

struct TRef { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name, op;
  io::Json attrs;
  std::map<std::string, TRef> t;
  bool has(const std::string& k) const { return t.count(k) != 0; }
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
  const char* dirs[] = {"tests/data/conv", "../tests/data/conv", "../../tests/data/conv", "data/conv"};
  std::string tried;
  for (const char* d : dirs) {
    std::ifstream f(std::string(d) + "/cases.json");
    if (!f) { tried += std::string(" ") + d; continue; }
    const std::string base = d;
    io::Json j = io::parse_json(io::read_file(base + "/cases.json"));
    Golden g;
    std::ifstream bin(base + "/" + j.get("file")->s, std::ios::binary);
    const size_t n = static_cast<size_t>(j.num("floats", 0));
    g.data.resize(n);
    bin.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * 4));
    if (!bin || bin.gcount() != static_cast<std::streamsize>(n * 4)) throw std::runtime_error("conv fixture: golden.bin is shorter than cases.json says");
    for (const io::Json& c : j.get("cases")->a) {
      Case k;
      k.name = c.get("name")->s;
      k.op = c.get("op")->s;
      k.attrs = *c.get("attrs");
      for (const auto& m : c.get("tensors")->o) {
        TRef r;
        for (const io::Json& d2 : m.second.get("shape")->a) r.shape.push_back(static_cast<int64_t>(d2.n));
        r.off = static_cast<size_t>(m.second.num("off", 0));
        if (r.off + static_cast<size_t>(numel_of(r.shape)) > n) throw std::runtime_error("conv fixture: tensor outside golden.bin");
        k.t[m.first] = r;
      }
      g.cases.push_back(std::move(k));
    }
    return g;
  }
  throw std::runtime_error("conv fixture: tests/data/conv/cases.json not found (run from the repository root; tried:" + tried + ")");
}

inline int ai(const io::Json& j, const char* k, int i) { return static_cast<int>(j.get(k)->a.at(static_cast<size_t>(i)).n); }
inline int an(const io::Json& j, const char* k) { return static_cast<int>(j.get(k)->n); }

struct Built {
  Graph g;
  int loss = -1, y = -1, t = -1;
  std::map<std::string, int> params;  // golden tensor name -> param node
};

// x_trainable / w_trainable = false build x as a plain Input / the weights as frozen params.
inline Built build(const Case& c, const Golden& gold, bool x_trainable = true, bool w_trainable = true) {
  Built b;
  Graph& g = b.g;
  auto P = [&](const char* name, bool trainable) {
    const int id = trainable ? g.param(c.t.at(name).shape, name, true) : g.param(c.t.at(name).shape, name, false);
    b.params[name] = id;
    return id;
  };
  auto X = [&]() {
    if (x_trainable) return P("x", true);
    const int id = g.input(c.t.at("x").shape, "x");
    b.params["x"] = id;
    return id;
  };
  const bool bias = c.has("b");
  const io::Json& a = c.attrs;
  if (c.op == "conv2d" || c.op == "conv2d_same") {
    const int x = X(), w = P("w", w_trainable), bi = bias ? P("b", w_trainable) : -1;
    b.y = c.op == "conv2d" ? g.conv2d_ex(x, w, bi, ai(a, "stride", 0), ai(a, "stride", 1), ai(a, "pad", 0), ai(a, "pad", 1), ai(a, "dil", 0), ai(a, "dil", 1), an(a, "groups"))
                           : g.conv2d_same(x, w, bi, ai(a, "stride", 0), ai(a, "stride", 1), ai(a, "dil", 0), ai(a, "dil", 1), an(a, "groups"));
  } else if (c.op == "conv1d") {
    const int x = X(), w = P("w", w_trainable), bi = bias ? P("b", w_trainable) : -1;
    b.y = g.conv1d(x, w, bi, an(a, "stride"), an(a, "pad"), an(a, "dil"), an(a, "groups"));
  } else if (c.op == "conv_transpose2d") {
    const int x = X(), w = P("w", w_trainable), bi = bias ? P("b", w_trainable) : -1;
    b.y = g.conv_transpose2d(x, w, bi, ai(a, "stride", 0), ai(a, "stride", 1), ai(a, "pad", 0), ai(a, "pad", 1), ai(a, "opad", 0), ai(a, "opad", 1), ai(a, "dil", 0), ai(a, "dil", 1),
                             an(a, "groups"));
  } else if (c.op == "conv_transpose1d") {
    const int x = X(), w = P("w", w_trainable), bi = bias ? P("b", w_trainable) : -1;
    b.y = g.conv_transpose1d(x, w, bi, an(a, "stride"), an(a, "pad"), an(a, "opad"), an(a, "dil"), an(a, "groups"));
  } else if (c.op == "shared") {
    const int x = X(), w = P("w", w_trainable), bi = P("b", w_trainable);
    const int y1 = g.conv2d_ex(x, w, bi, 1, 1, 1, 1, 1, 1, 1);
    b.y = g.conv2d_ex(g.relu(y1), w, bi, 1, 1, 1, 1, 1, 1, 1);
  } else if (c.op == "unet") {
    const int x = X(), w1 = P("w1", w_trainable), b1 = P("b1", w_trainable), w2 = P("w2", w_trainable), b2 = P("b2", w_trainable);
    const int u = g.conv_transpose2d(x, w1, b1, 2, 2, 0, 0, 0, 0, 1, 1, 1);
    b.y = g.relu(g.conv2d_ex(u, w2, b2, 1, 1, 1, 1, 1, 1, 1));
  } else if (c.op == "separable") {
    const int x = X(), wd = P("wd", w_trainable), wp = P("wp", w_trainable), bp = P("bp", w_trainable);
    b.y = g.conv2d_ex(g.relu(g.conv2d_ex(x, wd, -1, 2, 2, 1, 1, 1, 1, 8)), wp, bp, 1, 1, 0, 0, 1, 1, 1);
  } else {
    throw std::runtime_error("conv fixture: unknown op " + c.op);
  }
  (void)gold;
  if (g.node(b.y).shape != c.t.at("y").shape) throw std::runtime_error("conv fixture " + c.name + ": inferred output shape differs from PyTorch's");
  b.t = g.input(c.t.at("t").shape, "t");
  b.loss = g.mse(b.y, b.t);
  return b;
}

// ---- random convolution configurations (shared by the CPU oracle test and the GPU-vs-CPU fuzz) -------------------------
struct Cfg { int N, C, H, W, F, KH, KW, sh, sw, pt, pb, pl, pr, dh, dw, G; };

// `big` makes room for several 64-pixel column tiles, several reduction slices of the weight gradient and 16+ output channels
inline Cfg random_cfg(std::mt19937& r, bool big = false) {
  auto U = [&](int lo, int hi) { return lo + static_cast<int>(r() % static_cast<unsigned>(hi - lo + 1)); };
  Cfg c;
  c.G = U(0, 3) == 0 ? U(2, 4) : 1;
  const int Cg = U(0, 5) == 0 ? U(5, 20) : U(1, 4), Fg = U(0, 5) == 0 ? U(17, 40) : U(1, 5);  // sometimes more than one 16-row tile
  c.C = Cg * c.G; c.F = Fg * c.G;
  c.N = U(1, big ? 4 : 3);
  c.KH = U(1, 5); c.KW = U(1, 5);
  c.sh = U(1, 3); c.sw = U(1, 3);
  c.dh = U(1, 3); c.dw = U(1, 3);
  c.pt = U(0, 3); c.pb = U(0, 3); c.pl = U(0, 3); c.pr = U(0, 3);
  if (U(0, 5) == 0) { c.KH = c.KW = c.sh = c.sw = 1; c.pt = c.pb = c.pl = c.pr = 0; }  // pointwise: the plain-GEMM path
  const int ekh = c.dh * (c.KH - 1) + 1, ekw = c.dw * (c.KW - 1) + 1;
  c.H = std::max(U(1, big ? 36 : 13), std::max(1, ekh - c.pt - c.pb));
  c.W = std::max(U(1, big ? 36 : 13), std::max(1, ekw - c.pl - c.pr));
  return c;
}

inline std::string describe(const Cfg& c, int oph, int opw) {
  char b[220];
  std::snprintf(b, sizeof b, "N%d C%d %dx%d F%d k%dx%d s%dx%d pad t%d b%d l%d r%d d%dx%d G%d oph%d opw%d", c.N, c.C, c.H, c.W, c.F, c.KH, c.KW, c.sh, c.sw, c.pt, c.pb, c.pl, c.pr, c.dh, c.dw,
                c.G, oph, opw);
  return b;
}

// One conv (or transposed conv) with x, w, b as trainable params (node ids 0, 1, 2) and loss = mse(y, t).
// For a transposed conv C is Cin, F is Cout and the padding is symmetric (pt, pl).
struct Rand {
  Graph g;
  Cfg c{};
  int x = 0, w = 1, b = 2, y = -1, t = -1, loss = -1, oph = 0, opw = 0;
};
inline bool build_random(Cfg c, bool transposed, std::mt19937& r, Rand& out) {
  out.c = c;
  Graph& g = out.g;
  if (transposed) {
    out.c.pb = c.pt; out.c.pr = c.pl;
    out.oph = static_cast<int>(r() % static_cast<unsigned>(std::max(c.sh, c.dh)));
    out.opw = static_cast<int>(r() % static_cast<unsigned>(std::max(c.sw, c.dw)));
    const int64_t OH = (int64_t{c.H} - 1) * c.sh - 2 * c.pt + int64_t{c.dh} * (c.KH - 1) + out.oph + 1;
    const int64_t OW = (int64_t{c.W} - 1) * c.sw - 2 * c.pl + int64_t{c.dw} * (c.KW - 1) + out.opw + 1;
    if (OH < 1 || OW < 1) return false;
    g.param({c.N, c.C, c.H, c.W}, "x");
    g.param({c.C, c.F / c.G, c.KH, c.KW}, "w");
    g.param({c.F}, "b");
    out.y = g.conv_transpose2d(0, 1, 2, c.sh, c.sw, c.pt, c.pl, out.oph, out.opw, c.dh, c.dw, c.G);
  } else {
    g.param({c.N, c.C, c.H, c.W}, "x");
    g.param({c.F, c.C / c.G, c.KH, c.KW}, "w");
    g.param({c.F}, "b");
    out.y = g.conv2d_pad(0, 1, 2, c.sh, c.sw, c.pt, c.pb, c.pl, c.pr, c.dh, c.dw, c.G);
  }
  out.t = g.input(g.node(out.y).shape, "t");
  out.loss = g.mse(out.y, out.t);
  return true;
}

// max |a - ref| / max(max |ref|, 1e-12): error relative to the tensor's own scale
inline double scaled_err(const float* a, const float* ref, size_t n) {
  double worst = 0.0, mx = 1e-12;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return INFINITY;  // a NaN must never hide behind std::max
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - ref[i]));
    mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  }
  return worst / mx;
}

}  // namespace convfx
