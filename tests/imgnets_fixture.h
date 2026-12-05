#pragma once
// Shared by tests/test_imgnets.cpp (CPU) and tests/test_imgnets_gpu.cpp: the PyTorch golden cases written by
// scripts/make_imgnets_fixture.py (tests/data/imgnets/) and small helpers (error metric, VmHWM, fixture lookup).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/json.h"
#include "nn/imgnets.h"

namespace imgfx {

using namespace aic;

struct TRef { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name;
  io::Json config;
  std::map<std::string, TRef> t;
  std::vector<std::string> param_names;
  bool has(const std::string& k) const { return t.count(k) != 0; }
};
struct Golden {
  std::string dir;
  std::vector<float> data;
  std::vector<Case> cases;
  Tensor tensor(const Case& c, const std::string& k) const {
    const auto it = c.t.find(k);
    if (it == c.t.end()) throw std::runtime_error("imgnets fixture: " + c.name + " has no tensor " + k);
    Tensor x(it->second.shape);
    std::copy(data.begin() + static_cast<std::ptrdiff_t>(it->second.off), data.begin() + static_cast<std::ptrdiff_t>(it->second.off + x.numel()), x.data());
    return x;
  }
  const Case& find(const std::string& name) const {
    for (const Case& c : cases) if (c.name == name) return c;
    throw std::runtime_error("imgnets fixture: no case " + name);
  }
};

inline std::string find_dir() {
  for (const char* d : {"tests/data/imgnets", "../tests/data/imgnets", "../../tests/data/imgnets"}) {
    std::ifstream f(std::string(d) + "/cases.json");
    if (f) return d;
  }
  throw std::runtime_error("tests/data/imgnets/cases.json not found (run from the repository root; regenerate with scripts/make_imgnets_fixture.py)");
}

inline Golden load() {
  Golden g;
  g.dir = find_dir();
  const io::Json j = io::parse_json(io::read_file(g.dir + "/cases.json"));
  const size_t n = static_cast<size_t>(j.num("floats", 0));
  g.data.resize(n);
  std::ifstream bin(g.dir + "/" + j.get("file")->s, std::ios::binary);
  bin.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * 4));
  if (!bin || bin.gcount() != static_cast<std::streamsize>(n * 4)) throw std::runtime_error("imgnets fixture: imgnets.bin is shorter than cases.json says");
  for (const io::Json& c : j.get("cases")->a) {
    Case k;
    k.name = c.get("name")->s;
    k.config = *c.get("config");
    for (const io::Json& p : c.get("param_names")->a) k.param_names.push_back(p.s);
    for (const auto& m : c.get("tensors")->o) {
      TRef r;
      for (const io::Json& d : m.second.get("shape")->a) r.shape.push_back(static_cast<int64_t>(d.n));
      r.off = static_cast<size_t>(m.second.num("off", 0));
      if (r.off + static_cast<size_t>(numel_of(r.shape)) > n) throw std::runtime_error("imgnets fixture: tensor outside imgnets.bin");
      k.t[m.first] = r;
    }
    g.cases.push_back(std::move(k));
  }
  return g;
}

// max |a - ref| / max(max |ref|, floor): the error relative to the tensor's own scale (NaN / inf count as infinite)
inline double scaled_err(const float* a, const float* ref, size_t n, double floor_scale = 1e-6) {
  double worst = 0.0, mx = floor_scale;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - ref[i]));
    mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  }
  return worst / mx;
}

inline double vm_hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

}  // namespace imgfx
