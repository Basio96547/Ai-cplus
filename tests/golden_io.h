#pragma once
// Loader of the golden files written by scripts/make_recurrent_fixture.py and scripts/make_ctc_golden.py:
//   <dir>/golden.bin   float32 values, concatenated
//   <dir>/golden.json  {"floats": N, "cases": [{"name": ..., <scalar attributes>, "t": {key: {"shape": [...], "off": k}}}]}
// plus the "scalar loss with a known gradient seed" trick shared by the tests that need J^T w of an arbitrary graph output.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/json.h"

namespace aic::test {

struct GTens { std::vector<int64_t> shape; size_t off = 0; };
struct GCase {
  io::Json meta;
  std::string name;
  std::map<std::string, GTens> t;
  double num(const char* k) const { const io::Json* j = meta.get(k); if (!j) throw std::runtime_error(std::string("golden case ") + name + " has no attribute " + k); return j->type == io::Json::Type::Bool ? (j->b ? 1.0 : 0.0) : j->n; }
  int inum(const char* k) const { return static_cast<int>(num(k)); }
  bool flag(const char* k) const { const io::Json* j = meta.get(k); return j && ((j->type == io::Json::Type::Bool && j->b) || (j->type == io::Json::Type::Num && j->n != 0)); }
  std::string str(const char* k) const { const io::Json* j = meta.get(k); return j ? j->s : std::string(); }
};
struct GoldenSet {
  std::vector<float> data;
  std::vector<GCase> cases;
  bool has(const GCase& c, const std::string& k) const { return c.t.count(k) != 0; }
  Tensor get(const GCase& c, const std::string& k) const {
    const auto it = c.t.find(k);
    if (it == c.t.end()) throw std::runtime_error("golden case " + c.name + " has no tensor " + k);
    Tensor t(it->second.shape);
    std::copy(data.begin() + static_cast<std::ptrdiff_t>(it->second.off), data.begin() + static_cast<std::ptrdiff_t>(it->second.off + t.numel()), t.data());
    return t;
  }
};

inline std::string golden_dir(const std::string& name) {
  namespace fs = std::filesystem;
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c / "golden.json") && fs::exists(c / "golden.bin")) return c.string();
  throw std::runtime_error("tests/data/" + name + " not found (run from the repo root, or set AIC_TEST_DATA)");
}

inline GoldenSet load_golden_set(const std::string& name) {
  const std::string dir = golden_dir(name);
  const io::Json j = io::parse_json(io::read_file(dir + "/golden.json"));
  GoldenSet g;
  const size_t n = static_cast<size_t>(j.num("floats", 0));
  std::ifstream f(dir + "/golden.bin", std::ios::binary);
  g.data.resize(n);
  f.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * sizeof(float)));
  if (!f || static_cast<size_t>(f.gcount()) != n * sizeof(float)) throw std::runtime_error(dir + "/golden.bin is truncated");
  for (const io::Json& cj : j.get("cases")->a) {
    GCase c;
    c.meta = cj;
    c.name = cj.get("name")->s;
    for (const auto& m : cj.get("t")->o) {
      GTens t;
      for (const io::Json& d : m.second.get("shape")->a) t.shape.push_back(static_cast<int64_t>(d.n));
      t.off = static_cast<size_t>(m.second.get("off")->n);
      if (t.shape.empty()) t.shape.assign(1, 1);
      if (t.off + static_cast<size_t>(numel_of(t.shape)) > n) throw std::runtime_error("golden.bin: tensor out of range in " + c.name);
      c.t[m.first] = std::move(t);
    }
    g.cases.push_back(std::move(c));
  }
  return g;
}

// max |a-b| / max(floor, max|b|): the error of a tensor relative to the largest reference value, so one tiny entry cannot
// blow the ratio up and a wrong large entry cannot hide. NaN anywhere gives infinity.
inline double rel_err(const float* got, const float* want, size_t n, double floor_abs = 1e-6) {
  double mx = 0.0, worst = 0.0;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(static_cast<double>(want[i])));
  for (size_t i = 0; i < n; ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    if (!(d == d)) return INFINITY;
    worst = std::max(worst, d);
  }
  return worst / std::max(floor_abs, mx);
}

}  // namespace aic::test
