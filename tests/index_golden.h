#pragma once
// Shared by tests/test_index.cpp (CPU executor) and tests/test_index_gpu.cpp (OpenCL executor): loads the PyTorch
// goldens of tests/data/index (made by scripts/make_index_golden.py), builds the graph of each case and compares.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"

namespace aic::test {

// Counter-based hash: the same arithmetic as hash32() / val() in scripts/make_index_golden.py, so the "hub" cases need no
// stored inputs. Values have 24 significant bits, hence are exact in float32 and double.
inline uint32_t hash32(uint64_t i, uint64_t salt) {
  uint32_t x = static_cast<uint32_t>(i * 0x9E3779B1ull + salt * 0x85EBCA6Bull + 0x1234567ull);
  x ^= x >> 16; x *= 0x7FEB352Du;
  x ^= x >> 15; x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}
inline float hval(uint64_t i, uint64_t salt, float scale = 1.0f) {
  return static_cast<float>((static_cast<double>(hash32(i, salt) >> 8) - 8388608.0) / 8388608.0) * scale;
}
// Entry e goes to the hub unless e % 5 == 0, else to a hashed row (same as hub_rows() in the generator).
inline std::vector<float> hub_idx(int64_t E, int64_t n, int64_t hub, uint64_t salt) {
  std::vector<float> r(static_cast<size_t>(E));
  for (int64_t e = 0; e < E; ++e) r[static_cast<size_t>(e)] = e % 5 != 0 ? static_cast<float>(hub) : static_cast<float>(hash32(static_cast<uint64_t>(e), salt) % static_cast<uint64_t>(n));
  return r;
}

struct GoldenCase {
  std::string name, op;
  std::map<std::string, double> dims;
  std::map<std::string, std::vector<float>> arrays;
  int64_t d(const char* k) const { return static_cast<int64_t>(dims.at(k)); }
  bool hub() const { return op.rfind("hub_", 0) == 0; }
};

inline std::string golden_dir() {
  for (const char* d : {"tests/data/index", "../tests/data/index", "../../tests/data/index"}) {
    std::ifstream f(std::string(d) + "/manifest.json");
    if (f) return d;
  }
  throw std::runtime_error("golden fixtures tests/data/index not found (run the tests from the repository root)");
}

inline std::vector<GoldenCase> load_golden() {
  const std::string dir = golden_dir();
  const io::Json m = io::parse_json(io::read_file(dir + "/manifest.json"));
  std::ifstream bin(dir + "/golden.bin", std::ios::binary | std::ios::ate);
  if (!bin) throw std::runtime_error("cannot open " + dir + "/golden.bin");
  std::vector<float> data(static_cast<size_t>(bin.tellg()) / sizeof(float));
  bin.seekg(0);
  bin.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (static_cast<double>(data.size()) != m.num("floats", -1)) throw std::runtime_error("golden.bin does not match manifest.json");
  std::vector<GoldenCase> out;
  for (const io::Json& c : m.get("cases")->a) {
    GoldenCase g;
    g.name = c.get("name")->s;
    g.op = c.get("op")->s;
    for (const io::Member& kv : c.get("dims")->o) g.dims[kv.first] = kv.second.n;
    for (const io::Member& kv : c.get("arrays")->o) {
      const size_t off = static_cast<size_t>(kv.second.a.at(0).n), cnt = static_cast<size_t>(kv.second.a.at(1).n);
      g.arrays[kv.first].assign(data.begin() + static_cast<long>(off), data.begin() + static_cast<long>(off + cnt));
    }
    out.push_back(std::move(g));
  }
  return out;
}

// A case turned into a graph: every Param / Input with the tensor to bind, the output y and the gradients to compare.
struct CaseGraph {
  Graph g;
  int loss = -1, y = -1;
  std::vector<std::pair<int, Tensor>> params, inputs;
  struct Check { int node; std::string array; int stride; };  // gradient of Param `node` against golden array `array` (sampled by stride)
  std::vector<Check> grads;
  std::vector<float> y_ref;  // expected y (sampled by y_stride)
  int y_stride = 1;
};

inline Tensor tensor_of(std::vector<int64_t> shape, const std::vector<float>& v) {
  if (static_cast<int64_t>(v.size()) != numel_of(shape)) throw std::runtime_error("golden array has the wrong size");
  return Tensor(std::move(shape), v);
}

inline CaseGraph build_case(const GoldenCase& c) {
  CaseGraph k;
  Graph& g = k.g;
  auto A = [&](const char* n) -> const std::vector<float>& { return c.arrays.at(n); };
  auto param = [&](const char* name, std::vector<int64_t> shape, const std::vector<float>& v, const char* grad, int stride = 1) {
    const int id = g.param(shape, name);
    k.params.emplace_back(id, tensor_of(shape, v));
    k.grads.push_back({id, grad, stride});
    return id;
  };
  auto input = [&](const char* name, std::vector<int64_t> shape, const std::vector<float>& v) {
    const int id = g.input(shape, name);
    k.inputs.emplace_back(id, tensor_of(shape, v));
    return id;
  };
  const std::string& op = c.op;
  if (op == "gather_rows") {
    const int64_t N = c.d("N"), E = c.d("E"), F = c.d("F");
    const int x = param("x", {N, F}, A("x"), "dx");
    const int idx = input("idx", {E}, A("idx"));
    k.y = g.gather_rows(x, idx);
    k.loss = g.mse(k.y, input("target", {E, F}, A("target")));
  } else if (op == "scatter_add") {
    const int64_t E = c.d("E"), n = c.d("n"), F = c.d("F");
    const int src = param("src", {E, F}, A("src"), "dsrc");
    const int idx = input("idx", {E}, A("idx"));
    k.y = g.scatter_add(src, idx, static_cast<int>(n));
    k.loss = g.mse(k.y, input("target", {n, F}, A("target")));
  } else if (op == "index_add_rows") {
    const int64_t N = c.d("N"), E = c.d("E"), F = c.d("F");
    const int base = param("base", {N, F}, A("base"), "dbase");
    const int src = param("src", {E, F}, A("src"), "dsrc");
    const int idx = input("idx", {E}, A("idx"));
    k.y = g.index_add_rows(base, src, idx);
    k.loss = g.mse(k.y, input("target", {N, F}, A("target")));
  } else if (op == "segment_softmax") {
    const int64_t E = c.d("E"), H = c.d("H"), n = c.d("n");
    const int x = param("x", {E, H}, A("x"), "dx");
    const int seg = input("seg", {E}, A("seg"));
    k.y = g.segment_softmax(x, seg, static_cast<int>(n));
    k.loss = g.mse(k.y, input("target", {E, H}, A("target")));
  } else if (op == "segment_max") {
    const int64_t E = c.d("E"), F = c.d("F"), n = c.d("n");
    const int src = param("src", {E, F}, A("src"), "dsrc");
    const int seg = input("seg", {E}, A("seg"));
    k.y = g.segment_max(src, seg, static_cast<int>(n));
    k.loss = g.mse(k.y, input("target", {n, F}, A("target")));
  } else if (op == "masked_fill") {
    const int64_t R = c.d("R"), C = c.d("C");
    const bool row = c.d("rowmask") != 0;
    const int x = param("x", {R, C}, A("x"), "dx");
    const int mask = input("mask", row ? std::vector<int64_t>{R} : std::vector<int64_t>{R, C}, A("mask"));
    k.y = g.masked_fill(x, mask, static_cast<float>(c.dims.at("value")));
    k.loss = g.mse(k.y, input("target", {R, C}, A("target")));
  } else if (op == "where") {
    const int64_t R = c.d("R"), C = c.d("C");
    const bool row = c.d("rowmask") != 0;
    const int a = param("a", {R, C}, A("a"), "da");
    const int b = param("b", {R, C}, A("b"), "db");
    const int mask = input("mask", row ? std::vector<int64_t>{R} : std::vector<int64_t>{R, C}, A("mask"));
    k.y = g.where(mask, a, b);
    k.loss = g.mse(k.y, input("target", {R, C}, A("target")));
  } else if (op == "masked_softmax") {
    const int64_t E = c.d("E"), H = c.d("H"), n = c.d("n");
    const int x = param("x", {E, H}, A("x"), "dx");
    const int seg = input("seg", {E}, A("seg"));
    const int mask = input("mask", {E, H}, A("mask"));
    k.y = g.segment_softmax(g.masked_fill(x, mask, -INFINITY), seg, static_cast<int>(n));
    k.loss = g.mse(k.y, input("target", {E, H}, A("target")));
  } else if (c.hub()) {  // inputs regenerated from the hash, outputs (possibly sampled) from the golden
    const int64_t E = c.d("E"), n = c.d("n"), F = c.d("F"), hub = c.d("hub"), stride = c.d("stride");
    const bool sm = op == "hub_segment_softmax";
    std::vector<float> x(static_cast<size_t>(E * F)), t(static_cast<size_t>((sm ? E : n) * F));
    for (size_t i = 0; i < x.size(); ++i) x[i] = hval(i, 11, sm ? 4.0f : 1.0f);
    for (size_t i = 0; i < t.size(); ++i) t[i] = hval(i, 13);
    const std::vector<float> rows = hub_idx(E, n, hub, 7);
    const int xp = g.param({E, F}, "x");
    k.params.emplace_back(xp, tensor_of({E, F}, x));
    k.grads.push_back({xp, "dx_s", static_cast<int>(stride)});
    const int idx = input("idx", {E}, rows);
    if (op == "hub_scatter_add") k.y = g.scatter_add(xp, idx, static_cast<int>(n));
    else if (sm) k.y = g.segment_softmax(xp, idx, static_cast<int>(n));
    else k.y = g.segment_max(xp, idx, static_cast<int>(n));
    k.loss = g.mse(k.y, input("target", g.node(k.y).shape, t));
    k.y_stride = sm ? static_cast<int>(stride) : 1;
  } else {
    throw std::runtime_error("unknown golden op " + op);
  }
  k.y_ref = c.arrays.at("y");
  return k;
}

// max_i |got_i - ref_i| / max(|ref_i|, 1e-2 * max|ref|, 1e-12): relative error with a floor tied to the tensor's scale, so a
// gradient made of tiny values is judged against its own magnitude. Both inf at the same place counts as equal.
inline double max_rel_err(const float* got, const float* ref, size_t n, size_t stride = 1) {
  double scale = 0.0;
  for (size_t i = 0; i < n; ++i) if (std::isfinite(ref[i])) scale = std::max<double>(scale, std::fabs(ref[i]));
  double worst = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = got[i * stride], b = ref[i];
    if (a == b) continue;
    if (!std::isfinite(a) || !std::isfinite(b)) return INFINITY;
    worst = std::max(worst, std::fabs(a - b) / std::max({std::fabs(b), 1e-2 * scale, 1e-12}));
  }
  return worst;
}

}  // namespace aic::test
