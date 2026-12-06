#pragma once
// Helpers shared by the ViT / CLIP / image-processor tests: locating tests/data, reading the golden tensors written by
// scripts/make_{vit,clip,image_processor}_fixture.py (float32 little-endian blob + a JSON index of {shape, off}), error metrics.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/json.h"

namespace vc {

namespace fs = std::filesystem;

inline int g_fail = 0;
inline void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> inline bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

inline fs::path data_dir() {
  if (const char* e = std::getenv("AIC_TEST_DATA")) return fs::path(e);
  fs::path p = fs::current_path();
  for (int up = 0; up < 6; ++up, p = p.parent_path()) {
    if (fs::exists(p / "tests" / "data" / "clip_tokenizer")) return p / "tests" / "data";
    if (p == p.root_path()) break;
  }
  throw std::runtime_error("tests/data not found (run from the repository root)");
}

inline std::vector<float> read_floats(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  f.seekg(0, std::ios::end);
  const auto n = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<float> v(n / 4);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}

struct Golden {
  std::vector<float> blob;
  std::map<std::string, std::pair<std::vector<int64_t>, size_t>> index;  // name -> (shape, offset in floats)
  bool has(const std::string& n) const { return index.count(n) != 0; }
  aic::Tensor tensor(const std::string& n) const {
    const auto& [shape, off] = index.at(n);
    aic::Tensor t(shape);
    std::memcpy(t.data(), blob.data() + off, t.numel() * sizeof(float));
    return t;
  }
};

inline Golden load_golden(const fs::path& dir, const aic::io::Json& index_obj) {
  Golden g;
  g.blob = read_floats(dir / "expected.bin");
  for (const auto& [name, v] : index_obj.o) {
    std::vector<int64_t> shape;
    for (const aic::io::Json& d : v.get("shape")->a) shape.push_back(static_cast<int64_t>(d.n));
    g.index[name] = {shape, static_cast<size_t>(v.get("off")->n)};
  }
  return g;
}

inline double max_abs_diff(const float* a, const float* b, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
  return m;
}
inline double max_abs_diff(const aic::Tensor& a, const aic::Tensor& b) {
  if (a.shape() != b.shape()) return 1e30;
  return max_abs_diff(a.data(), b.data(), a.numel());
}
inline double max_abs(const aic::Tensor& a) {
  double m = 0;
  for (size_t i = 0; i < a.numel(); ++i) m = std::max(m, std::abs(static_cast<double>(a[i])));
  return m;
}
inline double max_abs_diff(const std::vector<float>& a, const float* b) { return max_abs_diff(a.data(), b, a.size()); }
inline double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, x = 0, y = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) { d += static_cast<double>(a[i]) * b[i]; x += static_cast<double>(a[i]) * a[i]; y += static_cast<double>(b[i]) * b[i]; }
  return x > 0 && y > 0 ? d / std::sqrt(x * y) : 0;
}

inline std::string temp_dir(const std::string& name) {
  const char* t = std::getenv("TMPDIR");
  fs::path p = fs::path(t && *t ? t : "/tmp") / ("aic_test_" + name);
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p.string();
}

// VmHWM (peak resident set) in MB from /proc/self/status, 0 where unavailable.
inline double peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

}  // namespace vc
