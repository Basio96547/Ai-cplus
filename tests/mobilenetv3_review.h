#pragma once
// Fixtures and comparison helpers of the review tests (tests/test_mobilenetv3_review.cpp on the CPU executor,
// tests/test_mobilenetv3_review_gpu.cpp on OpenCL): the end-to-end set of tests/data/mobilenetv3_review
// (scripts/make_mobilenetv3_review_fixture.py): two small models (timm, torchvision), photos, and the probabilities that the real
// timm / torchvision / Pillow pipelines give for them in float64.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tests/mobilenetv3_fixture.h"

static inline std::string num(double v) { std::ostringstream o; o.precision(3); o << v; return o.str(); }

static constexpr int kClasses = 10;

// ---- fixtures ------------------------------------------------------------------------------------------------------------------
struct Review {
  fs::path dir;
  io::Json expected;
  std::vector<std::string> photos;  // file names, sorted
  explicit Review(const fs::path& d) : dir(d) {
    expected = io::parse_json(io::read_file((d / "expected.json").string()));
    for (const auto& e : fs::directory_iterator(d / "photos")) photos.push_back(e.path().filename().string());
    std::sort(photos.begin(), photos.end());
  }
  std::string photo(const std::string& n) const { return (dir / "photos" / n).string(); }
  std::vector<double> want(const char* key, const std::string& photo_name) const {
    std::vector<double> v;
    const io::Json* set = expected.get(key);
    const io::Json* p = set ? set->get(photo_name) : nullptr;
    if (p) for (const io::Json& x : p->a) v.push_back(x.n);
    return v;
  }
  double margin(const std::string& photo_name, const char* what) const {
    const io::Json* m = expected.get("margins");
    const io::Json* p = m ? m->get(photo_name) : nullptr;
    return p ? p->num(what, -1) : -1;
  }
};

// All class probabilities of one prediction, indexed by class (the labels end in "_<i>" or " <i>").
static std::vector<double> prob_vector(const eng::ImgPrediction& p, int classes = kClasses) {
  std::vector<double> v(static_cast<size_t>(classes), -1.0);
  for (const eng::ClassScore& s : p.top) {
    const size_t pos = s.label.find_last_of("_ ");
    const int idx = pos == std::string::npos ? -1 : std::atoi(s.label.c_str() + pos + 1);
    if (idx >= 0 && idx < classes) v[static_cast<size_t>(idx)] = s.probability;
  }
  return v;
}
// label -> probability (the folders of the fine-tuning tests have their own class names)
static std::map<std::string, double> prob_map(const eng::ImgPrediction& p) {
  std::map<std::string, double> m;
  for (const eng::ClassScore& s : p.top) m[s.label] = s.probability;
  return m;
}
static double map_diff(const std::map<std::string, double>& a, const std::map<std::string, double>& b) {
  if (a.size() != b.size() || a.empty()) return 1e9;
  double d = 0;
  for (const auto& [k, v] : a) { const auto it = b.find(k); d = std::max(d, it == b.end() ? 1e9 : std::fabs(v - it->second)); }
  return d;
}
static double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size() || a.empty()) return 1e9;
  double d = 0;
  for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
  return d;
}

static std::vector<eng::ImgPrediction> predict_with(const eng::ImgExecFactory& device, const std::string& model, const std::vector<std::string>& files, const std::string& head = "", bool fast_jpeg = false, int batch = 1) {
  eng::ImgPredictSpec ps;
  ps.model_dir = model; ps.head = head; ps.images = files; ps.topk = kClasses; ps.batch = batch; ps.fast_jpeg = fast_jpeg;
  return eng::predict_images(device, ps);
}

// every photo of the fixture through the engine vs the reference probabilities; returns the worst difference
static double worst_vs_reference(const eng::ImgExecFactory& device, const Review& rv, const std::string& model, const char* key, const std::vector<std::string>& names, bool fast_jpeg, std::string* worst_name = nullptr) {
  double worst = 0;
  for (const std::string& n : names) {
    const auto r = predict_with(device, model, {rv.photo(n)}, "", fast_jpeg);
    const double d = r.size() == 1 && r[0].error.empty() ? max_diff(prob_vector(r[0]), rv.want(key, n)) : 1e9;
    if (d > worst) { worst = d; if (worst_name) *worst_name = n; }
  }
  return worst;
}

// TSV of the fixture photos: PNG ones are class "png", JPEG ones class "jpg".
static std::string write_review_tsv(const Work& w, const Review& rv, const std::string& name) {
  fs::create_directories(w.dir(name));
  const std::string tsv = w.dir(name) + "/data.tsv";
  std::ofstream t(tsv);
  for (const auto& n : rv.photos) t << fs::absolute(rv.photo(n)).string() << "\t" << (n.rfind("png", 0) == 0 ? "png" : "jpg") << "\n";
  return tsv;
}
