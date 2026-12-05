// aic:cpu-only  (head training on cached embeddings: no OpenCL, linked into the CPU test suite)
#include "engine/esm_head.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "core/tensor.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

constexpr int64_t kMaxDim = 1 << 20;            // features per vector
constexpr int64_t kMaxOutputs = 1 << 16;        // classes
constexpr int64_t kMaxFloats = int64_t(1) << 30;  // N * dim of one set (4 GB of float32)
constexpr size_t kMaxText = size_t(1) << 28;    // bytes of the names / classes blobs
constexpr size_t kMaxTag = 4096;

[[noreturn]] void fail(const std::string& path, const std::string& what) { throw std::runtime_error(path + ": " + what); }

// ---- text <-> float "byte tensors" -----------------------------------------------------------------------------------

Tensor to_bytes(const std::string& s) {
  Tensor t({static_cast<int64_t>(s.size())});
  for (size_t i = 0; i < s.size(); ++i) t[i] = static_cast<float>(static_cast<unsigned char>(s[i]));
  return t;
}

std::string from_bytes(const io::SafetensorsFile& st, const std::string& path, const std::string& name, size_t limit) {
  if (!st.has(name)) return {};
  const io::TensorInfo& ti = st.tensors().at(name);
  if (ti.shape.size() != 1 || ti.shape[0] < 0 || static_cast<uint64_t>(ti.shape[0]) > limit) fail(path, "\"" + name + "\" is not a byte vector of a plausible size");
  const Tensor t = st.load(name);
  std::string s(t.numel(), '\0');
  for (size_t i = 0; i < s.size(); ++i) {
    const float v = t[i];
    if (!(v >= 0.0f && v <= 255.0f) || v != std::floor(v)) fail(path, "\"" + name + "\" holds a value that is not a byte");
    s[i] = static_cast<char>(static_cast<unsigned char>(v));
  }
  return s;
}

std::string join_lines(const std::vector<std::string>& v, const std::string& path, const char* what) {
  std::string s;
  for (const std::string& e : v) {
    if (e.find('\n') != std::string::npos) fail(path, std::string(what) + " must not contain a line break");
    s += e;
    s += '\n';
  }
  return s;
}

std::vector<std::string> split_lines(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find('\n', i);
    if (j == std::string::npos) j = s.size();
    out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

bool finite_all(const float* p, size_t n) {
  for (size_t i = 0; i < n; ++i) if (!std::isfinite(p[i])) return false;
  return true;
}

// Writes next to the destination and renames: a crash or a full disk never leaves a truncated file under the final name.
void write_atomic(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors) {
  const std::string tmp = path + ".tmp";
  try {
    io::write_safetensors(tmp, tensors);
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) fail(path, "cannot move the finished file into place: " + ec.message());
  } catch (...) {
    std::error_code ec;
    fs::remove(tmp, ec);
    throw;
  }
}

Tensor scalar(float v) { return Tensor({1}, v); }

// ---- randomness ---------------------------------------------------------------------------------------------------------

struct SplitMix {
  uint64_t s;
  explicit SplitMix(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  size_t below(size_t n) { return static_cast<size_t>(next() % n); }
};

template <class T> void shuffle(std::vector<T>& v, SplitMix& r) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[r.below(i)]);
}

std::vector<double> ranks(const std::vector<double>& v) {
  std::vector<size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), size_t(0));
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
  std::vector<double> r(v.size());
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j + 1 < idx.size() && v[idx[j + 1]] == v[idx[i]]) ++j;
    const double avg = 0.5 * static_cast<double>(i + j) + 1.0;
    for (size_t k = i; k <= j; ++k) r[idx[k]] = avg;
    i = j + 1;
  }
  return r;
}

}  // namespace

// ---- metrics --------------------------------------------------------------------------------------------------------------

double accuracy_of(const std::vector<int>& predicted, const std::vector<int>& truth) {
  if (predicted.size() != truth.size()) throw std::invalid_argument("accuracy_of: size mismatch");
  if (truth.empty()) return std::numeric_limits<double>::quiet_NaN();
  size_t hit = 0;
  for (size_t i = 0; i < truth.size(); ++i) hit += predicted[i] == truth[i];
  return static_cast<double>(hit) / static_cast<double>(truth.size());
}

double pearson_of(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::invalid_argument("pearson_of: size mismatch");
  const size_t n = a.size();
  if (n < 2) return std::numeric_limits<double>::quiet_NaN();
  double ma = 0, mb = 0;
  for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
  ma /= static_cast<double>(n);
  mb /= static_cast<double>(n);
  double sab = 0, saa = 0, sbb = 0;
  for (size_t i = 0; i < n; ++i) {
    sab += (a[i] - ma) * (b[i] - mb);
    saa += (a[i] - ma) * (a[i] - ma);
    sbb += (b[i] - mb) * (b[i] - mb);
  }
  if (!(saa > 0) || !(sbb > 0)) return std::numeric_limits<double>::quiet_NaN();
  return sab / std::sqrt(saa * sbb);
}

double spearman_of(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) throw std::invalid_argument("spearman_of: size mismatch");
  return pearson_of(ranks(a), ranks(b));
}

// ---- embedding sets -------------------------------------------------------------------------------------------------------

void save_embedding_set(const std::string& path, const EsmEmbeddingSet& s) {
  if (s.n < 0 || s.dim < 1 || s.dim > kMaxDim || s.n > kMaxFloats / s.dim) fail(path, "implausible embedding set size");
  if (s.x.size() != static_cast<size_t>(s.n * s.dim)) fail(path, "x does not have n * dim values");
  if (!s.y.empty() && s.y.size() != static_cast<size_t>(s.n)) fail(path, "y does not have n values");
  if (!s.names.empty() && s.names.size() != static_cast<size_t>(s.n)) fail(path, "names does not have n entries");
  if (s.tag.size() > kMaxTag) fail(path, "tag is too long");
  if (!finite_all(s.x.data(), s.x.size()) || !finite_all(s.y.data(), s.y.size())) fail(path, "embeddings or labels hold a non-finite value");
  std::vector<std::pair<std::string, Tensor>> t;
  t.emplace_back("version", scalar(1.0f));
  t.emplace_back("embeddings", Tensor({s.n, s.dim}, s.x));
  if (!s.y.empty()) t.emplace_back("labels", Tensor({s.n}, s.y));
  if (!s.tag.empty()) t.emplace_back("tag", to_bytes(s.tag));
  if (!s.classes.empty()) t.emplace_back("classes", to_bytes(join_lines(s.classes, path, "class names")));
  if (!s.names.empty()) t.emplace_back("names", to_bytes(join_lines(s.names, path, "sequence names")));
  write_atomic(path, t);
}

EsmEmbeddingSet load_embedding_set(const std::string& path) {
  io::SafetensorsFile st(path);
  if (!st.has("embeddings")) fail(path, "not an embedding file (no \"embeddings\" tensor)");
  if (st.has("version")) {
    const Tensor v = st.load("version");
    if (v.numel() != 1 || v[0] != 1.0f) fail(path, "unsupported embedding file version");
  }
  const io::TensorInfo& ei = st.tensors().at("embeddings");
  if (ei.shape.size() != 2 || ei.shape[0] < 0 || ei.shape[1] < 1 || ei.shape[1] > kMaxDim || ei.shape[0] > kMaxFloats / ei.shape[1]) fail(path, "\"embeddings\" must be [n, dim] with a plausible size");
  EsmEmbeddingSet s;
  s.n = ei.shape[0];
  s.dim = ei.shape[1];
  Tensor x = st.load("embeddings");
  if (!finite_all(x.data(), x.numel())) fail(path, "\"embeddings\" holds a non-finite value");
  s.x.assign(x.data(), x.data() + x.numel());
  if (st.has("labels")) {
    const io::TensorInfo& li = st.tensors().at("labels");
    if (li.shape.size() != 1 || li.shape[0] != s.n) fail(path, "\"labels\" must have one value per embedding");
    const Tensor y = st.load("labels");
    if (!finite_all(y.data(), y.numel())) fail(path, "\"labels\" holds a non-finite value");
    s.y.assign(y.data(), y.data() + y.numel());
  }
  s.tag = from_bytes(st, path, "tag", kMaxTag);
  s.classes = split_lines(from_bytes(st, path, "classes", kMaxText));
  s.names = split_lines(from_bytes(st, path, "names", kMaxText));
  if (!s.names.empty() && s.names.size() != static_cast<size_t>(s.n)) fail(path, "\"names\" has " + std::to_string(s.names.size()) + " entries for " + std::to_string(s.n) + " embeddings");
  if (!s.classes.empty() && s.classes.size() > static_cast<size_t>(kMaxOutputs)) fail(path, "too many class names");
  return s;
}

// ---- heads ----------------------------------------------------------------------------------------------------------------

void esm_head_scores(const EsmHead& h, const float* x, float* out) {
  for (int64_t c = 0; c < h.outputs; ++c) {
    const float* w = h.w.data() + static_cast<size_t>(c * h.dim);
    double s = h.b[static_cast<size_t>(c)];
    for (int64_t d = 0; d < h.dim; ++d) s += static_cast<double>(w[d]) * x[d];
    out[c] = static_cast<float>(s);
  }
}

int esm_head_class(const EsmHead& h, const float* x) {
  if (h.task != HeadTask::Classify) return 0;
  std::vector<float> s(static_cast<size_t>(h.outputs));
  esm_head_scores(h, x, s.data());
  return static_cast<int>(std::max_element(s.begin(), s.end()) - s.begin());
}

std::vector<float> esm_head_predict(const EsmHead& h, const EsmEmbeddingSet& set) {
  if (set.dim != h.dim) throw std::runtime_error("head expects " + std::to_string(h.dim) + "-dimensional embeddings, the set has " + std::to_string(set.dim));
  std::vector<float> out(static_cast<size_t>(set.n * h.outputs));
  for (int64_t i = 0; i < set.n; ++i) esm_head_scores(h, set.x.data() + static_cast<size_t>(i * set.dim), out.data() + static_cast<size_t>(i * h.outputs));
  return out;
}

void save_esm_head(const std::string& path, const EsmHead& h) {
  if (h.dim < 1 || h.dim > kMaxDim || h.outputs < 1 || h.outputs > kMaxOutputs) fail(path, "implausible head size");
  if (h.w.size() != static_cast<size_t>(h.outputs * h.dim) || h.b.size() != static_cast<size_t>(h.outputs)) fail(path, "head tensors do not match dim / outputs");
  if (h.task == HeadTask::Classify && h.outputs < 2) fail(path, "a classifier needs at least two classes");
  if (h.task == HeadTask::Regress && h.outputs != 1) fail(path, "a regressor has one output");
  if (!h.classes.empty() && h.classes.size() != static_cast<size_t>(h.outputs)) fail(path, "class names do not match the number of outputs");
  if (!finite_all(h.w.data(), h.w.size()) || !finite_all(h.b.data(), h.b.size())) fail(path, "head holds a non-finite value");
  if (h.tag.size() > kMaxTag) fail(path, "tag is too long");
  std::vector<std::pair<std::string, Tensor>> t;
  t.emplace_back("version", scalar(1.0f));
  t.emplace_back("task", scalar(h.task == HeadTask::Classify ? 0.0f : 1.0f));
  t.emplace_back("weight", Tensor({h.outputs, h.dim}, h.w));
  t.emplace_back("bias", Tensor({h.outputs}, h.b));
  if (!h.tag.empty()) t.emplace_back("tag", to_bytes(h.tag));
  if (!h.classes.empty()) t.emplace_back("classes", to_bytes(join_lines(h.classes, path, "class names")));
  write_atomic(path, t);
}

EsmHead load_esm_head(const std::string& path) {
  io::SafetensorsFile st(path);
  if (!st.has("weight") || !st.has("bias") || !st.has("task")) fail(path, "not a head file (needs weight, bias and task)");
  if (st.has("version")) {
    const Tensor v = st.load("version");
    if (v.numel() != 1 || v[0] != 1.0f) fail(path, "unsupported head file version");
  }
  const io::TensorInfo& wi = st.tensors().at("weight");
  const io::TensorInfo& bi = st.tensors().at("bias");
  const io::TensorInfo& ti = st.tensors().at("task");
  if (wi.shape.size() != 2 || wi.shape[0] < 1 || wi.shape[0] > kMaxOutputs || wi.shape[1] < 1 || wi.shape[1] > kMaxDim || wi.shape[0] > kMaxFloats / wi.shape[1]) fail(path, "\"weight\" must be [outputs, dim] with a plausible size");
  if (bi.shape.size() != 1 || bi.shape[0] != wi.shape[0]) fail(path, "\"bias\" must have one value per output");
  if (ti.shape.size() != 1 || ti.shape[0] != 1) fail(path, "\"task\" must hold one value");
  EsmHead h;
  const Tensor task = st.load("task");
  if (task[0] != 0.0f && task[0] != 1.0f) fail(path, "unknown head task");
  h.task = task[0] == 0.0f ? HeadTask::Classify : HeadTask::Regress;
  h.outputs = wi.shape[0];
  h.dim = wi.shape[1];
  if (h.task == HeadTask::Classify && h.outputs < 2) fail(path, "a classifier needs at least two classes");
  if (h.task == HeadTask::Regress && h.outputs != 1) fail(path, "a regressor has one output");
  const Tensor w = st.load("weight"), b = st.load("bias");
  if (!finite_all(w.data(), w.numel()) || !finite_all(b.data(), b.numel())) fail(path, "the head holds a non-finite value");
  h.w.assign(w.data(), w.data() + w.numel());
  h.b.assign(b.data(), b.data() + b.numel());
  h.tag = from_bytes(st, path, "tag", kMaxTag);
  h.classes = split_lines(from_bytes(st, path, "classes", kMaxText));
  if (!h.classes.empty() && h.classes.size() != static_cast<size_t>(h.outputs)) fail(path, "the number of class names does not match the number of outputs");
  return h;
}

// ---- training -------------------------------------------------------------------------------------------------------------

namespace {

struct Eval { double metric = 0, loss = 0; };

// Scores of `rows` of the standardised features under (W, b): class logits or values.
struct Trainer {
  HeadTask task;
  int64_t D, C;
  const std::vector<float>& xs;  // standardised features [n, D]
  const std::vector<float>& ys;  // class index / standardised target
  std::vector<float> W, b;

  void scores(size_t row, float* out) const {
    const float* x = xs.data() + row * static_cast<size_t>(D);
    for (int64_t c = 0; c < C; ++c) {
      const float* w = W.data() + static_cast<size_t>(c * D);
      double s = b[static_cast<size_t>(c)];
      for (int64_t d = 0; d < D; ++d) s += static_cast<double>(w[d]) * x[d];
      out[c] = static_cast<float>(s);
    }
  }

  Eval evaluate(const std::vector<size_t>& rows) const {
    Eval e;
    if (rows.empty()) { e.metric = e.loss = std::numeric_limits<double>::quiet_NaN(); return e; }
    std::vector<float> s(static_cast<size_t>(C));
    if (task == HeadTask::Classify) {
      size_t hit = 0;
      double loss = 0;
      for (size_t r : rows) {
        scores(r, s.data());
        const int y = static_cast<int>(ys[r]);
        const int arg = static_cast<int>(std::max_element(s.begin(), s.end()) - s.begin());
        hit += arg == y;
        const double mx = *std::max_element(s.begin(), s.end());
        double z = 0;
        for (float v : s) z += std::exp(static_cast<double>(v) - mx);
        loss += std::log(z) + mx - s[static_cast<size_t>(y)];
      }
      e.metric = static_cast<double>(hit) / static_cast<double>(rows.size());
      e.loss = loss / static_cast<double>(rows.size());
    } else {
      std::vector<double> p, t;
      double loss = 0;
      for (size_t r : rows) {
        scores(r, s.data());
        p.push_back(s[0]);
        t.push_back(ys[r]);
        loss += (static_cast<double>(s[0]) - ys[r]) * (static_cast<double>(s[0]) - ys[r]);
      }
      e.metric = spearman_of(p, t);
      e.loss = loss / static_cast<double>(rows.size());
    }
    return e;
  }
};

}  // namespace

HeadReport train_esm_head(const EsmEmbeddingSet& set, const HeadOptions& o, EsmHead& head) {
  const std::string what = "esm head";
  if (set.n < 2) fail(what, "need at least two labelled embeddings");
  if (set.dim < 1 || set.dim > kMaxDim || set.n > kMaxFloats / set.dim) fail(what, "implausible embedding set size");
  if (set.x.size() != static_cast<size_t>(set.n * set.dim)) fail(what, "x does not have n * dim values");
  if (set.y.size() != static_cast<size_t>(set.n)) fail(what, "the embeddings have no labels");
  if (!finite_all(set.x.data(), set.x.size()) || !finite_all(set.y.data(), set.y.size())) fail(what, "embeddings or labels hold a non-finite value");
  if (o.epochs < 1 || o.epochs > 1000000) fail(what, "epochs must be in [1, 1000000]");
  if (!(o.lr > 0) || !std::isfinite(o.lr) || o.lr > 100) fail(what, "lr must be a positive number");
  if (!(o.weight_decay >= 0) || !std::isfinite(o.weight_decay) || o.weight_decay > 10) fail(what, "weight_decay must be in [0, 10]");
  if (o.batch < 1) fail(what, "batch must be at least 1");
  if (!(o.val_fraction >= 0 && o.val_fraction <= 0.9)) fail(what, "val_fraction must be in [0, 0.9]");
  if (o.patience < 0) fail(what, "patience must not be negative");
  const size_t N = static_cast<size_t>(set.n);
  const int64_t D = set.dim;

  // ---- labels and classes
  int64_t C = 1;
  std::vector<std::string> classes;
  if (o.task == HeadTask::Classify) {
    int64_t top = -1;
    for (float v : set.y) {
      if (v != std::floor(v) || v < 0 || v >= static_cast<float>(kMaxOutputs)) fail(what, "classification labels must be class indices (whole numbers >= 0)");
      top = std::max<int64_t>(top, static_cast<int64_t>(v));
    }
    C = set.classes.empty() ? top + 1 : static_cast<int64_t>(set.classes.size());
    if (top >= C) fail(what, "a label is outside the " + std::to_string(C) + " class names");
    if (C < 2) fail(what, "a classifier needs at least two classes");
    std::vector<size_t> count(static_cast<size_t>(C), 0);
    for (float v : set.y) ++count[static_cast<size_t>(v)];
    for (int64_t c = 0; c < C; ++c)
      if (count[static_cast<size_t>(c)] == 0) fail(what, "class " + (set.classes.empty() ? std::to_string(c) : set.classes[static_cast<size_t>(c)]) + " has no example");
    classes = set.classes;
    if (classes.empty()) for (int64_t c = 0; c < C; ++c) classes.push_back(std::to_string(c));
  }

  // ---- split (deterministic; stratified for classification, every class keeps at least one training example)
  SplitMix rng(o.seed);
  std::vector<size_t> train, val;
  {
    std::vector<std::vector<size_t>> groups;
    if (o.task == HeadTask::Classify) {
      groups.assign(static_cast<size_t>(C), {});
      for (size_t i = 0; i < N; ++i) groups[static_cast<size_t>(set.y[i])].push_back(i);
    } else {
      groups.emplace_back(N);
      std::iota(groups[0].begin(), groups[0].end(), size_t(0));
    }
    for (auto& g : groups) {
      shuffle(g, rng);
      size_t nv = o.val_fraction > 0 ? static_cast<size_t>(std::lround(o.val_fraction * static_cast<double>(g.size()))) : 0;
      if (o.val_fraction > 0 && nv == 0 && g.size() >= 2) nv = 1;
      if (g.size() <= nv) nv = g.size() > 1 ? g.size() - 1 : 0;
      val.insert(val.end(), g.begin(), g.begin() + static_cast<std::ptrdiff_t>(nv));
      train.insert(train.end(), g.begin() + static_cast<std::ptrdiff_t>(nv), g.end());
    }
    std::sort(val.begin(), val.end());
    std::sort(train.begin(), train.end());
  }
  if (train.size() < 2) fail(what, "fewer than two training examples after the validation split");

  // ---- standardisation statistics from the training rows only
  std::vector<double> mean(static_cast<size_t>(D), 0.0), sd(static_cast<size_t>(D), 1.0);
  if (o.standardize) {
    for (size_t r : train) for (int64_t d = 0; d < D; ++d) mean[static_cast<size_t>(d)] += set.x[r * static_cast<size_t>(D) + static_cast<size_t>(d)];
    for (double& m : mean) m /= static_cast<double>(train.size());
    std::vector<double> var(static_cast<size_t>(D), 0.0);
    for (size_t r : train)
      for (int64_t d = 0; d < D; ++d) {
        const double z = set.x[r * static_cast<size_t>(D) + static_cast<size_t>(d)] - mean[static_cast<size_t>(d)];
        var[static_cast<size_t>(d)] += z * z;
      }
    for (int64_t d = 0; d < D; ++d) {
      const double s = std::sqrt(var[static_cast<size_t>(d)] / static_cast<double>(train.size()));
      sd[static_cast<size_t>(d)] = s < 1e-8 ? 1.0 : s;  // a constant feature becomes 0 and carries no information
    }
  }
  double ym = 0, ysd = 1;
  if (o.task == HeadTask::Regress && o.standardize) {
    for (size_t r : train) ym += set.y[r];
    ym /= static_cast<double>(train.size());
    double var = 0;
    for (size_t r : train) var += (set.y[r] - ym) * (set.y[r] - ym);
    ysd = std::sqrt(var / static_cast<double>(train.size()));
    if (ysd < 1e-12) ysd = 1.0;
  }
  std::vector<float> xs(set.x.size()), ys(N);
  for (size_t r = 0; r < N; ++r) {
    for (int64_t d = 0; d < D; ++d) xs[r * static_cast<size_t>(D) + static_cast<size_t>(d)] = static_cast<float>((set.x[r * static_cast<size_t>(D) + static_cast<size_t>(d)] - mean[static_cast<size_t>(d)]) / sd[static_cast<size_t>(d)]);
    ys[r] = o.task == HeadTask::Classify ? set.y[r] : static_cast<float>((set.y[r] - ym) / ysd);
  }

  // ---- AdamW on the standardised problem
  Trainer tr{o.task, D, C, xs, ys, std::vector<float>(static_cast<size_t>(C * D), 0.0f), std::vector<float>(static_cast<size_t>(C), 0.0f)};
  std::vector<float> mW(tr.W.size(), 0.0f), vW(tr.W.size(), 0.0f), mb(tr.b.size(), 0.0f), vb(tr.b.size(), 0.0f);
  const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  long step = 0;
  std::vector<float> bestW = tr.W, bestb = tr.b;
  double best_metric = -2, best_loss = std::numeric_limits<double>::infinity();
  int best_epoch = 0, since_best = 0, epochs_run = 0;
  const bool have_val = !val.empty();
  std::vector<size_t> order = train;
  std::vector<float> gW(tr.W.size()), gb(tr.b.size()), s(static_cast<size_t>(C));
  for (int epoch = 1; epoch <= o.epochs; ++epoch) {
    shuffle(order, rng);
    for (size_t at = 0; at < order.size(); at += static_cast<size_t>(o.batch)) {
      const size_t end = std::min(order.size(), at + static_cast<size_t>(o.batch));
      std::fill(gW.begin(), gW.end(), 0.0f);
      std::fill(gb.begin(), gb.end(), 0.0f);
      for (size_t k = at; k < end; ++k) {
        const size_t r = order[k];
        tr.scores(r, s.data());
        if (o.task == HeadTask::Classify) {
          const float mx = *std::max_element(s.begin(), s.end());
          double z = 0;
          for (float v : s) z += std::exp(static_cast<double>(v - mx));
          for (int64_t c = 0; c < C; ++c) s[static_cast<size_t>(c)] = static_cast<float>(std::exp(static_cast<double>(s[static_cast<size_t>(c)] - mx)) / z) - (c == static_cast<int64_t>(ys[r]) ? 1.0f : 0.0f);
        } else {
          s[0] = 2.0f * (s[0] - ys[r]);
        }
        const float* x = xs.data() + r * static_cast<size_t>(D);
        for (int64_t c = 0; c < C; ++c) {
          float* g = gW.data() + static_cast<size_t>(c * D);
          const float gc = s[static_cast<size_t>(c)];
          for (int64_t d = 0; d < D; ++d) g[d] += gc * x[d];
          gb[static_cast<size_t>(c)] += gc;
        }
      }
      const float inv = 1.0f / static_cast<float>(end - at);
      ++step;
      const double c1 = 1.0 - std::pow(b1, static_cast<double>(step)), c2 = 1.0 - std::pow(b2, static_cast<double>(step));
      auto adam = [&](std::vector<float>& p, std::vector<float>& m, std::vector<float>& v, const std::vector<float>& g, double decay) {
        for (size_t i = 0; i < p.size(); ++i) {
          const double gi = static_cast<double>(g[i]) * inv;
          m[i] = static_cast<float>(b1 * m[i] + (1 - b1) * gi);
          v[i] = static_cast<float>(b2 * v[i] + (1 - b2) * gi * gi);
          const double upd = (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
          p[i] = static_cast<float>(p[i] - o.lr * (upd + decay * p[i]));
        }
      };
      adam(tr.W, mW, vW, gW, o.weight_decay);
      adam(tr.b, mb, vb, gb, 0.0);
    }
    epochs_run = epoch;
    if (!have_val) { best_epoch = epoch; continue; }
    const Eval e = tr.evaluate(val);
    const double metric = std::isnan(e.metric) ? -2.0 : e.metric;
    if (metric > best_metric + 1e-12 || (std::fabs(metric - best_metric) <= 1e-12 && e.loss < best_loss)) {
      best_metric = metric;
      best_loss = e.loss;
      best_epoch = epoch;
      since_best = 0;
      bestW = tr.W;
      bestb = tr.b;
    } else if (o.patience > 0 && ++since_best >= o.patience) {
      break;
    }
  }
  if (have_val) { tr.W = bestW; tr.b = bestb; }

  // ---- fold the standardisation into the head: it then applies to raw embeddings
  EsmHead h;
  h.task = o.task;
  h.dim = D;
  h.outputs = C;
  h.classes = classes;
  h.tag = set.tag;
  h.w.assign(static_cast<size_t>(C * D), 0.0f);
  h.b.assign(static_cast<size_t>(C), 0.0f);
  const double out_scale = o.task == HeadTask::Regress ? ysd : 1.0;
  for (int64_t c = 0; c < C; ++c) {
    double shift = tr.b[static_cast<size_t>(c)];
    for (int64_t d = 0; d < D; ++d) {
      const double w = tr.W[static_cast<size_t>(c * D + d)];
      h.w[static_cast<size_t>(c * D + d)] = static_cast<float>(out_scale * w / sd[static_cast<size_t>(d)]);
      shift -= w * mean[static_cast<size_t>(d)] / sd[static_cast<size_t>(d)];
    }
    h.b[static_cast<size_t>(c)] = static_cast<float>(out_scale * shift + (o.task == HeadTask::Regress ? ym : 0.0));
  }
  if (!finite_all(h.w.data(), h.w.size()) || !finite_all(h.b.data(), h.b.size())) fail(what, "training diverged (non-finite weights): lower --lr");

  // ---- report, measured with the folded head on the raw embeddings (what a user of the saved file gets)
  auto measure = [&](const std::vector<size_t>& rows, double& metric, double& loss) {
    if (rows.empty()) { metric = loss = std::numeric_limits<double>::quiet_NaN(); return; }
    std::vector<float> sc(static_cast<size_t>(C));
    if (o.task == HeadTask::Classify) {
      std::vector<int> pred, truth;
      double l = 0;
      for (size_t r : rows) {
        esm_head_scores(h, set.x.data() + r * static_cast<size_t>(D), sc.data());
        pred.push_back(static_cast<int>(std::max_element(sc.begin(), sc.end()) - sc.begin()));
        truth.push_back(static_cast<int>(set.y[r]));
        const double mx = *std::max_element(sc.begin(), sc.end());
        double z = 0;
        for (float v : sc) z += std::exp(static_cast<double>(v) - mx);
        l += std::log(z) + mx - sc[static_cast<size_t>(truth.back())];
      }
      metric = accuracy_of(pred, truth);
      loss = l / static_cast<double>(rows.size());
    } else {
      std::vector<double> pred, truth;
      double l = 0;
      for (size_t r : rows) {
        esm_head_scores(h, set.x.data() + r * static_cast<size_t>(D), sc.data());
        pred.push_back(sc[0]);
        truth.push_back(set.y[r]);
        l += (pred.back() - truth.back()) * (pred.back() - truth.back());
      }
      metric = spearman_of(pred, truth);
      loss = l / static_cast<double>(rows.size());
    }
  };
  HeadReport rep;
  rep.metric = o.task == HeadTask::Classify ? "accuracy" : "spearman";
  rep.epochs_run = epochs_run;
  rep.best_epoch = best_epoch;
  rep.train_n = static_cast<int64_t>(train.size());
  rep.val_n = static_cast<int64_t>(val.size());
  measure(train, rep.train_metric, rep.train_loss);
  measure(val, rep.val_metric, rep.val_loss);
  head = std::move(h);
  return rep;
}

}  // namespace aic::engine
