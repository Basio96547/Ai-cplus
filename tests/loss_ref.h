#pragma once
// Shared by tests/test_loss.cpp (CPU executor vs PyTorch) and tests/test_loss_gpu.cpp (OpenCL vs CPU executor):
// loads the float64 PyTorch goldens of tests/data/loss (scripts/make_loss_golden.py) and builds, for each golden case,
// the graph that computes it with the engine's builders.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"

namespace aic::test::loss {

struct Tens { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name, op;
  std::map<std::string, double> num;  // numeric / boolean attributes
  std::map<std::string, Tens> t;
};

struct Golden {
  std::vector<float> data;
  std::vector<Case> cases;
  bool has(const Case& c, const std::string& k) const { return c.t.count(k) != 0; }
  Tensor get(const Case& c, const std::string& k) const {
    const auto it = c.t.find(k);
    if (it == c.t.end()) throw std::runtime_error("golden case " + c.name + " has no tensor " + k);
    Tensor t(it->second.shape);
    std::copy(data.begin() + static_cast<std::ptrdiff_t>(it->second.off), data.begin() + static_cast<std::ptrdiff_t>(it->second.off + t.numel()), t.data());
    return t;
  }
  double attr(const Case& c, const std::string& k) const { return c.num.at(k); }
};

inline std::string data_dir() {
  namespace fs = std::filesystem;
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / "loss");
  cands.push_back("tests/data/loss");
  cands.push_back("../tests/data/loss");
  for (const auto& c : cands) if (fs::exists(c / "golden.json") && fs::exists(c / "golden.bin")) return c.string();
  throw std::runtime_error("tests/data/loss not found (run from the repo root, or set AIC_TEST_DATA)");
}

inline Golden load_golden() {
  const std::string dir = data_dir();
  const io::Json j = io::parse_json(io::read_file(dir + "/golden.json"));
  Golden g;
  std::ifstream f(dir + "/golden.bin", std::ios::binary);
  const size_t n = static_cast<size_t>(j.num("floats", 0));
  g.data.resize(n);
  f.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * sizeof(float)));
  if (!f || static_cast<size_t>(f.gcount()) != n * sizeof(float)) throw std::runtime_error("golden.bin is truncated");
  for (const io::Json& cj : j.get("cases")->a) {
    Case c;
    c.name = cj.get("name")->s;
    c.op = cj.get("op")->s;
    for (const auto& m : cj.get("attrs")->o) c.num[m.first] = m.second.type == io::Json::Type::Bool ? (m.second.b ? 1.0 : 0.0) : m.second.n;
    for (const auto& m : cj.get("t")->o) {
      Tens t;
      for (const io::Json& d : m.second.get("shape")->a) t.shape.push_back(static_cast<int64_t>(d.n));
      t.off = static_cast<size_t>(m.second.get("off")->n);
      if (t.shape.empty()) t.shape.assign(1, 1);  // 0-d golden = scalar
      if (t.off + static_cast<size_t>(numel_of(t.shape)) > n) throw std::runtime_error("golden.bin: tensor out of range in " + c.name);
      c.t[m.first] = std::move(t);
    }
    g.cases.push_back(std::move(c));
  }
  return g;
}

// A graph computing one golden case, with the values to bind.
struct Built {
  Graph g;
  int loss = -1;
  std::vector<std::pair<int, Tensor>> params;     // differentiated leaves
  std::vector<std::pair<int, Tensor>> inputs;     // constants (labels, teacher logits, ...)
  std::vector<std::pair<std::string, int>> grads; // golden gradient name -> parameter node
  std::vector<std::pair<std::string, int>> outs;  // golden value name -> node (to keep)
  bool loss_is_golden = true;                     // false: the loss node is only a vehicle for the gradients
};

// Vector-valued outputs (l2_normalize, seq_logprob) are checked through loss = mse(y, t) with t = y - w n / 2, whose
// gradient dy = 2 (y - t) / n = w is exactly the golden's upstream weighting.
inline int weighted_vehicle(Built& b, int y, const Tensor& y_golden, const Tensor& w) {
  const double n = static_cast<double>(y_golden.numel());
  Tensor t(y_golden.shape());
  for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>(static_cast<double>(y_golden[i]) - static_cast<double>(w[i]) * n / 2.0);
  const int ti = b.g.input(y_golden.shape(), "t");
  b.inputs.emplace_back(ti, t);
  b.loss_is_golden = false;
  return b.g.mse(y, ti);
}

inline Built build_case(const Golden& G, const Case& c, bool dpo_packed = false) {
  Built b;
  Graph& g = b.g;
  const auto P = [&](const std::string& k, const char* grad = nullptr) {
    const Tensor v = G.get(c, k);
    const int id = g.param(v.shape(), k);
    b.params.emplace_back(id, v);
    if (grad) b.grads.emplace_back(grad, id);
    return id;
  };
  const auto I = [&](const std::string& k) {
    const Tensor v = G.get(c, k);
    const int id = g.input(v.shape(), k);
    b.inputs.emplace_back(id, v);
    return id;
  };
  if (c.op == "l2_normalize") {
    const int x = P("x", "dx");
    const int y = g.l2_normalize(x, static_cast<float>(G.attr(c, "eps")));
    b.outs.emplace_back("y", y);
    b.loss = weighted_vehicle(b, y, G.get(c, "y"), G.get(c, "w"));
  } else if (c.op == "bce_with_logits") {
    const int lg = P("logits", "dlogits"), tg = P("targets", "dtargets");
    b.loss = g.bce_with_logits(lg, tg, G.attr(c, "has_pw") != 0 ? I("pos_weight") : -1);
  } else if (c.op == "softmax_ce_ls") {
    const int lg = P("logits", "dlogits");
    b.loss = g.softmax_ce_ls(lg, I("labels"), static_cast<float>(G.attr(c, "eps")));
  } else if (c.op == "kl_div_logits") {
    const int s = P("student", "dstudent"), t = I("teacher");
    b.loss = g.kl_div_logits(s, t, static_cast<float>(G.attr(c, "T")), G.attr(c, "has_mask") != 0 ? I("mask") : -1);
  } else if (c.op == "info_nce") {
    const int a = P("a", "da"), bb = P("b", "db");
    b.loss = G.attr(c, "has_bank") != 0 ? g.info_nce_bank(a, bb, I("bank"), static_cast<float>(G.attr(c, "T")))
                                        : g.info_nce(a, bb, static_cast<float>(G.attr(c, "T")), G.attr(c, "symmetric") != 0);
  } else if (c.op == "triplet") {
    const int a = P("a", "da"), p = P("p", "dp"), n = P("n", "dn");
    b.loss = g.triplet_loss(a, p, n, static_cast<float>(G.attr(c, "margin")), G.attr(c, "cosine") != 0);
  } else if (c.op == "huber") {
    const int p = P("pred", "dpred"), t = P("target", "dtarget");
    b.loss = G.attr(c, "smooth") != 0 ? g.smooth_l1(p, t, static_cast<float>(G.attr(c, "param"))) : g.huber_loss(p, t, static_cast<float>(G.attr(c, "param")));
  } else if (c.op == "cosine_embedding") {
    const int x1 = P("x1", "dx1"), x2 = P("x2", "dx2");
    b.loss = g.cosine_embedding_loss(x1, x2, I("y"), static_cast<float>(G.attr(c, "margin")));
  } else if (c.op == "seq_logprob") {
    const int lg = P("logits", "dlogits");
    const int seq = g.seq_logprob(lg, I("labels"), static_cast<int>(G.attr(c, "T")));
    b.outs.emplace_back("seq", seq);
    b.loss = weighted_vehicle(b, seq, G.get(c, "seq"), G.get(c, "w"));
  } else if (c.op == "dpo") {
    const float beta = static_cast<float>(G.attr(c, "beta")), ls = static_cast<float>(G.attr(c, "ls"));
    if (!dpo_packed) {
      const int pc = P("pi_c", "dpi_c"), pr = P("pi_r", "dpi_r");
      b.loss = g.dpo_loss(pc, pr, I("ref_c"), I("ref_r"), beta, ls);
    } else {  // one [2B] vector per kind: chosen rows, then rejected rows
      const auto cat = [&](const char* a, const char* bn) {
        const Tensor x = G.get(c, a), y = G.get(c, bn);
        Tensor r({x.dim(0) * 2});
        std::copy(x.data(), x.data() + x.numel(), r.data());
        std::copy(y.data(), y.data() + y.numel(), r.data() + x.numel());
        return r;
      };
      const Tensor pi = cat("pi_c", "pi_r"), ref = cat("ref_c", "ref_r");
      const int pid = g.param(pi.shape(), "pi");
      b.params.emplace_back(pid, pi);
      const int rid = g.input(ref.shape(), "ref");
      b.inputs.emplace_back(rid, ref);
      b.grads.emplace_back("dpi", pid);  // [2B] = dpi_c ++ dpi_r (the caller concatenates the golden)
      b.loss = g.dpo_loss_packed(pid, rid, beta, ls);
    }
  } else {
    throw std::runtime_error("loss_ref: unknown golden op " + c.op);
  }
  return b;
}

// max_i |got_i - ref_i| / max(|ref_i|, 1e-3 max_j |ref_j|): relative to each entry, except that entries below a thousandth
// of the tensor's largest one are judged against that floor. A reference that is zero up to rounding noise (max < 1e-7:
// the gradient of identical rows, of D = 1 normalisation, ...) cannot be judged relatively; there the error is
// max|got| / 1e-2, i.e. an absolute tolerance of 1e-6 at the 1e-4 limit.
inline double rel_err(const float* got, const float* ref, size_t n, double floor_frac = 1e-3) {
  double mx = 0.0;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  double worst = 0.0;
  if (mx < 1e-7) {
    for (size_t i = 0; i < n; ++i) { const double e = std::fabs(static_cast<double>(got[i])) / 1e-2; if (!(e <= worst)) worst = e; }
    return worst;
  }
  const double floor = floor_frac * mx;
  for (size_t i = 0; i < n; ++i) {
    const double e = std::fabs(static_cast<double>(got[i]) - ref[i]) / std::max(std::fabs(static_cast<double>(ref[i])), floor);
    if (!(e <= worst)) worst = e;  // NaN propagates as a failure
  }
  return worst;
}

}  // namespace aic::test::loss
