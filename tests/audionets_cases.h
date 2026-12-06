#pragma once
// Shared by tests/test_audionets.cpp (CPU executor) and tests/test_audionets_gpu.cpp (OpenCL vs CPU vs torch): loads the
// golden cases written by scripts/make_audionets_fixture.py (random-init torch references in float64: weights, input, eval
// and train-mode outputs, loss, every gradient and the BatchNorm running statistics after one train step) and builds the
// matching nn::AudioNet from the case's configuration.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/json.h"
#include "nn/audionets.h"
#include "runtime/executor.h"
#ifdef AIC_AN_GPU
#include "backends/adreno/adreno_executor.h"
#endif

namespace an {

using aic::Executor;
using aic::Program;
using aic::Tensor;
namespace nn = aic::nn;
using aic::io::Json;

struct Tens { std::vector<int64_t> shape; size_t off = 0; };
struct Case {
  std::string name, arch, loss;
  Json cfg;
  std::map<std::string, Tens> t;
  bool has(const std::string& k) const { return t.count(k) != 0; }
};
struct Golden {
  std::vector<float> blob;
  std::vector<Case> cases;
  Tensor get(const Case& c, const std::string& k) const {
    const auto it = c.t.find(k);
    if (it == c.t.end()) throw std::runtime_error("golden case " + c.name + ": no tensor " + k);
    Tensor t(it->second.shape);
    if (it->second.off + t.numel() > blob.size()) throw std::runtime_error("golden blob too short");
    std::memcpy(t.data(), blob.data() + it->second.off, t.numel() * sizeof(float));
    return t;
  }
};

inline std::string data_dir() {
  std::vector<std::string> cand{"tests/data/audionets"};
  std::string f = __FILE__;
  const size_t slash = f.find_last_of('/');
  if (slash != std::string::npos) cand.push_back(f.substr(0, slash) + "/data/audionets");
  if (const char* e = std::getenv("AIC_AUDIONETS_DATA")) cand.insert(cand.begin(), e);
  for (const auto& d : cand) if (std::ifstream(d + "/index.json")) return d;
  throw std::runtime_error("tests/data/audionets/index.json not found: run the tests from the repository root");
}

inline std::vector<int64_t> shape_of(const Json& j) {
  std::vector<int64_t> s;
  for (const auto& e : j.a) s.push_back(static_cast<int64_t>(std::llround(e.n)));
  return s;
}

inline Golden load_golden() {
  const std::string d = data_dir();
  Golden g;
  const Json idx = aic::io::parse_json(aic::io::read_file(d + "/index.json"));
  const std::string bin = aic::io::read_file(d + "/audionets.bin");
  g.blob.resize(bin.size() / 4);
  std::memcpy(g.blob.data(), bin.data(), g.blob.size() * 4);
  for (const auto& cj : idx.get("cases")->a) {
    Case c;
    c.name = cj.get("name")->s;
    c.arch = cj.get("arch")->s;
    c.loss = cj.get("loss")->s;
    c.cfg = *cj.get("cfg");
    for (const auto& m : cj.get("tensors")->o) {
      Tens t;
      t.shape = shape_of(*m.second.get("shape"));
      t.off = static_cast<size_t>(m.second.get("off")->n);
      c.t[m.first] = t;
    }
    g.cases.push_back(std::move(c));
  }
  return g;
}

inline int geti(const Json& j, const char* k) {
  const Json* v = j.get(k);
  if (!v) throw std::runtime_error(std::string("golden config: missing ") + k);
  return static_cast<int>(std::lround(v->n));
}
inline bool getb(const Json& j, const char* k) {
  const Json* v = j.get(k);
  if (!v) throw std::runtime_error(std::string("golden config: missing ") + k);
  return v->b;
}
inline std::vector<int> geti_list(const Json& j, const char* k) {
  const Json* v = j.get(k);
  if (!v) throw std::runtime_error(std::string("golden config: missing ") + k);
  std::vector<int> r;
  for (const auto& e : v->a) r.push_back(static_cast<int>(std::lround(e.n)));
  return r;
}

inline nn::AudioLoss loss_of(const Case& c) {
  return c.loss == "ce" ? nn::AudioLoss::SoftmaxCE : c.loss == "bce" ? nn::AudioLoss::Bce : nn::AudioLoss::None;
}

inline nn::AudioNet build(const Case& c, bool batch_stats) {
  const Json& j = c.cfg;
  if (c.arch == "matchbox") {
    nn::MatchboxConfig m;
    m.batch = geti(j, "batch"); m.feat_in = geti(j, "feat_in"); m.frames = geti(j, "frames"); m.classes = geti(j, "classes");
    for (const auto& bj : j.get("blocks")->a) {
      nn::MatchboxBlock b;
      b.filters = geti(bj, "filters"); b.repeat = geti(bj, "repeat"); b.kernel = geti(bj, "kernel"); b.stride = geti(bj, "stride");
      b.dilation = geti(bj, "dilation"); b.residual = getb(bj, "residual"); b.separable = getb(bj, "separable");
      m.blocks.push_back(b);
    }
    m.loss = loss_of(c);
    return nn::build_matchboxnet(m, batch_stats);
  }
  if (c.arch == "ecapa") {
    nn::EcapaConfig e;
    e.batch = geti(j, "batch"); e.feat_in = geti(j, "feat_in"); e.frames = geti(j, "frames"); e.classes = geti(j, "classes");
    e.embedding = geti(j, "embedding"); e.res2_scale = geti(j, "res2_scale"); e.se_channels = geti(j, "se_channels");
    e.attention_channels = geti(j, "attention_channels"); e.global_context = getb(j, "global_context"); e.final_bn = getb(j, "final_bn");
    e.cosine_head = getb(j, "cosine_head"); e.cosine_scale = static_cast<float>(j.get("cosine_scale")->n);
    e.channels = geti_list(j, "channels"); e.kernels = geti_list(j, "kernels"); e.dilations = geti_list(j, "dilations");
    e.loss = loss_of(c);
    return nn::build_ecapa(e, batch_stats);
  }
  nn::MelCnnConfig m;
  m.batch = geti(j, "batch"); m.frames = geti(j, "frames"); m.mels = geti(j, "mels"); m.classes = geti(j, "classes"); m.fc_dim = geti(j, "fc_dim");
  m.loss = loss_of(c);
  if (c.arch == "cnn6") {
    m.arch = nn::MelCnnConfig::Arch::Cnn6;
    m.widths = geti_list(j, "widths");
  } else {
    m.arch = nn::MelCnnConfig::Arch::MobileNetV1;
    for (const auto& lj : j.get("layers")->a) m.layers.push_back({static_cast<int>(std::lround(lj.a.at(0).n)), static_cast<int>(std::lround(lj.a.at(1).n))});
  }
  return nn::build_melcnn(m, batch_stats);
}

// Golden weights as the net's parameter map (every parameter and buffer of the torch state dict).
inline nn::AudioWeights golden_weights(const Golden& g, const Case& c, const nn::AudioNet& net) {
  nn::AudioWeights w;
  for (const auto& kv : net.params) w[kv.first] = g.get(c, "w:" + kv.first);
  return w;
}

// Largest |a - ref| over the tensor / max(largest |ref|, floor); 1e9 for a shape mismatch or a non-finite value.
inline double norm_err(const Tensor& a, const Tensor& ref, double floor = 1e-6) {
  if (!a.same_shape(ref)) return 1e9;
  double mx = 0.0, diff = 0.0;
  for (size_t i = 0; i < a.numel(); ++i) {
    if (!std::isfinite(a[i])) return 1e9;
    mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
    diff = std::max(diff, static_cast<double>(std::fabs(a[i] - ref[i])));
  }
  return diff / std::max(mx, floor);
}

// What one forward (and, when the net has a loss, backward) pass produced, by node.
struct Result {
  Tensor logits, embedding, stats;
  double loss = 0;
  std::map<std::string, Tensor> grads;  // by parameter name
  bool has_loss = false;
};

inline Result run_cpu(const Case& c, const Golden& g, bool train, std::unique_ptr<nn::AudioNet>* keep = nullptr) {
  auto net = std::make_unique<nn::AudioNet>(build(c, train));
  const bool backward = train && net->loss >= 0;
  Program p = compile(net->g, net->root(), net->keep(), 16, backward);
  Executor ex(std::move(p));
  const nn::AudioWeights w = golden_weights(g, c, *net);
  for (const auto& [name, id] : net->params) ex.param(id) = w.at(name);
  ex.set_input(net->x, g.get(c, "x"));
  if (net->labels >= 0) ex.set_input(net->labels, g.get(c, "labels"));
  ex.run();
  Result r;
  auto read = [&](int node) {
    Tensor t(ex.program().graph.node(node).shape);
    std::copy(ex.value(node), ex.value(node) + t.numel(), t.data());
    return t;
  };
  if (net->logits >= 0) r.logits = read(net->logits);
  r.embedding = read(net->embedding);
  if (net->stats >= 0) r.stats = read(net->stats);
  r.has_loss = net->loss >= 0;
  if (r.has_loss) r.loss = ex.loss();
  std::map<int, std::string> name_of;
  for (const auto& kv : net->params) name_of[kv.second] = kv.first;
  for (const auto& pg : ex.program().param_grads) r.grads[name_of.at(pg.first)] = read(pg.second);
  if (keep) *keep = std::move(net);
  return r;
}


#ifdef AIC_AN_GPU
// The same pass on the OpenCL device.
inline Result run_gpu(const Case& c, const Golden& g, bool train, aic::cl::Device& dev, std::unique_ptr<nn::AudioNet>* keep = nullptr) {
  auto net = std::make_unique<nn::AudioNet>(build(c, train));
  const bool backward = train && net->loss >= 0;
  aic::AdrenoExecutor gpu(aic::compile(net->g, net->root(), net->keep(), aic::AdrenoExecutor::program_alignment_floats(dev), backward), dev);
  const nn::AudioWeights w = golden_weights(g, c, *net);
  for (const auto& [name, id] : net->params) gpu.set_param(id, w.at(name));
  gpu.set_input(net->x, g.get(c, "x"));
  if (net->labels >= 0) gpu.set_input(net->labels, g.get(c, "labels"));
  gpu.run();
  Result r;
  if (net->logits >= 0) r.logits = gpu.read(net->logits);
  r.embedding = gpu.read(net->embedding);
  if (net->stats >= 0) r.stats = gpu.read(net->stats);
  r.has_loss = net->loss >= 0;
  if (r.has_loss) r.loss = gpu.loss();
  std::map<int, std::string> name_of;
  for (const auto& kv : net->params) name_of[kv.second] = kv.first;
  for (const auto& pg : gpu.program().param_grads) r.grads[name_of.at(pg.first)] = gpu.read(pg.second);
  if (keep) *keep = std::move(net);
  return r;
}
#endif

// The labels / targets input of the golden case (empty tensor for a net without a loss).
inline Tensor golden_labels(const Golden& g, const Case& c) { return c.has("labels") ? g.get(c, "labels") : Tensor(); }

}  // namespace an
