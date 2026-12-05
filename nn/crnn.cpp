#include "nn/crnn.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aic::nn {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("crnn: " + m); }

// splitmix64 for the initial values (identical on every platform).
struct Init {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uniform(float bound) { return (static_cast<float>(static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f) * bound; }
};

uint64_t hash_name(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  return h;
}

RnnConfig rnn_config(const CrnnConfig& c) {
  RnnConfig r;
  r.kind = c.rnn;
  r.input_size = c.feature_dim();
  r.hidden_size = c.hidden;
  r.num_layers = c.rnn_layers;
  r.bidirectional = c.bidirectional;
  r.batch = c.batch;
  r.seq = std::max(1, c.seq_len());
  r.fused = c.fused_rnn;
  r.prefix = "rnn.";
  return r;
}

}  // namespace

int CrnnConfig::seq_len() const {
  int w = img_w;
  for (const auto& b : blocks) w /= std::max(1, b.pool_w);
  return w;
}

int CrnnConfig::feature_dim() const { return blocks.empty() ? in_ch * img_h : blocks.back().out; }

void CrnnConfig::validate() const {
  if (in_ch < 1 || in_ch > 16) fail("in_ch must be in [1, 16]");
  if (batch < 1 || batch > 4096) fail("batch must be in [1, 4096]");
  if (img_h < 4 || img_h > 512 || img_w < 4 || img_w > 8192) fail("image size must be in [4, 512] x [4, 8192]");
  if (blocks.empty() || blocks.size() > 16) fail("1..16 convolution blocks required");
  int h = img_h, w = img_w;
  for (const auto& b : blocks) {
    if (b.out < 1 || b.out > 4096) fail("block channels must be in [1, 4096]");
    if (b.pool_h < 1 || b.pool_w < 1 || b.pool_h > 16 || b.pool_w > 16) fail("pool sizes must be in [1, 16]");
    h /= b.pool_h;
    w /= b.pool_w;
    if (h < 1 || w < 1) fail("the pooling stack shrinks the " + std::to_string(img_h) + " x " + std::to_string(img_w) + " image to nothing");
  }
  if (hidden < 1 || hidden > 4096 || rnn_layers < 1 || rnn_layers > 8) fail("hidden must be in [1, 4096] and rnn_layers in [1, 8]");
  if (num_classes < 2 || num_classes > 70000) fail("num_classes (symbols + blank) must be in [2, 70000]");
}

CrnnConfig crnn_standard(int num_classes, int batch, int img_w) {
  CrnnConfig c;
  c.in_ch = 1; c.img_h = 32; c.img_w = img_w; c.batch = batch; c.num_classes = num_classes;
  c.blocks = {{64, 2, 2, false}, {128, 2, 2, false}, {256, 1, 1, true}, {256, 2, 1, true}, {512, 1, 1, true}, {512, 2, 1, true}};
  c.hidden = 256; c.rnn_layers = 2; c.bidirectional = true;
  return c;
}

CrnnConfig crnn_small(int num_classes, int batch, int img_w) {
  CrnnConfig c;
  c.in_ch = 1; c.img_h = 16; c.img_w = img_w; c.batch = batch; c.num_classes = num_classes;
  c.blocks = {{16, 2, 2, true}, {32, 2, 2, true}, {64, 2, 1, true}};
  c.hidden = 48; c.rnn_layers = 2; c.bidirectional = true;
  return c;
}

std::vector<CrnnParamSpec> crnn_param_specs(const CrnnConfig& cfg) {
  cfg.validate();
  std::vector<CrnnParamSpec> s;
  int in = cfg.in_ch;
  for (size_t i = 0; i < cfg.blocks.size(); ++i) {
    const CrnnBlock& b = cfg.blocks[i];
    const std::string id = std::to_string(i);
    s.push_back({"conv" + id + ".weight", {b.out, in, 3, 3}, true, CrnnParamKind::ConvWeight});
    if (!b.bn) {
      s.push_back({"conv" + id + ".bias", {b.out}, true, CrnnParamKind::ConvBias});
    } else {
      s.push_back({"bn" + id + ".weight", {b.out}, true, CrnnParamKind::BnGamma});
      s.push_back({"bn" + id + ".bias", {b.out}, true, CrnnParamKind::BnBeta});
      s.push_back({"bn" + id + ".running_mean", {b.out}, false, CrnnParamKind::BnMean});
      s.push_back({"bn" + id + ".running_var", {b.out}, false, CrnnParamKind::BnVar});
    }
    in = b.out;
  }
  for (const auto& p : rnn_param_specs(rnn_config(cfg))) s.push_back({p.first, p.second, true, CrnnParamKind::Rnn});
  s.push_back({"fc.weight", {cfg.num_classes, cfg.rnn_out_dim()}, true, CrnnParamKind::FcWeight});
  s.push_back({"fc.bias", {cfg.num_classes}, true, CrnnParamKind::FcBias});
  return s;
}

int64_t crnn_param_count(const CrnnConfig& cfg) {
  int64_t n = 0;
  for (const auto& p : crnn_param_specs(cfg)) if (p.trainable) n += numel_of(p.shape);
  return n;
}

Tensor crnn_init_param(const CrnnConfig& cfg, const CrnnParamSpec& sp, uint64_t seed) {
  Tensor t(sp.shape);
  float* d = t.data();
  const size_t n = static_cast<size_t>(t.numel());
  Init rng{seed * 0x2545F4914F6CDD1Dull + hash_name(sp.name)};
  switch (sp.kind) {
    case CrnnParamKind::ConvWeight: {
      const float fan_in = static_cast<float>(sp.shape[1] * sp.shape[2] * sp.shape[3]);
      const float bound = std::sqrt(6.0f / fan_in);
      for (size_t i = 0; i < n; ++i) d[i] = rng.uniform(bound);
      break;
    }
    case CrnnParamKind::ConvBias:
    case CrnnParamKind::BnBeta:
    case CrnnParamKind::BnMean: std::fill(d, d + n, 0.0f); break;
    case CrnnParamKind::BnGamma:
    case CrnnParamKind::BnVar: std::fill(d, d + n, 1.0f); break;
    case CrnnParamKind::Rnn: return rnn_init_param(sp.shape, cfg.hidden, seed * 7919 + hash_name(sp.name));
    case CrnnParamKind::FcWeight:
    case CrnnParamKind::FcBias: {
      const float bound = 1.0f / std::sqrt(static_cast<float>(cfg.rnn_out_dim()));
      for (size_t i = 0; i < n; ++i) d[i] = rng.uniform(bound);
      break;
    }
  }
  return t;
}

int CrnnNet::param(const std::string& name) const {
  for (const auto& p : params) if (p.first == name) return p.second;
  fail("no parameter named " + name);
}

CrnnNet build_crnn(Graph& g, const CrnnConfig& cfg, CrnnMode mode, int max_target_len) {
  cfg.validate();
  CrnnNet net;
  const int B = cfg.batch, T = cfg.seq_len();
  net.x = g.input({B, cfg.in_ch, cfg.img_h, cfg.img_w}, "image");
  int x = net.x, h = cfg.img_h;
  auto P = [&](const std::string& name, std::vector<int64_t> shape, bool trainable) {
    const int node = g.param(std::move(shape), name, trainable);
    net.params.push_back({name, node});
    return node;
  };
  for (size_t i = 0; i < cfg.blocks.size(); ++i) {
    const CrnnBlock& b = cfg.blocks[i];
    const std::string id = std::to_string(i);
    const int cin = i == 0 ? cfg.in_ch : cfg.blocks[i - 1].out;
    const int w = P("conv" + id + ".weight", {b.out, cin, 3, 3}, true);
    const int bias = b.bn ? -1 : P("conv" + id + ".bias", {b.out}, true);
    x = g.conv2d_ex(x, w, bias, 1, 1, 1, 1, 1, 1, 1);
    if (b.bn) {
      const int gamma = P("bn" + id + ".weight", {b.out}, true);
      const int beta = P("bn" + id + ".bias", {b.out}, true);
      if (mode == CrnnMode::Train) {  // the training graph never reads the running statistics: the host updates them
        int stats = -1;
        x = g.batchnorm2d_train(x, gamma, beta, cfg.bn_eps, &stats);
        net.bn_stats.push_back({"bn" + id, stats});
      } else {
        const int rm = P("bn" + id + ".running_mean", {b.out}, false);
        const int rv = P("bn" + id + ".running_var", {b.out}, false);
        x = g.batchnorm2d(x, gamma, beta, rm, rv, cfg.bn_eps);
      }
    }
    x = g.relu(x);
    if (b.pool_h > 1 || b.pool_w > 1) x = g.maxpool2d(x, b.pool_h, b.pool_w, b.pool_h, b.pool_w, 0, 0, 1, 1, false);
    h /= b.pool_h;
  }
  if (h > 1) x = g.maxpool2d(x, h, 1, h, 1, 0, 0, 1, 1, false);  // collapse the height
  x = g.reshape(x, {B, cfg.feature_dim(), T});
  x = g.permute(x, {0, 2, 1});  // [B, T, C]

  RnnInput ri;
  ri.x = x;
  const RnnOutput ro = build_rnn(g, rnn_config(cfg), ri);
  for (const auto& p : rnn_param_specs(rnn_config(cfg))) net.params.push_back({p.first, ro.params.at(p.first)});
  const int D = cfg.rnn_out_dim();
  const int fw = P("fc.weight", {cfg.num_classes, D}, true);
  const int fb = P("fc.bias", {cfg.num_classes}, true);
  int y = g.reshape(ro.y, {static_cast<int64_t>(B) * T, D});
  y = g.add_bias(g.matmul(y, fw, false, true), fb);
  net.logits = g.reshape(y, {B, T, cfg.num_classes});
  net.log_probs = g.log_softmax(net.logits);
  if (mode == CrnnMode::Train) {
    if (max_target_len < 1) fail("max_target_len must be >= 1 for the training graph");
    net.targets = g.input({B, max_target_len}, "targets");
    net.input_lengths = g.input({B}, "input_lengths");
    net.target_lengths = g.input({B}, "target_lengths");
    net.loss = g.ctc_loss(net.log_probs, net.targets, net.input_lengths, net.target_lengths, 0, 1, true);
  }
  return net;
}

}  // namespace aic::nn
