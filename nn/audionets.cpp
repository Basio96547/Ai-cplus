#include "nn/audionets.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include "io/safetensors.h"
#include "nn/batchnorm_stats.h"

namespace aic::nn {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("audionets: " + what); }
void need(bool ok, const std::string& what) { if (!ok) fail(what); }

std::string num(int64_t v) { return std::to_string(v); }

// Shared builder state: parameter registry, BatchNorm bookkeeping and the layer helpers all three networks use.
struct Ctx {
  AudioNet& n;
  Graph& g;
  bool batch_stats;
  float eps;
  std::vector<int> stat_nodes;

  int param(const std::string& name, std::vector<int64_t> shape, ParamInit::Kind kind, double fan_in, bool trainable = true) {
    need(!n.params.count(name), "duplicate parameter " + name);
    const int id = g.param(std::move(shape), name, trainable);
    n.params[name] = id;
    n.init[name] = {kind, fan_in};
    return id;
  }

  // x[B,Cin,T] -> [B,Cout,T'] with "same" padding for odd kernels: zeros (PyTorch / NeMo) or reflection (SpeechBrain).
  int conv1d(int x, const std::string& name, int64_t cin, int64_t cout, int k, int stride, int dil, int groups, bool bias, bool reflect) {
    need(k >= 1 && k % 2 == 1, name + ": only odd kernel sizes are supported (got " + num(k) + ")");
    need(groups >= 1 && cin % groups == 0 && cout % groups == 0, name + ": channels " + num(cin) + " -> " + num(cout) + " are not divisible by groups " + num(groups));
    const double fan = static_cast<double>(cin / groups) * k;
    const int w = param(name + ".weight", {cout, cin / groups, k}, ParamInit::Weight, fan);
    const int b = bias ? param(name + ".bias", {cout}, ParamInit::Bias, fan) : -1;
    const int p = dil * (k - 1) / 2;
    if (reflect && p > 0) {
      const int64_t T = g.node(x).shape[2];
      need(T > p, name + ": reflect padding of " + num(p) + " needs more than " + num(p) + " time steps, got " + num(T));
      return g.conv1d(g.pad1d(x, p, p, PadMode::Reflect), w, b, stride, 0, dil, groups);
    }
    return g.conv1d(x, w, b, stride, p, dil, groups);
  }

  // BatchNorm over the channel axis of [B,C,T] (T may be 1) or [B,C,H,W].
  int bn(int x, const std::string& name, int64_t C) {
    const std::vector<int64_t> s = g.node(x).shape;
    const bool three = s.size() == 3;
    need(three || s.size() == 4, name + ": BatchNorm input must be rank 3 or 4");
    need(s[1] == C, name + ": BatchNorm has " + num(C) + " channels but the input has " + num(s[1]));
    const int x4 = three ? g.reshape(x, {s[0], s[1], 1, s[2]}) : x;
    BnLayer l;
    l.name = name;
    l.channels = C;
    l.gamma = param(name + ".weight", {C}, ParamInit::One, 1);
    l.beta = param(name + ".bias", {C}, ParamInit::Zero, 1);
    l.mean = param(name + ".running_mean", {C}, ParamInit::Zero, 1, false);
    l.var = param(name + ".running_var", {C}, ParamInit::One, 1, false);
    int y;
    if (batch_stats) {
      int st = -1;
      y = g.batchnorm2d_train(x4, l.gamma, l.beta, eps, &st);
      stat_nodes.push_back(st);
    } else {
      y = g.batchnorm2d(x4, l.gamma, l.beta, l.mean, l.var, eps);
    }
    n.bns.push_back(l);
    return three ? g.reshape(y, s) : y;
  }

  // y = x W^T + b with checkpoint layout W[out, in].
  int linear(int x, const std::string& name, int64_t in, int64_t out) {
    const int w = param(name + ".weight", {out, in}, ParamInit::Weight, static_cast<double>(in));
    const int b = param(name + ".bias", {out}, ParamInit::Bias, static_cast<double>(in));
    return g.add_bias(g.matmul(x, w, false, true), b);
  }

  // The head of a classifier: the loss input and the loss node.
  void loss_head(AudioLoss kind) {
    n.batch = g.node(n.logits).shape[0];
    n.classes = g.node(n.logits).shape[1];
    if (kind == AudioLoss::SoftmaxCE) {
      n.labels = g.input({n.batch}, "labels");
      n.loss = g.softmax_ce(n.logits, n.labels);
    } else if (kind == AudioLoss::Bce) {
      n.labels = g.input({n.batch, n.classes}, "targets");
      n.loss = g.bce_with_logits(n.logits, n.labels);
    } else if (kind == AudioLoss::SoftCE) {
      n.labels = g.input({n.batch, n.classes}, "targets");
      // KL(targets || softmax(logits)), mean over the batch: the same gradient as the cross entropy against the targets (the
      // loss value is lower by the entropy of the targets, 0 for one-hot rows). The loss ops take the target as logits.
      n.loss = g.kl_div_logits(n.logits, g.log(g.clamp(n.labels, 1e-12f, 1.0f)), 1.0f);
    }
  }

  // One vector with every BatchNorm's batch statistics: the host reads a single value per step.
  void finish() {
    n.batch_stats = batch_stats;
    if (!batch_stats) return;
    std::vector<int> parts;
    int64_t off = 0;
    for (size_t i = 0; i < n.bns.size(); ++i) {
      n.bns[i].stats_offset = off;
      off += 2 * n.bns[i].channels;
      parts.push_back(g.reshape(stat_nodes[i], {2 * n.bns[i].channels}));
    }
    n.stats = g.concat(parts, 0);
  }
};

}  // namespace

std::vector<int> AudioNet::keep() const {
  std::vector<int> k;
  for (int v : {logits, embedding, stats}) if (v >= 0) k.push_back(v);
  return k;
}

// ---- MatchboxNet -----------------------------------------------------------------------------------------------------------

MatchboxConfig MatchboxConfig::matchboxnet(int B, int R, int C, int feat_in, int classes, int frames, int batch, int prologue_stride) {
  need(B >= 1 && R >= 1 && C >= 1, "matchboxnet: B, R and C must be >= 1");
  MatchboxConfig c;
  c.batch = batch; c.feat_in = feat_in; c.frames = frames; c.classes = classes;
  c.blocks.push_back({128, 1, 11, prologue_stride, 1, false, true});
  for (int i = 0; i < B; ++i) c.blocks.push_back({C, R, 13 + 2 * i, 1, 1, true, true});
  c.blocks.push_back({128, 1, 29, 1, 2, false, true});
  c.blocks.push_back({128, 1, 1, 1, 1, false, false});
  return c;
}

AudioNet build_matchboxnet(const MatchboxConfig& c, bool batch_stats) {
  need(c.batch >= 1 && c.feat_in >= 1 && c.frames >= 1 && c.classes >= 1, "matchboxnet: batch, feat_in, frames and classes must be >= 1");
  need(!c.blocks.empty(), "matchboxnet: no blocks");
  AudioNet n;
  Ctx b{n, n.g, batch_stats, c.bn_eps, {}};
  Graph& g = n.g;
  n.x = g.input({c.batch, c.feat_in, c.frames}, "features");
  int x = n.x;
  int64_t ch = c.feat_in;
  for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
    const MatchboxBlock& blk = c.blocks[bi];
    need(blk.filters >= 1 && blk.repeat >= 1 && blk.kernel >= 1 && blk.stride >= 1 && blk.dilation >= 1, "matchboxnet: block " + num(bi) + " has a non-positive size");
    need(!(blk.residual && blk.stride != 1), "matchboxnet: a residual block with stride > 1 is not supported");
    const std::string p = "encoder.encoder." + num(static_cast<int64_t>(bi));
    int cur = x;
    int64_t cin = ch;
    int mi = 0;  // index inside NeMo's mconv ModuleList (activation and dropout occupy one slot each)
    auto slot = [&](const char* what) { return p + ".mconv." + num(mi++) + what; };
    for (int r = 0; r < blk.repeat; ++r) {
      const int stride = r == 0 ? blk.stride : 1;
      if (blk.separable) {
        cur = b.conv1d(cur, slot(".conv"), cin, cin, blk.kernel, stride, blk.dilation, static_cast<int>(cin), false, false);  // depthwise
        cur = b.conv1d(cur, slot(".conv"), cin, blk.filters, 1, 1, 1, 1, false, false);                                         // pointwise
      } else {
        cur = b.conv1d(cur, slot(".conv"), cin, blk.filters, blk.kernel, stride, blk.dilation, 1, false, false);
      }
      cur = b.bn(cur, p + ".mconv." + num(mi++), blk.filters);
      if (r + 1 < blk.repeat) { cur = g.relu(cur); mi += 2; }
      cin = blk.filters;
    }
    if (blk.residual) {
      int res = b.conv1d(x, p + ".res.0.0.conv", ch, blk.filters, 1, 1, 1, 1, false, false);
      res = b.bn(res, p + ".res.0.1", blk.filters);
      cur = g.add(cur, res);
    }
    x = g.relu(cur);
    ch = blk.filters;
  }
  n.embedding = g.reduce_mean(x, {2});  // AdaptiveAvgPool1d(1) + squeeze: [B, C]
  n.logits = b.linear(n.embedding, "decoder.decoder_layers.0", ch, c.classes);
  b.loss_head(c.loss);
  b.finish();
  return n;
}

// ---- ECAPA-TDNN ------------------------------------------------------------------------------------------------------------

EcapaConfig EcapaConfig::ecapa(int C, int feat_in, int frames, int batch, int classes, int embedding) {
  EcapaConfig c;
  c.batch = batch; c.feat_in = feat_in; c.frames = frames; c.classes = classes; c.embedding = embedding;
  c.channels = {C, C, C, C, 3 * C};
  c.kernels = {5, 3, 3, 3, 1};
  c.dilations = {1, 2, 3, 4, 1};
  return c;
}

namespace {

constexpr float kStdFloor = 1e-12f;  // SpeechBrain's eps under the square root of the statistics
constexpr float kNoUpper = 1e30f;

// conv (reflect "same" padding, bias) -> ReLU -> BatchNorm, SpeechBrain's TDNNBlock. Names <p>.conv.conv.* and <p>.norm.norm.*.
int tdnn(Ctx& b, int x, const std::string& p, int64_t cin, int64_t cout, int k, int dil) {
  int y = b.conv1d(x, p + ".conv.conv", cin, cout, k, 1, dil, 1, true, true);
  y = b.g.relu(y);
  return b.bn(y, p + ".norm.norm", cout);
}

int res2net(Ctx& b, int x, const std::string& p, int64_t C, int scale, int k, int dil) {
  Graph& g = b.g;
  const int64_t h = C / scale;
  const std::vector<int> parts = g.split(x, 1, std::vector<int64_t>(static_cast<size_t>(scale), h));
  std::vector<int> outs;
  int prev = -1;
  for (int i = 0; i < scale; ++i) {
    int y;
    if (i == 0) y = parts[0];
    else y = tdnn(b, i == 1 ? parts[static_cast<size_t>(i)] : g.add(parts[static_cast<size_t>(i)], prev), p + ".blocks." + num(i - 1), h, h, k, dil);
    outs.push_back(y);
    prev = y;
  }
  return g.concat(outs, 1);
}

int se_block(Ctx& b, int x, const std::string& p, int64_t C, int64_t se) {
  Graph& g = b.g;
  int s = g.reduce_mean(x, {2}, true);  // lengths are fixed: the mean over all T steps
  s = g.relu(b.conv1d(s, p + ".conv1.conv", C, se, 1, 1, 1, 1, true, false));
  s = g.sigmoid(b.conv1d(s, p + ".conv2.conv", se, C, 1, 1, 1, 1, true, false));
  return g.bmul(s, x);
}

int se_res2_block(Ctx& b, int x, const std::string& p, int64_t cin, int64_t cout, int scale, int se, int k, int dil) {
  Graph& g = b.g;
  int residual = x;
  if (cin != cout) residual = b.conv1d(x, p + ".shortcut.conv", cin, cout, 1, 1, 1, 1, true, false);
  int y = tdnn(b, x, p + ".tdnn1", cin, cout, 1, 1);
  y = res2net(b, y, p + ".res2net_block", cout, scale, k, dil);
  y = tdnn(b, y, p + ".tdnn2", cout, cout, 1, 1);
  y = se_block(b, y, p + ".se_block", cout, se);
  return g.add(y, residual);
}

// mean and std over time of x[B,C,T] with weights w[B,C,T] summing to 1 over T (w = nullptr: uniform 1/T), both [B,C,1].
std::pair<int, int> weighted_stats(Graph& g, int x, int w) {
  int mean, dev;
  if (w < 0) {
    mean = g.reduce_mean(x, {2}, true);
    dev = g.square(g.bsub(x, mean));
    return {mean, g.sqrt(g.clamp(g.reduce_mean(dev, {2}, true), kStdFloor, kNoUpper))};
  }
  mean = g.reduce_sum(g.bmul(w, x), {2}, true);
  dev = g.bmul(w, g.square(g.bsub(x, mean)));
  return {mean, g.sqrt(g.clamp(g.reduce_sum(dev, {2}, true), kStdFloor, kNoUpper))};
}

}  // namespace

AudioNet build_ecapa(const EcapaConfig& c, bool batch_stats) {
  const size_t L = c.channels.size();
  need(L >= 3 && c.kernels.size() == L && c.dilations.size() == L, "ecapa: channels, kernels and dilations need the same length >= 3");
  need(c.batch >= 1 && c.feat_in >= 1 && c.frames >= 1 && c.embedding >= 1 && c.classes >= 0, "ecapa: batch, feat_in, frames and embedding must be >= 1");
  need(c.res2_scale >= 2 && c.se_channels >= 1 && c.attention_channels >= 1, "ecapa: res2_scale >= 2, se_channels >= 1, attention_channels >= 1");
  need(!batch_stats || c.batch >= 2, "ecapa: BatchNorm over the pooled statistics needs a batch of at least 2 when training (use the frozen-statistics graph for batch 1)");
  for (size_t i = 0; i < L; ++i) {
    need(c.channels[i] >= 1 && c.kernels[i] >= 1 && c.dilations[i] >= 1, "ecapa: non-positive layer size");
    if (i >= 1 && i + 1 < L) need(c.channels[i] % c.res2_scale == 0, "ecapa: channels " + num(c.channels[i]) + " are not divisible by res2_scale " + num(c.res2_scale));
    const int pad = c.dilations[i] * (c.kernels[i] - 1) / 2;
    need(c.frames > pad, "ecapa: " + num(c.frames) + " frames are too few for reflect padding of " + num(pad) + " (layer " + num(static_cast<int64_t>(i)) + ")");
  }
  AudioNet n;
  Ctx b{n, n.g, batch_stats, c.bn_eps, {}};
  Graph& g = n.g;
  const int64_t B = c.batch, T = c.frames;
  n.x = g.input({B, c.feat_in, T}, "features");

  std::vector<int> layer_out;
  int x = tdnn(b, n.x, "blocks.0", c.feat_in, c.channels[0], c.kernels[0], c.dilations[0]);
  layer_out.push_back(x);
  for (size_t i = 1; i + 1 < L; ++i) {
    x = se_res2_block(b, x, "blocks." + num(static_cast<int64_t>(i)), c.channels[i - 1], c.channels[i], c.res2_scale, c.se_channels, c.kernels[i], c.dilations[i]);
    layer_out.push_back(x);
  }
  // multi-layer feature aggregation over the SE-Res2 outputs
  int64_t agg = 0;
  for (size_t i = 1; i + 1 < L; ++i) agg += c.channels[i];
  x = tdnn(b, g.concat(std::vector<int>(layer_out.begin() + 1, layer_out.end()), 1), "mfa", agg, c.channels[L - 1], c.kernels[L - 1], c.dilations[L - 1]);
  const int64_t C = c.channels[L - 1];

  // attentive statistics pooling
  int attn_in = x;
  if (c.global_context) {
    const auto [mean, stdv] = weighted_stats(g, x, -1);
    attn_in = g.concat({x, g.expand(mean, {B, C, T}), g.expand(stdv, {B, C, T})}, 1);
  }
  int a = tdnn(b, attn_in, "asp.tdnn", c.global_context ? 3 * C : C, c.attention_channels, 1, 1);
  a = g.softmax(b.conv1d(g.tanh(a), "asp.conv.conv", c.attention_channels, C, 1, 1, 1, 1, true, false));  // over time
  const auto [mean, stdv] = weighted_stats(g, x, a);
  int pooled = g.concat({mean, stdv}, 1);  // [B, 2C, 1]
  pooled = b.bn(pooled, "asp_bn.norm", 2 * C);
  int e = b.conv1d(pooled, "fc.conv", 2 * C, c.embedding, 1, 1, 1, 1, true, false);
  if (c.final_bn) e = b.bn(e, "fc_bn.norm", c.embedding);
  n.embedding = g.reshape(e, {B, c.embedding});
  n.batch = B;
  if (c.classes > 0) {
    if (c.cosine_head) {
      const int w = b.param("classifier.weight", {c.classes, c.embedding}, ParamInit::Weight, static_cast<double>(c.embedding));
      n.logits = g.scale(g.matmul(g.l2_normalize(n.embedding), g.l2_normalize(w), false, true), c.cosine_scale);
    } else {
      n.logits = b.linear(n.embedding, "classifier", c.embedding, c.classes);
    }
    b.loss_head(c.loss);
  }
  b.finish();
  return n;
}

// ---- PANNs CNNs --------------------------------------------------------------------------------------------------------------

MelCnnConfig MelCnnConfig::cnn6(int classes, int frames, int mels, int batch, int width) {
  need(width >= 1, "cnn6: width must be >= 1");
  MelCnnConfig c;
  c.arch = Arch::Cnn6;
  c.classes = classes; c.frames = frames; c.mels = mels; c.batch = batch;
  c.widths = {width, 2 * width, 4 * width, 8 * width};
  c.fc_dim = 8 * width;
  return c;
}

MelCnnConfig MelCnnConfig::mobilenet_v1(int classes, int frames, int mels, int batch, double width) {
  need(width > 0 && width <= 8, "mobilenet: width multiplier must be in (0, 8]");
  MelCnnConfig c;
  c.arch = Arch::MobileNetV1;
  c.classes = classes; c.frames = frames; c.mels = mels; c.batch = batch;
  const int spec[][2] = {{32, 2}, {64, 1}, {128, 2}, {128, 1}, {256, 2}, {256, 1}, {512, 2}, {512, 1}, {512, 1}, {512, 1}, {512, 1}, {512, 1}, {1024, 2}, {1024, 1}};
  for (const auto& s : spec) c.layers.push_back({std::max(4, static_cast<int>(std::lround(s[0] * width))), s[1]});
  c.fc_dim = c.layers.back().out;
  return c;
}

AudioNet build_melcnn(const MelCnnConfig& c, bool batch_stats) {
  need(c.batch >= 1 && c.frames >= 1 && c.mels >= 1 && c.classes >= 1 && c.fc_dim >= 1, "melcnn: batch, frames, mels, classes and fc_dim must be >= 1");
  need(!batch_stats || c.batch >= 2 || c.frames * c.mels > 1, "melcnn: BatchNorm needs more than one value per channel");
  AudioNet n;
  Ctx b{n, n.g, batch_stats, c.bn_eps, {}};
  Graph& g = n.g;
  n.x = g.input({c.batch, 1, c.frames, c.mels}, "logmel");
  // bn0 normalises every mel bin: the reference transposes (B,1,T,F) -> (B,F,T,1), applies BatchNorm2d(F) and transposes back
  int x = g.permute(b.bn(g.permute(n.x, {0, 3, 2, 1}), "bn0", c.mels), {0, 3, 2, 1});
  int64_t ch = 1;
  if (c.arch == MelCnnConfig::Arch::Cnn6) {
    need(!c.widths.empty(), "cnn6: no stages");
    for (size_t i = 0; i < c.widths.size(); ++i) {
      const std::string p = "conv_block" + num(static_cast<int64_t>(i) + 1);
      const int64_t out = c.widths[i];
      need(out >= 1, "cnn6: non-positive width");
      const int w = b.param(p + ".conv1.weight", {out, ch, 5, 5}, ParamInit::Weight, static_cast<double>(ch) * 25);
      x = g.conv2d_ex(x, w, -1, 1, 1, 2, 2, 1, 1, 1);
      x = g.relu(b.bn(x, p + ".bn1", out));
      x = g.avgpool2d(x, 2, 2);
      ch = out;
    }
  } else {
    need(!c.layers.empty(), "mobilenet: no layers");
    for (size_t i = 0; i < c.layers.size(); ++i) {
      const std::string p = "features." + num(static_cast<int64_t>(i));
      const int64_t out = c.layers[i].out;
      const int stride = c.layers[i].stride;
      need(out >= 1 && stride >= 1, "mobilenet: non-positive layer size");
      auto pool = [&](int v) { return stride > 1 ? g.avgpool2d(v, stride, stride) : v; };  // PANNs: AvgPool2d(stride) after the conv
      if (i == 0) {  // conv_bn: conv3x3, avgpool, BN, ReLU
        const int w = b.param(p + ".0.weight", {out, ch, 3, 3}, ParamInit::Weight, static_cast<double>(ch) * 9);
        x = pool(g.conv2d_ex(x, w, -1, 1, 1, 1, 1, 1, 1, 1));
        x = g.relu(b.bn(x, p + ".2", out));
      } else {  // conv_dw: depthwise 3x3, avgpool, BN, ReLU, pointwise 1x1, BN, ReLU
        const int dw = b.param(p + ".0.weight", {ch, 1, 3, 3}, ParamInit::Weight, 9.0);
        x = pool(g.conv2d_ex(x, dw, -1, 1, 1, 1, 1, 1, 1, static_cast<int>(ch)));
        x = g.relu(b.bn(x, p + ".2", ch));
        const int pw = b.param(p + ".4.weight", {out, ch, 1, 1}, ParamInit::Weight, static_cast<double>(ch));
        x = g.relu(b.bn(g.conv2d_ex(x, pw, -1, 1, 1, 0, 0, 1, 1, 1), p + ".5", out));
      }
      ch = out;
    }
  }
  x = g.reduce_mean(x, {3});                                   // mean over mel: [B,C,T']
  x = g.badd(g.reduce_max(x, {2}), g.reduce_mean(x, {2}));     // max + mean over time: [B,C]
  n.embedding = g.relu(b.linear(x, "fc1", ch, c.fc_dim));
  n.logits = b.linear(n.embedding, "fc_audioset", c.fc_dim, c.classes);
  b.loss_head(c.loss);
  b.finish();
  return n;
}

// ---- weights -----------------------------------------------------------------------------------------------------------------

namespace {

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
float uniform_pm1(uint64_t& s) { return static_cast<float>(static_cast<double>(splitmix(s) >> 11) * (2.0 / 9007199254740992.0) - 1.0); }

uint64_t name_hash(const std::string& s) {  // FNV-1a
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ULL; }
  return h;
}

bool same_up_to_unit_dims(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  std::vector<int64_t> x, y;
  for (int64_t d : a) if (d != 1) x.push_back(d);
  for (int64_t d : b) if (d != 1) y.push_back(d);
  return x == y;
}

}  // namespace

AudioWeights init_weights(const AudioNet& net, uint64_t seed) {
  AudioWeights w;
  for (const auto& [name, id] : net.params) {
    const ParamInit& pi = net.init.at(name);
    Tensor t(net.g.node(id).shape, 0.0f);
    uint64_t s = seed * 0x2545F4914F6CDD1DULL ^ name_hash(name);
    switch (pi.kind) {
      case ParamInit::One: for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f; break;
      case ParamInit::Zero: break;
      case ParamInit::Weight: { const float a = static_cast<float>(std::sqrt(6.0 / pi.fan_in)); for (size_t i = 0; i < t.numel(); ++i) t[i] = a * uniform_pm1(s); break; }
      case ParamInit::Bias: { const float a = static_cast<float>(1.0 / std::sqrt(pi.fan_in)); for (size_t i = 0; i < t.numel(); ++i) t[i] = a * uniform_pm1(s); break; }
    }
    w[name] = std::move(t);
  }
  return w;
}

AudioWeights load_weights(const AudioNet& net, const std::string& path, std::vector<std::string>* unused, const std::vector<std::string>& skip_prefixes) {
  const io::SafetensorsFile st(path);
  auto skipped = [&](const std::string& name) {
    for (const std::string& p : skip_prefixes) if (name.compare(0, p.size(), p) == 0) return true;
    return false;
  };
  std::string prefix;
  bool found = false;
  for (const char* cand : {"", "model.", "module.", "embedding_model.", "net."}) {
    bool all = true;
    for (const auto& kv : net.params) if (!skipped(kv.first) && !st.has(std::string(cand) + kv.first)) { all = false; break; }
    if (all) { prefix = cand; found = true; break; }
  }
  if (!found) {
    std::string missing;
    int count = 0;
    for (const auto& kv : net.params) if (!skipped(kv.first) && !st.has(kv.first)) { if (count++ < 3) missing += (missing.empty() ? "" : ", ") + kv.first; }
    throw std::runtime_error(path + ": this is not a checkpoint of the requested network: " + num(count) + " of " + num(static_cast<int64_t>(net.params.size())) +
                             " tensors are missing, e.g. " + missing + " (names follow the reference implementation: see nn/audionets.h)");
  }
  AudioWeights w;
  std::set<std::string> claimed;
  for (const auto& [name, id] : net.params) {
    if (skipped(name)) continue;
    Tensor t = st.load(prefix + name);
    const auto& want = net.g.node(id).shape;
    if (t.shape() != want) {
      if (!same_up_to_unit_dims(t.shape(), want)) {
        std::string a, b;
        for (int64_t d : t.shape()) a += (a.empty() ? "" : "x") + num(d);
        for (int64_t d : want) b += (b.empty() ? "" : "x") + num(d);
        throw std::runtime_error(path + ": tensor " + prefix + name + " has shape " + a + " but this network needs " + b + " (different width, class count or architecture?)");
      }
      t = Tensor(want, std::vector<float>(t.data(), t.data() + t.numel()));
    }
    for (size_t i = 0; i < t.numel(); ++i)
      if (!std::isfinite(t[i])) throw std::runtime_error(path + ": tensor " + prefix + name + " contains NaN or Inf");
    claimed.insert(prefix + name);
    w[name] = std::move(t);
  }
  if (unused) {
    unused->clear();
    for (const auto& kv : st.tensors()) if (!claimed.count(kv.first)) unused->push_back(kv.first);
  }
  return w;
}

void save_weights(const AudioNet& net, const AudioWeights& w, const std::string& path) {
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& kv : net.params) {
    const auto it = w.find(kv.first);
    if (it == w.end()) throw std::runtime_error("save_weights: no value for " + kv.first);
    out.emplace_back(kv.first, it->second);
  }
  io::write_safetensors(path, out);
}

void update_bn_stats(const AudioNet& net, AudioWeights& w, const float* stats, float momentum) {
  for (const BnLayer& l : net.bns) update_running_stats(w.at(l.name + ".running_mean"), w.at(l.name + ".running_var"), stats + l.stats_offset, momentum);
}

int64_t count_trainable(const AudioNet& net) {
  int64_t n = 0;
  for (const auto& kv : net.params) {
    const Node& nd = net.g.node(kv.second);
    if (nd.trainable) n += numel_of(nd.shape);
  }
  return n;
}

}  // namespace aic::nn
