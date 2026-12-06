#include "nn/mobilenetv3.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

namespace {

// ---- timm's architecture definition strings (timm/models/mobilenetv3.py, _gen_mobilenet_v3) ---------------------
// ir = InvertedResidual, ds = DepthwiseSeparable, cn = ConvBnAct; r repeats, k kernel, s stride, e expansion,
// c output channels, se squeeze-excite ratio, nre = ReLU instead of the model's hard-swish.
const std::vector<std::vector<std::string>>& arch_def(const std::string& arch) {
  static const std::vector<std::vector<std::string>> large = {
      {"ds_r1_k3_s1_e1_c16_nre"},
      {"ir_r1_k3_s2_e4_c24_nre", "ir_r1_k3_s1_e3_c24_nre"},
      {"ir_r3_k5_s2_e3_c40_se0.25_nre"},
      {"ir_r1_k3_s2_e6_c80", "ir_r1_k3_s1_e2.5_c80", "ir_r2_k3_s1_e2.3_c80"},
      {"ir_r2_k3_s1_e6_c112_se0.25"},
      {"ir_r3_k5_s2_e6_c160_se0.25"},
      {"cn_r1_k1_s1_c960"},
  };
  static const std::vector<std::vector<std::string>> small = {
      {"ds_r1_k3_s2_e1_c16_se0.25_nre"},
      {"ir_r1_k3_s2_e4.5_c24_nre", "ir_r1_k3_s1_e3.67_c24_nre"},
      {"ir_r1_k5_s2_e4_c40_se0.25", "ir_r2_k5_s1_e6_c40_se0.25"},
      {"ir_r2_k5_s1_e3_c48_se0.25"},
      {"ir_r3_k5_s2_e6_c96_se0.25"},
      {"cn_r1_k1_s1_c576"},
  };
  if (arch == "large") return large;
  if (arch == "small") return small;
  throw std::runtime_error("mobilenetv3: unknown architecture \"" + arch + "\" (expected large or small)");
}

struct BlockArgs {
  std::string type;      // ir | ds | cn
  int kernel = 3, stride = 1, out_chs = 0;
  double exp_ratio = 1.0, se_ratio = 0.0;
  bool relu = false;     // "nre": ReLU instead of hard-swish
  bool noskip = false;
};

// timm _decode_block_str for the option letters the large / small definitions use.
std::pair<BlockArgs, int> decode_block(const std::string& s) {
  BlockArgs b;
  int repeat = 1;
  size_t pos = s.find('_');
  b.type = s.substr(0, pos);
  while (pos != std::string::npos) {
    const size_t next = s.find('_', pos + 1);
    const std::string op = s.substr(pos + 1, next == std::string::npos ? std::string::npos : next - pos - 1);
    pos = next;
    if (op == "noskip") { b.noskip = true; continue; }
    if (op == "nre") { b.relu = true; continue; }
    if (op.empty()) continue;
    size_t d = 0;
    while (d < op.size() && !(op[d] >= '0' && op[d] <= '9')) ++d;
    const std::string key = op.substr(0, d);
    const double v = std::atof(op.c_str() + d);
    if (key == "r") repeat = static_cast<int>(v);
    else if (key == "k") b.kernel = static_cast<int>(v);
    else if (key == "s") b.stride = static_cast<int>(v);
    else if (key == "e") b.exp_ratio = v;
    else if (key == "c") b.out_chs = static_cast<int>(v);
    else if (key == "se") b.se_ratio = v;
  }
  return {b, repeat};
}

// timm _scale_stage_depth (depth_trunc = 'ceil'): python's round() is half-to-even, nearbyint matches it.
std::vector<BlockArgs> scale_stage_depth(const std::vector<BlockArgs>& stack, const std::vector<int>& repeats, double depth_multiplier) {
  int num_repeat = 0;
  for (int r : repeats) num_repeat += r;
  int scaled = static_cast<int>(std::ceil(static_cast<double>(num_repeat) * depth_multiplier));
  std::vector<int> rs(repeats.size());
  for (size_t i = repeats.size(); i-- > 0;) {
    rs[i] = std::max(1, static_cast<int>(std::nearbyint(static_cast<double>(repeats[i]) / num_repeat * scaled)));
    num_repeat -= repeats[i];
    scaled -= rs[i];
  }
  std::vector<BlockArgs> out;
  for (size_t i = 0; i < stack.size(); ++i)
    for (int k = 0; k < rs[i]; ++k) out.push_back(stack[i]);
  return out;
}

bool ends_with(const std::string& s, const std::string& suffix) { return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0; }

// Channels of the trunk's last 1x1 conv (960 / 576 at width 1.0): the `num_features` that timm 1.0.x writes to config.json.
int trunk_width(const MobileNetV3Config& c) {
  const BlockArgs last = decode_block(arch_def(c.arch).back().back()).first;
  return make_divisible(static_cast<double>(last.out_chs) * c.channel_multiplier);
}

std::string dims(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

struct Builder {
  const MobileNetV3Config& cfg;
  MobileNetV3Model& m;
  Graph& g;
  bool conv_affine_train = false;  // conv weights / biases train
  bool bn_affine_train = false;

  int param(const std::string& name, std::vector<int64_t> shape, bool trainable) {
    const int id = g.param(std::move(shape), name, trainable);
    m.params[name] = id;
    return id;
  }
  int conv(int x, const std::string& name, int out_ch, int k, int stride, int groups, bool bias) {
    const auto& xs = g.node(x).shape;
    const int64_t in_ch = xs[1];
    const int w = param(name + ".weight", {out_ch, in_ch / groups, k, k}, conv_affine_train);
    const int b = bias ? param(name + ".bias", {out_ch}, conv_affine_train) : -1;
    const int pad = (stride - 1 + (k - 1)) / 2;  // timm get_padding(k, stride, dilation 1)
    return g.conv2d_ex(x, w, b, stride, stride, pad, pad, 1, 1, groups);
  }
  int bn(int x, const std::string& name, bool act, bool relu) {
    const int C = static_cast<int>(g.node(x).shape[1]);
    MnV3BnLayer L;
    L.name = name; L.channels = C;
    L.gamma = param(name + ".weight", {C}, bn_affine_train);
    L.beta = param(name + ".bias", {C}, bn_affine_train);
    L.mean = param(name + ".running_mean", {C}, false);
    L.var = param(name + ".running_var", {C}, false);
    int y;
    if (cfg.bn == MnV3BnMode::Train) y = g.batchnorm2d_train(x, L.gamma, L.beta, cfg.bn_eps, &L.stats);
    else y = g.batchnorm2d(x, L.gamma, L.beta, L.mean, L.var, cfg.bn_eps);
    m.bns.push_back(L);
    if (!act) return y;
    return relu ? g.relu(y) : g.hardswish(y);
  }
  int squeeze_excite(int x, const std::string& name, double ratio) {
    const int C = static_cast<int>(g.node(x).shape[1]);
    const int rd = make_divisible(C * ratio);
    int s = g.reduce_mean(x, {2, 3}, true);
    s = conv(s, name + ".conv_reduce", rd, 1, 1, 1, true);
    s = g.relu(s);
    s = conv(s, name + ".conv_expand", C, 1, 1, 1, true);
    return g.bmul(x, g.hardsigmoid(s));
  }
};

}  // namespace

int make_divisible(double v, int divisor, double round_limit) {
  const int min_value = divisor;
  int nv = std::max(min_value, static_cast<int>(std::floor(v + divisor / 2.0)) / divisor * divisor);
  if (nv < round_limit * v) nv += divisor;
  return nv;
}

MobileNetV3Config mobilenetv3_config_for(const std::string& timm_name) {
  std::string n = timm_name;
  const size_t dot = n.find('.');
  if (dot != std::string::npos) n.resize(dot);  // "mobilenetv3_large_100.ra_in1k" -> "mobilenetv3_large_100"
  MobileNetV3Config c;
  const std::string prefix = "mobilenetv3_";
  if (n.rfind(prefix, 0) != 0) throw std::runtime_error("not a timm MobileNetV3 name: " + timm_name);
  const std::string rest = n.substr(prefix.size());
  const size_t us = rest.find('_');
  if (us == std::string::npos) throw std::runtime_error("not a timm MobileNetV3 name: " + timm_name);
  c.arch = rest.substr(0, us);
  const std::string tail = rest.substr(us + 1);
  if (c.arch != "large" && c.arch != "small") throw std::runtime_error("unsupported MobileNetV3 variant \"" + timm_name + "\" (only mobilenetv3_large_* and mobilenetv3_small_*)");
  if (tail == "100") c.channel_multiplier = 1.0;
  else if (tail == "075") c.channel_multiplier = 0.75;
  else if (tail == "050") c.channel_multiplier = 0.5;
  else if (tail == "035") c.channel_multiplier = 0.35;
  else throw std::runtime_error("unsupported MobileNetV3 variant \"" + timm_name + "\" (supported width suffixes: 035, 050, 075, 100; the \"minimal\" and other variants are not implemented)");
  return c;
}

MobileNetV3Config read_mobilenetv3_config(const std::string& dir, std::vector<std::string>* labels) {
  const io::Json j = io::parse_json(io::read_file(dir + "/config.json"));
  if (j.type != io::Json::Type::Obj) throw std::runtime_error(dir + "/config.json is not a JSON object");
  const io::Json* arch = j.get("architecture");
  const io::Json* pc = j.get("pretrained_cfg");
  std::string name = arch && arch->type == io::Json::Type::Str ? arch->s : "";
  if (name.empty() && pc) { const io::Json* a = pc->get("architecture"); if (a && a->type == io::Json::Type::Str) name = a->s; }
  if (name.empty()) throw std::runtime_error(dir + "/config.json has no \"architecture\" entry: not a timm hub model folder");
  MobileNetV3Config c = mobilenetv3_config_for(name);
  const double nc = j.num("num_classes", 0);
  if (nc >= 1 && nc <= 1e6) c.num_classes = static_cast<int>(nc);
  else if (nc != 0) throw std::runtime_error(dir + "/config.json: implausible num_classes");
  const double nf = j.num("num_features", 0);
  if (nf != 0 && !(nf >= 1 && nf <= 65536)) throw std::runtime_error(dir + "/config.json: implausible num_features");
  // not written by timm (the registered widths are in the architecture name): used by the width-reduced test models
  const double cm = j.num("channel_multiplier", 0), dm = j.num("depth_multiplier", 0);
  if (cm > 0 && cm <= 4) c.channel_multiplier = cm;
  else if (cm != 0) throw std::runtime_error(dir + "/config.json: implausible channel_multiplier");
  if (dm > 0 && dm <= 4) c.depth_multiplier = dm;
  else if (dm != 0) throw std::runtime_error(dir + "/config.json: implausible depth_multiplier");
  // num_features is the conv_head width in older timm hub files (1280 / 1024) and the trunk width in timm 1.0.x files (960 / 576):
  // the trunk width says nothing about the head, which then keeps its default (the loader reads the real width from the weights)
  if (nf != 0 && static_cast<int>(nf) != trunk_width(c)) c.head_features = static_cast<int>(nf);
  if (pc) {
    const io::Json* is = pc->get("input_size");
    if (is && is->type == io::Json::Type::Arr && is->a.size() == 3 && is->a[1].type == io::Json::Type::Num && is->a[1].n >= 32 && is->a[1].n <= 2048)
      c.image = static_cast<int>(is->a[1].n);
  }
  if (labels) {
    labels->clear();
    const io::Json* ln = j.get("label_names");
    if (ln && ln->type == io::Json::Type::Arr)
      for (const io::Json& v : ln->a) if (v.type == io::Json::Type::Str) labels->push_back(v.s);
  }
  return c;
}

MobileNetV3Model build_mobilenetv3(const MobileNetV3Config& cfg) {
  if (cfg.batch < 1 || cfg.image < 32 || cfg.image > 4096 || cfg.in_chans < 1 || cfg.num_classes < 1)
    throw std::runtime_error("mobilenetv3: batch >= 1, 32 <= image <= 4096, in_chans >= 1 and num_classes >= 1 required");
  if (!(cfg.channel_multiplier > 0.0 && cfg.channel_multiplier <= 4.0) || !(cfg.depth_multiplier > 0.0 && cfg.depth_multiplier <= 4.0))
    throw std::runtime_error("mobilenetv3: channel_multiplier and depth_multiplier must be in (0, 4]");
  if (cfg.tune != Tune::None && !cfg.with_loss) throw std::runtime_error("mobilenetv3: training needs with_loss");
  const bool small = cfg.arch == "small";
  const auto& defs = arch_def(cfg.arch);
  const int head_features = cfg.head_features > 0 ? cfg.head_features : (small ? 1024 : 1280);
  const bool fix_stem = cfg.channel_multiplier < 0.75;
  auto round_chs = [&](int c) { return make_divisible(static_cast<double>(c) * cfg.channel_multiplier); };

  MobileNetV3Model m;
  m.cfg = cfg;
  Graph& g = m.g;
  Builder b{cfg, m, g};
  b.conv_affine_train = cfg.tune == Tune::All;
  b.bn_affine_train = cfg.tune == Tune::All && (cfg.bn == MnV3BnMode::Train || cfg.train_bn_affine);

  m.image = g.input({cfg.batch, cfg.in_chans, cfg.image, cfg.image}, "image");
  m.stem_channels = fix_stem ? 16 : round_chs(16);
  int x = b.conv(m.image, "conv_stem", m.stem_channels, 3, 2, 1, false);
  x = b.bn(x, "bn1", true, false);
  m.taps.emplace_back("stem", x);

  int in_chs = m.stem_channels;
  int stage = 0;
  for (const auto& stack_strs : defs) {
    std::vector<BlockArgs> stack;
    std::vector<int> repeats;
    for (const std::string& s : stack_strs) {
      auto [ba, rep] = decode_block(s);
      stack.push_back(ba);
      repeats.push_back(rep);
    }
    const std::vector<BlockArgs> blocks = scale_stage_depth(stack, repeats, cfg.depth_multiplier);
    for (size_t bi = 0; bi < blocks.size(); ++bi) {
      BlockArgs ba = blocks[bi];
      if (bi >= 1) ba.stride = 1;  // only the first block of a stage downsamples
      const int out_chs = round_chs(ba.out_chs);
      const std::string pre = "blocks." + std::to_string(stage) + "." + std::to_string(bi);
      const int shortcut = x;
      if (ba.type == "ir") {
        const int mid = make_divisible(static_cast<double>(in_chs) * ba.exp_ratio);
        x = b.conv(x, pre + ".conv_pw", mid, 1, 1, 1, false);
        x = b.bn(x, pre + ".bn1", true, ba.relu);
        x = b.conv(x, pre + ".conv_dw", mid, ba.kernel, ba.stride, mid, false);
        x = b.bn(x, pre + ".bn2", true, ba.relu);
        if (ba.se_ratio > 0) x = b.squeeze_excite(x, pre + ".se", ba.se_ratio);
        x = b.conv(x, pre + ".conv_pwl", out_chs, 1, 1, 1, false);
        x = b.bn(x, pre + ".bn3", false, false);
        if (in_chs == out_chs && ba.stride == 1 && !ba.noskip) x = g.add(x, shortcut);
      } else if (ba.type == "ds") {
        x = b.conv(x, pre + ".conv_dw", in_chs, ba.kernel, ba.stride, in_chs, false);
        x = b.bn(x, pre + ".bn1", true, ba.relu);
        if (ba.se_ratio > 0) x = b.squeeze_excite(x, pre + ".se", ba.se_ratio);
        x = b.conv(x, pre + ".conv_pw", out_chs, 1, 1, 1, false);
        x = b.bn(x, pre + ".bn2", false, false);
        if (in_chs == out_chs && ba.stride == 1 && !ba.noskip) x = g.add(x, shortcut);
      } else if (ba.type == "cn") {
        x = b.conv(x, pre + ".conv", out_chs, ba.kernel, ba.stride, 1, false);
        x = b.bn(x, pre + ".bn1", true, ba.relu);
      } else {
        throw std::runtime_error("mobilenetv3: unknown block type " + ba.type);
      }
      in_chs = out_chs;
      ++m.num_blocks;
      if (bi + 1 == blocks.size()) m.taps.emplace_back("stage" + std::to_string(stage), x);
    }
    ++stage;
  }
  m.num_stages = stage;
  m.last_channels = in_chs;
  m.trunk = x;
  m.taps.emplace_back("trunk", x);

  // head: pool first, then the 1x1 conv_head on the pooled vector (timm order), hard-swish, flatten, linear classifier
  m.pooled = g.reshape(g.global_avg_pool(x), {cfg.batch, m.last_channels});
  m.taps.emplace_back("pooled", m.pooled);
  int h = g.reshape(m.pooled, {cfg.batch, m.last_channels, 1, 1});
  h = b.conv(h, "conv_head", head_features, 1, 1, 1, true);
  h = g.hardswish(h);
  m.features = g.reshape(h, {cfg.batch, head_features});
  m.taps.emplace_back("features", m.features);
  const bool head_trains = cfg.tune != Tune::None;
  m.head_w = b.param("classifier.weight", {cfg.num_classes, head_features}, head_trains);
  m.head_b = b.param("classifier.bias", {cfg.num_classes}, head_trains);
  m.logits = g.add_bias(g.matmul(m.features, m.head_w, false, true), m.head_b);
  m.taps.emplace_back("logits", m.logits);
  if (cfg.with_loss) {
    m.labels = g.input({cfg.batch}, "labels");
    m.loss = cfg.label_smoothing > 0.0f ? g.softmax_ce_ls(m.logits, m.labels, cfg.label_smoothing) : g.softmax_ce(m.logits, m.labels);
  }
  return m;
}

int64_t mobilenetv3_param_count(const MobileNetV3Model& m, bool trainable_only) {
  int64_t n = 0;
  for (const auto& [name, id] : m.params) {
    if (ends_with(name, ".running_mean") || ends_with(name, ".running_var")) continue;
    const Node& nd = m.g.node(id);
    if (trainable_only && !nd.trainable) continue;
    n += numel_of(nd.shape);
  }
  return n;
}

// ---- weights ---------------------------------------------------------------------------------------------------

namespace {

// Number of blocks of each stage and the layer layout (expand / SE present) are needed to translate torchvision names.
struct TvBlock { int stage, block; bool expand, se; };

std::vector<TvBlock> tv_blocks(const MobileNetV3Model& m) {
  std::vector<TvBlock> out;
  for (int s = 0; s < m.num_stages; ++s) {
    for (int b = 0;; ++b) {
      const std::string pre = "blocks." + std::to_string(s) + "." + std::to_string(b);
      const bool dw = m.params.count(pre + ".conv_dw.weight") != 0, cn = m.params.count(pre + ".conv.weight") != 0;
      if (!dw && !cn) break;
      if (cn) continue;  // the trunk's last conv is features.N below
      out.push_back({s, b, m.params.count(pre + ".conv_pw.weight") && m.params.count(pre + ".conv_pwl.weight") != 0, m.params.count(pre + ".se.conv_reduce.weight") != 0});
    }
  }
  return out;
}

}  // namespace

std::string torchvision_to_timm_name(const MobileNetV3Model& m, const std::string& tv) {
  static const char* kBn[] = {"weight", "bias", "running_mean", "running_var"};
  auto bn_tail = [&](const std::string& rest) -> std::string {  // rest = "<weight|bias|running_mean|running_var|num_batches_tracked>"
    for (const char* k : kBn) if (rest == k) return rest;
    return "";
  };
  if (tv == "classifier.0.weight") return "conv_head.weight";
  if (tv == "classifier.0.bias") return "conv_head.bias";
  if (tv == "classifier.3.weight") return "classifier.weight";
  if (tv == "classifier.3.bias") return "classifier.bias";
  if (tv.rfind("features.", 0) != 0) return "";
  const size_t p1 = tv.find('.', 9);
  if (p1 == std::string::npos) return "";
  const int fi = std::atoi(tv.substr(9, p1 - 9).c_str());
  const std::string rest = tv.substr(p1 + 1);
  if (fi == 0) {  // stem: features.0.0 conv, features.0.1 bn
    if (rest == "0.weight") return "conv_stem.weight";
    if (rest.rfind("1.", 0) == 0) { const std::string t = bn_tail(rest.substr(2)); return t.empty() ? "" : "bn1." + t; }
    return "";
  }
  const std::vector<TvBlock> blocks = tv_blocks(m);
  if (fi >= 1 && fi <= static_cast<int>(blocks.size())) {
    const TvBlock& b = blocks[static_cast<size_t>(fi - 1)];
    const std::string pre = "blocks." + std::to_string(b.stage) + "." + std::to_string(b.block) + ".";
    if (rest.rfind("block.", 0) != 0) return "";
    const std::string r2 = rest.substr(6);
    const size_t dot = r2.find('.');
    if (dot == std::string::npos) return "";
    const int li = std::atoi(r2.substr(0, dot).c_str());
    const std::string r3 = r2.substr(dot + 1);
    // layer order inside torchvision's block: [expand] depthwise [SE] project
    int idx = 0;
    const int expand_at = b.expand ? idx++ : -1;
    const int dw_at = idx++;
    const int se_at = b.se ? idx++ : -1;
    const int proj_at = idx++;
    auto conv_bn = [&](const std::string& conv, const std::string& bn) -> std::string {
      if (r3 == "0.weight") return pre + conv + ".weight";
      if (r3.rfind("1.", 0) == 0) { const std::string t = bn_tail(r3.substr(2)); return t.empty() ? "" : pre + bn + "." + t; }
      return "";
    };
    if (li == expand_at) return conv_bn("conv_pw", "bn1");
    if (li == dw_at) return b.expand ? conv_bn("conv_dw", "bn2") : conv_bn("conv_dw", "bn1");
    if (li == se_at) {
      if (r3 == "fc1.weight") return pre + "se.conv_reduce.weight";
      if (r3 == "fc1.bias") return pre + "se.conv_reduce.bias";
      if (r3 == "fc2.weight") return pre + "se.conv_expand.weight";
      if (r3 == "fc2.bias") return pre + "se.conv_expand.bias";
      return "";
    }
    if (li == proj_at) return b.expand ? conv_bn("conv_pwl", "bn3") : conv_bn("conv_pw", "bn2");
    return "";
  }
  if (fi == static_cast<int>(blocks.size()) + 1) {  // the trunk's last conv: timm blocks.{last}.0.conv / bn1
    const std::string pre = "blocks." + std::to_string(m.num_stages - 1) + ".0.";
    if (rest == "0.weight") return pre + "conv.weight";
    if (rest.rfind("1.", 0) == 0) { const std::string t = bn_tail(rest.substr(2)); return t.empty() ? "" : pre + "bn1." + t; }
  }
  return "";
}

bool is_torchvision_checkpoint(const io::SafetensorsFile& file) { return file.has("features.0.0.weight") && !file.has("conv_stem.weight"); }

int checkpoint_head_features(const io::SafetensorsFile& file) {
  // timm: conv_head is a 1x1 Conv2d [H, C, 1, 1]; torchvision: classifier.0 is a Linear [H, C] on the pooled vector
  const bool tv = is_torchvision_checkpoint(file);
  const auto it = file.tensors().find(tv ? "classifier.0.weight" : "conv_head.weight");
  if (it == file.tensors().end()) return 0;
  const std::vector<int64_t>& sh = it->second.shape;
  if (sh.size() != (tv ? 2u : 4u) || sh[0] < 1 || sh[0] > 65536) return 0;
  return static_cast<int>(sh[0]);
}

void adapt_config_to_checkpoint(MobileNetV3Config& cfg, const io::SafetensorsFile& file) {
  const int h = checkpoint_head_features(file);
  if (h > 0) cfg.head_features = h;
  cfg.bn_eps = is_torchvision_checkpoint(file) ? kTorchvisionBnEps : kTimmBnEps;
}

std::vector<std::string> load_mobilenetv3(const MobileNetV3Model& m, const io::SafetensorsFile& file, const SetParam& set, LoadOptions* opt) {
  const bool skip_head = opt && opt->skip_head;
  // Decide the naming: torchvision files carry "features." tensors, timm files "conv_stem.weight".
  const bool tv = is_torchvision_checkpoint(file);
  if (opt) opt->torchvision = tv;
  if (!tv && !file.has("conv_stem.weight"))
    throw std::runtime_error("checkpoint has no conv_stem.weight (timm naming) and no features.0.0.weight (torchvision naming): not a MobileNetV3 checkpoint");

  // name in the file -> name of the model tensor
  std::map<std::string, std::string> file_to_model;
  std::set<std::string> ignored;
  for (const auto& [fname, info] : file.tensors()) {
    if (ends_with(fname, ".num_batches_tracked") || fname == "num_batches_tracked") { ignored.insert(fname); continue; }
    std::string mname = fname;
    if (tv) {
      mname = torchvision_to_timm_name(m, fname);
      if (mname.empty()) throw std::runtime_error("checkpoint tensor " + fname + " has no counterpart in this MobileNetV3 (another architecture?)");
    }
    if (skip_head && (mname == "classifier.weight" || mname == "classifier.bias")) { ignored.insert(fname); continue; }
    if (!m.params.count(mname)) throw std::runtime_error("checkpoint tensor " + fname + " does not exist in this MobileNetV3 (" + m.cfg.arch + ", width " + std::to_string(m.cfg.channel_multiplier) +
                                                          "): wrong variant? (e.g. a small checkpoint with a large config)");
    file_to_model[mname] = fname;
  }
  std::vector<std::string> loaded;
  for (const auto& [name, id] : m.params) {
    if (skip_head && (name == "classifier.weight" || name == "classifier.bias")) continue;
    auto it = file_to_model.find(name);
    if (it == file_to_model.end()) throw std::runtime_error("checkpoint is missing tensor " + name + (tv ? " (torchvision naming)" : ""));
    const io::TensorInfo& ti = file.tensors().at(it->second);
    const auto& want = m.g.node(id).shape;
    // torchvision stores conv_head as a Linear [out, in]; the same numbers as the 1x1 conv [out, in, 1, 1]
    const bool lin_vs_conv = tv && name == "conv_head.weight" && ti.shape.size() == 2 && want.size() == 4 && ti.shape[0] == want[0] && ti.shape[1] == want[1];
    if (ti.shape != want && !lin_vs_conv) {
      std::string hint;
      if (name == "classifier.weight" && ti.shape.size() == 2 && want.size() == 2 && ti.shape[0] == want[0])
        hint = " (the same number of classes but " + std::to_string(ti.shape[1]) + " input features instead of " + std::to_string(want[1]) + ": a head of another backbone, or a config.json whose num_features is not the conv_head width)";
      else if (name == "classifier.weight" || name == "classifier.bias")
        hint = " (a different number of classes? load with a new head instead)";
      throw std::runtime_error("checkpoint tensor " + it->second + " has shape " + dims(ti.shape) + " but the model expects " + dims(want) + hint);
    }
    if (ti.dtype != "F32" && ti.dtype != "F16" && ti.dtype != "BF16") throw std::runtime_error("checkpoint tensor " + it->second + " has unsupported dtype " + ti.dtype);
    Tensor t = file.load(it->second);
    if (lin_vs_conv) t = Tensor(want, std::vector<float>(t.data(), t.data() + t.numel()));
    for (size_t i = 0; i < t.numel(); ++i)
      if (!std::isfinite(t[i])) throw std::runtime_error("checkpoint tensor " + it->second + " contains NaN or infinity");
    set(id, t);
    loaded.push_back(name);
  }
  return loaded;
}

void init_mobilenetv3_head(Tensor& weight, Tensor& bias, uint64_t seed) {
  if (weight.rank() != 2 || bias.rank() != 1 || bias.dim(0) != weight.dim(0)) throw std::runtime_error("init_mobilenetv3_head: weight must be [classes, features] and bias [classes]");
  const double range = 1.0 / std::sqrt(static_cast<double>(weight.dim(0) + weight.dim(1)));  // timm efficientnet_init_weights for Linear
  const Tensor r = Tensor::randn(weight.shape(), seed * 7919 + 13, 1.0f);
  for (size_t i = 0; i < weight.numel(); ++i) {
    // randn -> uniform(-1,1) through the normal CDF so the head is uniform like timm's
    const double u = 0.5 * std::erfc(-static_cast<double>(r[i]) / std::sqrt(2.0));
    weight[i] = static_cast<float>((2.0 * u - 1.0) * range);
  }
  for (size_t i = 0; i < bias.numel(); ++i) bias[i] = 0.0f;
}

void init_mobilenetv3_random(const MobileNetV3Model& m, const SetParam& set, uint64_t seed) {
  uint64_t k = seed * 1000003ull;
  for (const auto& [name, id] : m.params) {
    const Node& n = m.g.node(id);
    ++k;
    if (name == "classifier.weight") {
      Tensor w(n.shape), b({n.shape[0]});
      init_mobilenetv3_head(w, b, k);
      set(id, w);
    } else if (ends_with(name, ".running_var") || (ends_with(name, ".weight") && n.shape.size() == 1)) {
      set(id, Tensor(n.shape, 1.0f));
    } else if (n.shape.size() == 4) {  // conv weight [out, in/groups, k, k]
      const double fan_out = static_cast<double>(n.shape[0]) * static_cast<double>(n.shape[2]) * static_cast<double>(n.shape[3]);
      // a depthwise weight has in/groups == 1, so groups == out and fan_out / groups == k*k (timm's fix_group_fanout)
      const double groups = n.shape[1] == 1 ? static_cast<double>(n.shape[0]) : 1.0;
      set(id, Tensor::randn(n.shape, k, static_cast<float>(std::sqrt(2.0 / (fan_out / groups)))));
    } else {
      set(id, Tensor(n.shape, 0.0f));  // biases, running means
    }
  }
}

void save_mobilenetv3(const std::string& path, const MobileNetV3Model& m, const GetParam& get, bool with_head) {
  std::vector<std::pair<std::string, Tensor>> ts;
  for (const auto& [name, id] : m.params) {
    if (!with_head && (name == "classifier.weight" || name == "classifier.bias")) continue;
    ts.emplace_back(name, get(id));
  }
  io::write_safetensors(path, ts);
}

}  // namespace aic::nn
