#include "nn/imgnets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "io/safetensors.h"

namespace aic::nn {

const char* imgnet_kind_name(ImgNetKind k) {
  switch (k) {
    case ImgNetKind::Fsrcnn: return "fsrcnn";
    case ImgNetKind::Espcn: return "espcn";
    case ImgNetKind::Dncnn: return "dncnn";
    case ImgNetKind::Unet: return "unet";
  }
  return "?";
}
bool parse_imgnet_kind(const std::string& s, ImgNetKind* k) {
  for (ImgNetKind c : {ImgNetKind::Fsrcnn, ImgNetKind::Espcn, ImgNetKind::Dncnn, ImgNetKind::Unet}) {
    if (s == imgnet_kind_name(c)) { *k = c; return true; }
  }
  return false;
}
const char* imgloss_name(ImgLoss l) {
  switch (l) {
    case ImgLoss::L2: return "l2";
    case ImgLoss::L1: return "l1";
    case ImgLoss::Huber: return "huber";
    case ImgLoss::CrossEntropy: return "ce";
    case ImgLoss::Bce: return "bce";
  }
  return "?";
}
bool parse_imgloss(const std::string& s, ImgLoss* l) {
  for (ImgLoss c : {ImgLoss::L2, ImgLoss::L1, ImgLoss::Huber, ImgLoss::CrossEntropy, ImgLoss::Bce}) {
    if (s == imgloss_name(c)) { *l = c; return true; }
  }
  return false;
}

int ImgNetConfig::receptive_radius() const {
  switch (kind) {
    case ImgNetKind::Fsrcnn: return 2 + m + (4 + scale - 1) / scale;  // 5x5, m x 3x3, 9x9 stride `scale` deconvolution
    case ImgNetKind::Espcn: return 2 + 1 + 1;
    case ImgNetKind::Dncnn: return depth;
    case ImgNetKind::Unet: {
      // Conservative bound of how far (in input pixels) a pixel's value can travel: every 3x3 conv at resolution 2^i adds 2^i,
      // every 2x2 pool adds 2^(i-1) and every upsampling one coarse pixel.
      int r = 2;
      for (int i = 1; i <= levels; ++i) r += (1 << (i - 1)) + (1 << (i + 1));
      for (int j = 1; j <= levels; ++j) r += (1 << (levels - j + 1)) + 2 * (1 << (levels - j));
      return r;
    }
  }
  return 0;
}

ImgNetConfig imgnet_preset(const std::string& name) {
  ImgNetConfig c;
  if (name == "fsrcnn") { c.kind = ImgNetKind::Fsrcnn; c.d = 56; c.s = 12; c.m = 4; }
  else if (name == "fsrcnn-s") { c.kind = ImgNetKind::Fsrcnn; c.d = 32; c.s = 5; c.m = 1; }
  else if (name == "espcn") { c.kind = ImgNetKind::Espcn; }
  else if (name == "dncnn") { c.kind = ImgNetKind::Dncnn; c.depth = 17; }
  else if (name == "dncnn-b") { c.kind = ImgNetKind::Dncnn; c.depth = 20; }
  else if (name == "unet") { c.kind = ImgNetKind::Unet; c.loss = ImgLoss::CrossEntropy; c.height = c.width = 64; }
  else if (name == "unet-small") { c.kind = ImgNetKind::Unet; c.base = 16; c.loss = ImgLoss::CrossEntropy; c.height = c.width = 64; }
  else throw std::runtime_error("unknown network '" + name + "' (fsrcnn, fsrcnn-s, espcn, dncnn, dncnn-b, unet, unet-small)");
  return c;
}

namespace {

void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
void range(const char* what, int v, int lo, int hi) {
  need(v >= lo && v <= hi, std::string(what) + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got " + std::to_string(v));
}

int largest_divisor_le(int c, int limit) {
  for (int g = std::min(c, std::max(limit, 1)); g >= 1; --g) if (c % g == 0) return g;
  return 1;
}

}  // namespace

void validate_imgnet_config(const ImgNetConfig& c) {
  range("batch", c.batch, 1, 4096);
  range("height", c.height, 1, 16384);
  range("width", c.width, 1, 16384);
  range("channels", c.channels, 1, 64);
  need(std::isfinite(c.huber_delta) && c.huber_delta > 0, "huber_delta must be positive");
  need(std::isfinite(c.bn_eps) && c.bn_eps >= 0, "bn_eps must be >= 0");
  const double px = static_cast<double>(c.batch) * c.channels * c.height * c.width * c.out_scale() * c.out_scale();
  need(px < 4e8, "image batch too large (" + std::to_string(c.batch) + " x " + std::to_string(c.channels) + " x " + std::to_string(c.height) + " x " +
                     std::to_string(c.width) + "): reduce batch or size");
  switch (c.kind) {
    case ImgNetKind::Fsrcnn:
      range("d", c.d, 1, 1024); range("s", c.s, 1, 1024); range("m", c.m, 0, 64); range("scale", c.scale, 1, 8);
      break;
    case ImgNetKind::Espcn:
      range("f1", c.f1, 1, 1024); range("f2", c.f2, 1, 1024); range("scale", c.scale, 1, 8);
      break;
    case ImgNetKind::Dncnn:
      range("depth", c.depth, 3, 64); range("features", c.features, 1, 1024);
      break;
    case ImgNetKind::Unet:
      range("levels", c.levels, 1, 6); range("base", c.base, 1, 512); range("classes", c.classes, 1, 1024); range("gn_groups", c.gn_groups, 1, 256);
      need(c.height % (1 << c.levels) == 0 && c.width % (1 << c.levels) == 0,
           "U-Net with " + std::to_string(c.levels) + " levels needs height and width that are multiples of " + std::to_string(1 << c.levels) + ", got " +
               std::to_string(c.height) + "x" + std::to_string(c.width) + " (tile or pad the image)");
      break;
  }
  if (c.is_sr() || c.kind == ImgNetKind::Dncnn) need(c.loss == ImgLoss::L2 || c.loss == ImgLoss::L1 || c.loss == ImgLoss::Huber, std::string(imgnet_kind_name(c.kind)) + " is trained with l2, l1 or huber");
  else {
    need(c.loss == ImgLoss::CrossEntropy || c.loss == ImgLoss::Bce, "the U-Net is trained with ce or bce");
    need(c.loss != ImgLoss::CrossEntropy || c.classes >= 2, "cross entropy needs at least 2 classes (use bce for one)");
  }
  need(!c.base_input || c.is_sr(), "base_input (global residual) exists for the super-resolution nets only");
}

// ---- config <-> JSON ------------------------------------------------------------------------------------------------

std::string imgnet_config_to_json(const ImgNetConfig& c) {
  char b[1000];
  std::snprintf(b, sizeof b,
                "{\"net\": \"%s\", \"batch\": %d, \"height\": %d, \"width\": %d, \"channels\": %d, \"loss\": \"%s\", \"huber_delta\": %.9g, \"base_input\": %s, "
                "\"d\": %d, \"s\": %d, \"m\": %d, \"scale\": %d, \"f1\": %d, \"f2\": %d, \"tanh\": %s, \"depth\": %d, \"features\": %d, "
                "\"head_bias\": %s, \"body_bias\": %s, \"tail_bias\": %s, \"unet_base\": %d, \"levels\": %d, \"classes\": %d, \"bilinear\": %s, "
                "\"align_corners\": %s, \"norm\": \"%s\", \"gn_groups\": %d, \"bn_eps\": %.9g}",
                imgnet_kind_name(c.kind), c.batch, c.height, c.width, c.channels, imgloss_name(c.loss), static_cast<double>(c.huber_delta), c.base_input ? "true" : "false", c.d, c.s,
                c.m, c.scale, c.f1, c.f2, c.tanh_act ? "true" : "false", c.depth, c.features, c.head_bias ? "true" : "false", c.body_bias ? "true" : "false",
                c.tail_bias ? "true" : "false", c.base, c.levels, c.classes, c.bilinear ? "true" : "false", c.align_corners ? "true" : "false", c.norm == UnetNorm::Batch ? "batch" : "group", c.gn_groups,
                static_cast<double>(c.bn_eps));
  return b;
}

ImgNetConfig imgnet_config_from_json(const io::Json& j) {
  need(j.type == io::Json::Type::Obj, "network config: a JSON object is required");
  ImgNetConfig c;
  auto str = [&](const char* k, const std::string& d) {
    const io::Json* v = j.get(k);
    if (!v) return d;
    need(v->type == io::Json::Type::Str, std::string("network config: \"") + k + "\" must be a string");
    return v->s;
  };
  auto num = [&](const char* k, double d) {
    const io::Json* v = j.get(k);
    if (!v) return d;
    need(v->type == io::Json::Type::Num && std::isfinite(v->n), std::string("network config: \"") + k + "\" must be a number");
    return v->n;
  };
  auto integer = [&](const char* k, int d) {
    const double v = num(k, d);
    need(v == std::floor(v) && std::fabs(v) < 1e9, std::string("network config: \"") + k + "\" must be an integer");
    return static_cast<int>(v);
  };
  auto flag = [&](const char* k, bool d) {
    const io::Json* v = j.get(k);
    if (!v) return d;
    need(v->type == io::Json::Type::Bool, std::string("network config: \"") + k + "\" must be true or false");
    return v->b;
  };
  need(parse_imgnet_kind(str("net", "fsrcnn"), &c.kind), "network config: unknown \"net\"");
  c.batch = integer("batch", c.batch); c.height = integer("height", c.height); c.width = integer("width", c.width); c.channels = integer("channels", c.channels);
  c.loss = c.kind == ImgNetKind::Unet ? ImgLoss::CrossEntropy : ImgLoss::L2;
  need(parse_imgloss(str("loss", imgloss_name(c.loss)), &c.loss), "network config: unknown \"loss\"");
  c.huber_delta = static_cast<float>(num("huber_delta", c.huber_delta));
  c.base_input = flag("base_input", false);
  c.d = integer("d", c.d); c.s = integer("s", c.s); c.m = integer("m", c.m); c.scale = integer("scale", c.scale);
  c.f1 = integer("f1", c.f1); c.f2 = integer("f2", c.f2); c.tanh_act = flag("tanh", true);
  c.depth = integer("depth", c.depth); c.features = integer("features", c.features);
  c.head_bias = flag("head_bias", true); c.body_bias = flag("body_bias", false); c.tail_bias = flag("tail_bias", true);
  c.base = integer("unet_base", c.base); c.levels = integer("levels", c.levels); c.classes = integer("classes", c.classes); c.bilinear = flag("bilinear", true); c.align_corners = flag("align_corners", true);
  const std::string norm = str("norm", "batch");
  need(norm == "batch" || norm == "group", "network config: \"norm\" must be batch or group");
  c.norm = norm == "batch" ? UnetNorm::Batch : UnetNorm::Group;
  c.gn_groups = integer("gn_groups", c.gn_groups);
  c.bn_eps = static_cast<float>(num("bn_eps", c.bn_eps));
  validate_imgnet_config(c);
  return c;
}

// ---- graph builders ---------------------------------------------------------------------------------------------------

int subpixel_deconv(Graph& g, int x, int w, int bias, int scale) {
  constexpr int K = 9, P = 4;
  const std::vector<int64_t> ws = g.node(w).shape;
  if (ws.size() != 4 || ws[2] != K || ws[3] != K) throw std::invalid_argument("subpixel_deconv: the weight must be [D, C, 9, 9]");
  if (scale < 1) throw std::invalid_argument("subpixel_deconv: scale must be >= 1");
  if (scale == 1) return g.conv_transpose2d(x, w, bias, 1, 1, P, P, 0, 0, 1, 1, 1);
  const int s = scale;
  const int64_t D = ws[0], C = ws[1];
  // Output pixel o = s*q + r takes x[q - j] * w[s*j + r + P] for every j with 0 <= s*j + r + P < K: j in [j_lo, j_hi] over all
  // phases r, i.e. a T-tap convolution along each axis (taps u = -j) whose kernel for phase r is the s-strided sub-kernel.
  const auto floor_div = [](int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };
  const int j_hi = floor_div(P, s);                 // phase 0 reaches furthest to the positive side
  const int j_lo = -floor_div(P + s - 1, s);        // ceil((-(s-1) - P) / s): phase s-1 reaches furthest to the negative side
  const int T = j_hi - j_lo + 1;
  const int left = -(s * j_lo + P);                 // ext[e] = w[e - left], e = (j - j_lo) * s + r
  const int right = T * s - K - left;
  if (left < 0 || right < 0) throw std::logic_error("subpixel_deconv: inconsistent polyphase geometry");
  // The gather ops (flip, permute) take at most 5 axes: the kernel is rebuilt one spatial axis at a time.
  int k = g.pad_const(w, {{0, 0}, {0, 0}, {left, right}, {left, right}});  // [D, C, T*s, T*s]
  k = g.reshape(k, {D, C, T, s, static_cast<int64_t>(T) * s});               // d, c, j - j_lo, r_h, (j - j_lo, r_w)
  k = g.flip(k, 2);                                                         // tap t_h = j_hi - j (u = -j ascending)
  k = g.permute(k, {1, 3, 0, 2, 4});                                        // c, r_h, d, t_h, (j - j_lo, r_w)
  k = g.reshape(k, {C * s, D, T, T, s});                                    // (c, r_h), d, t_h, j - j_lo, r_w
  k = g.flip(k, 3);                                                         // t_w
  k = g.permute(k, {0, 4, 1, 2, 3});                                        // (c, r_h), r_w, d, t_h, t_w
  k = g.reshape(k, {C * s * s, D, T, T});                                   // output channel c*s*s + r_h*s + r_w (pixel_shuffle order)
  int b = g.reshape(bias, {C, 1});
  b = g.reshape(g.expand(b, {C, static_cast<int64_t>(s) * s}), {C * s * s});
  // taps cover x[q - j_hi .. q - j_lo]: pad j_hi before and -j_lo after so the output keeps H x W.
  return g.pixel_shuffle(g.conv2d_pad(x, k, b, 1, 1, j_hi, -j_lo, j_hi, -j_lo, 1, 1, 1), s);
}

namespace {

struct Builder {
  ImgNetModel& m;
  Graph& g;
  const ImgNetConfig& cfg;

  int param(const std::string& name, std::vector<int64_t> shape, ParamRole role, int64_t fan_in = 1, int64_t fan_out = 1, bool trainable = true) {
    const int id = g.param(std::move(shape), name, trainable);
    m.params[name] = id;
    m.infos.push_back({name, id, role, fan_in, fan_out});
    return id;
  }

  int conv(const std::string& name, int x, int cout, int k, bool bias, int pad = -1) {
    const int64_t cin = g.node(x).shape[1];
    if (pad < 0) pad = k / 2;
    const int w = param(name + ".weight", {cout, cin, k, k}, ParamRole::ConvWeight, cin * k * k, static_cast<int64_t>(cout) * k * k);
    const int b = bias ? param(name + ".bias", {cout}, ParamRole::ConvBias) : -1;
    return g.conv2d_ex(x, w, b, 1, 1, pad, pad, 1, 1, 1);
  }

  // PReLU with one slope per channel: relu(x) + a * (x - relu(x)) (a broadcast over N, H, W; the gradient of `a` sums over them).
  int prelu(const std::string& name, int x) {
    const int64_t C = g.node(x).shape[1];
    const int a = param(name + ".weight", {C}, ParamRole::PreluSlope);
    const int r = g.relu(x);
    return g.add(r, g.bmul(g.reshape(a, {1, C, 1, 1}), g.sub(x, r)));
  }

  int norm(const std::string& name, int x) {
    const int64_t C = g.node(x).shape[1];
    const int gamma = param(name + ".weight", {C}, ParamRole::NormGamma);
    const int beta = param(name + ".bias", {C}, ParamRole::NormBeta);
    if (cfg.kind == ImgNetKind::Unet && cfg.norm == UnetNorm::Group) return g.groupnorm(x, gamma, beta, largest_divisor_le(static_cast<int>(C), cfg.gn_groups), cfg.bn_eps);
    const int rm = param(name + ".running_mean", {C}, ParamRole::NormRunningMean, 1, 1, false);
    const int rv = param(name + ".running_var", {C}, ParamRole::NormRunningVar, 1, 1, false);
    if (!cfg.training) return g.batchnorm2d(x, gamma, beta, rm, rv, cfg.bn_eps);
    int stats = -1;
    const int y = g.batchnorm2d_train(x, gamma, beta, cfg.bn_eps, &stats);
    m.bn_stats.push_back({stats, rm, rv});
    return y;
  }

  // U-Net DoubleConv: conv3x3, norm, relu, conv3x3, norm, relu (no conv bias: the norm shifts).
  int double_conv(const std::string& p, int x, int mid, int out) {
    int h = g.relu(norm(p + ".double_conv.1", conv(p + ".double_conv.0", x, mid, 3, false)));
    return g.relu(norm(p + ".double_conv.4", conv(p + ".double_conv.3", h, out, 3, false)));
  }
};

void build_fsrcnn_net(Builder& b, ImgNetModel& m) {
  const ImgNetConfig& c = m.cfg;
  Graph& g = m.g;
  int h = b.prelu("first_part.1", b.conv("first_part.0", m.input, c.d, 5, true));
  h = b.prelu("mid_part.1", b.conv("mid_part.0", h, c.s, 1, true));
  for (int i = 0; i < c.m; ++i) h = b.prelu("mid_part." + std::to_string(3 + 2 * i), b.conv("mid_part." + std::to_string(2 + 2 * i), h, c.s, 3, true));
  h = b.prelu("mid_part." + std::to_string(3 + 2 * c.m), b.conv("mid_part." + std::to_string(2 + 2 * c.m), h, c.d, 1, true));
  const int w = b.param("last_part.weight", {c.d, c.channels, 9, 9}, ParamRole::DeconvWeight, static_cast<int64_t>(c.d) * 81, static_cast<int64_t>(c.channels) * 81);
  const int bias = b.param("last_part.bias", {c.channels}, ParamRole::DeconvBias);
  m.pred = subpixel_deconv(g, h, w, bias, c.scale);
}

void build_espcn_net(Builder& b, ImgNetModel& m) {
  const ImgNetConfig& c = m.cfg;
  Graph& g = m.g;
  auto act = [&](int x) { return c.tanh_act ? g.tanh(x) : g.relu(x); };
  int h = act(b.conv("first_part.0", m.input, c.f1, 5, true));
  h = act(b.conv("first_part.2", h, c.f2, 3, true));
  h = b.conv("last_part.0", h, c.channels * c.scale * c.scale, 3, true);
  m.pred = c.scale == 1 ? h : g.pixel_shuffle(h, c.scale);
}

void build_dncnn_net(Builder& b, ImgNetModel& m) {
  const ImgNetConfig& c = m.cfg;
  Graph& g = m.g;
  int h = g.relu(b.conv("dncnn.0", m.input, c.features, 3, c.head_bias));
  for (int k = 0; k < c.depth - 2; ++k) {
    h = g.relu(b.norm("dncnn." + std::to_string(3 + 3 * k), b.conv("dncnn." + std::to_string(2 + 3 * k), h, c.features, 3, c.body_bias)));
  }
  m.pred = b.conv("dncnn." + std::to_string(3 * c.depth - 4), h, c.channels, 3, c.tail_bias);  // predicted noise
}

void build_unet_net(Builder& b, ImgNetModel& m) {
  const ImgNetConfig& c = m.cfg;
  Graph& g = m.g;
  const int L = c.levels, f = c.bilinear ? 2 : 1;
  auto ch = [&](int i) { return c.base << i; };
  std::vector<int> skip;  // skip[i]: output of the encoder at resolution 2^-i
  int x = b.double_conv("inc", m.input, ch(0), ch(0));
  skip.push_back(x);
  for (int i = 1; i <= L; ++i) {
    const int out = i == L ? ch(L) / f : ch(i);
    x = b.double_conv("down" + std::to_string(i) + ".maxpool_conv.1", g.maxpool2(x), out, out);
    skip.push_back(x);
  }
  for (int j = 1; j <= L; ++j) {
    const int s = L - j;                                    // resolution index of the skip connection
    const int out = j == L ? ch(0) : ch(s) / f;
    const std::string p = "up" + std::to_string(j);
    int up;
    const std::vector<int64_t> sh = g.node(x).shape;
    if (c.bilinear) {
      up = g.upsample_bilinear2d(x, static_cast<int>(sh[2]) * 2, static_cast<int>(sh[3]) * 2, c.align_corners);
    } else {
      const int64_t cin = sh[1];
      const int w = b.param(p + ".up.weight", {cin, cin / 2, 2, 2}, ParamRole::DeconvWeight, cin * 4, (cin / 2) * 4);
      const int bias = b.param(p + ".up.bias", {cin / 2}, ParamRole::DeconvBias);
      up = g.conv_transpose2d(x, w, bias, 2, 2, 0, 0, 0, 0, 1, 1, 1);
    }
    const int cat = g.concat({skip[static_cast<size_t>(s)], up}, 1);
    const int64_t cc = g.node(cat).shape[1];
    x = b.double_conv(p + ".conv", cat, c.bilinear ? static_cast<int>(cc / 2) : out, out);
  }
  m.pred = b.conv("outc.conv", x, c.classes, 1, true, 0);  // logits
}

}  // namespace

std::vector<int> ImgNetModel::keep() const {
  std::vector<int> k{result};
  if (pred != result) k.push_back(pred);
  for (const BatchNormStatsRef& b : bn_stats) k.push_back(b.stats);
  return k;
}

ImgNetModel build_imgnet(const ImgNetConfig& cfg) {
  validate_imgnet_config(cfg);
  ImgNetModel m;
  m.cfg = cfg;
  Graph& g = m.g;
  const ImgNetConfig& c = m.cfg;
  Builder b{m, g, c};
  m.input = g.input({c.batch, c.channels, c.height, c.width}, "x");
  switch (c.kind) {
    case ImgNetKind::Fsrcnn: build_fsrcnn_net(b, m); break;
    case ImgNetKind::Espcn: build_espcn_net(b, m); break;
    case ImgNetKind::Dncnn: build_dncnn_net(b, m); break;
    case ImgNetKind::Unet: build_unet_net(b, m); break;
  }
  const std::vector<int64_t> out_shape = g.node(m.pred).shape;
  if (c.is_sr()) {
    need(out_shape == std::vector<int64_t>({c.batch, c.channels, static_cast<int64_t>(c.height) * c.scale, static_cast<int64_t>(c.width) * c.scale}),
         "internal error: super-resolution output shape is not scale * input");
    if (c.base_input) {
      m.base = g.input(out_shape, "base");
      m.result = g.add(m.pred, m.base);
    } else {
      m.result = m.pred;
    }
  } else if (c.kind == ImgNetKind::Dncnn) {
    m.result = g.sub(m.input, m.pred);
  } else {
    m.result = m.pred;
  }
  if (!c.with_loss) return m;
  const int64_t N = c.batch, H = c.height, W = c.width;
  if (c.kind == ImgNetKind::Unet) {
    if (c.loss == ImgLoss::CrossEntropy) {
      m.target = g.input({N * H * W}, "labels");
      const int rows = g.reshape(g.permute(m.result, {0, 2, 3, 1}), {N * H * W, c.classes});
      m.loss = g.softmax_ce_ls(rows, m.target, 0.0f);
    } else {
      // BCE with an ignore marker. sigmoid(x) = softmax([-x/2, x/2])[1], so the BCE of a 0 / 1 target t is exactly the 2-class cross
      // entropy of the row [-x/2, x/2] with label t, and softmax_ce_ls already has the conventions a segmentation loss needs: a label
      // outside [0, 2) (the -1 of a void pixel) is ignored, the mean runs over the valid rows only, and a batch without any valid
      // row has loss 0 and gradient 0. (The fused bce_with_logits op averages over every element and takes soft targets, negative
      // ones included, so it cannot carry an ignore marker.) The targets must be exactly 0, 1 or -1.
      m.target = g.input({N, c.classes, H, W}, "targets");
      const int64_t R = N * c.classes * H * W;
      const int col = g.reshape(m.result, {R, 1});
      const int rows = g.concat({g.scale(col, -0.5f), g.scale(col, 0.5f)}, 1);
      m.loss = g.softmax_ce_ls(rows, g.reshape(m.target, {R}), 0.0f);
    }
  } else {
    m.target = g.input(g.node(m.result).shape, "target");
    if (c.loss == ImgLoss::L2) m.loss = g.mse(m.result, m.target);
    else if (c.loss == ImgLoss::L1) m.loss = g.smooth_l1(m.result, m.target, 0.0f);  // beta 0 = plain L1
    else m.loss = g.huber_loss(m.result, m.target, c.huber_delta);
  }
  return m;
}

// ---- initialisation -----------------------------------------------------------------------------------------------------

std::map<std::string, Tensor> init_imgnet_params(const ImgNetModel& m, uint64_t seed) {
  std::map<std::string, Tensor> out;
  uint64_t k = 0;
  for (const ParamInfo& p : m.infos) {
    const std::vector<int64_t>& shape = m.g.node(p.node).shape;
    const uint64_t s = seed * 1000003ull + (++k) * 7919ull;
    switch (p.role) {
      case ParamRole::ConvWeight: {
        // He-normal on the fan-in; tanh nets (ESPCN) use the LeCun scale 1/fan_in; the DnCNN tail starts small so that the
        // untrained network is "predict no noise" and the denoising has to be learnt on top of the identity.
        double var = 2.0 / static_cast<double>(p.fan_in);
        if (m.cfg.kind == ImgNetKind::Espcn && m.cfg.tanh_act) var = 1.0 / static_cast<double>(p.fan_in);
        float gain = 1.0f;
        if (m.cfg.kind == ImgNetKind::Dncnn && p.name == "dncnn." + std::to_string(3 * m.cfg.depth - 4) + ".weight") gain = 0.05f;
        out[p.name] = Tensor::randn(shape, s, static_cast<float>(std::sqrt(var)) * gain);
        break;
      }
      case ParamRole::DeconvWeight:
        out[p.name] = Tensor::randn(shape, s, m.cfg.kind == ImgNetKind::Fsrcnn ? 0.001f : static_cast<float>(std::sqrt(1.0 / static_cast<double>(p.fan_in))));
        break;
      case ParamRole::PreluSlope: out[p.name] = Tensor(shape, 0.25f); break;
      case ParamRole::NormGamma: case ParamRole::NormRunningVar: out[p.name] = Tensor(shape, 1.0f); break;
      case ParamRole::ConvBias: case ParamRole::DeconvBias: case ParamRole::NormBeta: case ParamRole::NormRunningMean: out[p.name] = Tensor(shape, 0.0f); break;
    }
  }
  return out;
}

// ---- checkpoints ---------------------------------------------------------------------------------------------------------

std::string NameMap::apply(const std::string& n) const {
  auto it = exact.find(n);
  if (it != exact.end()) return it->second;
  for (const auto& [from, to] : prefixes) {
    if (!from.empty() && n.compare(0, from.size(), from) == 0) return to + n.substr(from.size());
  }
  return n;
}

NameMap parse_name_map(const std::string& text) {
  const io::Json j = io::parse_json(text);
  need(j.type == io::Json::Type::Obj, "name map: a JSON object {\"exact\": {...}, \"prefix\": {...}} is required");
  NameMap nm;
  for (const char* key : {"exact", "prefix"}) {
    const io::Json* o = j.get(key);
    if (!o) continue;
    need(o->type == io::Json::Type::Obj, std::string("name map: \"") + key + "\" must be an object of strings");
    for (const io::Member& mem : o->o) {
      need(mem.second.type == io::Json::Type::Str, std::string("name map: the value of \"") + mem.first + "\" must be a string");
      if (std::string(key) == "exact") nm.exact[mem.first] = mem.second.s;
      else nm.prefixes.emplace_back(mem.first, mem.second.s);
    }
  }
  return nm;
}

NameMap name_map_preset(const std::string& name) {
  NameMap nm;
  if (name.empty() || name == "none") return nm;
  if (name == "kair") { nm.prefixes.emplace_back("model.", "dncnn."); return nm; }
  throw std::runtime_error("unknown name map preset '" + name + "' (none, kair); or pass a JSON file");
}

std::string WeightReport::text() const {
  auto list = [](const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 8; ++i) s += (i ? ", " : "") + v[i];
    if (v.size() > 8) s += ", ... (" + std::to_string(v.size()) + " in all)";
    return s;
  };
  std::string t;
  if (!missing.empty()) t += "not in the file (defaults kept): " + list(missing) + ". ";
  if (!unexpected.empty()) t += "in the file but unused: " + list(unexpected) + ". ";
  if (!hint.empty()) t += hint + ". ";
  return t.empty() ? "every tensor matched" : t;
}

std::map<std::string, Tensor> read_imgnet_weights(const ImgNetModel& m, const std::string& path, const NameMap& names, WeightReport* report) {
  const io::SafetensorsFile f(path);
  std::map<std::string, std::string> file_of;  // model name -> checkpoint name
  std::vector<std::string> unexpected, unused_biases, unused_bias_names;
  // the names a checkpoint tensor may stand for, in the order they are tried: through the name map, then without a leading wrapper prefix
  auto candidates = [&](const std::string& nm) {
    std::vector<std::string> c{names.apply(nm)};
    for (const char* pre : {"module.", "model.", "net."}) {
      const std::string p = pre;
      if (nm.compare(0, p.size(), p) == 0) c.push_back(names.apply(nm.substr(p.size())));
    }
    return c;
  };
  auto is_bias_of_biasless_conv = [&](const std::string& cand) {
    if (cand.size() <= 5 || cand.compare(cand.size() - 5, 5, ".bias") != 0) return false;
    const auto w = m.params.find(cand.substr(0, cand.size() - 5) + ".weight");
    if (w == m.params.end()) return false;
    for (const ParamInfo& pi : m.infos) if (pi.node == w->second) return pi.role == ParamRole::ConvWeight || pi.role == ParamRole::DeconvWeight;
    return false;
  };
  for (const auto& [nm, info] : f.tensors()) {
    (void)info;
    if (nm.size() >= 19 && nm.compare(nm.size() - 19, 19, "num_batches_tracked") == 0) continue;
    std::string cand;
    const std::vector<std::string> options = candidates(nm);
    for (const std::string& o : options) if (m.params.count(o)) { cand = o; break; }
    if (cand.empty()) {
      unexpected.push_back(nm);
      for (const std::string& o : options) if (is_bias_of_biasless_conv(o)) { unused_biases.push_back(nm); unused_bias_names.push_back(o); break; }
      continue;
    }
    // (not need(cond, msg-with-file_of[cand]): the message would be built first on some compilers and operator[] would insert the key)
    if (const auto dup = file_of.find(cand); dup != file_of.end()) throw std::runtime_error("two checkpoint tensors map to '" + cand + "': " + dup->second + " and " + nm + " (check the name map)");
    file_of[cand] = nm;
  }
  std::map<std::string, Tensor> out;
  std::vector<std::string> missing, hard_missing;
  for (const ParamInfo& p : m.infos) {
    auto it = file_of.find(p.name);
    if (it == file_of.end()) {
      missing.push_back(p.name);
      if (p.role != ParamRole::NormRunningMean && p.role != ParamRole::NormRunningVar) hard_missing.push_back(p.name);
      continue;
    }
    Tensor t = f.load(it->second);
    const std::vector<int64_t>& want = m.g.node(p.node).shape;
    if (t.shape() != want) {
      auto squeezed = [](const std::vector<int64_t>& s) {  // shape without singleton dimensions: [C,1,1] and [C] hold the same values
        std::vector<int64_t> r;
        for (int64_t d : s) if (d != 1) r.push_back(d);
        return r;
      };
      if (p.role == ParamRole::PreluSlope && t.numel() == 1) {  // one shared slope: nn.PReLU() instead of nn.PReLU(channels)
        t = Tensor(want, t[0]);
      } else if (squeezed(t.shape()) == squeezed(want)) {
        t = Tensor(want, std::vector<float>(t.data(), t.data() + t.numel()));
      } else {
        auto shape_str = [](const std::vector<int64_t>& s) {
          std::string r = "[";
          for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
          return r + "]";
        };
        throw std::runtime_error("checkpoint tensor " + it->second + " has shape " + shape_str(t.shape()) + " but the model needs " + shape_str(want) + " for " + p.name +
                                 " (wrong d / s / m / depth / base / channels / classes / scale for this checkpoint?)");
      }
    }
    for (size_t i = 0; i < t.numel(); ++i) need(std::isfinite(t[i]), "checkpoint tensor " + it->second + " contains NaN or inf");
    out[p.name] = std::move(t);
  }
  WeightReport rep;
  rep.missing = missing; rep.unexpected = unexpected; rep.unused_biases = unused_biases;
  if (!unused_biases.empty()) {
    const size_t nb = unused_biases.size();
    rep.hint = std::to_string(nb) + (nb > 1 ? " of them are biases" : " of them is the bias") + " of convolutions this network was built without: dropping " + (nb > 1 ? "them" : "it") +
               " changes the output (not even in front of a BatchNorm is such a bias redundant: the running mean has absorbed it)";
    if (m.cfg.kind == ImgNetKind::Dncnn) {
      bool head = false, body = false, tail = false;
      for (const std::string& n : unused_bias_names) {
        if (n == "dncnn.0.bias") head = true;
        else if (n == "dncnn." + std::to_string(3 * m.cfg.depth - 4) + ".bias") tail = true;
        else body = true;
      }
      std::string flags;
      for (const auto& [on, name] : {std::pair<bool, const char*>{head, "head"}, {body, "body"}, {tail, "tail"}})
        if (on) flags += std::string(flags.empty() ? "" : ", ") + name + "_bias (--" + name + "-bias 1)";
      rep.hint += ". Set " + flags;
    }
  }
  if (report) *report = rep;
  if (!hard_missing.empty()) {
    WeightReport r; r.missing = hard_missing; r.unexpected = unexpected;
    throw std::runtime_error("checkpoint " + path + " lacks tensors of this network (" + r.text() + "). Wrong network settings, or a port with other names: use --name-map");
  }
  // BatchNorm running statistics absent from the file keep their identity values.
  const std::map<std::string, Tensor> init = init_imgnet_params(m, 0);
  for (const std::string& n : missing) out[n] = init.at(n);
  return out;
}

void write_imgnet_weights(const std::string& path, const std::map<std::string, Tensor>& values) {
  std::vector<std::pair<std::string, Tensor>> v(values.begin(), values.end());
  io::write_safetensors(path, v);
}

}  // namespace aic::nn
