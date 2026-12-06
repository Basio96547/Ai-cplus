#include "nn/pointnet.h"

#include <algorithm>
#include <cmath>
#include <regex>
#include <set>
#include <stdexcept>

#include "io/safetensors.h"

namespace aic::nn {

namespace {

[[noreturn]] void bad(const std::string& m) { throw std::invalid_argument("pointnet: " + m); }

std::string s(int v) { return std::to_string(v); }

void check_widths(const std::vector<int>& w, const char* what, bool may_be_empty) {
  if (w.empty() && !may_be_empty) bad(std::string(what) + " must not be empty");
  for (int c : w)
    if (c < 1 || c > 16384) bad(std::string(what) + " entries must be in [1, 16384]");
}

}  // namespace

void PointNetConfig::validate() const {
  if (batch < 1 || batch > 4096) bad("batch must be in [1, 4096]");
  if (points < 1 || points > (1 << 20)) bad("points must be in [1, 1048576]");
  if (batch < min_batch()) bad("batch statistics need a batch of at least 2 clouds (BatchNorm1d on the FC layers of the T-Nets / the classification head; a segmentation model without T-Nets can train on single clouds)");
  if (bn == BnMode::Batch && static_cast<int64_t>(batch) * points < 2) bad("batch statistics need at least 2 values per channel (batch * points >= 2)");
  if (classes < 1 || classes > (1 << 20)) bad("classes must be in [1, 1048576]");
  check_widths(mlp1, "mlp1", false);
  check_widths(mlp2, "mlp2", false);
  check_widths(tnet_local, "tnet_local", false);
  check_widths(tnet_global, "tnet_global", true);
  check_widths(head, "head", true);
  check_widths(seg_head, "seg_head", true);
  if (!(bn_eps > 0.0f)) bad("bn_eps must be positive");
  if (!(reg_weight >= 0.0f) || !std::isfinite(reg_weight)) bad("reg_weight must be a finite number >= 0");
  // the biggest activation of a forward pass must stay inside the 2^31-element limit of the tensor family
  const int widest = std::max({*std::max_element(mlp1.begin(), mlp1.end()), *std::max_element(mlp2.begin(), mlp2.end()),
                               *std::max_element(tnet_local.begin(), tnet_local.end()),
                               task == PointNetTask::Seg ? global_dim() + mlp1.back() : 1});
  if (static_cast<double>(batch) * points * widest >= 2147483648.0) bad("batch * points * widest layer exceeds 2^31 elements");
}

std::vector<int> PointNetModel::keep() const {
  std::vector<int> k;
  for (int n : {logits, trans, trans_feat, global_feat, ce, reg}) if (n >= 0) k.push_back(n);
  for (const PointNetBn& b : bns) if (b.stats >= 0) k.push_back(b.stats);
  return k;
}

PointNetModel build_pointnet(const PointNetConfig& cfg) {
  cfg.validate();
  PointNetModel m;
  m.cfg = cfg;
  Graph& g = m.g;
  const int64_t B = cfg.batch, N = cfg.points;
  const bool seg = cfg.task == PointNetTask::Seg;

  auto param = [&](const std::string& name, std::vector<int64_t> shape, bool trainable = true) {
    const int id = g.param(std::move(shape), name, trainable);
    m.params[name] = id;
    return id;
  };
  // 1x1 convolution over the points (torch Conv1d k=1): x [B,Cin,1,N] -> [B,Cout,1,N]; weight [Cout,Cin,1] as in the state_dict
  auto conv = [&](int x, const std::string& name, int64_t cin, int64_t cout) {
    const int w = param(name + ".weight", {cout, cin, 1}), b = param(name + ".bias", {cout});
    return g.conv2d_ex(x, g.reshape(w, {cout, cin, 1, 1}), b, 1, 1, 0, 0, 1, 1, 1);
  };
  auto fc = [&](int x, const std::string& name, int64_t cin, int64_t cout) {  // x [B,Cin] -> [B,Cout]
    return g.add_bias(g.matmul(x, param(name + ".weight", {cout, cin}), false, true), param(name + ".bias", {cout}));
  };
  // BatchNorm over [B,C,1,N] (or [B,C,1,1]): batch statistics or the frozen running statistics
  auto bn4 = [&](int x, const std::string& name, int64_t C) {
    const int gamma = param(name + ".weight", {C}), beta = param(name + ".bias", {C});
    PointNetBn rec;
    rec.name = name;
    rec.channels = static_cast<int>(C);
    rec.running_mean = param(name + ".running_mean", {C}, false);
    rec.running_var = param(name + ".running_var", {C}, false);
    int y;
    if (cfg.bn == BnMode::Batch) {
      y = g.batchnorm2d_train(x, gamma, beta, cfg.bn_eps, &rec.stats);
    } else {
      y = g.batchnorm2d(x, gamma, beta, rec.running_mean, rec.running_var, cfg.bn_eps);
    }
    m.bns.push_back(rec);
    return y;
  };
  auto bn_fc = [&](int x, const std::string& name, int64_t C) {  // BatchNorm1d on [B,C]
    return g.reshape(bn4(g.reshape(x, {B, C, 1, 1}), name, C), {B, C});
  };

  // Per-sample matrix product out[b] = A[b] X[b] with A [B,p,q], X [B,q,r]: a grouped 1x1 convolution (groups = B) whose
  // "weights" are the matrices A and whose "image" is X laid out as [1, B*q, 1, r].
  auto bmm = [&](int A, int X) {
    const auto& sa = g.node(A).shape;
    const auto& sx = g.node(X).shape;
    const int64_t p = sa[1], q = sa[2], r = sx[2];
    const int y = g.conv2d_ex(g.reshape(X, {1, B * q, 1, r}), g.reshape(A, {B * p, q, 1, 1}), -1, 1, 1, 0, 0, 1, 1, static_cast<int>(B));
    return g.reshape(y, {B, p, r});
  };
  // x [B,k,1,N] -> per-sample x^T T (torch.bmm(x.transpose(2,1), T).transpose(2,1)): channel j = sum_i T[i][j] x[i]
  auto apply_transform = [&](int x, int T, int64_t k) {
    const int w = g.reshape(g.permute(T, {0, 2, 1}), {B * k, k, 1, 1});
    const int y = g.conv2d_ex(g.reshape(x, {1, B * k, 1, N}), w, -1, 1, 1, 0, 0, 1, 1, static_cast<int>(B));
    return g.reshape(y, {B, k, 1, N});
  };
  auto eye_input = [&](int64_t k) {  // flattened k x k identity as an Input the host binds once
    const std::string name = "const.eye" + std::to_string(k);
    for (const auto& c : m.constants)
      if (g.node(c.first).name == name) return c.first;
    const int id = g.input({k * k}, name);
    Tensor t({k * k}, 0.0f);
    for (int64_t i = 0; i < k; ++i) t[static_cast<size_t>(i * k + i)] = 1.0f;
    m.constants.emplace_back(id, std::move(t));
    return id;
  };

  // T-Net (STN3d / STNkd): mini PointNet -> max over points -> FC -> k x k matrix + identity
  auto tnet = [&](int x, const std::string& prefix, int64_t k) {
    int64_t cin = k;
    int h = x;
    const int nl = static_cast<int>(cfg.tnet_local.size()), ng = static_cast<int>(cfg.tnet_global.size());
    for (int i = 0; i < nl; ++i) {
      h = g.relu(bn4(conv(h, prefix + ".conv" + s(i + 1), cin, cfg.tnet_local[static_cast<size_t>(i)]), prefix + ".bn" + s(i + 1), cfg.tnet_local[static_cast<size_t>(i)]));
      cin = cfg.tnet_local[static_cast<size_t>(i)];
    }
    h = g.reshape(g.reduce_max(h, {3}, true), {B, cin});
    for (int j = 0; j < ng; ++j) {
      h = g.relu(bn_fc(fc(h, prefix + ".fc" + s(j + 1), cin, cfg.tnet_global[static_cast<size_t>(j)]), prefix + ".bn" + s(nl + j + 1), cfg.tnet_global[static_cast<size_t>(j)]));
      cin = cfg.tnet_global[static_cast<size_t>(j)];
    }
    m.tnet_out_layers.push_back(prefix + ".fc" + s(ng + 1));
    h = g.badd(fc(h, prefix + ".fc" + s(ng + 1), cin, k * k), eye_input(k));
    return g.reshape(h, {B, k, k});
  };

  m.points = g.input({B, 3, 1, N}, "points");
  int x = m.points;
  if (cfg.input_transform) {
    m.trans = tnet(x, "feat.stn", 3);
    x = apply_transform(x, m.trans, 3);
  }
  int64_t cin = 3;
  int layer = 0;
  for (int c : cfg.mlp1) {
    ++layer;
    x = g.relu(bn4(conv(x, "feat.conv" + s(layer), cin, c), "feat.bn" + s(layer), c));
    cin = c;
  }
  if (cfg.feature_transform) {
    m.trans_feat = tnet(x, "feat.fstn", cin);
    x = apply_transform(x, m.trans_feat, cin);
  }
  const int pointfeat = x;
  const int64_t pf_ch = cin;
  for (size_t i = 0; i < cfg.mlp2.size(); ++i) {
    ++layer;
    const int c = cfg.mlp2[i];
    x = bn4(conv(x, "feat.conv" + s(layer), cin, c), "feat.bn" + s(layer), c);
    if (i + 1 < cfg.mlp2.size()) x = g.relu(x);  // the last shared layer has no ReLU (PointNetfeat: x = bn3(conv3(x)))
    cin = c;
  }
  const int pooled = g.reduce_max(x, {3}, true);  // [B,C,1,1]; the gradient goes to the first maximum like torch.max
  m.global_feat = g.reshape(pooled, {B, cin});

  if (!seg) {
    int h = m.global_feat;
    int64_t hc = cin;
    for (size_t i = 0; i < cfg.head.size(); ++i) {
      h = g.relu(bn_fc(fc(h, "fc" + s(static_cast<int>(i) + 1), hc, cfg.head[i]), "bn" + s(static_cast<int>(i) + 1), cfg.head[i]));
      hc = cfg.head[i];
    }
    m.logits = fc(h, "fc" + s(static_cast<int>(cfg.head.size()) + 1), hc, cfg.classes);
  } else {
    int h = g.concat({g.expand(pooled, {B, cin, 1, N}), pointfeat}, 1);  // global feature first, per-point feature second
    int64_t hc = cin + pf_ch;
    for (size_t i = 0; i < cfg.seg_head.size(); ++i) {
      h = g.relu(bn4(conv(h, "conv" + s(static_cast<int>(i) + 1), hc, cfg.seg_head[i]), "bn" + s(static_cast<int>(i) + 1), cfg.seg_head[i]));
      hc = cfg.seg_head[i];
    }
    h = conv(h, "conv" + s(static_cast<int>(cfg.seg_head.size()) + 1), hc, cfg.classes);  // [B,k,1,N]
    m.logits = g.reshape(g.permute(h, {0, 3, 2, 1}), {B * N, cfg.classes});             // row b*N + n
  }

  if (cfg.with_loss) {
    m.labels = g.input({seg ? B * N : B}, "labels");
    m.ce = g.softmax_ce(m.logits, m.labels);
    m.loss = m.ce;
    if (cfg.feature_transform) {
      const int64_t k = pf_ch;
      const int T = m.trans_feat;
      const int gram = bmm(T, g.permute(T, {0, 2, 1}));                       // T T^T per sample
      const int d = g.bsub(gram, g.reshape(eye_input(k), {k, k}));            // - I
      // ||d||_F per sample; the clamp keeps sqrt'(0) out of the graph (torch's norm backward is 0 there too)
      const int fro = g.sqrt(g.clamp(g.reduce_sum(g.square(d), {1, 2}), 1e-12f, 1e30f));
      // mean over the batch as an L1 loss against zero (beta 0): a loss-family leaf, so it may be added to the CE at the root
      // of the autodiff; its gradient at a norm of exactly 0 is 0, like torch's
      const int zeros = g.input({B}, "const.zeros");
      m.constants.emplace_back(zeros, Tensor({B}, 0.0f));
      m.reg = g.smooth_l1(fro, zeros, 0.0f);
      if (cfg.reg_weight > 0.0f) m.loss = g.add(m.ce, g.scale(m.reg, cfg.reg_weight));
    }
  }
  return m;
}

// ---- weights --------------------------------------------------------------------------------------------------

namespace {

// splitmix64 -> uniform [0,1)
struct Rng {
  uint64_t s;
  double next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
  }
};

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

PointNetWeights init_pointnet_weights(const PointNetModel& m, uint64_t seed) {
  PointNetWeights w;
  Rng rng{seed * 0x2545F4914F6CDD1Dull + 0x1234567ull};
  const std::set<std::string> zero(m.tnet_out_layers.begin(), m.tnet_out_layers.end());
  for (const auto& [name, id] : m.params) {  // map order: deterministic
    const Node& n = m.g.node(id);
    Tensor t(n.shape);
    const size_t dot = name.rfind('.');
    const std::string prefix = name.substr(0, dot), field = name.substr(dot + 1);
    if (field == "running_mean") { /* zeros */ }
    else if (field == "running_var") std::fill(t.data(), t.data() + t.numel(), 1.0f);
    else if (m.params.count(prefix + ".running_mean")) {  // BatchNorm affine
      if (field == "weight") std::fill(t.data(), t.data() + t.numel(), 1.0f);
    } else if (!zero.count(prefix)) {  // conv / linear: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) like torch's default
      const Node& wn = m.g.node(m.params.at(prefix + ".weight"));
      const double fan_in = static_cast<double>(numel_of(wn.shape) / wn.shape[0]), bound = 1.0 / std::sqrt(fan_in);
      for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>((2.0 * rng.next() - 1.0) * bound);
    }
    w[name] = std::move(t);
  }
  return w;
}

namespace {

// torch-pointcloud (PyG MLP) names -> ours, everything but the T-Nets' MLPs; empty when `name` is not of that scheme
std::string pyg_to_fxia22(const std::string& name, const PointNetConfig& c) {
  static const std::regex tnet_fc(R"(^encoder\.(stnet|ftnet)\.transform\.(weight|bias)$)");
  static const std::regex mlp(R"(^encoder\.(mlp1|mlp2)\.(lins|norms)\.(\d+)\.(?:module\.)?(\w+)$)");
  static const std::regex out_norm(R"(^encoder\.out_norm\.(?:module\.)?(\w+)$)");
  static const std::regex head(R"(^head\.(lins|norms)\.(\d+)\.(?:module\.)?(\w+)$)");
  const int ng = static_cast<int>(c.tnet_global.size());
  const int n1 = static_cast<int>(c.mlp1.size()), n2 = static_cast<int>(c.mlp2.size());
  std::smatch r;
  auto num = [](const std::string& v) { return v.size() > 6 ? -1 : std::atoi(v.c_str()); };
  if (std::regex_match(name, r, tnet_fc)) return std::string(r[1] == "stnet" ? "feat.stn" : "feat.fstn") + ".fc" + s(ng + 1) + "." + std::string(r[2]);
  if (std::regex_match(name, r, mlp)) {
    const int i = num(r[3]);
    if (i < 0) return "";
    const int off = r[1] == "mlp1" ? 0 : n1;
    return std::string("feat.") + (r[2] == "lins" ? "conv" : "bn") + s(off + i + 1) + "." + std::string(r[4]);
  }
  if (std::regex_match(name, r, out_norm)) return "feat.bn" + s(n1 + n2) + "." + std::string(r[1]);
  if (std::regex_match(name, r, head)) {
    const int i = num(r[2]);
    if (i < 0) return "";
    return std::string(r[1] == "lins" ? "fc" : "bn") + s(i + 1) + "." + std::string(r[3]);
  }
  return "";
}

// The MLPs inside the T-Nets: local_nn = convs + bn1.., global_nn = fcs + the following bns
std::string pyg_tnet_name(const std::string& name, const PointNetConfig& c) {
  static const std::regex re(R"(^encoder\.(stnet|ftnet)\.(local_nn|global_nn)\.(lins|norms)\.(\d+)\.(?:module\.)?(\w+)$)");
  std::smatch r;
  if (!std::regex_match(name, r, re) || r[4].length() > 6) return "";
  const int nl = static_cast<int>(c.tnet_local.size());
  const int i = std::atoi(std::string(r[4]).c_str());
  const std::string pre = r[1] == "stnet" ? "feat.stn" : "feat.fstn";
  const bool local = r[2] == "local_nn", lin = r[3] == "lins";
  std::string layer;
  if (local) layer = std::string(lin ? ".conv" : ".bn") + s(i + 1);
  else layer = lin ? ".fc" + s(i + 1) : ".bn" + s(nl + i + 1);
  return pre + layer + "." + std::string(r[5]);
}

std::string canonical_name(std::string name, const PointNetConfig& c, bool* pyg) {
  *pyg = false;
  for (const char* p : {"module.", "model."})
    if (name.rfind(p, 0) == 0) name = name.substr(std::string(p).size());
  std::string t = pyg_tnet_name(name, c);
  if (t.empty()) t = pyg_to_fxia22(name, c);
  if (t.empty()) return name;
  *pyg = true;
  return t;
}

// element counts must agree and the non-singleton dimensions must be the same
bool shapes_compatible(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
  std::vector<int64_t> x, y;
  for (int64_t d : a) if (d != 1) x.push_back(d);
  for (int64_t d : b) if (d != 1) y.push_back(d);
  return x == y;
}

std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

}  // namespace

PointNetWeights load_pointnet_weights(const PointNetModel& m, const std::string& path, const std::map<std::string, std::string>& rename,
                                      std::vector<std::string>* notes) {
  const io::SafetensorsFile f(path);
  std::map<std::string, std::string> source;  // our name -> name in the file
  std::vector<std::string> unknown;
  size_t n_ignored = 0, n_renamed = 0;
  for (const auto& [fname, info] : f.tensors()) {
    (void)info;
    std::string name = fname;
    bool pyg = false;
    const auto it = rename.find(fname);
    if (it != rename.end()) name = it->second;
    else name = canonical_name(fname, m.cfg, &pyg);
    if (ends_with(name, ".num_batches_tracked") || name == "num_batches_tracked") {
      ++n_ignored;
      continue;
    }
    if (!m.params.count(name)) { unknown.push_back(fname); continue; }
    if (!source.emplace(name, fname).second) throw std::runtime_error("pointnet: both \"" + source[name] + "\" and \"" + fname + "\" map to " + name);
    if (name != fname) {
      ++n_renamed;
      if (notes && n_renamed <= 3) notes->push_back("renamed " + fname + " -> " + name);
    }
  }
  std::vector<std::string> missing;
  for (const auto& [name, id] : m.params) { (void)id; if (!source.count(name)) missing.push_back(name); }
  if (!missing.empty()) {
    std::string msg = "pointnet: " + path + " lacks " + std::to_string(missing.size()) + " of " + std::to_string(m.params.size()) + " tensors of this configuration, e.g.";
    for (size_t i = 0; i < missing.size() && i < 8; ++i) msg += " " + missing[i];
    if (!unknown.empty()) {
      msg += "; the file has unrecognised names, e.g.";
      for (size_t i = 0; i < unknown.size() && i < 8; ++i) msg += " " + unknown[i];
    }
    msg += " (check the configuration: T-Nets, mlp widths, classes; `predict-points --weights FILE --inspect 1` lists the file)";
    throw std::runtime_error(msg);
  }
  PointNetWeights w;
  for (const auto& [name, fname] : source) {
    const Node& n = m.g.node(m.params.at(name));
    const io::TensorInfo& ti = f.tensors().at(fname);
    if (!shapes_compatible(ti.shape, n.shape))
      throw std::runtime_error("pointnet: " + fname + " has shape " + shape_str(ti.shape) + " but this configuration needs " + shape_str(n.shape) + " for " + name +
                               " (check the size / widths / classes; `predict-points --weights FILE --inspect 1` lists the file)");
    Tensor raw = f.load(fname);
    Tensor t(n.shape);
    std::copy(raw.data(), raw.data() + raw.numel(), t.data());
    for (size_t i = 0; i < t.numel(); ++i)
      if (!std::isfinite(t[i])) throw std::runtime_error("pointnet: " + fname + " contains NaN or infinity");
    w[name] = std::move(t);
  }
  if (notes) {
    if (n_renamed > 3) notes->push_back("... and " + std::to_string(n_renamed - 3) + " more tensors renamed to the torch state_dict names");
    if (n_ignored) notes->push_back("ignored " + std::to_string(n_ignored) + " num_batches_tracked counters");
    if (!unknown.empty()) notes->push_back(std::to_string(unknown.size()) + " tensors of the file are not used by this configuration");
  }
  return w;
}

void save_pointnet_weights(const PointNetModel& m, const PointNetWeights& w, const std::string& path, long batches_tracked) {
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, id] : m.params) {
    const auto it = w.find(name);
    if (it == w.end()) throw std::runtime_error("pointnet: no value for " + name + " (cannot save)");
    if (it->second.shape() != m.g.node(id).shape) throw std::runtime_error("pointnet: wrong shape for " + name);
    out.emplace_back(name, it->second);
  }
  for (const PointNetBn& b : m.bns) out.emplace_back(b.name + ".num_batches_tracked", Tensor(std::vector<int64_t>{}, static_cast<float>(batches_tracked)));
  io::write_safetensors(path, out);
}

int checkpoint_classes(const PointNetModel& m, const std::string& path, const std::map<std::string, std::string>& rename) {
  const io::SafetensorsFile f(path);
  const std::string last = m.cfg.task == PointNetTask::Seg ? "conv" + s(static_cast<int>(m.cfg.seg_head.size()) + 1) + ".weight" : "fc" + s(static_cast<int>(m.cfg.head.size()) + 1) + ".weight";
  for (const auto& [fname, info] : f.tensors()) {
    std::string name;
    bool pyg = false;
    const auto it = rename.find(fname);
    if (it != rename.end()) name = it->second;
    else name = canonical_name(fname, m.cfg, &pyg);
    if (name == last && !info.shape.empty()) return static_cast<int>(info.shape[0]);
  }
  return -1;
}

std::string describe_pointnet_checkpoint(const PointNetModel& m, const std::string& path) {
  const io::SafetensorsFile f(path);
  std::string r;
  size_t covered = 0, total = 0;
  std::set<std::string> have;
  for (const auto& [fname, ti] : f.tensors()) {
    bool pyg = false;
    const std::string name = canonical_name(fname, m.cfg, &pyg);
    const bool ours = m.params.count(name) != 0;
    if (ours) have.insert(name);
    ++total;
    r += "  " + fname + "  " + ti.dtype + " " + shape_str(ti.shape);
    if (ours) r += name == fname ? "" : "  -> " + name;
    else if (ends_with(fname, "num_batches_tracked")) r += "  (ignored)";
    else r += "  (not used)";
    r += "\n";
  }
  covered = have.size();
  r += "  " + std::to_string(total) + " tensors in the file; " + std::to_string(covered) + " of the " + std::to_string(m.params.size()) +
       " tensors of this configuration are covered\n";
  return r;
}

}  // namespace aic::nn
