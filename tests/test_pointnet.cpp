// PointNet (nn/pointnet) on the CPU reference executor against PyTorch (tests/data/pointnet, scripts/make_pointnet_fixture.py):
//  1. eval mode (running statistics): logits, per-point logits, input / feature transforms
//  2. train mode (batch statistics): the same, loss = CE + reg_weight * ||TT^T - I||, the running-statistics update, and the
//     gradient of EVERY trainable parameter, for cls and seg, with / without T-Nets, the paper's (64,64) first MLP, odd sizes,
//     duplicated points (ties in the max-pool), ignored labels
//  3. the state_dict loader: names, shapes, prefixes, the torch-pointcloud (PyG) naming, errors
//  4. properties: permutation invariance, identity transform when the T-Net output is zero, determinism, config errors
// Behaviour with real pretrained weights is NOT covered here (no weights can be downloaded in the test environment).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <set>
#include <stdexcept>

#include "tests/gradcheck.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
namespace pn = aic::test::pn;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static bool throws(const std::function<void()>& f, const char* needle = nullptr) {
  try { f(); } catch (const std::exception& e) { return !needle || std::string(e.what()).find(needle) != std::string::npos; }
  return false;
}

static double g_eval_err = 0, g_train_err = 0, g_grad_err = 0, g_stat_err = 0, g_rel_err = 0;

static nn::PointNetModel build(const pn::Case& c, nn::BnMode bn, bool loss) {
  nn::PointNetConfig cfg = c.cfg;
  cfg.bn = bn;
  cfg.with_loss = loss;
  return nn::build_pointnet(cfg);
}

static void test_case(const pn::Case& c) {
  const nn::PointNetModel train = build(c, nn::BnMode::Batch, true), eval = build(c, nn::BnMode::Running, false);
  const pn::Fixture f = pn::load_fixture(c, train);
  const bool seg = c.cfg.task == nn::PointNetTask::Seg;

  // 1. eval
  const pn::Run e = pn::run_cpu(eval, f.weights, f.points, f.labels, false);
  double err = pn::norm_err(e.logits, f.io.at("eval.logits"));
  if (eval.trans >= 0) err = std::max(err, pn::norm_err(e.trans, f.io.at("eval.trans")));
  if (eval.trans_feat >= 0) err = std::max(err, pn::norm_err(e.trans_feat, f.io.at("eval.trans_feat")));
  g_eval_err = std::max(g_eval_err, err);
  char msg[300];
  std::snprintf(msg, sizeof msg, "%-15s eval  : %s logits %lldx%lld%s%s vs torch, normalised max error %.1e", c.name.c_str(), seg ? "per-point" : "class",
                (long long)e.logits.dim(0), (long long)e.logits.dim(1), eval.trans >= 0 ? ", T3" : "", eval.trans_feat >= 0 ? ", Tk" : "", err);
  check(err < 2e-4, msg);

  // 2. train
  const pn::Run t = pn::run_cpu(train, f.weights, f.points, f.labels, true);
  double terr = pn::norm_err(t.logits, f.io.at("train.logits"));
  if (train.trans >= 0) terr = std::max(terr, pn::norm_err(t.trans, f.io.at("train.trans")));
  if (train.trans_feat >= 0) terr = std::max(terr, pn::norm_err(t.trans_feat, f.io.at("train.trans_feat")));
  const double eloss = std::fabs(t.loss - f.io.at("train.loss")[0]) / std::max(1e-3f, std::fabs(f.io.at("train.loss")[0]));
  const double ece = std::fabs(t.ce - f.io.at("train.ce")[0]) / std::max(1e-3f, std::fabs(f.io.at("train.ce")[0]));
  const double ereg = train.reg >= 0 ? std::fabs(t.reg - f.io.at("train.reg")[0]) / std::max(1e-3f, std::fabs(f.io.at("train.reg")[0])) : 0.0;
  g_train_err = std::max({g_train_err, terr, eloss, ece, ereg});
  std::snprintf(msg, sizeof msg, "%-15s train : logits/transforms %.1e, loss %.1e (%.4f), ce %.1e, reg %.1e (%.4f)", c.name.c_str(), terr, eloss, t.loss, ece, ereg, t.reg);
  check(terr < 2e-4 && eloss < 1e-4 && ece < 1e-4 && ereg < 1e-3, msg);

  // gradients of every trainable parameter
  std::map<std::string, Tensor> want;
  for (const auto& kv : f.io) if (kv.first.rfind("grad.", 0) == 0) want[kv.first.substr(5)] = kv.second;
  const pn::GradCmp gc = pn::compare_grads(t.grads, want);
  g_grad_err = std::max(g_grad_err, gc.bound);
  g_rel_err = std::max(g_rel_err, gc.rel);
  std::snprintf(msg, sizeof msg, "%-15s grads : %zu parameters, same set as torch %s, worst error / allowance %.2f (%s), signal-carrying gradients to %.1e", c.name.c_str(), want.size(), gc.same_set ? "yes" : "NO", gc.bound, gc.worst.c_str(), gc.rel);
  check(gc.same_set && gc.bound <= 1.0 && gc.rel < 1e-3, msg);

  // running statistics after the host-side update vs torch's BatchNorm
  const nn::PointNetWeights w2 = pn::updated_running(train, f.weights, t);
  double serr = 0;
  for (const nn::PointNetBn& b : train.bns) {
    serr = std::max(serr, pn::norm_err(w2.at(b.name + ".running_mean"), f.io.at("train.running_mean." + b.name), 1e-5));
    serr = std::max(serr, pn::norm_err(w2.at(b.name + ".running_var"), f.io.at("train.running_var." + b.name), 1e-5));
  }
  g_stat_err = std::max(g_stat_err, serr);
  std::snprintf(msg, sizeof msg, "%-15s running statistics of %zu BatchNorms after one step vs torch: %.1e", c.name.c_str(), train.bns.size(), serr);
  check(serr < 2e-5, msg);
}

// ---- loader ------------------------------------------------------------------------------------------------------

// Inverse of the loader's torch-pointcloud mapping, written independently: our name -> the PyG-MLP name the hub file would use.
static std::string to_pyg_name(const std::string& n, const nn::PointNetConfig& c) {
  const int nl = static_cast<int>(c.tnet_local.size()), ng = static_cast<int>(c.tnet_global.size());
  const int n1 = static_cast<int>(c.mlp1.size()), n2 = static_cast<int>(c.mlp2.size());
  const size_t dot = n.rfind('.');
  const std::string prefix = n.substr(0, dot), field = n.substr(dot + 1);
  auto num_after = [](const std::string& s, const std::string& key) { return std::atoi(s.c_str() + s.rfind(key) + key.size()); };
  auto bn_field = [&](const std::string& base, int idx) { return base + ".norms." + std::to_string(idx) + ".module." + field; };
  for (const char* t : {"feat.stn", "feat.fstn"}) {
    if (prefix.rfind(std::string(t) + ".", 0) != 0) continue;
    const std::string enc = std::string("encoder.") + (std::string(t) == "feat.stn" ? "stnet" : "ftnet");
    const std::string layer = prefix.substr(std::string(t).size() + 1);
    const int i = num_after(layer, layer.rfind("conv", 0) == 0 ? "conv" : layer.rfind("fc", 0) == 0 ? "fc" : "bn");
    if (layer.rfind("conv", 0) == 0) return enc + ".local_nn.lins." + std::to_string(i - 1) + "." + field;
    if (layer.rfind("fc", 0) == 0) return i == ng + 1 ? enc + ".transform." + field : enc + ".global_nn.lins." + std::to_string(i - 1) + "." + field;
    return i <= nl ? bn_field(enc + ".local_nn", i - 1) : bn_field(enc + ".global_nn", i - nl - 1);
  }
  if (prefix.rfind("feat.", 0) == 0) {
    const std::string layer = prefix.substr(5);
    const bool is_conv = layer.rfind("conv", 0) == 0;
    const int i = num_after(layer, is_conv ? "conv" : "bn");
    const std::string mlp = i <= n1 ? "encoder.mlp1" : "encoder.mlp2";
    const int j = i <= n1 ? i - 1 : i - n1 - 1;
    if (is_conv) return mlp + ".lins." + std::to_string(j) + "." + field;
    if (i == n1 + n2) return "encoder.out_norm." + field;
    return bn_field(mlp, j);
  }
  const bool is_fc = prefix.rfind("fc", 0) == 0;
  const int i = num_after(prefix, is_fc ? "fc" : "bn");
  return is_fc ? "head.lins." + std::to_string(i - 1) + "." + field : bn_field("head", i - 1);
}

static std::string tmp_dir() {
  const char* t = std::getenv("TMPDIR");
  const std::string d = std::string(t ? t : "/tmp") + "/aic_pointnet_test";
  std::filesystem::create_directories(d);
  return d;
}

static void test_loader(const std::vector<pn::Case>& cases) {
  const pn::Case* base = nullptr;
  for (const auto& c : cases) if (c.name == "cls_tnets") base = &c;
  if (!base) { check(false, "fixture cls_tnets missing"); return; }
  const nn::PointNetModel m = build(*base, nn::BnMode::Running, false);
  const nn::PointNetWeights ref = nn::load_pointnet_weights(m, base->dir + "/model.safetensors");
  check(ref.size() == m.params.size(), "loader: all " + std::to_string(ref.size()) + " tensors of the torch state_dict found (num_batches_tracked ignored)");
  const io::SafetensorsFile src(base->dir + "/model.safetensors");
  bool has_i64 = false;
  for (const auto& kv : src.tensors()) has_i64 = has_i64 || kv.second.dtype == "I64";
  check(has_i64, "the fixture file really contains int64 num_batches_tracked entries like a torch checkpoint");

  auto same = [&](const nn::PointNetWeights& w) {
    if (w.size() != ref.size()) return false;
    for (const auto& kv : ref) { const auto it = w.find(kv.first); if (it == w.end() || it->second.shape() != kv.second.shape() || pn::norm_err(it->second, kv.second, 1e-30) != 0.0) return false; }
    return true;
  };
  auto write = [&](const std::string& name, const std::function<std::string(const std::string&)>& rename, bool flatten_conv) {
    std::vector<std::pair<std::string, Tensor>> v;
    for (const auto& [n, t] : ref) {
      Tensor x = t;
      if (flatten_conv && t.rank() == 3) x = pn::with_shape(t, {t.dim(0), t.dim(1)});
      v.emplace_back(rename(n), x);
    }
    const std::string p = tmp_dir() + "/" + name;
    io::write_safetensors(p, v);
    return p;
  };
  const auto id = [](const std::string& n) { return n; };
  check(same(nn::load_pointnet_weights(m, write("prefix.safetensors", [](const std::string& n) { return "module." + n; }, false))), "loader: DataParallel \"module.\" prefix is stripped");
  check(same(nn::load_pointnet_weights(m, write("pyg.safetensors", [&](const std::string& n) { return to_pyg_name(n, base->cfg); }, true))),
        "loader: torch-pointcloud / PyG-MLP names (encoder.stnet.local_nn.lins.0.weight, ...norms.0.module.running_mean, head.lins.2.bias) map onto ours; Linear [out,in] loads into Conv1d [out,in,1]");
  check(same(nn::load_pointnet_weights(m, write("pyg_nomodule.safetensors", [&](const std::string& n) {
    std::string s = to_pyg_name(n, base->cfg);
    const size_t p = s.find(".module.");
    if (p != std::string::npos) s.erase(p, 7);
    return s;
  }, true))), "loader: the same without the PyG \".module.\" wrapper");
  {
    std::map<std::string, std::string> ren;
    for (const auto& kv : ref) ren["x_" + kv.first] = kv.first;
    check(same(nn::load_pointnet_weights(m, write("renamed.safetensors", [](const std::string& n) { return "x_" + n; }, false), ren)), "loader: explicit rename table");
  }
  std::vector<std::string> notes;
  nn::load_pointnet_weights(m, base->dir + "/model.safetensors", {}, &notes);
  check(!notes.empty(), "loader: notes the ignored num_batches_tracked entries");
  const std::string desc = nn::describe_pointnet_checkpoint(m, base->dir + "/model.safetensors");
  check(desc.find("feat.stn.conv1.weight") != std::string::npos && desc.find("covered") != std::string::npos, "inspect lists the tensors and how many are covered");

  // errors
  {  // a missing tensor
    std::vector<std::pair<std::string, Tensor>> v;
    for (const auto& [n, t] : ref) if (n != "feat.fstn.fc3.bias") v.emplace_back(n, t);
    io::write_safetensors(tmp_dir() + "/missing.safetensors", v);
    check(throws([&] { nn::load_pointnet_weights(m, tmp_dir() + "/missing.safetensors"); }, "feat.fstn.fc3.bias"), "loader: a missing tensor is named in the error");
  }
  {  // wrong shape
    std::vector<std::pair<std::string, Tensor>> v;
    for (const auto& [n, t] : ref) v.emplace_back(n, n == "fc3.weight" ? Tensor({4, 16}, 0.5f) : t);
    io::write_safetensors(tmp_dir() + "/shape.safetensors", v);
    check(throws([&] { nn::load_pointnet_weights(m, tmp_dir() + "/shape.safetensors"); }, "fc3.weight"), "loader: a wrong shape is refused with the tensor name (e.g. another number of classes)");
  }
  {  // NaN
    std::vector<std::pair<std::string, Tensor>> v;
    for (const auto& [n, t] : ref) { Tensor x = t; if (n == "bn1.running_var") x[0] = std::nanf(""); v.emplace_back(n, x); }
    io::write_safetensors(tmp_dir() + "/nan.safetensors", v);
    check(throws([&] { nn::load_pointnet_weights(m, tmp_dir() + "/nan.safetensors"); }, "NaN"), "loader: NaN / infinity in a weight is refused");
  }
  {  // a model without T-Nets cannot use a file with them? the extra tensors are simply unused; a model WITH T-Nets cannot use a file without
    nn::PointNetConfig c2 = base->cfg;
    c2.input_transform = false; c2.feature_transform = false; c2.bn = nn::BnMode::Running; c2.with_loss = false;
    const nn::PointNetModel m2 = nn::build_pointnet(c2);
    // weights of m2 are a different set (feat.conv1 takes 3 channels either way, so shapes agree): the T-Net tensors are ignored
    std::vector<std::string> n2;
    const nn::PointNetWeights w2 = nn::load_pointnet_weights(m2, base->dir + "/model.safetensors", {}, &n2);
    check(w2.size() == m2.params.size() && !n2.empty() && n2.back().find("not used") != std::string::npos, "loader: tensors the configuration does not use (the T-Nets) are skipped with a note");
    std::string other;
    for (const auto& c : cases) if (c.name == "cls_wide") other = c.dir;
    check(!other.empty() && throws([&] { nn::load_pointnet_weights(m, other + "/model.safetensors"); }, "shape"), "loader: a file of another configuration (other widths) is refused");
  }
  check(throws([&] { nn::load_pointnet_weights(m, tmp_dir() + "/does_not_exist.safetensors"); }, "cannot open"), "loader: missing file");
  {
    std::ofstream o(tmp_dir() + "/garbage.safetensors", std::ios::binary);
    o << "this is not a safetensors file at all";
  }
  check(throws([&] { nn::load_pointnet_weights(m, tmp_dir() + "/garbage.safetensors"); }), "loader: garbage file throws");
  // save / load round trip (and torch-compatible num_batches_tracked)
  nn::save_pointnet_weights(m, ref, tmp_dir() + "/saved.safetensors", 42);
  check(same(nn::load_pointnet_weights(m, tmp_dir() + "/saved.safetensors")), "save + load round trip is exact");
  const io::SafetensorsFile saved(tmp_dir() + "/saved.safetensors");
  check(saved.has("feat.stn.bn1.num_batches_tracked") && saved.has("bn2.running_var") && saved.tensors().at("feat.stn.conv1.weight").shape == std::vector<int64_t>({8, 3, 1}),
        "saved file uses the torch state_dict names and shapes, with num_batches_tracked");
}

// ---- properties ---------------------------------------------------------------------------------------------------

static void test_properties(const std::vector<pn::Case>& cases) {
  const pn::Case* base = nullptr;
  for (const auto& c : cases) if (c.name == "cls_tnets") base = &c;
  if (!base) return;
  const nn::PointNetModel eval = build(*base, nn::BnMode::Running, false);
  const pn::Fixture f = pn::load_fixture(*base, eval);
  const int B = base->cfg.batch, N = base->cfg.points;
  // permutation invariance (the max-pool and the shared MLPs do not see the order of the points)
  std::vector<int> perm(static_cast<size_t>(N));
  std::iota(perm.begin(), perm.end(), 0);
  std::srand(5);
  for (int i = N - 1; i > 0; --i) std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(std::rand() % (i + 1))]);
  Tensor shuffled = f.points;
  for (int b = 0; b < B; ++b)
    for (int c = 0; c < 3; ++c)
      for (int n = 0; n < N; ++n) shuffled[static_cast<size_t>((b * 3 + c) * N + n)] = f.points[static_cast<size_t>((b * 3 + c) * N + perm[static_cast<size_t>(n)])];
  const pn::Run a = pn::run_cpu(eval, f.weights, f.points, f.labels, false), s = pn::run_cpu(eval, f.weights, shuffled, f.labels, false);
  check(pn::norm_err(s.logits, a.logits) < 1e-5, "permutation invariance: shuffled points give the same logits (" + std::to_string(pn::norm_err(s.logits, a.logits)) + ")");
  // zero T-Net output => T = I exactly, the transform is the identity and the regulariser is 0
  nn::PointNetWeights w = f.weights;
  for (const std::string& layer : eval.tnet_out_layers) { std::fill(w.at(layer + ".weight").data(), w.at(layer + ".weight").data() + w.at(layer + ".weight").numel(), 0.0f); std::fill(w.at(layer + ".bias").data(), w.at(layer + ".bias").data() + w.at(layer + ".bias").numel(), 0.0f); }
  const pn::Run id = pn::run_cpu(eval, w, f.points, f.labels, false);
  double dev = 0;
  for (int b = 0; b < B; ++b) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) dev = std::max(dev, std::fabs(static_cast<double>(id.trans[static_cast<size_t>((b * 3 + i) * 3 + j)]) - (i == j)));
  check(dev == 0.0, "zero T-Net output: the input transform is exactly the identity");
  const nn::PointNetModel train = build(*base, nn::BnMode::Batch, true);
  const pn::Run tr = pn::run_cpu(train, w, f.points, f.labels, true);
  check(tr.reg < 2e-6 && std::isfinite(tr.loss), "orthogonal transforms: regulariser ~0 (" + std::to_string(tr.reg) + ") and finite, and so are all gradients");
  bool finite = true;
  for (const auto& kv : tr.grads) for (size_t i = 0; i < kv.second.numel(); ++i) finite = finite && std::isfinite(kv.second[i]);
  check(finite, "gradients are finite at an exactly orthogonal transform (sqrt'(0) is kept out of the graph)");
  // determinism
  const pn::Run t1 = pn::run_cpu(train, f.weights, f.points, f.labels, true), t2 = pn::run_cpu(train, f.weights, f.points, f.labels, true);
  bool same = t1.loss == t2.loss;
  for (const auto& kv : t1.grads) same = same && std::memcmp(kv.second.data(), t2.grads.at(kv.first).data(), kv.second.numel() * 4) == 0;
  check(same, "two runs are bit-identical (loss and every gradient)");
  // a trainable parameter set without running statistics
  size_t trainable = 0;
  for (const auto& [name, id2] : train.params) trainable += train.g.node(id2).trainable ? 1 : 0;
  check(t1.grads.size() == trainable, "every trainable parameter has a gradient, the running statistics have none (" + std::to_string(trainable) + ")");
  // frozen BatchNorm (Running mode) trains too: only gamma / beta and the weights get gradients, the loss is a function of the running statistics
  nn::PointNetConfig fc = base->cfg;
  fc.bn = nn::BnMode::Running; fc.with_loss = true;
  const nn::PointNetModel frozen = nn::build_pointnet(fc);
  const pn::Run fr = pn::run_cpu(frozen, f.weights, f.points, f.labels, true);
  check(fr.grads.size() == trainable && std::isfinite(fr.loss) && fr.stats.empty(), "frozen BatchNorm form: forward + backward with running statistics (loss " + std::to_string(fr.loss) + ")");
  // finite differences of the whole network on a few random scalars: independent of the torch fixtures
  {
    const double eps = 3e-3;
    double worst = 0;
    int n = 0;
    std::srand(11);
    nn::PointNetWeights w3 = f.weights;
    for (const char* name : {"feat.conv2.weight", "feat.fstn.fc3.weight", "fc3.bias", "feat.stn.bn2.weight", "feat.stn.conv1.bias"}) {
      Tensor& t = w3.at(name);
      for (int k = 0; k < 4; ++k) {
        const size_t i = static_cast<size_t>(std::rand()) % t.numel();
        const float o = t[i];
        auto loss_at = [&](float v) { t[i] = v; return static_cast<double>(pn::run_cpu(frozen, w3, f.points, f.labels, true).loss); };
        const double num = (loss_at(o + static_cast<float>(eps)) - loss_at(o - static_cast<float>(eps))) / (2 * eps);
        t[i] = o;
        const double ana = fr.grads.at(name)[i];
        worst = std::max(worst, std::fabs(num - ana) / std::max(1.0, std::fabs(num) + std::fabs(ana)));
        ++n;
      }
    }
    check(worst < 2e-2, "finite differences vs the analytic gradient on " + std::to_string(n) + " scalars of the frozen-BN network: " + std::to_string(worst));
  }
}

static void test_config_errors() {
  nn::PointNetConfig ok;
  ok.batch = 4; ok.points = 16; ok.classes = 3;
  check(!throws([&] { nn::build_pointnet(ok); }), "default full-width configuration builds");
  auto bad = [&](const std::function<void(nn::PointNetConfig&)>& mod, const char* needle) {
    nn::PointNetConfig c = ok;
    mod(c);
    return throws([&] { nn::build_pointnet(c); }, needle);
  };
  check(bad([](auto& c) { c.batch = 0; }, "batch"), "config: batch 0 refused");
  check(bad([](auto& c) { c.batch = 1; }, "at least 2"), "config: batch statistics with one cloud refused (torch refuses too)");
  check(!bad([](auto& c) { c.batch = 1; c.bn = nn::BnMode::Running; }, "batch"), "config: one cloud is fine with running statistics");
  check(bad([](auto& c) { c.points = 0; }, "points"), "config: 0 points refused");
  check(bad([](auto& c) { c.classes = 0; }, "classes"), "config: 0 classes refused");
  check(bad([](auto& c) { c.mlp1.clear(); }, "mlp1"), "config: empty mlp1 refused");
  check(bad([](auto& c) { c.mlp2 = {128, -1}; }, "mlp2"), "config: negative width refused");
  check(bad([](auto& c) { c.reg_weight = -1; }, "reg_weight"), "config: negative regulariser weight refused");
  check(bad([](auto& c) { c.batch = 4096; c.points = 1 << 20; }, "2^31"), "config: an activation beyond 2^31 elements refused");
  nn::PointNetConfig inf = ok;
  inf.with_loss = false;
  inf.bn = nn::BnMode::Running;
  const nn::PointNetModel m = nn::build_pointnet(inf);
  check(m.labels < 0 && m.loss < 0 && m.ce < 0 && m.logits >= 0, "inference graph has no labels / loss");
  // 3.5 M parameters: the published PointNetCls(40, feature_transform=True)
  nn::PointNetConfig full;
  full.bn = nn::BnMode::Running; full.with_loss = false;
  const nn::PointNetModel fm = nn::build_pointnet(full);
  size_t trainable = 0, total = 0;
  for (const auto& [n, id] : fm.params) { const size_t k = static_cast<size_t>(numel_of(fm.g.node(id).shape)); total += k; if (fm.g.node(id).trainable) trainable += k; }
  check(trainable == 3471473, "published PointNetCls(40, feature_transform=True) has 3,471,473 trainable parameters, as torch counts (" + std::to_string(trainable) + "; " + std::to_string(total) + " with running statistics)");
}

int main() {
  std::vector<pn::Case> cases;
  try { cases = pn::load_cases(); }
  catch (const std::exception& e) { std::printf("FAIL cannot load the fixtures: %s\n", e.what()); return 1; }
  check(cases.size() >= 8, std::to_string(cases.size()) + " fixture cases found");
  for (const auto& c : cases) test_case(c);
  char msg[300];
  std::snprintf(msg, sizeof msg, "worst over %zu cases: eval %.1e, train outputs %.1e, gradients %.2f of the bound (signal-carrying: %.1e), running statistics %.1e", cases.size(), g_eval_err, g_train_err, g_grad_err, g_rel_err, g_stat_err);
  check(true, msg);
  test_loader(cases);
  test_properties(cases);
  test_config_errors();
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
