// nn/imgnets on the CPU reference executor: FSRCNN, ESPCN, DnCNN and the U-Net against plain torch reference modules
// (tests/data/imgnets, scripts/make_imgnets_fixture.py: random-init, randomised BatchNorm statistics / PReLU slopes / biases,
// float64 autograd). Checked per case: the parameter names and shapes, the forward output in training mode (batch statistics)
// and in inference mode (running statistics), the loss, the gradient of EVERY trainable parameter, the running-statistics
// update, then the checkpoint loader on torch-saved safetensors (also corrupted ones), the name map, config validation and the
// pixel-shuffle / transposed-convolution geometry for scale 1..4.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>

#include "compiler/autodiff.h"
#include "io/safetensors.h"
#include "nn/batchnorm_stats.h"
#include "nn/imgnets.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/imgnets_fixture.h"

using namespace aic;
using namespace aic::nn;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

template <class F>
static bool throws_runtime(F&& f, const char* contains = "") {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(contains) != std::string::npos; } catch (...) { return false; }
  return false;
}

struct CaseResult { double y_train = 0, loss = 0, grads = 0, y_eval = 0, stats = 0; size_t n_grads = 0, n_params = 0; };

// Runs one golden case on the CPU executor; returns the errors (and fails the names / shapes / gradient-set checks itself).
static CaseResult run_case(const imgfx::Golden& gold, const imgfx::Case& c, bool* structure_ok) {
  CaseResult r;
  ImgNetConfig cfg = imgnet_config_from_json(c.config);
  cfg.training = true;
  ImgNetModel m = build_imgnet(cfg);
  // names and shapes == the torch state_dict
  std::set<std::string> want(c.param_names.begin(), c.param_names.end()), have;
  for (const auto& [n, id] : m.params) { (void)id; have.insert(n); }
  bool ok = want == have;
  if (!ok) {
    for (const auto& n : want) if (!have.count(n)) std::printf("     missing in the engine graph: %s\n", n.c_str());
    for (const auto& n : have) if (!want.count(n)) std::printf("     not in the torch module: %s\n", n.c_str());
  }
  for (const auto& [n, id] : m.params) {
    if (!want.count(n)) continue;
    if (m.g.node(id).shape != c.t.at("w:" + n).shape) { ok = false; std::printf("     shape mismatch for %s\n", n.c_str()); }
  }
  *structure_ok = ok;
  if (!ok) return r;
  r.n_params = m.params.size();

  Executor ex(compile(m.g, m.loss, m.keep()));
  auto bind = [&](Executor& e, const ImgNetModel& mm) {
    for (const auto& [n, id] : mm.params) e.param(id) = gold.tensor(c, "w:" + n);
    e.set_input(mm.input, gold.tensor(c, "x"));
    if (mm.base >= 0) e.set_input(mm.base, gold.tensor(c, "base"));
    if (mm.target >= 0) {  // the U-Net CE labels are one flat row per pixel in the graph, [N,H,W] in torch
      const Tensor t = gold.tensor(c, "target");
      e.set_input(mm.target, Tensor(mm.g.node(mm.target).shape, std::vector<float>(t.data(), t.data() + t.numel())));
    }
  };
  bind(ex, m);
  ex.run();
  const Tensor y = gold.tensor(c, "y_train");
  r.y_train = imgfx::scaled_err(ex.value(m.result), y.data(), y.numel());
  r.loss = std::fabs(ex.loss() - gold.tensor(c, "loss_train")[0]) / std::max(1e-6f, std::fabs(gold.tensor(c, "loss_train")[0]));
  std::set<std::string> grad_want, grad_have;
  double gmax = 0;  // gradients are compared relative to max(own scale, 1e-4 * the largest gradient): the bias of a conv in front of a BatchNorm has
                    // a mathematically zero gradient, which is float noise in both implementations
  for (const auto& kv : c.t) {
    if (kv.first.rfind("g:", 0) != 0) continue;
    grad_want.insert(kv.first.substr(2));
    const Tensor g = gold.tensor(c, kv.first);
    for (size_t i = 0; i < g.numel(); ++i) gmax = std::max(gmax, static_cast<double>(std::fabs(g[i])));
  }
  for (const auto& [pn, gn] : ex.program().param_grads) {
    const std::string name = m.g.node(pn).name;
    grad_have.insert(name);
    if (!grad_want.count(name)) continue;
    const Tensor ref = gold.tensor(c, "g:" + name);
    r.grads = std::max(r.grads, imgfx::scaled_err(ex.value(gn), ref.data(), ref.numel(), 1e-4 * gmax));
  }
  r.n_grads = grad_have.size();
  if (grad_want != grad_have) { r.grads = 1e9; std::printf("     gradient set differs from torch (%zu vs %zu)\n", grad_have.size(), grad_want.size()); }
  // running statistics after the training step
  for (const BatchNormStatsRef& b : m.bn_stats) {
    const std::string name = m.g.node(b.running_mean).name.substr(0, m.g.node(b.running_mean).name.size() - std::strlen(".running_mean"));
    Tensor rm = gold.tensor(c, "w:" + name + ".running_mean"), rv = gold.tensor(c, "w:" + name + ".running_var");
    update_running_stats(rm, rv, ex.value(b.stats), 0.1f);
    const Tensor rm1 = gold.tensor(c, "rm_after:" + name), rv1 = gold.tensor(c, "rv_after:" + name);
    r.stats = std::max({r.stats, imgfx::scaled_err(rm.data(), rm1.data(), rm.numel()), imgfx::scaled_err(rv.data(), rv1.data(), rv.numel())});
  }
  // inference graph (running statistics)
  ImgNetConfig icfg = cfg;
  icfg.training = false;
  icfg.with_loss = false;
  ImgNetModel im = build_imgnet(icfg);
  Executor iex(compile(im.g, im.result, {}, 16, false));
  bind(iex, im);
  iex.run();
  const Tensor ye = gold.tensor(c, "y_eval");
  r.y_eval = imgfx::scaled_err(iex.value(im.result), ye.data(), ye.numel());
  return r;
}

static void test_goldens(const imgfx::Golden& gold) {
  double wy = 0, wl = 0, wg = 0, we = 0, ws = 0;
  for (const imgfx::Case& c : gold.cases) {
    bool structure_ok = false, threw = false;
    CaseResult r;
    try { r = run_case(gold, c, &structure_ok); }
    catch (const std::exception& e) { std::printf("     exception: %s\n", e.what()); threw = true; }
    char msg[260];
    std::snprintf(msg, sizeof msg, "%-26s %3zu params  y %.1e  loss %.1e  grads(%zu) %.1e  y_eval %.1e  bn stats %.1e", c.name.c_str(), r.n_params, r.y_train, r.loss, r.n_grads, r.grads, r.y_eval, r.stats);
    const bool ok = !threw && structure_ok && r.y_train < 2e-4 && r.loss < 2e-4 && r.grads < 5e-4 && r.y_eval < 2e-4 && r.stats < 2e-4;
    check(ok, msg);
    wy = std::max(wy, r.y_train); wl = std::max(wl, r.loss); wg = std::max(wg, r.grads); we = std::max(we, r.y_eval); ws = std::max(ws, r.stats);
  }
  std::printf("     worst over %zu golden cases (scaled max error vs torch float64): y %.2e, loss %.2e, grads %.2e, y_eval %.2e, bn stats %.2e\n", gold.cases.size(), wy, wl, wg, we, ws);
}

// ---- geometry: pixel shuffle and transposed convolutions for scale 1..4, odd sizes -----------------------------------------------------------------
static void test_geometry() {
  int cases = 0, bad = 0;
  for (int scale = 1; scale <= 4; ++scale) {
    for (const auto& hw : std::vector<std::pair<int, int>>{{1, 1}, {5, 7}, {8, 8}, {13, 6}}) {
      for (ImgNetKind k : {ImgNetKind::Fsrcnn, ImgNetKind::Espcn}) {
        ImgNetConfig c;
        c.kind = k; c.scale = scale; c.height = hw.first; c.width = hw.second; c.batch = 1; c.channels = 2;
        c.d = 6; c.s = 3; c.m = 1; c.f1 = 6; c.f2 = 4;
        c.with_loss = false; c.training = false;
        const ImgNetModel m = build_imgnet(c);
        const auto& sh = m.g.node(m.result).shape;
        ++cases;
        if (sh != std::vector<int64_t>({1, 2, int64_t{hw.first} * scale, int64_t{hw.second} * scale})) { ++bad; std::printf("     %s scale %d %dx%d -> bad shape\n", imgnet_kind_name(k), scale, hw.first, hw.second); }
      }
    }
  }
  check(bad == 0, "FSRCNN deconvolution and ESPCN pixel shuffle give exactly scale * input for scale 1..4 (" + std::to_string(cases) + " shapes)");
  // pixel_shuffle channel order: output channel c at (h*r+i, w*r+j) = input channel c*r*r + i*r + j at (h, w) (torch's order)
  for (int r = 2; r <= 4; ++r) {
    Graph g;
    const int x = g.param({1, 2 * r * r, 3, 2}, "x");
    const int y = g.pixel_shuffle(x, r);
    const int t = g.input(g.node(y).shape, "t");
    const int loss = g.mse(y, t);
    Executor ex(compile(g, loss, {y}));
    Tensor in = Tensor::randn({1, 2 * r * r, 3, 2}, 5 + r);
    ex.param(x) = in;
    ex.set_input(t, Tensor({1, 2, 3 * r, 2 * r}, 0.0f));
    ex.run();
    bool ok = true;
    for (int c = 0; c < 2; ++c) for (int i = 0; i < r; ++i) for (int j = 0; j < r; ++j) for (int h = 0; h < 3; ++h) for (int w = 0; w < 2; ++w) {
      const float got = ex.value(y)[((c * 3 * r + h * r + i) * 2 * r) + w * r + j];
      const float want = in[(((c * r * r + i * r + j) * 3 + h) * 2) + w];
      ok = ok && got == want;
    }
    check(ok, "pixel_shuffle r=" + std::to_string(r) + " follows torch's channel order (c, i, j)");
  }
  // transposed convolution of the FSRCNN: out[o] = sum over taps; the explicit stride/pad/output_padding formula
  for (int scale = 2; scale <= 4; ++scale) {
    const int H = 5, W = 4, k = 9;
    Graph g;
    const int x = g.param({1, 1, H, W}, "x"), w = g.param({1, 1, k, k}, "w");
    const int y = g.conv_transpose2d(x, w, -1, scale, scale, 4, 4, scale - 1, scale - 1, 1, 1, 1);
    const int t = g.input(g.node(y).shape, "t");
    const int loss = g.mse(y, t);
    Executor ex(compile(g, loss, {y}));
    Tensor in = Tensor::randn({1, 1, H, W}, 11 + scale), ker = Tensor::randn({1, 1, k, k}, 17 + scale);
    ex.param(x) = in; ex.param(w) = ker;
    ex.set_input(t, Tensor({1, 1, H * scale, W * scale}, 0.0f));
    ex.run();
    // direct scatter: input pixel (i, j) adds in * kernel to output rows i*s - 4 + a
    std::vector<double> ref(static_cast<size_t>(H * scale) * static_cast<size_t>(W * scale), 0.0);
    for (int i = 0; i < H; ++i) for (int j = 0; j < W; ++j) for (int a = 0; a < k; ++a) for (int b = 0; b < k; ++b) {
      const int oy = i * scale - 4 + a, ox = j * scale - 4 + b;
      if (oy < 0 || ox < 0 || oy >= H * scale || ox >= W * scale) continue;
      ref[static_cast<size_t>(oy) * static_cast<size_t>(W * scale) + static_cast<size_t>(ox)] += static_cast<double>(in[static_cast<size_t>(i * W + j)]) * ker[static_cast<size_t>(a * k + b)];
    }
    double err = 0;
    for (size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::fabs(ref[i] - ex.value(y)[i]));
    check(err < 1e-4, "9x9 transposed convolution, stride " + std::to_string(scale) + ": explicit scatter reference (max err " + std::to_string(err) + ")");
  }
}

// ---- configuration ---------------------------------------------------------------------------------------------------------------------------------
static void test_config() {
  for (const char* p : {"fsrcnn", "fsrcnn-s", "espcn", "dncnn", "dncnn-b", "unet", "unet-small"}) {
    ImgNetConfig c = imgnet_preset(p);
    if (c.kind == ImgNetKind::Unet) c.height = c.width = 32;
    c.with_loss = true;
    const ImgNetConfig back = imgnet_config_from_json(io::parse_json(imgnet_config_to_json(c)));
    check(imgnet_config_to_json(back) == imgnet_config_to_json(c), std::string("config JSON round trip: ") + p);
  }
  check(throws_runtime([] { imgnet_preset("resnet"); }, "unknown network"), "unknown preset is rejected with a readable message");
  ImgNetConfig u = imgnet_preset("unet-small");
  u.height = 30; u.width = 32;
  check(throws_runtime([&] { build_imgnet(u); }, "multiples of 16"), "U-Net side that is not a multiple of 2^levels is rejected, naming the multiple");
  ImgNetConfig f = imgnet_preset("fsrcnn");
  f.scale = 9;
  check(throws_runtime([&] { build_imgnet(f); }, "scale"), "scale 9 is rejected");
  f.scale = 2; f.loss = ImgLoss::CrossEntropy;
  check(throws_runtime([&] { build_imgnet(f); }, "l2, l1 or huber"), "regression net with a classification loss is rejected");
  f.loss = ImgLoss::L2; f.batch = 0;
  check(throws_runtime([&] { build_imgnet(f); }, "batch"), "batch 0 is rejected");
  f.batch = 4096; f.height = f.width = 16384;
  check(throws_runtime([&] { build_imgnet(f); }, "too large"), "absurd image batch is rejected before anything is allocated");
  ImgNetConfig d = imgnet_preset("dncnn");
  d.depth = 2;
  check(throws_runtime([&] { build_imgnet(d); }, "depth"), "DnCNN depth 2 is rejected");
  check(throws_runtime([] { imgnet_config_from_json(io::parse_json("{\"net\": \"fsrcnn\", \"d\": 1.5}")); }, "integer"), "non-integer config value is rejected");
  check(throws_runtime([] { imgnet_config_from_json(io::parse_json("{\"net\": \"fsrcnn\", \"d\": \"x\"}")); }, "number"), "string where a number is expected is rejected");
  check(throws_runtime([] { imgnet_config_from_json(io::parse_json("[1]")); }, "JSON object"), "non-object config is rejected");
  // the published sizes (parameter counts of the papers' models, with per-channel PReLU slopes)
  ImgNetConfig pf = imgnet_preset("fsrcnn");
  pf.scale = 3; pf.with_loss = false; pf.training = false; pf.height = pf.width = 8;
  const ImgNetModel pm = build_imgnet(pf);
  int64_t total = 0;
  for (const ParamInfo& p : pm.infos) total += numel_of(pm.g.node(p.node).shape);
  // weights 1400 + 672 + 5184 + 672 + 4536 = 12464 (the paper's count) + 173 biases + 172 per-channel PReLU slopes = 12809
  check(total > 12000 && total < 13000, "FSRCNN(56,12,4) has " + std::to_string(total) + " parameters (the paper reports about 12k)");
  // deterministic init
  const ImgNetModel um = build_imgnet([&] { ImgNetConfig c = imgnet_preset("unet-small"); c.height = c.width = 16; c.levels = 2; return c; }());
  const auto a = init_imgnet_params(um, 7), b = init_imgnet_params(um, 7), c2 = init_imgnet_params(um, 8);
  bool same = true, diff = false;
  for (const auto& [n, t] : a) {
    same = same && std::memcmp(t.data(), b.at(n).data(), t.numel() * 4) == 0;
    if (t.numel() > 10 && std::memcmp(t.data(), c2.at(n).data(), t.numel() * 4) != 0) diff = true;
  }
  check(same && diff && a.size() == um.params.size(), "init_imgnet_params is deterministic per seed and differs between seeds");
}

// ---- checkpoints ---------------------------------------------------------------------------------------------------------------------------------
static std::string tmp_dir() {
  const char* t = std::getenv("TMPDIR");
  const std::string d = std::string(t ? t : "/tmp") + "/aic_imgnets_test";
  std::filesystem::create_directories(d);
  return d;
}

static void test_checkpoints(const imgfx::Golden& gold) {
  // torch-saved state_dicts (with num_batches_tracked int64 entries) load by name and equal the fixture weights
  for (const char* nm : {"fsrcnn_s3_rgb", "dncnn_d5", "unet_bn_bilinear_ce"}) {
    const imgfx::Case& c = gold.find(nm);
    ImgNetConfig cfg = imgnet_config_from_json(c.config);
    cfg.training = false; cfg.with_loss = false;
    const ImgNetModel m = build_imgnet(cfg);
    WeightReport rep;
    const auto w = read_imgnet_weights(m, gold.dir + "/" + nm + ".safetensors", {}, &rep);
    double worst = 0;
    for (const auto& [n, t] : w) worst = std::max(worst, imgfx::scaled_err(t.data(), gold.tensor(c, "w:" + n).data(), t.numel()));
    check(w.size() == m.params.size() && worst == 0.0 && rep.missing.empty() && rep.unexpected.empty(),
          std::string("torch-saved checkpoint ") + nm + ".safetensors: " + std::to_string(w.size()) + " tensors equal the module's, num_batches_tracked ignored (" + rep.text() + ")");
  }
  const imgfx::Case& c = gold.find("dncnn_d5");
  ImgNetConfig cfg = imgnet_config_from_json(c.config);
  cfg.training = false; cfg.with_loss = false;
  const ImgNetModel m = build_imgnet(cfg);
  const std::string dir = tmp_dir();
  // write + read round trip with the model's own names, through a prefix ("module." of DataParallel / "model." wrappers)
  std::map<std::string, Tensor> vals;
  for (const auto& [n, id] : m.params) { (void)id; vals[n] = gold.tensor(c, "w:" + n); }
  write_imgnet_weights(dir + "/rt.safetensors", vals);
  auto back = read_imgnet_weights(m, dir + "/rt.safetensors");
  bool eq = back.size() == vals.size();
  for (const auto& [n, t] : vals) eq = eq && std::memcmp(t.data(), back.at(n).data(), t.numel() * 4) == 0;
  check(eq, "write_imgnet_weights / read_imgnet_weights round trip is exact");
  for (const char* prefix : {"module.", "model.", "net."}) {
    std::map<std::string, Tensor> pv;
    for (const auto& [n, t] : vals) pv[prefix + n] = t;
    write_imgnet_weights(dir + "/pref.safetensors", pv);
    WeightReport rep;
    const auto r = read_imgnet_weights(m, dir + "/pref.safetensors", {}, &rep);
    check(r.size() == vals.size() && rep.unexpected.empty(), std::string("a leading \"") + prefix + "\" is stripped automatically");
  }
  {  // KAIR layout: model.N -> dncnn.N through the preset and through a JSON map
    std::map<std::string, Tensor> kv;
    for (const auto& [n, t] : vals) kv["model." + n.substr(6)] = t;  // "dncnn." -> "model."
    write_imgnet_weights(dir + "/kair.safetensors", kv);
    const auto r1 = read_imgnet_weights(m, dir + "/kair.safetensors", name_map_preset("kair"));
    const auto r2 = read_imgnet_weights(m, dir + "/kair.safetensors", parse_name_map("{\"prefix\": {\"model.\": \"dncnn.\"}}"));
    check(throws_runtime([&] { read_imgnet_weights(m, dir + "/kair.safetensors", {}); }, "name-map"), "without the map a KAIR-style checkpoint is refused, pointing at --name-map");
    check(r1.size() == vals.size() && r2.size() == vals.size(), "NameMap: KAIR-style `model.N` names load through the preset and through a JSON prefix map");
  }
  {  // exact rename
    std::map<std::string, Tensor> ev;
    for (const auto& [n, t] : vals) ev[n == "dncnn.0.weight" ? "head.conv.weight" : n] = t;
    write_imgnet_weights(dir + "/exact.safetensors", ev);
    check(throws_runtime([&] { read_imgnet_weights(m, dir + "/exact.safetensors"); }, "lacks tensors"), "a renamed tensor without a name map is reported as missing");
    NameMap nm = parse_name_map("{\"exact\": {\"head.conv.weight\": \"dncnn.0.weight\"}}");
    check(read_imgnet_weights(m, dir + "/exact.safetensors", nm).size() == vals.size(), "NameMap: an exact rename fixes it");
  }
  {  // shape mismatch names both shapes; a missing BN running stat keeps its default; a shared PReLU slope broadcasts
    std::map<std::string, Tensor> sv = vals;
    sv["dncnn.0.weight"] = Tensor({8, 1, 5, 5}, 0.1f);
    write_imgnet_weights(dir + "/shape.safetensors", sv);
    check(throws_runtime([&] { read_imgnet_weights(m, dir + "/shape.safetensors"); }, "[8,1,5,5]"), "shape mismatch: the message shows the checkpoint shape and the one the model needs");
    std::map<std::string, Tensor> nv = vals;
    nv.erase("dncnn.3.running_mean"); nv.erase("dncnn.3.running_var");
    write_imgnet_weights(dir + "/norun.safetensors", nv);
    WeightReport rep;
    const auto r = read_imgnet_weights(m, dir + "/norun.safetensors", {}, &rep);
    check(rep.missing.size() == 2 && r.at("dncnn.3.running_var")[0] == 1.0f && r.at("dncnn.3.running_mean")[0] == 0.0f, "missing BatchNorm running statistics keep mean 0 / var 1 and are reported");
    ImgNetConfig fc = imgnet_preset("fsrcnn-s");
    fc.scale = 2; fc.with_loss = false; fc.training = false; fc.height = fc.width = 8;
    const ImgNetModel fm = build_imgnet(fc);
    std::map<std::string, Tensor> fv = init_imgnet_params(fm, 3);
    fv["first_part.1.weight"] = Tensor({1}, 0.3f);  // nn.PReLU() with a single shared slope
    write_imgnet_weights(dir + "/shared.safetensors", fv);
    const auto fr = read_imgnet_weights(fm, dir + "/shared.safetensors");
    check(fr.at("first_part.1.weight").numel() == 32 && fr.at("first_part.1.weight")[31] == 0.3f, "a shared PReLU slope ([1]) is broadcast to every channel");
    fv["first_part.1.weight"] = Tensor({32, 1, 1}, 0.2f);
    write_imgnet_weights(dir + "/sq.safetensors", fv);
    check(read_imgnet_weights(fm, dir + "/sq.safetensors").at("first_part.1.weight").shape() == std::vector<int64_t>({32}), "shapes that differ in singleton dimensions only are accepted");
    fv["first_part.0.bias"][3] = std::nanf("");
    write_imgnet_weights(dir + "/nan.safetensors", fv);
    check(throws_runtime([&] { read_imgnet_weights(fm, dir + "/nan.safetensors"); }, "NaN"), "a NaN in a checkpoint tensor is rejected");
  }
  // corrupted files: every outcome is a clean exception or a normal load, never a crash (also run under ASan / UBSan)
  {
    std::ifstream f(gold.dir + "/dncnn_d5.safetensors", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::mt19937 rng(99);
    int threw = 0, loaded = 0, n = 0;
    for (int t = 0; t < 400; ++t) {
      std::string b = bytes;
      const int kind = t % 4;
      if (kind == 0) b.resize(rng() % b.size());                                          // truncation
      else if (kind == 1) { for (int k = 0; k < 4; ++k) b[rng() % std::min<size_t>(b.size(), 600)] = static_cast<char>(rng()); }  // header damage
      else if (kind == 2) { for (int k = 0; k < 8; ++k) b[rng() % b.size()] = static_cast<char>(rng()); }                          // anywhere
      else { const size_t pos = rng() % std::min<size_t>(b.size(), 16); b[pos] = static_cast<char>(0xff); }                       // header length field
      const std::string path = dir + "/fuzz.safetensors";
      { std::ofstream o(path, std::ios::binary); o.write(b.data(), static_cast<std::streamsize>(b.size())); }
      ++n;
      try { read_imgnet_weights(m, path); ++loaded; } catch (const std::exception&) { ++threw; }
    }
    check(threw + loaded == n && threw > 0, "corrupted checkpoints (" + std::to_string(n) + " variants): " + std::to_string(threw) + " rejected cleanly, " + std::to_string(loaded) + " loaded, no crash");
  }
  check(throws_runtime([&] { read_imgnet_weights(m, dir + "/does_not_exist.safetensors"); }), "a missing checkpoint file throws");
  check(throws_runtime([] { name_map_preset("nope"); }, "unknown name map"), "unknown name map preset is rejected");
  check(throws_runtime([] { parse_name_map("{\"exact\": {\"a\": 1}}"); }, "must be a string"), "name map with a non-string target is rejected");
}

int main() {
  try {
    const imgfx::Golden gold = imgfx::load();
    test_goldens(gold);
    test_checkpoints(gold);
  } catch (const std::exception& e) {
    check(false, std::string("fixtures: ") + e.what());
  }
  test_geometry();
  test_config();
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
