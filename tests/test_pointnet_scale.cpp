// PointNet at its published size on the CPU reference executor: the full architecture (3.47 M parameters, T-Nets, 1024-wide
// global feature) with random weights, N = 1024 points, batch 32 (override: AIC_PN_BATCH, AIC_PN_POINTS), one forward and one
// training step for classification and for segmentation. Nothing to compare against at this size except sanity (finite,
// loss near ln(k) for random weights, every trainable parameter gets a gradient): the point is that nothing breaks at scale
// (memory plan, 1x1 convolutions over 32768 points, 1088-channel concat). Reports time and peak memory (VmHWM).
// With AIC_POINTNET_FULL_DIR=<dir made by `make_pointnet_fixture.py --full <dir>`> the full-width model is ALSO compared with
// PyTorch (B = 8, N = 256): logits, transforms, loss and all gradients, in eval and train mode.
#include <chrono>
#include <cstdio>

#include "tests/gradcheck.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
namespace pn = aic::test::pn;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

static double ms_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

static void scale_run(nn::PointNetTask task, int B, int N, int classes) {
  const bool seg = task == nn::PointNetTask::Seg;
  nn::PointNetConfig cfg;
  cfg.task = task; cfg.batch = B; cfg.points = N; cfg.classes = classes;
  const char* what = seg ? "segmentation" : "classification";
  // forward (inference graph, running statistics)
  nn::PointNetConfig icfg = cfg;
  icfg.bn = nn::BnMode::Running; icfg.with_loss = false;
  const nn::PointNetModel inf = nn::build_pointnet(icfg);
  const nn::PointNetWeights w = nn::init_pointnet_weights(inf, 3);
  const Tensor pts = pn::random_points(B, N, 5), lab = pn::random_labels(seg ? static_cast<int64_t>(B) * N : B, classes);
  auto t0 = std::chrono::steady_clock::now();
  const pn::Run f = pn::run_cpu(inf, w, pts, lab, false);
  const double fwd_ms = ms_since(t0);
  bool finite = true;
  for (size_t i = 0; i < f.logits.numel(); ++i) finite = finite && std::isfinite(f.logits[i]);
  char msg[300];
  std::snprintf(msg, sizeof msg, "full-size %s forward, B=%d N=%d: %.1f s, logits %lldx%lld finite, peak memory %.0f MB", what, B, N, fwd_ms / 1000, (long long)f.logits.dim(0), (long long)f.logits.dim(1), pn::vm_hwm_mb());
  check(finite && f.logits.dim(0) == (seg ? static_cast<int64_t>(B) * N : B) && f.logits.dim(1) == classes, msg);

  // one training step (batch statistics, backward, all gradients)
  const nn::PointNetModel train = nn::build_pointnet(cfg);
  nn::PointNetWeights w2 = nn::init_pointnet_weights(train, 3);
  // random T-Net outputs so the regulariser is not trivially ~0
  for (const std::string& layer : train.tnet_out_layers) {
    Tensor& t = w2.at(layer + ".weight");
    t = Tensor::randn(t.shape(), 9, 0.01f);
  }
  t0 = std::chrono::steady_clock::now();
  const pn::Run r = pn::run_cpu(train, w2, pts, lab, true);
  const double step_ms = ms_since(t0);
  size_t trainable = 0;
  for (const auto& [n, id] : train.params) trainable += train.g.node(id).trainable;
  bool gfinite = r.grads.size() == trainable;
  for (const auto& kv : r.grads) for (size_t i = 0; i < kv.second.numel(); ++i) gfinite = gfinite && std::isfinite(kv.second[i]);
  const double lnk = std::log(static_cast<double>(classes));
  std::snprintf(msg, sizeof msg, "full-size %s train step (fwd + bwd, %zu BatchNorms), B=%d N=%d: %.1f s, loss %.3f (ln k = %.3f), reg %.3f, %zu gradients finite, peak memory %.0f MB",
                what, train.bns.size(), B, N, step_ms / 1000, r.loss, lnk, r.reg, r.grads.size(), pn::vm_hwm_mb());
  check(gfinite && std::isfinite(r.loss) && r.loss > 0.5 * lnk && r.loss < 3.0 * lnk + 1.0, msg);
}

static void full_width_golden(const std::string& dir) {
  for (const std::string name : {"full_cls", "full_seg"}) {
    pn::Case c;
    c.name = name; c.dir = dir + "/" + name; c.cfg = pn::read_config(c.dir);
    nn::PointNetConfig e = c.cfg, t = c.cfg;
    e.bn = nn::BnMode::Running; e.with_loss = false;
    const nn::PointNetModel eval = nn::build_pointnet(e), train = nn::build_pointnet(t);
    const pn::Fixture f = pn::load_fixture(c, train);
    const pn::Run a = pn::run_cpu(eval, f.weights, f.points, f.labels, false);
    const pn::Run b = pn::run_cpu(train, f.weights, f.points, f.labels, true);
    const std::map<std::string, Tensor> want = pn::prefixed(f.io, "grad.");
    const pn::TolCmp gc = pn::compare_grads_tol(b.grads, want, pn::prefixed(f.io, "tol."));
    const double ee = std::max({pn::norm_err(a.logits, f.io.at("eval.logits")), pn::norm_err(a.trans, f.io.at("eval.trans")), pn::norm_err(a.trans_feat, f.io.at("eval.trans_feat"))});
    const double et = std::max({pn::norm_err(b.logits, f.io.at("train.logits")), pn::norm_err(b.trans, f.io.at("train.trans")), pn::norm_err(b.trans_feat, f.io.at("train.trans_feat"))});
    const double el = std::fabs(b.loss - f.io.at("train.loss")[0]) / std::fabs(f.io.at("train.loss")[0]);
    char msg[300];
    std::snprintf(msg, sizeof msg, "%s (published widths, 3.47 M parameters) vs PyTorch: eval %.1e, train %.1e, loss %.1e, %zu gradients vs the float64 reference: %.2f of 5x PyTorch's own float32 error (worst %s; largest error %.1e of the largest gradient, PyTorch float32 itself %.1e)", name.c_str(), ee, et, el, want.size(), gc.ratio, gc.worst.c_str(), gc.err, gc.torch_err);
    check(ee < 1e-4 && et < 1e-3 && el < 1e-4 && gc.same_set && gc.ratio <= 1.0, msg);
  }
}

int main() {
  const int B = std::getenv("AIC_PN_BATCH") ? std::atoi(std::getenv("AIC_PN_BATCH")) : 32;
  const int N = std::getenv("AIC_PN_POINTS") ? std::atoi(std::getenv("AIC_PN_POINTS")) : 1024;
  try {
    scale_run(nn::PointNetTask::Cls, B, N, 40);
    scale_run(nn::PointNetTask::Seg, B, N, 50);
    if (const char* d = std::getenv("AIC_POINTNET_FULL_DIR")) full_width_golden(d);
    else std::printf("     (set AIC_POINTNET_FULL_DIR to also compare the published widths with PyTorch)\n");
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
