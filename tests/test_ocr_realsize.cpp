// Real-size CRNN on the CPU executor: the standard recogniser (32 x 400 input, T = 100 frames, 7.69 M parameters, 2-layer BiLSTM with
// 256 units per direction) with batch 16: graph size, compile time, one inference forward and one full training step (forward +
// CTC + backward + AdamW), with wall time and the process's peak resident memory (VmHWM). The same shapes on the OpenCL device are in
// tests/test_ocr_gpu.cpp. Numbers are printed so the report can quote them; the assertions only require finite, sane results.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "engine/ocr.h"
#include "nn/crnn.h"

using namespace aic;
using namespace aic::engine;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
  try {
    const int B = 16, S = 24, classes = 64;
    nn::CrnnConfig cfg = nn::crnn_standard(classes, B, 400);
    const int T = cfg.seq_len();
    check(T == 100 && cfg.img_h == 32, "standard CRNN: T = 100 frames from a 32 x 400 image");
    std::printf("     %lld trainable parameters (%.2f M)\n", static_cast<long long>(nn::crnn_param_count(cfg)), nn::crnn_param_count(cfg) / 1e6);
    auto dev = make_cpu_ocr_device();
    const double rss0 = ocr_peak_rss_mb();

    // inference graph
    double t0 = now_s();
    Graph ge;
    const nn::CrnnNet ne = nn::build_crnn(ge, cfg, nn::CrnnMode::Eval);
    const size_t eval_nodes = ge.size();
    Program pe = compile(std::move(ge), ne.log_probs, {ne.log_probs}, dev->align_floats(), false);
    const double compile_eval = now_s() - t0;
    auto re = dev->make_runner(std::move(pe), OcrOptimizer());
    for (const auto& sp : nn::crnn_param_specs(cfg)) re->set_param(ne.param(sp.name), nn::crnn_init_param(cfg, sp, 1));
    Tensor x = Tensor::randn({B, 1, cfg.img_h, cfg.img_w}, 3, 0.5f);
    re->set_input(ne.x, x);
    t0 = now_s();
    re->run();
    const double fwd = now_s() - t0;
    const Tensor lp = re->read(ne.log_probs);
    bool norm = lp.dim(0) == B && lp.dim(1) == T && lp.dim(2) == classes;
    double worst = 0;
    for (int r = 0; r < B * T; ++r) {
      double z = 0;
      for (int c = 0; c < classes; ++c) z += std::exp(lp[static_cast<size_t>(r * classes + c)]);
      worst = std::max(worst, std::fabs(z - 1.0));
    }
    check(norm && worst < 1e-3, "inference forward: log_probs [16,100,64], every frame sums to 1 (worst " + std::to_string(worst) + ")");
    std::printf("     inference: %zu nodes, compile %.2f s, forward %.2f s, peak RSS %.0f MB (before: %.0f MB)\n", eval_nodes, compile_eval, fwd, ocr_peak_rss_mb(), rss0);
    re.reset();

    // training graph
    t0 = now_s();
    Graph g;
    const nn::CrnnNet net = nn::build_crnn(g, cfg, nn::CrnnMode::Train, S);
    const size_t fwd_nodes = g.size();
    std::vector<int> keep;
    for (const auto& s : net.bn_stats) keep.push_back(s.second);
    Program p = compile(std::move(g), net.loss, keep, dev->align_floats(), true);
    const double compile_train = now_s() - t0;
    const size_t all_nodes = p.graph.size();
    const double arena_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / 1e6;
    auto rt = dev->make_runner(std::move(p), OcrOptimizer());
    for (const auto& sp : nn::crnn_param_specs(cfg)) if (sp.trainable) rt->set_param(net.param(sp.name), nn::crnn_init_param(cfg, sp, 1));
    Tensor tg({B, S}), il({B}, static_cast<float>(T)), tl({B}, 12.0f);
    for (size_t i = 0; i < tg.numel(); ++i) tg[i] = static_cast<float>(1 + (i * 7 + i / 5) % (classes - 1));
    rt->set_input(net.x, x); rt->set_input(net.targets, tg); rt->set_input(net.input_lengths, il); rt->set_input(net.target_lengths, tl);
    t0 = now_s();
    double gn = 0;
    const float loss = rt->step(1e-4f, 5.0, &gn);
    const double step_s = now_s() - t0;
    check(std::isfinite(loss) && loss > 5 && loss < 200 && std::isfinite(gn) && gn > 0, "training step: finite CTC loss " + std::to_string(loss) + " and gradient norm " + std::to_string(gn));
    const Tensor st = rt->read(net.bn_stats.back().second);
    check(st.dim(0) == 2 && st.dim(1) == 512 && std::isfinite(st[0]) && st[512] > 0, "BatchNorm statistics of the last block are readable and sane");
    std::printf("     training: %zu nodes forward, %zu with backward, compile %.2f s, planned arena %.0f MB, step %.1f s, peak RSS %.0f MB\n", fwd_nodes, all_nodes, compile_train, arena_mb, step_s, ocr_peak_rss_mb());
    const double peak = ocr_peak_rss_mb();
    check(peak > 0 && peak < 4000, "peak resident memory " + std::to_string(peak) + " MB < 4 GB");
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_fail) { std::printf("%d FAILED\n", g_fail); return 1; }
  std::printf("all passed\n");
  return 0;
}
