// aic:gpu
// OpenCL tests of the OCR recogniser (any OpenCL runtime, incl. PoCL on a CPU; exits 2 without a device):
//   * a small CRNN (conv + BatchNorm + BiLSTM + CTC) gives the same inference output and the same training step on the GPU executor
//     as on the CPU executor, from identical weights and data
//   * train_ocr() on the device learns the synthetic font (loss falls, model saved) and predict_ocr() reads it back
//   * the real-size CRNN (32 x 400, T = 100, batch 16): inference and one training step on the device, with time, kernel launches
//     and the process's peak resident memory (VmHWM). On PoCL these times are a CPU's, not an Adreno's.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "engine/ocr.h"
#include "engine/runner.h"
#include "io/synth_text.h"
#include "nn/crnn.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static double rel_err(const Tensor& a, const Tensor& b) {
  double m = 0, d = 0;
  for (size_t i = 0; i < a.numel(); ++i) { m = std::max<double>(m, std::fabs(b[i])); d = std::max<double>(d, std::fabs(static_cast<double>(a[i]) - b[i])); }
  return d / std::max(m, 1e-3);
}

static void test_cpu_parity(Session& s, bool fused) {
  std::printf("[CRNN GPU vs CPU, %s LSTM]\n", fused ? "fused" : "unrolled");
  const std::string tag = fused ? "fused: " : "unrolled: ";
  nn::CrnnConfig cfg;
  cfg.in_ch = 1; cfg.img_h = 8; cfg.img_w = 24; cfg.batch = 4; cfg.num_classes = 6;
  cfg.blocks = {{6, 2, 2, true}, {8, 2, 1, true}};
  cfg.hidden = 8; cfg.rnn_layers = 2; cfg.bidirectional = true; cfg.fused_rnn = fused;
  auto cpu = make_cpu_ocr_device();
  auto gpu = make_gpu_ocr_device(s);
  std::map<std::string, Tensor> w;
  for (const auto& sp : nn::crnn_param_specs(cfg)) {
    w[sp.name] = nn::crnn_init_param(cfg, sp, 5);
    if (sp.kind == nn::CrnnParamKind::BnMean) w[sp.name] = Tensor::randn(sp.shape, 3, 0.3f);
    if (sp.kind == nn::CrnnParamKind::BnVar) { w[sp.name] = Tensor::randn(sp.shape, 4, 0.2f); for (size_t i = 0; i < w[sp.name].numel(); ++i) w[sp.name][i] = 1.0f + std::fabs(w[sp.name][i]); }
  }
  const Tensor x = Tensor::randn({4, 1, 8, 24}, 9, 0.7f);

  // inference
  Tensor out[2];
  for (int k = 0; k < 2; ++k) {
    OcrDevice& dev = k == 0 ? *cpu : *gpu;
    Graph g;
    const nn::CrnnNet net = nn::build_crnn(g, cfg, nn::CrnnMode::Eval);
    Program p = compile(std::move(g), net.log_probs, {net.log_probs}, dev.align_floats(), false);
    auto r = dev.make_runner(std::move(p), OcrOptimizer());
    for (const auto& kv : net.params) r->set_param(kv.second, w.at(kv.first));
    r->set_input(net.x, x);
    r->run();
    out[k] = r->read(net.log_probs);
  }
  check(rel_err(out[1], out[0]) < 1e-3, tag + "inference: GPU log_probs == CPU log_probs (rel err " + std::to_string(rel_err(out[1], out[0])) + ")");

  // one training step: loss, BatchNorm statistics and the updated weights
  Tensor tg({4, 3}), il({4}), tl({4});
  const float t0[] = {1, 2, 3, 4, 4, 0, 2, 0, 0, 5, 1, 0};
  for (int i = 0; i < 12; ++i) tg[static_cast<size_t>(i)] = t0[i];
  il[0] = 12; il[1] = 11; il[2] = 9; il[3] = 12; tl[0] = 3; tl[1] = 2; tl[2] = 1; tl[3] = 2;
  float loss[2] = {0, 0};
  std::map<std::string, Tensor> after[2];
  Tensor stats[2];
  for (int k = 0; k < 2; ++k) {
    OcrDevice& dev = k == 0 ? *cpu : *gpu;
    Graph g;
    const nn::CrnnNet net = nn::build_crnn(g, cfg, nn::CrnnMode::Train, 3);
    std::vector<int> keep;
    for (const auto& b : net.bn_stats) keep.push_back(b.second);
    Program p = compile(std::move(g), net.loss, keep, dev.align_floats(), true);
    OcrOptimizer oo;
    auto r = dev.make_runner(std::move(p), oo);
    for (const auto& kv : net.params) r->set_param(kv.second, w.at(kv.first));
    r->set_input(net.x, x); r->set_input(net.targets, tg); r->set_input(net.input_lengths, il); r->set_input(net.target_lengths, tl);
    double gn = 0;
    loss[k] = r->step(1e-3f, 5.0, &gn);
    for (const auto& kv : net.params) after[k][kv.first] = r->get_param(kv.second);
    stats[k] = r->read(net.bn_stats[0].second);
    if (k == 1) std::printf("     (GPU grad norm %.4f)\n", gn);
  }
  check(std::fabs(loss[0] - loss[1]) < 1e-3 * std::max(1.0f, std::fabs(loss[0])), tag + "training step: GPU loss " + std::to_string(loss[1]) + " == CPU loss " + std::to_string(loss[0]));
  check(rel_err(stats[1], stats[0]) < 1e-3, tag + "training step: BatchNorm batch statistics agree");
  double worst = 0;
  std::string where;
  for (const auto& kv : after[0]) {
    const double e = rel_err(after[1].at(kv.first), kv.second);
    if (e > worst) { worst = e; where = kv.first; }
  }
  check(worst < 5e-3, tag + "training step: every updated weight agrees (clipped AdamW; worst rel err " + std::to_string(worst) + " in " + where + ")");
}

static void test_training_on_device(Session& s, const fs::path& scratch) {
  OcrSpec sp;
  sp.device = "gpu"; sp.steps = 160; sp.batch = 16; sp.lr = 3e-3; sp.eval_lines = 48; sp.out_dir = (scratch / "gpu_model").string();
  Control ctl;
  const double t0 = now_s();
  const OcrResult r = train_ocr(s, sp, nullptr, ctl);
  std::printf("     device training: %d steps in %.1f s (%.1f ms/step), loss %.3f -> %.3f, CER %.1f%%, peak %.0f MB\n", r.steps_done, now_s() - t0, r.ms_per_step, r.loss_first, r.loss_last, 100 * r.cer, r.peak_mb);
  check(r.steps_done == 160 && r.loss_last < 0.9 * r.loss_first && !r.cancelled, "train_ocr on the device: the CTC loss falls");
  check(fs::exists(scratch / "gpu_model" / "model.safetensors"), "the model is saved");
  const OcrModel m = load_ocr_model(sp.out_dir);
  io::SynthRng rng(5);
  io::SynthStyle st; st.height = 16;
  std::vector<io::Image> imgs{io::render_text_line("12345", st, rng), io::render_text_line("906", st, rng)};
  const auto g = predict_ocr(s, m, imgs, 4, "gpu");
  const auto c = predict_ocr_on(*make_cpu_ocr_device(), m, imgs, 4);
  check(g.size() == 2 && g[0].text == c[0].text && g[1].text == c[1].text && g[0].greedy == c[0].greedy, "predict_ocr: GPU and CPU decode the same text (\"" + g[0].text + "\", \"" + g[1].text + "\")");
}

static void test_real_size(Session& s, bool fused) {
  std::printf("[real-size CRNN on the device, %s LSTM]\n", fused ? "fused" : "unrolled");
  const std::string tag = fused ? "fused: " : "unrolled: ";
  const int B = 16, S = 24, classes = 64;
  nn::CrnnConfig cfg = nn::crnn_standard(classes, B, 400);
  cfg.fused_rnn = fused;
  auto dev = make_gpu_ocr_device(s);
  const double rss0 = ocr_peak_rss_mb();
  Tensor x = Tensor::randn({B, 1, cfg.img_h, cfg.img_w}, 3, 0.5f);
  {
    Graph g;
    const nn::CrnnNet net = nn::build_crnn(g, cfg, nn::CrnnMode::Eval);
    Program p = compile(std::move(g), net.log_probs, {net.log_probs}, dev->align_floats(), false);
    auto r = dev->make_runner(std::move(p), OcrOptimizer());
    for (const auto& sp : nn::crnn_param_specs(cfg)) r->set_param(net.param(sp.name), nn::crnn_init_param(cfg, sp, 1));
    r->set_input(net.x, x);
    r->run();
    (void)r->read(net.log_probs);  // first run includes kernel compilation
    const size_t l0 = r->launches();
    const double t0 = now_s();
    r->run();
    const Tensor lp = r->read(net.log_probs);
    const double fwd = now_s() - t0;
    double z = 0;
    for (int c = 0; c < classes; ++c) z += std::exp(lp[static_cast<size_t>(c)]);
    check(lp.dim(1) == 100 && std::fabs(z - 1.0) < 1e-3, tag + "real-size inference on the device: log_probs [16,100,64], frame sums to 1");
    std::printf("     real-size inference: %.2f s, %zu kernel launches, peak RSS %.0f MB (before %.0f MB)\n", fwd, r->launches() - l0, ocr_peak_rss_mb(), rss0);
  }
  Graph g;
  const nn::CrnnNet net = nn::build_crnn(g, cfg, nn::CrnnMode::Train, S);
  std::vector<int> keep;
  for (const auto& b : net.bn_stats) keep.push_back(b.second);
  Program p = compile(std::move(g), net.loss, keep, dev->align_floats(), true);
  const size_t nodes = p.graph.size();
  const double arena_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / 1e6;
  auto r = dev->make_runner(std::move(p), OcrOptimizer());
  for (const auto& sp : nn::crnn_param_specs(cfg)) if (sp.trainable) r->set_param(net.param(sp.name), nn::crnn_init_param(cfg, sp, 1));
  Tensor tg({B, S}), il({B}, 100.0f), tl({B}, 12.0f);
  for (size_t i = 0; i < tg.numel(); ++i) tg[i] = static_cast<float>(1 + (i * 7 + i / 5) % (classes - 1));
  r->set_input(net.x, x); r->set_input(net.targets, tg); r->set_input(net.input_lengths, il); r->set_input(net.target_lengths, tl);
  double gn = 0;
  double t0 = now_s();
  const float loss1 = r->step(1e-4f, 5.0, &gn);  // includes kernel compilation
  const double first = now_s() - t0;
  const size_t l0 = r->launches();
  t0 = now_s();
  const float loss2 = r->step(1e-4f, 5.0, &gn);
  const double step_s = now_s() - t0;
  check(std::isfinite(loss1) && loss1 > 5 && std::isfinite(gn) && gn > 0 && loss2 < loss1, tag + "real-size training step on the device: finite loss " + std::to_string(loss1) + " -> " + std::to_string(loss2) + " (second step on the same batch)");
  std::printf("     real-size training: %zu nodes, planned arena %.0f MB, first step %.2f s (with kernel compilation), second %.2f s, %zu kernel launches, peak RSS %.0f MB\n", nodes, arena_mb, first, step_s, r->launches() - l0, ocr_peak_rss_mb());
}

int main() {
  Session s;
  try { s = open_session(1.0, 6.0); } catch (const std::exception& e) { std::printf("no OpenCL device: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", s.dev->name().c_str());
  try {
    const fs::path scratch = fs::temp_directory_path() / ("aic_ocr_gpu_" + std::to_string(::getpid()));
    fs::create_directories(scratch);
    test_cpu_parity(s, false);
    test_cpu_parity(s, true);
    test_training_on_device(s, scratch);
    test_real_size(s, false);
    test_real_size(s, true);
    fs::remove_all(scratch);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_fail) { std::printf("%d FAILED\n", g_fail); return 1; }
  std::printf("all passed\n");
  return 0;
}
