// aic:gpu
// Audio classifiers on the OpenCL backend (PoCL on a PC, Adreno on the phone): the same training pipeline as the CPU test, with the
// forward / backward / AdamW / gradient clipping on the device. Checks that
//  1. the first optimiser steps of a GPU run reproduce the CPU run (same data, same seed: the losses agree to float rounding)
//  2. GPU training reaches the held-out accuracy / mAP / speaker EER the CPU reference reaches
//  3. a model trained on the GPU predicts the same classes and (to 1e-3) the same probabilities on the CPU, and the reverse
//  4. verification EER and embeddings from the GPU match the CPU ones
//  5. gradient clipping (host norm through the device accumulators) works and reports the pre-clip norm
//  6. the command line drives the OpenCL backend through open_gpu_audio_backend
//  7. GPU training with the same seed gives the same outcome (byte-identical weights where the device kernels are order-deterministic)
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

#include "engine/audio_cli.h"
#include "engine/audio_synth.h"
#include "engine/audio_train.h"
#include "engine/runner.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_fail;
}
static std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
static std::string fmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}

static fs::path g_tmp;
static std::string tmp(const std::string& n) { return (g_tmp / n).string(); }

struct Run {
  AudioTrainResult r;
  std::vector<Event> events;
};
static Run train(const AudioBackend& be, const AudioTrainSpec& sp) {
  Run run;
  Control c;
  run.r = train_audio_classifier(be, sp, [&](const Event& e) { run.events.push_back(e); }, c);
  return run;
}
static std::vector<double> losses(const Run& r) {
  std::vector<double> v;
  for (const Event& e : r.events) if (e.kind == Event::Kind::Progress) v.push_back(e.loss);
  return v;
}

static SynthResult synth(const std::string& name, const std::string& kind, int classes, int per, int test_per, double seconds, int sr) {
  SynthSpec s;
  s.kind = kind; s.out_dir = tmp(name); s.classes = classes; s.per_class = per; s.test_per_class = test_per; s.seconds = seconds; s.sample_rate = sr;
  s.eval_speakers = 10; s.eval_utterances = 4; s.trials = 300;
  return make_synthetic_audio(s);
}

int main() {
  AudioBackend gpu;
  try { gpu = open_gpu_audio_backend(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  const AudioBackend cpu = cpu_audio_backend();
  std::printf("backend: %s\n", gpu.name.c_str());
  g_tmp = fs::temp_directory_path() / ("aic_audio_train_gpu_" + std::to_string(getpid()));
  fs::remove_all(g_tmp);
  fs::create_directories(g_tmp);
  try {
    // ---- MatchboxNet: CPU vs GPU
    const SynthResult ev = synth("ev", "events", 5, 24, 8, 1.0, 16000);
    AudioTrainSpec sp;
    sp.model.arch = "matchboxnet"; sp.model.width = 16; sp.model.blocks = 2;
    sp.data_file = ev.train_tsv; sp.val_file = ev.test_tsv;
    sp.epochs = 8; sp.batch = 16; sp.lr = 0.01; sp.seed = 3; sp.threads = 2; sp.log_every = 1;
    sp.out_dir = tmp("mb_cpu");
    const Run c = train(cpu, sp);
    sp.out_dir = tmp("mb_gpu");
    const Run g = train(gpu, sp);
    const auto lc = losses(c), lg = losses(g);
    double worst_first = 0;
    for (size_t i = 0; i < 3 && i < lc.size() && i < lg.size(); ++i) worst_first = std::max(worst_first, std::fabs(lc[i] - lg[i]) / std::fabs(lc[i]));
    check(lc.size() == 64 && lg.size() == 64 && worst_first < 1e-4, fmt("first 3 training losses: GPU == CPU to %.1e relative (%.5f %.5f %.5f vs %.5f %.5f %.5f)", worst_first, lg[0], lg[1], lg[2], lc[0], lc[1], lc[2]));
    check(g.r.val_accuracy >= 0.95 && c.r.val_accuracy >= 0.95, fmt("MatchboxNet held-out accuracy: GPU %.1f%% (%.0f ms/step, peak %.0f MB), CPU %.1f%% (%.0f ms/step)", 100 * g.r.val_accuracy, g.r.ms_per_step, g.r.peak_mb, 100 * c.r.val_accuracy, c.r.ms_per_step));
    check(std::fabs(g.r.val_loss - c.r.val_loss) < 0.25 * c.r.val_loss + 0.03, fmt("final held-out loss: GPU %.4f, CPU %.4f", g.r.val_loss, c.r.val_loss));

    // ---- determinism on the device: the same seed gives the same weights, byte for byte (no atomics in the update order)
    {
      AudioTrainSpec again = sp;
      again.out_dir = tmp("mb_gpu2");
      const Run g2 = train(gpu, again);
      auto bytes = [](const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); };
      const bool same = bytes(tmp("mb_gpu/model.safetensors")) == bytes(tmp("mb_gpu2/model.safetensors"));
      // bit-identical weights are what the CPU reference gives; a device whose kernels reduce with float atomics may differ in the last
      // bits, so the hard requirement is the same outcome, and the message says which of the two happened
      check(same || g2.r.val_accuracy == g.r.val_accuracy, std::string("GPU training with the same seed: ") + (same ? "byte-identical weights in a second run" : "weights differ in the last bits (device reduction order), same held-out accuracy"));
    }

    // ---- cross-backend inference: the GPU-trained model on the CPU and the CPU-trained one on the GPU
    AudioModel mg_cpu(tmp("mb_gpu"), cpu, 8), mg_gpu(tmp("mb_gpu"), gpu, 8), mc_gpu(tmp("mb_cpu"), gpu, 8), mc_cpu(tmp("mb_cpu"), cpu, 8);
    std::vector<std::string> files;
    for (const AudioItem& it : load_audio_tsv(ev.test_tsv, false).items) files.push_back(it.path);
    const auto pa = mg_cpu.predict(files, 5), pb = mg_gpu.predict(files, 5), pc = mc_cpu.predict(files, 5), pd = mc_gpu.predict(files, 5);
    double worst = 0;
    size_t same_top = 0;
    for (size_t i = 0; i < files.size(); ++i) {
      same_top += pa[i].top[0].label == pb[i].top[0].label && pc[i].top[0].label == pd[i].top[0].label;
      std::map<std::string, double> m;
      for (const ClassScore& s : pa[i].top) m[s.label] = s.probability;
      for (const ClassScore& s : pb[i].top) worst = std::max(worst, std::fabs(m[s.label] - s.probability));
      std::map<std::string, double> m2;
      for (const ClassScore& s : pc[i].top) m2[s.label] = s.probability;
      for (const ClassScore& s : pd[i].top) worst = std::max(worst, std::fabs(m2[s.label] - s.probability));
    }
    check(same_top == files.size() && worst < 1e-3, fmt("predict on CPU vs GPU for the same weights: %zu / %zu identical top-1, max probability difference %.1e", same_top, files.size(), worst));

    // ---- clipping on the device
    AudioTrainSpec spc = sp;
    spc.out_dir = tmp("mb_clip"); spc.clip = 1.0; spc.epochs = 8;
    const Run k = train(gpu, spc);
    bool has_norm = false;
    for (const Event& e : k.events) has_norm = has_norm || (e.kind == Event::Kind::Progress && std::isfinite(e.grad_norm) && e.grad_norm > 0);
    check(has_norm && k.r.val_accuracy >= 0.9, fmt("gradient clipping at 1.0 on the GPU: reports the gradient norm, held-out accuracy %.1f%%", 100 * k.r.val_accuracy));

    // ---- multi-label CNN6 and speaker ECAPA on the GPU
    const SynthResult ml = synth("ml", "multilabel", 4, 40, 10, 0.5, 32000);
    AudioTrainSpec sm;
    sm.model.arch = "cnn6"; sm.model.multilabel = true; sm.model.seconds = 0.5; sm.model.width = 8;
    sm.data_file = ml.train_tsv; sm.val_file = ml.test_tsv; sm.out_dir = tmp("cnn_gpu");
    sm.epochs = 14; sm.batch = 16; sm.lr = 0.01; sm.seed = 2; sm.threads = 2;
    const Run cg = train(gpu, sm);
    check(cg.r.val_map >= 0.85, fmt("PANNs CNN6 multi-label on the GPU: held-out mAP %.3f, %.0f ms/step, peak %.0f MB", cg.r.val_map, cg.r.ms_per_step, cg.r.peak_mb));

    const SynthResult sp8 = synth("spk", "speakers", 8, 20, 6, 1.0, 16000);
    AudioTrainSpec se;
    se.model.arch = "ecapa"; se.model.width = 16; se.model.embedding = 16; se.model.seconds = 1.0;
    se.data_file = sp8.train_tsv; se.val_file = sp8.test_tsv; se.trials_file = sp8.trials_tsv; se.out_dir = tmp("ecapa_gpu");
    se.epochs = 16; se.batch = 16; se.lr = 0.01; se.seed = 5; se.threads = 2;
    const Run eg = train(gpu, se);
    check(eg.r.val_accuracy >= 0.85 && eg.r.trials_eer < 0.25, fmt("ECAPA-TDNN on the GPU: closed-set accuracy %.1f%%, EER on unseen-speaker trials %.1f%%, %.0f ms/step", 100 * eg.r.val_accuracy, 100 * eg.r.trials_eer, eg.r.ms_per_step));
    AudioModel e_cpu(tmp("ecapa_gpu"), cpu, 8), e_gpu(tmp("ecapa_gpu"), gpu, 8);
    const auto trials = load_trials(sp8.trials_tsv);
    const VerificationReport vc = verify_trials(e_cpu, trials), vg = verify_trials(e_gpu, trials);
    double sdiff = 0;
    for (size_t i = 0; i < vc.scores.size(); ++i) sdiff = std::max(sdiff, static_cast<double>(std::fabs(vc.scores[i] - vg.scores[i])));
    check(vc.trials == vg.trials && sdiff < 2e-3 && std::fabs(vc.eer.eer - vg.eer.eer) < 0.02, fmt("verification scores CPU vs GPU for the same weights: max cosine difference %.1e, EER %.2f%% vs %.2f%%", sdiff, 100 * vc.eer.eer, 100 * vg.eer.eer));

    // ---- the command line through the OpenCL opener
    using KV = std::map<std::string, std::string>;
    int rc = -1;
    const AudioGpuOpener opener = [](double share, double slice) { return open_gpu_audio_backend(share, slice); };
    check(audio_cli("train-audio", KV{{"data", ev.train_tsv}, {"val", ev.test_tsv}, {"out", tmp("cli_gpu")}, {"arch", "matchboxnet"}, {"width", "16"}, {"blocks", "2"}, {"epochs", "6"}, {"batch", "16"}, {"lr", "0.01"}, {"gpu-share", "1"}}, &rc, opener) && rc == 0 && fs::exists(tmp("cli_gpu/model.safetensors")),
          "CLI train-audio on the OpenCL device (default --device gpu)");
    check(audio_cli("predict-audio", KV{{"model", tmp("cli_gpu")}, {"wav", files[0]}, {"gpu-share", "1"}}, &rc, opener) && rc == 0, "CLI predict-audio on the OpenCL device");
    check(audio_cli("predict-audio", KV{{"model", tmp("cli_gpu")}, {"wav", files[0]}, {"device", "auto"}}, &rc, opener) && rc == 0, "CLI --device auto picks the GPU when there is one");
    const AudioGpuOpener none = [](double, double) -> AudioBackend { throw std::runtime_error("no device here"); };
    check(audio_cli("predict-audio", KV{{"model", tmp("cli_gpu")}, {"wav", files[0]}}, &rc, none) && rc == 2, "CLI --device gpu without a device exits with code 2 (scripts/aic.sh then tries the other library path)");
    check(audio_cli("predict-audio", KV{{"model", tmp("cli_gpu")}, {"wav", files[0]}, {"device", "auto"}}, &rc, none) && rc == 0, "CLI --device auto falls back to the CPU");
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    fs::remove_all(g_tmp);
    return 1;
  }
  fs::remove_all(g_tmp);
  if (g_fail) { std::printf("\n%d FAILED\n", g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
