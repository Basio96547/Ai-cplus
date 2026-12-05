// aic:gpu
// Real-size audio networks, one process per (network, backend) so that the peak resident memory (VmHWM) of each run is its own:
//   MatchboxNet-3x1x64   35 classes, kws40, 1 s (40 x 51), batch 32
//   ECAPA-TDNN C=512     100 speakers, 80-mel fbank, 3 s (80 x 301), batch 8
//   PANNs CNN6           527 classes (AudioSet), panns64, 10 s (1001 x 64), batch 4
//   PANNs MobileNetV1    527 classes, same input, batch 4
// Each child builds the training graph, runs a frozen-statistics forward pass (cold = includes kernel compilation, then warm) and
// training steps (batch statistics, AdamW), on the CPU reference executor and on the OpenCL device, and reports the times and
// the VmHWM. The parent checks that both backends finish with finite numbers, that the OpenCL logits / loss / updated weights
// agree with the CPU ones on the same weights and inputs, and prints a table. Random weights and random features: this is about
// size, speed and memory, not accuracy. AIC_REALSIZE_SKIP_CPU=1 skips the (slow) CPU runs, AIC_REALSIZE_ONLY=name runs one network.
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "engine/audio_rng.h"
#include "engine/audio_train.h"

using namespace aic;
using namespace aic::engine;
using Clock = std::chrono::steady_clock;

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
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static double vm_hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return -1;
}

struct Config {
  const char* name;
  AudioModelSpec spec;
  int batch;
  bool multilabel;
  int train_steps_gpu;
};

static std::vector<Config> configs() {
  std::vector<Config> c;
  {
    AudioModelSpec m;
    m.arch = "matchboxnet"; m.width = 64; m.blocks = 3; m.repeat = 1; m.classes = 35;
    c.push_back({"matchboxnet_3x1x64", m, 32, false, 2});
  }
  {
    AudioModelSpec m;
    m.arch = "ecapa"; m.width = 512; m.embedding = 192; m.classes = 100;  // 3 s default, fbank80
    c.push_back({"ecapa_c512", m, 8, false, 2});
  }
  {
    AudioModelSpec m;
    m.arch = "cnn6"; m.classes = 527; m.multilabel = true;  // 10 s default, panns64
    c.push_back({"cnn6", m, 4, true, 2});
  }
  {
    AudioModelSpec m;
    m.arch = "mobilenet"; m.classes = 527; m.multilabel = true;
    c.push_back({"mobilenet_v1", m, 4, true, 2});
  }
  return c;
}

// ---- the child: one network on one backend; prints "key value" lines to `out` ---------------------------------------------------
static int child(const Config& c, bool gpu, FILE* out) {
  const AudioBackend be = gpu ? open_gpu_audio_backend(1.0, 6.0) : cpu_audio_backend();
  const AudioFeatureSpec fs = audio_feature_spec(c.spec);
  const int B = c.batch;
  std::fprintf(out, "backend %s\n", be.name.c_str());
  std::fprintf(out, "input %dx%d\n", fs.rows, fs.frames);
  audio::Rng rng(12345);
  Tensor x(fs.transpose ? std::vector<int64_t>{B, 1, fs.frames, fs.rows} : std::vector<int64_t>{B, fs.rows, fs.frames});
  for (size_t i = 0; i < x.numel(); ++i) x[i] = static_cast<float>(rng.normal());
  const nn::AudioLoss kind = c.multilabel ? nn::AudioLoss::Bce : nn::AudioLoss::SoftmaxCE;

  // frozen-statistics forward (the evaluation / inference graph)
  auto t = Clock::now();
  nn::AudioNet ev = build_audio_net(c.spec, B, false, nn::AudioLoss::None);
  nn::AudioWeights w = nn::init_weights(ev, 7);
  std::unique_ptr<AudioExec> fx = be.make(compile(ev.g, ev.root(), ev.keep(), be.align_floats, false));
  for (const auto& [name, id] : ev.params) fx->set_param(id, w.at(name));
  std::fprintf(out, "params %lld\n", static_cast<long long>(nn::count_trainable(ev)));
  std::fprintf(out, "build_forward_ms %.1f\n", ms_since(t));
  fx->set_input(ev.x, x);
  t = Clock::now();
  fx->run();
  Tensor lg = fx->read(ev.logits);
  std::fprintf(out, "forward_cold_ms %.1f\n", ms_since(t));
  t = Clock::now();
  fx->run();
  lg = fx->read(ev.logits);
  std::fprintf(out, "forward_warm_ms %.1f\n", ms_since(t));
  double ss = 0;
  bool finite = true;
  for (size_t i = 0; i < lg.numel(); ++i) { ss += static_cast<double>(lg[i]) * lg[i]; finite = finite && std::isfinite(lg[i]); }
  std::fprintf(out, "logits_finite %d\nlogits_sumsq %.9g\nlogit0 %.9g\n", finite ? 1 : 0, ss, static_cast<double>(lg[0]));
  std::fprintf(out, "vmhwm_forward_mb %.0f\n", vm_hwm_mb());
  fx.reset();

  // training steps with batch statistics
  t = Clock::now();
  nn::AudioNet tr = build_audio_net(c.spec, B, true, kind);
  std::unique_ptr<AudioExec> ex = be.make(compile(tr.g, tr.loss, tr.keep(), be.align_floats, true));
  for (const auto& [name, id] : tr.params) ex->set_param(id, w.at(name));
  ex->use_adamw(1e-3f, 1e-4f);
  std::fprintf(out, "build_train_ms %.1f\n", ms_since(t));
  const size_t K = static_cast<size_t>(c.spec.classes);
  Tensor y = c.multilabel ? Tensor({B, static_cast<int64_t>(K)}) : Tensor({B});
  for (int b = 0; b < B; ++b) {
    if (c.multilabel) { for (int k = 0; k < 3; ++k) y[static_cast<size_t>(b) * K + rng.below(static_cast<uint32_t>(K))] = 1.0f; }
    else y[static_cast<size_t>(b)] = static_cast<float>(rng.below(static_cast<uint32_t>(K)));
  }
  ex->set_input(tr.x, x);
  ex->set_input(tr.labels, y);
  const int steps = gpu ? c.train_steps_gpu : 1;
  double loss_first = 0, loss_last = 0;
  for (int s = 0; s < steps; ++s) {
    t = Clock::now();
    const double l = ex->train_step(0, nullptr);
    const double dt = ms_since(t);
    if (s == 0) {
      loss_first = l;
      std::fprintf(out, "train_cold_ms %.1f\n", dt);
      // the sum of |w| of the first parameter (map order) after the first step identifies the update
      const Tensor p0 = ex->get_param(tr.params.begin()->second);
      double a = 0;
      for (size_t i = 0; i < p0.numel(); ++i) a += std::fabs(p0[i]);
      std::fprintf(out, "param0_abs %.9g\n", a);
    }
    if (s == steps - 1 && s > 0) std::fprintf(out, "train_warm_ms %.1f\n", dt);
    loss_last = l;
  }
  std::fprintf(out, "loss_first %.9g\nloss_last %.9g\n", loss_first, loss_last);
  std::fprintf(out, "vmhwm_train_mb %.0f\n", vm_hwm_mb());
  return 0;
}

// ---- the parent ----------------------------------------------------------------------------------------------------------------------
static std::map<std::string, std::string> run_child(const Config& c, bool gpu, int* status) {
  int fd[2];
  if (pipe(fd) != 0) { *status = -1; return {}; }
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    close(fd[0]);
    FILE* out = fdopen(fd[1], "w");
    int rc = 1;
    try { rc = child(c, gpu, out); }
    catch (const std::exception& e) { std::fprintf(out, "error %s\n", e.what()); rc = 3; }
    std::fclose(out);
    _exit(rc);
  }
  close(fd[1]);
  std::map<std::string, std::string> kv;
  FILE* in = fdopen(fd[0], "r");
  char line[1024];
  while (std::fgets(line, sizeof line, in)) {
    std::string s = line;
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    const size_t sp = s.find(' ');
    kv[s.substr(0, sp)] = sp == std::string::npos ? "" : s.substr(sp + 1);
  }
  std::fclose(in);
  int st = 0;
  waitpid(pid, &st, 0);
  *status = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + (WIFSIGNALED(st) ? WTERMSIG(st) : 0);
  return kv;
}

static double num(const std::map<std::string, std::string>& m, const char* k) {
  const auto it = m.find(k);
  return it == m.end() ? -1.0 : std::atof(it->second.c_str());
}

int main() {
  const char* only = std::getenv("AIC_REALSIZE_ONLY");
  const bool skip_cpu = std::getenv("AIC_REALSIZE_SKIP_CPU") && std::string(std::getenv("AIC_REALSIZE_SKIP_CPU")) == "1";
  std::printf("%-20s %-9s %9s %9s %9s %10s %10s %9s %9s\n", "network", "backend", "params", "fwd cold", "fwd warm", "step cold", "step warm", "peak fwd", "peak train");
  std::vector<std::string> rows;
  for (const Config& c : configs()) {
    if (only && std::string(only) != c.name) continue;
    std::map<std::string, std::map<std::string, std::string>> r;
    for (const bool gpu : {false, true}) {
      if (!gpu && skip_cpu) continue;
      int status = 0;
      r[gpu ? "gpu" : "cpu"] = run_child(c, gpu, &status);
      const auto& m = r[gpu ? "gpu" : "cpu"];
      const std::string tag = std::string(c.name) + (gpu ? " on OpenCL" : " on CPU");
      if (status == 2 && gpu) { std::printf("NO OPENCL DEVICE\n"); return 2; }
      check(status == 0 && m.count("vmhwm_train_mb"), tag + ": forward and training step completed (exit status " + std::to_string(status) + (m.count("error") ? ", " + m.at("error") : "") + ")");
      if (status != 0 || !m.count("vmhwm_train_mb")) continue;
      check(num(m, "logits_finite") == 1 && std::isfinite(num(m, "loss_first")) && std::isfinite(num(m, "loss_last")) && num(m, "loss_first") > 0, tag + fmt(": finite logits and loss (first-step loss %.4f)", num(m, "loss_first")));
      check(num(m, "vmhwm_train_mb") > 0 && num(m, "vmhwm_train_mb") < 3000, tag + fmt(": peak resident memory %.0f MB (forward only %.0f MB)", num(m, "vmhwm_train_mb"), num(m, "vmhwm_forward_mb")));
      std::printf("%-20s %-9s %9.0f %7.0fms %7.0fms %8.0fms %8.0fms %7.0fMB %7.0fMB\n", c.name, gpu ? "opencl" : "cpu", num(m, "params"), num(m, "forward_cold_ms"), num(m, "forward_warm_ms"), num(m, "train_cold_ms"),
                  m.count("train_warm_ms") ? num(m, "train_warm_ms") : -1.0, num(m, "vmhwm_forward_mb"), num(m, "vmhwm_train_mb"));
      std::fflush(stdout);
    }
    if (r.count("cpu") && r.count("gpu") && r["cpu"].count("loss_first") && r["gpu"].count("loss_first")) {
      const auto& a = r["cpu"];
      const auto& b = r["gpu"];
      auto rel = [](double x, double y) { return std::fabs(x - y) / std::max(1e-12, std::fabs(x)); };
      check(rel(num(a, "logits_sumsq"), num(b, "logits_sumsq")) < 2e-3 && std::fabs(num(a, "logit0") - num(b, "logit0")) < 2e-3 * (1 + std::fabs(num(a, "logit0"))),
            std::string(c.name) + fmt(": OpenCL forward == CPU forward at real size (sum of squares %.6g vs %.6g, rel diff %.1e)", num(b, "logits_sumsq"), num(a, "logits_sumsq"), rel(num(a, "logits_sumsq"), num(b, "logits_sumsq"))));
      check(rel(num(a, "loss_first"), num(b, "loss_first")) < 2e-3 && rel(num(a, "param0_abs"), num(b, "param0_abs")) < 1e-3,
            std::string(c.name) + fmt(": first training step: loss %.6f (CPU) vs %.6f (OpenCL), first weight tensor after the AdamW update %.6g vs %.6g", num(a, "loss_first"), num(b, "loss_first"), num(a, "param0_abs"), num(b, "param0_abs")));
    }
    if (r.count("gpu") && r["gpu"].count("loss_last") && r["gpu"].count("train_warm_ms"))
      check(std::isfinite(num(r["gpu"], "loss_last")), std::string(c.name) + fmt(": loss after %d OpenCL steps %.4f (first %.4f)", c.train_steps_gpu, num(r["gpu"], "loss_last"), num(r["gpu"], "loss_first")));
  }
  if (g_fail) { std::printf("\n%d FAILED\n", g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
