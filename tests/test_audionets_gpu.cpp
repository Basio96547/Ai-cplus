// aic:gpu
// Audio networks on the OpenCL backend (PoCL on a PC, Adreno on the phone): every torch golden case (MatchboxNet, ECAPA-TDNN,
// PANNs CNN6 / MobileNetV1) in eval and train mode must match torch float64 AND the CPU reference executor: outputs, loss,
// every parameter gradient and the BatchNorm batch statistics. Runs are deterministic (bit-identical on repeat). One GPU
// training run on a tiny task proves forward + backward + AdamW + the host-side running-statistics update work together.
#define AIC_AN_GPU 1
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>

#include "backends/adreno/adreno_executor.h"
#include "tests/audionets_cases.h"
#include "tests/gradcheck.h"

using namespace aic;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

// Largest gradient value of a result: the unit in which gradients that are mathematically zero (the bias in front of a
// softmax) and tiny next to the others are compared.
static double grad_scale(const std::map<std::string, Tensor>& grads) {
  double s = 0;
  for (const auto& kv : grads) for (size_t i = 0; i < kv.second.numel(); ++i) s = std::max(s, static_cast<double>(std::fabs(kv.second[i])));
  return s;
}

// Worst normalised difference between two results over outputs, loss, batch statistics and every gradient.
static double result_diff(const an::Result& a, const an::Result& b) {
  double w = 0;
  auto upd = [&](double e) { w = std::max(w, e); };
  if (b.logits.numel()) upd(an::norm_err(a.logits, b.logits));
  upd(an::norm_err(a.embedding, b.embedding));
  if (b.stats.numel()) upd(an::norm_err(a.stats, b.stats, 1e-4));
  if (b.has_loss) upd(std::fabs(a.loss - b.loss) / std::max(1e-6, std::fabs(b.loss)));
  if (a.grads.size() != b.grads.size()) upd(1e9);
  const double floor = std::max(1e-5, 1e-3 * grad_scale(b.grads));
  for (const auto& kv : b.grads) {
    const auto it = a.grads.find(kv.first);
    upd(it == a.grads.end() ? 1e9 : an::norm_err(it->second, kv.second, floor));
  }
  return w;
}

static bool bit_equal(const an::Result& a, const an::Result& b) {
  auto eq = [](const Tensor& x, const Tensor& y) { return x.same_shape(y) && std::memcmp(x.data(), y.data(), x.numel() * sizeof(float)) == 0; };
  if (!eq(a.logits, b.logits) || !eq(a.embedding, b.embedding) || !eq(a.stats, b.stats) || a.grads.size() != b.grads.size()) return false;
  for (const auto& kv : a.grads) if (!b.grads.count(kv.first) || !eq(kv.second, b.grads.at(kv.first))) return false;
  return true;
}

static void test_goldens(const an::Golden& gold, cl::Device& dev) {
  double worst_torch = 0, worst_cpu = 0;
  for (const an::Case& c : gold.cases) {
    double d_torch = 0, d_cpu = 0;
    for (bool train : {false, true}) {
      const an::Result g = an::run_gpu(c, gold, train, dev), cpu = an::run_cpu(c, gold, train);
      // against torch: outputs and loss, and in train mode every gradient
      const std::string pre = train ? "train_" : "eval_";
      double e = an::norm_err(g.embedding, gold.get(c, pre + "embedding"));
      if (c.has(pre + "logits")) e = std::max(e, an::norm_err(g.logits, gold.get(c, pre + "logits")));
      if (c.has(pre + "loss")) e = std::max(e, std::fabs(g.loss - gold.get(c, pre + "loss")[0]) / std::max(1e-6, std::fabs(static_cast<double>(gold.get(c, pre + "loss")[0]))));
      if (train) {
        std::map<std::string, Tensor> ref;
        for (const auto& kv : c.t) if (kv.first.rfind("g:", 0) == 0) ref[kv.first.substr(2)] = gold.get(c, kv.first);
        const double floor = std::max(1e-5, 1e-3 * grad_scale(ref));
        if (ref.size() != g.grads.size()) e = 1e9;
        for (const auto& kv : ref) {
          const auto it = g.grads.find(kv.first);
          e = std::max(e, it == g.grads.end() ? 1e9 : an::norm_err(it->second, kv.second, floor));
        }
      }
      d_torch = std::max(d_torch, e);
      d_cpu = std::max(d_cpu, result_diff(g, cpu));
    }
    worst_torch = std::max(worst_torch, d_torch); worst_cpu = std::max(worst_cpu, d_cpu);
    char msg[200];
    std::snprintf(msg, sizeof msg, "%-30s GPU vs torch %.1e   GPU vs CPU executor %.1e (eval + train)", c.name.c_str(), d_torch, d_cpu);
    check(d_torch < 2e-4 && d_cpu < 2e-4, msg);
  }
  std::printf("     worst over %zu cases: vs torch %.2e, vs CPU %.2e\n", gold.cases.size(), worst_torch, worst_cpu);
}

static void test_determinism(const an::Golden& gold, cl::Device& dev) {
  int n = 0, same = 0;
  for (const an::Case& c : gold.cases) {
    const an::Result a = an::run_gpu(c, gold, true, dev), b = an::run_gpu(c, gold, true, dev);
    ++n; same += bit_equal(a, b);
  }
  check(same == n, "GPU runs are bit-identical on repeat (" + std::to_string(same) + "/" + std::to_string(n) + " cases)");
}

// A tiny MatchboxNet learns a two-class task on the GPU: forward + backward + AdamW on the device, batch statistics folded
// into the running statistics on the host, then the frozen-statistics graph classifies with the learned weights.
static void test_training(cl::Device& dev) {
  const int B = 16, F = 8, T = 24, K = 2;
  nn::MatchboxConfig mc = nn::MatchboxConfig::matchboxnet(1, 1, 8, F, K, T, B);
  nn::AudioNet tr = nn::build_matchboxnet(mc, true);
  nn::AudioNet ev = nn::build_matchboxnet(mc, false);
  nn::AudioWeights w = nn::init_weights(tr, 3);
  AdrenoExecutor gpu(compile(tr.g, tr.loss, tr.keep(), AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (const auto& [name, id] : tr.params) gpu.set_param(id, w.at(name));
  gpu.use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  auto batch = [&](uint64_t seed, Tensor& x, Tensor& y) {
    x = Tensor::randn({B, F, T}, seed, 0.3f);
    y = Tensor({B});
    for (int i = 0; i < B; ++i) {
      y[static_cast<size_t>(i)] = static_cast<float>(i % 2);
      const int band = (i % 2) * (F / 2);  // class 0: energy in the low rows, class 1: in the high rows
      for (int r = band; r < band + F / 2; ++r) for (int t = 0; t < T; ++t) x[(static_cast<size_t>(i) * F + r) * T + t] += 1.0f;
    }
  };
  Tensor x, y;
  float first = 0, last = 0;
  for (int step = 0; step < 60; ++step) {
    batch(100 + static_cast<uint64_t>(step), x, y);
    gpu.set_input(tr.x, x); gpu.set_input(tr.labels, y);
    last = gpu.train_step();
    if (step == 0) first = last;
    const Tensor st = gpu.read(tr.stats);
    nn::update_bn_stats(tr, w, st.data(), 0.1f);
  }
  // evaluation graph: trained weights + the running statistics kept on the host
  AdrenoExecutor eg(compile(ev.g, ev.loss, ev.keep(), AdrenoExecutor::program_alignment_floats(dev), false), dev);
  for (const auto& [name, id] : ev.params) {
    const bool is_stat = name.find(".running_") != std::string::npos;
    eg.set_param(id, is_stat ? w.at(name) : gpu.get_param(tr.params.at(name)));
  }
  batch(9999, x, y);
  eg.set_input(ev.x, x); eg.set_input(ev.labels, y);
  eg.run();
  const Tensor lg = eg.read(ev.logits);
  int ok = 0;
  for (int i = 0; i < B; ++i) ok += (lg[static_cast<size_t>(i) * K + 1] > lg[static_cast<size_t>(i) * K]) == (y[static_cast<size_t>(i)] > 0.5f);
  char msg[200];
  std::snprintf(msg, sizeof msg, "GPU trains a tiny MatchboxNet: loss %.3f -> %.4f, held-out batch %d/%d with frozen running statistics", first, last, ok, B);
  check(last < 0.2f * first && ok >= B - 1, msg);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const an::Golden gold = an::load_golden();
    test_goldens(gold, *dev);
    test_determinism(gold, *dev);
    test_training(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
