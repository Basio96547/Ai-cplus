// aic:gpu
// GNN layers and models on the OpenCL executor (PoCL on a PC, Adreno on the phone): every PyTorch golden of tests/data/gnn
// (forward values and all parameter gradients) against the GPU, GPU against the CPU executor on the same programs, and
// bit-exact determinism across runs. Training on the device is covered by tests/test_gnn_train_gpu.cpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "tests/gnn_golden.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::nn::gnn;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

struct GnnGpuRunner {
  AdrenoExecutor ex;
  GnnGpuRunner(Graph g, int loss, const std::vector<int>& keep, cl::Device& dev)
      : ex(compile(std::move(g), loss, keep, AdrenoExecutor::program_alignment_floats(dev)), dev) {}
  void param(int n, const Tensor& t) { ex.set_param(n, t); }
  void input(int n, const Tensor& t) { ex.set_input(n, t); }
  void run() { ex.run(); }
  Tensor read(int n) { return ex.read(n); }
  const Program& program() const { return ex.program(); }
};

// Float32 summation order differs between the device kernels and PyTorch / the CPU executor; the largest differences (~1.5e-4
// relative to the tensor's largest value) are GAT attention-vector gradients, sums of many terms that nearly cancel.
static constexpr double kGpuLimit = 4e-4;

static void test_goldens(cl::Device& dev) {
  const std::vector<GnnCase> cases = load_gnn_golden();
  std::map<std::string, double> per_op, per_op_cpu;
  int bad = 0;
  double worst = 0, worst_cpu = 0;
  for (const GnnCase& c : cases) {
    GnnRun r = build_gnn_case(c);
    GnnGpuRunner gpu(r.g, r.loss, r.keep, dev);
    std::string label;
    const double e = evaluate_gnn_case(c, r, gpu, &label);
    // the same program on the CPU executor: every kept value and gradient must agree
    GnnCpuRunner cpu(r.g, r.loss, r.keep);
    for (auto& [n, t] : r.params) cpu.param(n, t);
    for (auto& [n, t] : r.inputs) cpu.input(n, t);
    cpu.run();
    double e_cpu = 0;
    std::vector<int> nodes = r.keep;
    nodes.push_back(r.loss);
    for (auto& pg : cpu.program().param_grads) nodes.push_back(pg.second);
    for (int n : nodes) {
      const Tensor a = gpu.read(n), b = cpu.read(n);
      e_cpu = std::max(e_cpu, gnn_rel_err(a.data(), b.data(), b.numel()));
    }
    const std::string group = c.op == "model" ? "model_" + c.task : c.op;
    per_op[group] = std::max(per_op[group], e);
    per_op_cpu[group] = std::max(per_op_cpu[group], e_cpu);
    worst = std::max(worst, e);
    worst_cpu = std::max(worst_cpu, e_cpu);
    if (std::getenv("AIC_VERBOSE")) std::printf("     %-36s GPU vs PyTorch %.2e (%s), GPU vs CPU %.2e\n", c.name.c_str(), e, label.c_str(), e_cpu);
    if (!(e < kGpuLimit && e_cpu < kGpuLimit)) { ++bad; std::printf("FAIL golden %-36s GPU vs PyTorch %.2e at %s, GPU vs CPU %.2e\n", c.name.c_str(), e, label.c_str(), e_cpu); ++g_failures; }
  }
  for (auto& [op, e] : per_op) std::printf("     %-12s worst GPU vs PyTorch %.2e, GPU vs CPU %.2e\n", op.c_str(), e, per_op_cpu[op]);
  char msg[220];
  std::snprintf(msg, sizeof msg, "GPU: %zu golden cases: worst GPU vs PyTorch %.2e, worst GPU vs CPU %.2e (limit 4e-4)", cases.size(), worst, worst_cpu);
  check(bad == 0 && cases.size() >= 50, msg);
}

static bool same_bits(const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) == 0; }

static void test_determinism(cl::Device& dev) {
  int checked = 0, bad = 0;
  for (const GnnCase& c : load_gnn_golden()) {
    if (c.op != "model" && c.name.find("hub") == std::string::npos) continue;
    GnnRun r = build_gnn_case(c);
    std::vector<Tensor> first;
    for (int round = 0; round < 3; ++round) {
      GnnGpuRunner gpu(r.g, r.loss, r.keep, dev);
      for (auto& [n, t] : r.params) gpu.param(n, t);
      for (auto& [n, t] : r.inputs) gpu.input(n, t);
      gpu.run(); gpu.run();
      std::vector<Tensor> now;
      for (int n : r.keep) now.push_back(gpu.read(n));
      for (auto& [pn, gn] : gpu.program().param_grads) now.push_back(gpu.read(gn));
      if (round == 0) first = now;
      else for (size_t i = 0; i < now.size(); ++i) if (!same_bits(first[i], now[i])) ++bad;
    }
    ++checked;
  }
  check(bad == 0 && checked >= 15, "GPU results are bit-identical across runs and executors (" + std::to_string(checked) + " model / hub cases)");
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    test_goldens(*dev);
    test_determinism(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
