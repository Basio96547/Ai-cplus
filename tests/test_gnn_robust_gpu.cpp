// aic:gpu
// The GPU side of tests/test_gnn_robust.cpp: the max aggregator on tied neighbours (the gradient is split evenly among the tied
// entries, in the light, chunked and heavy-row kernels alike) on the OpenCL executor against the PyTorch reference.
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "tests/gnn_tie_case.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

struct GpuRunner {
  AdrenoExecutor ex;
  GpuRunner(Graph g, int loss, const std::vector<int>& keep, cl::Device& dev)
      : ex(compile(std::move(g), loss, keep, AdrenoExecutor::program_alignment_floats(dev)), dev) {}
  void param(int n, const Tensor& t) { ex.set_param(n, t); }
  void input(int n, const Tensor& t) { ex.set_input(n, t); }
  void run() { ex.run(); }
  Tensor read(int n) { return ex.read(n); }
  const Program& program() const { return ex.program(); }
};

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const TieCaseResult r = run_tie_case([&](Graph g, int loss, std::vector<int> keep) { return GpuRunner(std::move(g), loss, keep, *dev); });
    char msg[240];
    std::snprintf(msg, sizeof msg, "GPU: SAGE max on tied neighbours vs PyTorch: out %.1e, dx %.1e, dW_l %.1e, db_l %.1e, dW_r %.1e (limit 1e-4)", r.out, r.gx, r.gwl, r.gbl, r.gwr);
    check(r.out < 1e-4 && r.gx < 1e-4 && r.gwl < 1e-4 && r.gbl < 1e-4 && r.gwr < 1e-4, msg);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
