// aic:gpu
// TEMPORARY probe (not committed): first node where the GPU eval graph departs from the CPU one on the full-width fixture.
#include <cstdio>
#include <memory>

#include "backends/adreno/adreno_executor.h"
#include "tests/gradcheck.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
namespace pn = aic::test::pn;

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); } catch (const std::exception& e) { std::printf("NO DEVICE %s\n", e.what()); return 2; }
  const std::string dir = std::getenv("AIC_POINTNET_FULL_DIR");
  pn::Case c;
  c.name = "full_cls"; c.dir = dir + "/full_cls"; c.cfg = pn::read_config(c.dir);
  nn::PointNetConfig e = c.cfg;
  e.bn = nn::BnMode::Running; e.with_loss = false;
  const nn::PointNetModel m = nn::build_pointnet(e);
  const pn::Fixture f = pn::load_fixture(c, nn::build_pointnet(c.cfg));
  std::vector<int> keep = m.keep();
  const int n = static_cast<int>(m.g.nodes().size());
  for (int i = 0; i < n; ++i) keep.push_back(i);
  Program pc = compile(m.g, m.logits, keep, 16, false);
  Executor ex(std::move(pc));
  for (const auto& [name, t] : f.weights) ex.param(m.params.at(name)) = t;
  for (const auto& [id, t] : m.constants) ex.set_input(id, t);
  ex.set_input(m.points, f.points);
  ex.run();
  AdrenoExecutor gpu(compile(m.g, m.logits, keep, AdrenoExecutor::program_alignment_floats(*dev), false), *dev);
  for (const auto& [name, t] : f.weights) gpu.set_param(m.params.at(name), t);
  for (const auto& [id, t] : m.constants) gpu.set_input(id, t);
  gpu.set_input(m.points, f.points);
  gpu.run();
  int shown = 0;
  for (int i = 0; i < n; ++i) {
    const Node& nd = ex.program().graph.node(i);
    if (nd.op == Op::Input || nd.op == Op::Param) continue;
    Tensor a(nd.shape);
    std::copy(ex.value(i), ex.value(i) + a.numel(), a.data());
    Tensor b;
    try { b = gpu.read(i); } catch (const std::exception&) { continue; }
    const double err = pn::norm_err(b, a, 1e-6);
    double mx = 0;
    for (size_t k = 0; k < a.numel(); ++k) mx = std::max(mx, (double)std::fabs(a[k]));
    if (err > 3e-6 && shown < 40) {
      std::printf("node %d op %d name %s shape [", i, static_cast<int>(nd.op), nd.name.c_str());
      for (auto d : nd.shape) std::printf("%lld ", (long long)d);
      std::printf("] max|cpu| %.3e rel err %.2e\n", mx, err);
      ++shown;
    }
  }
  return 0;
}
