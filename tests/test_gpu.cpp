// aic:gpu
// Phase 2 tests: the OpenCL (Adreno) backend must agree with the CPU reference executor on loss and
// every parameter gradient, and must train. Runs on any OpenCL device (PoCL on a PC, Adreno on the phone).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>

#include "backends/adreno/adreno_executor.h"
#include "tests/gradcheck.h"

using namespace aic;

static void check(bool ok, const char* name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
  if (!ok) ++test::g_failures;
}

static Tensor labels_tensor(int64_t B, int64_t C, int seed) {
  Tensor t({B});
  for (int64_t i = 0; i < B; ++i) t[i] = static_cast<float>((i * 7 + seed) % C);
  return t;
}

// Fills all params/inputs deterministically; labels get valid class ids.
struct Filled { std::vector<std::pair<int, Tensor>> params, inputs; };
static Filled fill(const Graph& g, uint64_t seed) {
  int64_t classes = 2;
  for (const Node& n : g.nodes()) if (n.op == Op::SoftmaxCE) classes = g.node(n.in[0]).shape[1];
  Filled f;
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    if (n.op == Op::Param) f.params.emplace_back(i, Tensor::randn(n.shape, seed + i, 0.3f));
    if (n.op == Op::Input) f.inputs.emplace_back(i, n.name == "labels" ? labels_tensor(n.shape[0], classes, 3) : Tensor::randn(n.shape, seed * 3 + i, 1.0f));
  }
  return f;
}

static void parity(cl::Device& dev, const char* name, const std::function<int(Graph&)>& build, double tol = 2e-3) {
  Graph g;
  const int loss = build(g);
  Executor cpu(compile(g, loss));
  AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  Filled f = fill(g, 42);
  for (auto& [n, t] : f.params) { cpu.param(n) = t; gpu.set_param(n, t); }
  for (auto& [n, t] : f.inputs) { cpu.set_input(n, t); gpu.set_input(n, t); }
  cpu.run();
  gpu.run();
  double worst = std::fabs(cpu.loss() - gpu.loss()) / std::max(1.0f, std::fabs(cpu.loss()));
  for (auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn);
    const float* cg = cpu.value(gn);
    for (size_t i = 0; i < gg.numel(); ++i)
      worst = std::max<double>(worst, std::fabs(cg[i] - gg[i]) / std::max(1.0f, std::fabs(cg[i]) + std::fabs(gg[i])));
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "%-34s loss/grad max rel err %.1e", name, worst);
  check(worst < tol && !cpu.program().param_grads.empty(), msg);
}

static int mlp(Graph& g, int64_t B, int64_t in, int64_t hid, int64_t out, bool relu) {
  int x = g.input({B, in}, "x"), y = g.input({B}, "labels");
  int w1 = g.param({in, hid}), b1 = g.param({hid}), w2 = g.param({hid, out}), b2 = g.param({out});
  int h = g.add_bias(g.matmul(x, w1), b1);
  h = relu ? g.relu(h) : g.tanh(h);
  return g.softmax_ce(g.add_bias(g.matmul(h, w2), b2), y);
}

// Labels < 0 are ignored: the loss is the mean over the remaining rows, ignored rows get no gradient, GPU == CPU.
static void test_masked_loss(cl::Device& dev) {
  const int B = 10, C = 4;
  Graph g;
  const int loss = mlp(g, B, 6, 8, C, true);
  Executor cpu(compile(g, loss));
  AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  Filled f = fill(g, 7);
  Tensor lab({B});
  for (int i = 0; i < B; ++i) lab[i] = (i % 3 == 1) ? -1.0f : static_cast<float>(i % C);  // rows 1, 4, 7 ignored
  int labels_id = -1;
  for (auto& [n, t] : f.params) { cpu.param(n) = t; gpu.set_param(n, t); }
  for (auto& [n, t] : f.inputs) { const bool isl = g.node(n).name == "labels"; if (isl) labels_id = n; const Tensor& v = isl ? lab : t; cpu.set_input(n, v); gpu.set_input(n, v); }
  cpu.run(); gpu.run();
  double worst = std::fabs(cpu.loss() - gpu.loss()) / std::max(1.0f, std::fabs(cpu.loss()));
  for (auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn);
    const float* cg = cpu.value(gn);
    for (size_t i = 0; i < gg.numel(); ++i) worst = std::max<double>(worst, std::fabs(cg[i] - gg[i]) / std::max(1.0f, std::fabs(cg[i]) + std::fabs(gg[i])));
  }
  // reference: a batch holding only the valid rows must give the same loss
  Graph g2;
  const int loss2 = mlp(g2, 7, 6, 8, C, true);
  Executor ref(compile(g2, loss2));
  Filled f2 = fill(g2, 7);
  for (size_t i = 0; i < f2.params.size(); ++i) ref.param(f2.params[i].first) = f.params[i].second;  // same graph shape: same order
  Tensor x2({7, 6}), l2({7});
  const Tensor* x1 = nullptr;
  for (auto& [n, t] : f.inputs) if (n != labels_id) x1 = &t;
  for (int i = 0, k = 0; i < B; ++i) if (lab[i] >= 0) { for (int j = 0; j < 6; ++j) x2[k * 6 + j] = (*x1)[i * 6 + j]; l2[k] = lab[i]; ++k; }
  for (auto& [n, t] : f2.inputs) ref.set_input(n, g2.node(n).name == "labels" ? l2 : x2);
  ref.run();
  const double dref = std::fabs(ref.loss() - cpu.loss());
  char msg[160];
  std::snprintf(msg, sizeof msg, "masked CE: GPU == CPU (%.1e) and == valid-rows-only batch (%.1e)", worst, dref);
  check(worst < 2e-3 && dref < 1e-5, msg);
}

static int cnn(Graph& g, int64_t B, int pad) {
  int x = g.input({B, 2, 8, 8}, "x"), y = g.input({B}, "labels");
  int cw = g.param({3, 2, 3, 3}), cb = g.param({3});
  int h = g.maxpool2(g.tanh(g.conv2d(x, cw, cb, pad)));
  const int64_t side = (8 + 2 * pad - 2) / 2;
  h = g.reshape(h, {B, 3 * side * side});
  int fw = g.param({3 * side * side, 4}), fb = g.param({4});
  return g.softmax_ce(g.add_bias(g.matmul(h, fw), fb), y);
}

static void test_matmul_shapes(cl::Device& dev) {
  // every transpose combination, on shapes that hit the blocked path (8|M, 4|N) and the generic path
  for (auto [M, K, N] : {std::tuple<int64_t, int64_t, int64_t>{16, 12, 8}, {3, 5, 7}, {8, 1, 4}, {24, 33, 20}})
    for (int combo = 0; combo < 4; ++combo) {
      const bool ta = combo & 1, tb = combo & 2;
      char name[80];
      std::snprintf(name, sizeof name, "matmul %lldx%lldx%lld ta=%d tb=%d", (long long)M, (long long)K, (long long)N, ta, tb);
      parity(dev, name, [&](Graph& g) {
        int a = g.param(ta ? std::vector<int64_t>{K, M} : std::vector<int64_t>{M, K}, "a");
        int b = g.param(tb ? std::vector<int64_t>{N, K} : std::vector<int64_t>{K, N}, "b");
        return g.mse(g.matmul(a, b, ta, tb), g.input({M, N}, "t"));
      });
    }
}

static void test_training(cl::Device& dev) {
  const int B = 48, C = 3, D = 4;
  Tensor noise = Tensor::randn({B, D}, 3, 0.3f), x({B, D}), y({B});
  const float centers[3][4] = {{2, 0, -2, 0}, {-2, 2, 0, 0}, {0, -2, 2, 2}};
  for (int i = 0; i < B; ++i) { y[i] = static_cast<float>(i % C); for (int j = 0; j < D; ++j) x[i * D + j] = centers[i % C][j] + noise[i * D + j]; }
  for (int which = 0; which < 2; ++which) {
    Graph g;
    const int loss = mlp(g, B, D, 16, C, true);
    AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
    Filled f = fill(g, 11);
    for (auto& [n, t] : f.params) gpu.set_param(n, t);
    gpu.set_input(0, x);
    gpu.set_input(1, y);
    if (which == 0) gpu.use_sgd({0.1f, 0.9f, 0.0f}); else gpu.use_adamw({0.01f, 0.9f, 0.999f, 1e-8f, 0.0f});
    const float first = gpu.train_step();
    float last = first;
    for (int i = 0; i < 150; ++i) last = gpu.train_step();
    char msg[100];
    std::snprintf(msg, sizeof msg, "GPU train MLP (%s): loss %.3f -> %.4f", which ? "AdamW" : "SGD+momentum", first, last);
    check(last < 0.05f, msg);
  }
}

static double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static void bench(cl::Device& dev) {
  const int64_t B = 256, in = 512, hid = 512, out = 16;
  Graph g;
  const int loss = mlp(g, B, in, hid, out, true);
  Executor cpu(compile(g, loss));
  AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  Filled f = fill(g, 7);
  for (auto& [n, t] : f.params) { cpu.param(n) = t; gpu.set_param(n, t); }
  for (auto& [n, t] : f.inputs) { cpu.set_input(n, t); gpu.set_input(n, t); }
  gpu.use_sgd({0.01f, 0.9f, 0.0f});
  gpu.train_step();  // warm-up: compiles kernels
  auto t = std::chrono::steady_clock::now();
  for (int i = 0; i < 20; ++i) gpu.train_step();
  const double gms = ms_since(t) / 20;
  t = std::chrono::steady_clock::now();
  cpu.run();
  const double cms = ms_since(t);
  std::printf("     bench MLP %lldx%lld->%lld->%lld batch %lld: GPU %.2f ms/step, CPU (naive, 1 thread) %.1f ms/step\n",
              (long long)in, (long long)hid, (long long)hid, (long long)out, (long long)B, gms, cms);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s (sub-buffer alignment %zu B)\n", dev->name().c_str(), dev->sub_buffer_align_bytes());
  test_matmul_shapes(*dev);
  test_masked_loss(*dev);
  parity(*dev, "mlp relu (aligned dims)", [](Graph& g) { return mlp(g, 16, 8, 16, 4, true); });
  parity(*dev, "mlp tanh (odd dims)", [](Graph& g) { return mlp(g, 6, 5, 7, 3, false); });
  parity(*dev, "cnn pad=1", [](Graph& g) { return cnn(g, 3, 1); });
  parity(*dev, "cnn pad=0", [](Graph& g) { return cnn(g, 2, 0); });
  parity(*dev, "mse + shared value", [](Graph& g) {
    int x = g.input({5, 4}, "x"), w = g.param({4, 3}), b = g.param({3});
    return g.mse(g.tanh(g.matmul(x, w)), g.tanh(g.add_bias(g.matmul(x, w), b)));
  });
  test_training(*dev);
  bench(*dev);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
