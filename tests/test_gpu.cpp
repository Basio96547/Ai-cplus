// aic:gpu
// Phase 2 tests: the OpenCL (Adreno) backend must agree with the CPU reference executor on loss and
// every parameter gradient, and must train. Runs on any OpenCL device (PoCL on a PC, Adreno on the phone).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "tests/encoder_ref.h"
#include "tests/gradcheck.h"

using namespace aic;
namespace enc = aic::test::enc;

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

// ---- encoder ops (LayerNorm, Gelu, AttnBidir, one BERT layer): GPU against the CPU executor and a double reference ----
// Forward-only programs. Error metric: |got - ref| / max(|ref|, floor) (see tests/encoder_ref.h). GPU vs CPU limit 1e-4.
static const double kGpuTol = 1e-4;
static double g_ln_cpu = 0, g_ln_ref = 0, g_gelu_cpu = 0, g_gelu_ref = 0, g_attn_cpu = 0, g_attn_ref = 0, g_layer_cpu = 0, g_layer_ref = 0;

using Binding = std::vector<std::pair<int, const Tensor*>>;

static Tensor run_cpu_fwd(const Graph& g, int out, const Binding& params, const Binding& inputs) {
  Executor cpu(compile(g, out, {}, 16, false));
  for (auto& [id, t] : params) cpu.param(id) = *t;
  for (auto& [id, t] : inputs) cpu.set_input(id, *t);
  cpu.run();
  Tensor r(g.node(out).shape);
  std::memcpy(r.data(), cpu.value(out), sizeof(float) * r.numel());
  return r;
}
static Tensor run_gpu_fwd(cl::Device& dev, const Graph& g, int out, const Binding& params, const Binding& inputs, int runs = 1) {
  AdrenoExecutor gpu(compile(g, out, {}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
  for (auto& [id, t] : params) gpu.set_param(id, *t);
  for (auto& [id, t] : inputs) gpu.set_input(id, *t);
  for (int i = 0; i < runs; ++i) gpu.run();
  return gpu.read(out);
}
static bool identical(const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::memcmp(a.data(), b.data(), sizeof(float) * a.numel()) == 0; }

static void test_gpu_layernorm(cl::Device& dev) {
  // H = 1 and 2048 bracket the work-group stride loop (256 lanes); R = 13 is not a multiple of anything
  for (int64_t H : {1, 7, 32, 384, 1000, 2048})
    for (float eps : {1e-12f, 1e-5f}) {
      const int64_t R = 13;
      Tensor x = enc::ln_rows(R, H, 100 + H), gamma = Tensor::randn({H}, 7 + H, 0.3f), beta = Tensor::randn({H}, 8 + H, 0.5f);
      for (int64_t j = 0; j < H; ++j) gamma[j] += 1.0f;
      Graph g;
      const int xi = g.input({R, H}, "x"), gi = g.param({H}, "gamma", false), bi = g.param({H}, "beta", false);
      const int out = g.layer_norm(xi, gi, bi, eps);
      const Binding params{{gi, &gamma}, {bi, &beta}}, inputs{{xi, &x}};
      const Tensor c = run_cpu_fwd(g, out, params, inputs), d = run_gpu_fwd(dev, g, out, params, inputs);
      const double e_cpu = enc::max_err(d.data(), c.data(), c.numel());
      const double e_ref = enc::max_err(d.data(), enc::ref_layernorm(enc::to_d(x), enc::to_d(gamma), enc::to_d(beta), R, H, eps));
      g_ln_cpu = std::max(g_ln_cpu, e_cpu); g_ln_ref = std::max(g_ln_ref, e_ref);
      char msg[160];
      std::snprintf(msg, sizeof msg, "layernorm H=%-4lld eps=%.0e: GPU vs CPU %.2e, GPU vs double %.2e", (long long)H, eps, e_cpu, e_ref);
      check(e_cpu < kGpuTol && e_ref < kGpuTol && enc::all_finite(d.data(), d.numel()), msg);
    }
}

static void test_gpu_gelu(cl::Device& dev) {
  const int64_t N = 40001;
  Tensor x({N});
  for (int64_t i = 0; i < N; ++i) x[i] = static_cast<float>(-20.0 + 0.001 * static_cast<double>(i));
  Graph g;
  const int xi = g.input({N}, "x");
  const int out = g.gelu(xi);
  const Binding inputs{{xi, &x}};
  const Tensor c = run_cpu_fwd(g, out, {}, inputs), d = run_gpu_fwd(dev, g, out, {}, inputs);
  enc::Vec ref(N);
  for (int64_t i = 0; i < N; ++i) ref[static_cast<size_t>(i)] = enc::ref_gelu(x[i]);
  const double e_cpu = enc::max_err(d.data(), c.data(), c.numel(), 1e-30), e_ref = enc::max_err(d.data(), ref, 1e-30);
  g_gelu_cpu = e_cpu; g_gelu_ref = e_ref;
  char msg[160];
  std::snprintf(msg, sizeof msg, "gelu sweep -20..20 (%lld points): GPU vs CPU %.2e, GPU vs double %.2e (relative)", (long long)N, e_cpu, e_ref);
  check(e_cpu < kGpuTol && e_ref < kGpuTol, msg);

  // limits: tiny values keep x/2, gelu(0) == 0, +-inf do not turn into NaN, +-20 behave like the CPU
  const float inf = std::numeric_limits<float>::infinity();
  Tensor t({12}, {1e-8f, -1e-8f, 1e-20f, -1e-20f, 1e-30f, -1e-30f, 0.0f, -0.0f, 20.0f, -20.0f, inf, -inf});
  Graph g2;
  const int ti = g2.input({12}, "t");
  const int tout = g2.gelu(ti);
  const Tensor td = run_gpu_fwd(dev, g2, tout, {}, {{ti, &t}});
  bool tiny = true;
  for (int i = 0; i < 6; ++i) tiny = tiny && std::fabs(td[i] - 0.5f * t[i]) <= 1e-5f * std::fabs(0.5f * t[i]);
  check(tiny && td[6] == 0.0f && td[7] == 0.0f && td[8] == 20.0f && std::fabs(td[9]) < 1e-30f && td[10] == inf && td[11] == 0.0f,
        "gelu on GPU: tiny values ~x/2, gelu(0) == 0, gelu(20) == 20, gelu(-20) ~ 0, +inf -> +inf, -inf -> 0 (no NaN)");
}

static Tensor run_attn_gpu(cl::Device& dev, const enc::AttnCase& c, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& lens, bool cpu) {
  const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
  Graph g;
  const int qi = g.input({R, W}, "q"), ki = g.input({R, W}, "k"), vi = g.input({R, W}, "v"), li = g.input({c.B}, "lens");
  const int out = g.attn_bidir(qi, ki, vi, li, c.T, c.H, c.D);
  const Binding inputs{{qi, &q}, {ki, &k}, {vi, &v}, {li, &lens}};
  return cpu ? run_cpu_fwd(g, out, {}, inputs) : run_gpu_fwd(dev, g, out, {}, inputs);
}

static void test_gpu_attn_bidir(cl::Device& dev) {
  // (2,130,...) crosses the 64-lane stride twice, (1,512,2,128) is the BERT-large T with the widest head, D = 96 and
  // T = 1 are off the beaten path, (1,1024,1,64) is the longest sequence the kernel accepts
  const enc::AttnCase cases[] = {{2, 16, 12, 32}, {1, 5, 3, 8}, {3, 40, 4, 64}, {2, 130, 2, 32}, {1, 512, 2, 128}, {2, 64, 16, 64}, {2, 9, 2, 96}, {2, 1, 3, 32}, {1, 1024, 1, 64}};
  for (const enc::AttnCase& c : cases) {
    const int64_t R = static_cast<int64_t>(c.B) * c.T, W = static_cast<int64_t>(c.H) * c.D;
    const Tensor q = Tensor::randn({R, W}, 1 + c.T, 1.0f), k = Tensor::randn({R, W}, 2 + c.T, 1.0f), v = Tensor::randn({R, W}, 3 + c.T, 1.0f);
    auto sets = enc::lens_sets(c);
    if (c.T >= 512) sets = {{static_cast<float>(c.T)}, {301}};
    if (c.H == 16) sets = {{64, 33}, {1, 0}};
    double e_cpu = 0, e_ref = 0;
    bool finite = true, zeros = true, mask = true, pad_finite = true;
    for (const auto& ls : sets) {
      const Tensor lens({c.B}, ls);
      const Tensor d = run_attn_gpu(dev, c, q, k, v, lens, false), h = run_attn_gpu(dev, c, q, k, v, lens, true);
      e_cpu = std::max(e_cpu, enc::max_err(d.data(), h.data(), h.numel()));
      if (c.T <= 130) e_ref = std::max(e_ref, enc::max_err(d.data(), enc::ref_attn_bidir(enc::to_d(q), enc::to_d(k), enc::to_d(v), enc::to_d(lens), c.B, c.T, c.H, c.D)));
      finite = finite && enc::all_finite(d.data(), d.numel());
      for (int b = 0; b < c.B; ++b)
        if (ls[static_cast<size_t>(b)] == 0) for (int64_t i = 0; i < static_cast<int64_t>(c.T) * W; ++i) zeros = zeros && d[static_cast<int64_t>(b) * c.T * W + i] == 0.0f;
      // padding-mask property on the GPU: padded q/k/v rows hold garbage (NaN in k/v), valid rows must not change at all
      for (int variant = 0; variant < 2; ++variant) {
        Tensor q2 = q, k2 = k, v2 = v;
        enc::scribble_padding(q2, c, ls, 1e4f, false);
        enc::scribble_padding(k2, c, ls, 1e4f, variant == 1);
        enc::scribble_padding(v2, c, ls, 1e4f, variant == 1);
        const Tensor d2 = run_attn_gpu(dev, c, q2, k2, v2, lens, false);
        for (int b = 0; b < c.B; ++b)
          for (int t = 0; t < c.T; ++t)
            for (int64_t j = 0; j < W; ++j) {
              const int64_t i = (static_cast<int64_t>(b) * c.T + t) * W + j;
              if (t < static_cast<int>(ls[static_cast<size_t>(b)])) mask = mask && d2[i] == d[i];
              else if (ls[static_cast<size_t>(b)] > 0) pad_finite = pad_finite && std::isfinite(d2[i]);  // padded query rows stay finite
            }
      }
    }
    g_attn_cpu = std::max(g_attn_cpu, e_cpu); g_attn_ref = std::max(g_attn_ref, e_ref);
    char msg[200];
    std::snprintf(msg, sizeof msg, "attn_bidir B=%d T=%-4d H=%-2d D=%-3d: GPU vs CPU %.2e, vs double %.2e, finite, lens 0 -> zeros", c.B, c.T, c.H, c.D, e_cpu, e_ref);
    check(e_cpu < kGpuTol && e_ref < kGpuTol && finite && zeros, msg);
    std::snprintf(msg, sizeof msg, "attn_bidir B=%d T=%-4d H=%-2d D=%-3d: padded q/k/v rows (garbage, NaN in k/v) change nothing on the GPU", c.B, c.T, c.H, c.D);
    check(mask && pad_finite, msg);
  }
  // large logits: exp overflows in float unless the row max is subtracted
  {
    const enc::AttnCase c{2, 16, 4, 32};
    const Tensor q = Tensor::randn({32, 128}, 31, 6.0f), k = Tensor::randn({32, 128}, 32, 6.0f), v = Tensor::randn({32, 128}, 33), lens({2}, {16, 9});
    const Tensor d = run_attn_gpu(dev, c, q, k, v, lens, false), h = run_attn_gpu(dev, c, q, k, v, lens, true);
    const double e = enc::max_err(d.data(), h.data(), h.numel());
    g_attn_cpu = std::max(g_attn_cpu, e);
    char msg[100];
    std::snprintf(msg, sizeof msg, "attn_bidir large logits (~+-100, exp overflows float) on GPU: finite, GPU vs CPU %.2e", e);
    check(e < kGpuTol && enc::all_finite(d.data(), d.numel()), msg);
  }
  // the float count is rounded and clamped exactly like the CPU does: > T -> T, negative / NaN -> 0, 2.6 -> 3
  {
    const enc::AttnCase c{4, 8, 2, 16};
    const Tensor q = Tensor::randn({32, 32}, 41), k = Tensor::randn({32, 32}, 42), v = Tensor::randn({32, 32}, 43);
    const Tensor odd({4}, {13.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), 2.6f}), tidy({4}, {8.0f, 0.0f, 0.0f, 3.0f});
    const Tensor a = run_attn_gpu(dev, c, q, k, v, odd, false), b = run_attn_gpu(dev, c, q, k, v, tidy, false), h = run_attn_gpu(dev, c, q, k, v, odd, true);
    const double e = enc::max_err(a.data(), h.data(), h.numel());  // GPU vs CPU only agree to rounding; the clamping itself is exact (a == b)
    check(identical(a, b) && e < kGpuTol, "attn_bidir lens on GPU: 13 -> T, -2 and NaN -> 0, 2.6 -> 3 (same rows as the CPU)");
  }
  // sequences beyond what the local-memory kernel holds are refused up front, not run out of bounds
  for (auto [T, D] : {std::pair<int, int>{1025, 32}, {16, 160}}) {
    Graph g;
    const int qi = g.input({T, D}, "q"), li = g.input({1}, "lens");
    const int out = g.attn_bidir(qi, qi, qi, li, T, 1, D);
    bool refused = false;
    try { AdrenoExecutor gpu(compile(g, out, {}, AdrenoExecutor::program_alignment_floats(dev), false), dev); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()).find("attn_bidir") != std::string::npos; }
    char msg[100];
    std::snprintf(msg, sizeof msg, "gpu attn_bidir refuses T=%d D=%d with an error naming the op", T, D);
    check(refused, msg);
  }
}

// One post-LN BERT layer (matmul trans_b + add_bias + attn_bidir + add + layer_norm + gelu). Weights are rounded to fp16
// because the GPU keeps frozen matmul weights in fp16: the CPU and the double reference then see the very same numbers.
static void test_gpu_bert_layer(cl::Device& dev) {
  const std::function<float(float)> to_half = [](float v) { return half_to_float(float_to_half(v)); };
  const enc::BertCfg cfgs[] = {{2, 16, 4, 32, 256, 1e-12f}, {3, 5, 2, 8, 40, 1e-12f}, {2, 12, 2, 16, 64, 1e-5f}, {2, 24, 12, 32, 1536, 1e-12f}};
  const std::vector<std::vector<float>> lens_of = {{16, 9}, {5, 2, 0}, {12, 1}, {24, 17}};
  for (size_t ci = 0; ci < 4; ++ci) {
    const enc::BertCfg& c = cfgs[ci];
    const enc::BertW w = enc::make_bert_weights(c, 5 + ci, to_half);
    const Tensor x = Tensor::randn({c.rows(), c.hid()}, 77 + ci), lens({c.B}, lens_of[ci]);
    const enc::Vec ref = enc::ref_bert_layer(c, w, enc::to_d(x), enc::to_d(lens));
    for (int as_params = 0; as_params < 2; ++as_params) {
      enc::BertGraph bg = enc::build_bert_layer(c, w, as_params);
      Binding params, inputs{{bg.x, &x}, {bg.lens, &lens}};
      for (auto& wt : bg.weights) (as_params ? params : inputs).push_back(wt);
      const Tensor h = run_cpu_fwd(bg.g, bg.out, params, inputs), d = run_gpu_fwd(dev, bg.g, bg.out, params, inputs), d2 = run_gpu_fwd(dev, bg.g, bg.out, params, inputs, 2);
      const double e_cpu = enc::max_err(d.data(), h.data(), h.numel()), e_ref = enc::max_err(d.data(), ref);
      g_layer_cpu = std::max(g_layer_cpu, e_cpu); g_layer_ref = std::max(g_layer_ref, e_ref);
      char msg[200];
      std::snprintf(msg, sizeof msg, "bert layer B=%d T=%d heads=%d D=%d ffn=%d (weights as %s): GPU vs CPU %.2e, vs double %.2e", c.B, c.T, c.nh, c.D, c.ffn, as_params ? "params" : "inputs", e_cpu, e_ref);
      check(e_cpu < kGpuTol && e_ref < kGpuTol && enc::all_finite(d.data(), d.numel()) && identical(d, d2), msg);  // d2: a second run() gives the same bits
    }
  }
}

static void test_gpu_encoder(cl::Device& dev) {
  test_gpu_layernorm(dev);
  test_gpu_gelu(dev);
  test_gpu_attn_bidir(dev);
  test_gpu_bert_layer(dev);
  std::printf("     encoder ops on GPU, worst error vs CPU / vs double: LayerNorm %.2e / %.2e, Gelu %.2e / %.2e, AttnBidir %.2e / %.2e, BERT layer %.2e / %.2e (limit %.0e)\n",
              g_ln_cpu, g_ln_ref, g_gelu_cpu, g_gelu_ref, g_attn_cpu, g_attn_ref, g_layer_cpu, g_layer_ref, kGpuTol);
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
  test_gpu_encoder(*dev);
  test_training(*dev);
  bench(*dev);
  std::printf(test::g_failures ? "\n%d FAILED\n" : "\nall passed\n", test::g_failures);
  return test::g_failures ? 1 : 0;
}
