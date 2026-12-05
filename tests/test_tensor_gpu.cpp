// aic:gpu
// The "tensor" op family on the OpenCL backend: every PyTorch golden case, every random-shape case and a set of
// edge shapes (reduction sizes around the 64-lane work-group boundary, softmax column counts 1..70, ties across
// lanes, big concat/pad/slice/permute, 5-D broadcasting, element counts that are not multiples of the work-group
// size) must give the same outputs and gradients as the CPU executor (<= 2e-4 relative) and agree with the
// float64 PyTorch goldens. Runs on any OpenCL device (PoCL on a PC, Adreno on the phone).
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "core/tensor_ops.h"
#include "tests/gradcheck.h"
#include "tests/tensor_harness.h"
#include "tests/tensor_random.h"

using namespace aic;
using namespace aic::test;

static constexpr double kTolGpu = 2e-4;     // GPU vs CPU (relative, see max_rel_err)
static constexpr double kTolGolden = 3e-4;  // GPU vs float64 PyTorch: the 1e-4 CPU budget plus the 2e-4 GPU budget

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

// ---- running one golden case on the GPU (same protocol as run_case_cpu, see tests/tensor_harness.h) -----------
static CaseResult run_case_gpu(cl::Device& dev, const Golden& gd, const Json& c, BuiltCase& b) {
  AdrenoExecutor ex(compile(b.g, b.loss, {b.y, b.s < 0 ? b.y : b.s}, AdrenoExecutor::program_alignment_floats(dev), b.has_grad), dev);
  const auto& ins = c.get("in")->a;
  for (size_t i = 0; i < ins.size(); ++i) ex.set_param(b.params[i], gd.get(ins[i].s));
  CaseResult r;
  r.grads.resize(ins.size());
  if (b.has_grad) {
    ex.set_input(b.dyin, gd.get(c.get("dy")->s));
    ex.set_input(b.target, Tensor({1}, 0.0f));
    ex.run();
    r.target = static_cast<float>(static_cast<double>(ex.read(b.s)[0]) - 1.0);  // seed 2 (s - t) ~ 2
    ex.set_input(b.target, Tensor({1}, r.target));
  }
  ex.run();
  r.y = ex.read(b.y);
  if (b.has_grad) {
    r.s = ex.read(b.s)[0];
    r.seed = 2.0 * (static_cast<double>(r.s) - static_cast<double>(r.target));
    for (auto& [pn, gn] : ex.program().param_grads)
      for (size_t i = 0; i < b.params.size(); ++i)
        if (b.params[i] == pn) r.grads[i] = ex.read(gn);
    normalise_grads(r);
  }
  return r;
}

static void test_goldens(cl::Device& dev, const Golden& gd) {
  struct Agg { int cases = 0, grads = 0; double fwd = 0, bwd = 0, gfwd = 0, gbwd = 0; };
  std::map<std::string, Agg> by_op;
  double worst_fwd = 0, worst_bwd = 0, worst_gfwd = 0, worst_gbwd = 0;
  int n_cases = 0, n_grads = 0;
  for (const Json& c : gd.cases()) {
    const std::string name = c.get("name")->s, op = c.get("op")->s;
    try {
      BuiltCase b = build_case(gd, c);
      const CaseResult cpu = run_case_cpu(gd, c, b);
      const CaseResult gpu = run_case_gpu(dev, gd, c, b);
      Agg& a = by_op[op];
      size_t at = 0;
      const double fe = max_rel_err(gpu.y, cpu.y, &at), ge = max_rel_err(gpu.y, gd.get(c.get("out")->s));
      a.fwd = std::max(a.fwd, fe);
      a.gfwd = std::max(a.gfwd, ge);
      ++a.cases; ++n_cases;
      if (!(fe <= kTolGpu)) check(false, "golden " + name + ": GPU forward differs from the CPU by " + std::to_string(fe) + " at element " + std::to_string(at));
      if (!(ge <= kTolGolden)) check(false, "golden " + name + ": GPU forward differs from PyTorch by " + std::to_string(ge));
      const auto& grads = c.get("grad")->a;
      for (size_t i = 0; i < grads.size(); ++i) {
        if (grads[i].type != Json::Type::Str) continue;
        const double be = max_rel_err(gpu.grads[i], cpu.grads[i], &at), bg = max_rel_err(gpu.grads[i], gd.get(grads[i].s));
        a.bwd = std::max(a.bwd, be);
        a.gbwd = std::max(a.gbwd, bg);
        ++a.grads; ++n_grads;
        if (!(be <= kTolGpu)) check(false, "golden " + name + ": GPU gradient of input " + std::to_string(i) + " differs from the CPU by " + std::to_string(be) + " at element " + std::to_string(at));
        if (!(bg <= kTolGolden)) check(false, "golden " + name + ": GPU gradient of input " + std::to_string(i) + " differs from PyTorch by " + std::to_string(bg));
      }
    } catch (const std::exception& e) {
      check(false, "golden " + name + ": " + e.what());
    }
  }
  for (auto& [op, a] : by_op) {
    char msg[220];
    std::snprintf(msg, sizeof msg, "gpu golden %-16s %3d cases %3d grads  vs CPU fwd %.1e bwd %.1e   vs PyTorch fwd %.1e bwd %.1e", op.c_str(), a.cases, a.grads, a.fwd, a.bwd, a.gfwd, a.gbwd);
    check(a.fwd <= kTolGpu && a.bwd <= kTolGpu && a.gfwd <= kTolGolden && a.gbwd <= kTolGolden, msg);
    worst_fwd = std::max(worst_fwd, a.fwd); worst_bwd = std::max(worst_bwd, a.bwd);
    worst_gfwd = std::max(worst_gfwd, a.gfwd); worst_gbwd = std::max(worst_gbwd, a.gbwd);
  }
  char msg[220];
  std::snprintf(msg, sizeof msg, "gpu goldens: %d cases, %d gradients; worst vs CPU fwd %.2e bwd %.2e (limit %.0e), vs PyTorch fwd %.2e bwd %.2e (limit %.0e)",
                n_cases, n_grads, worst_fwd, worst_bwd, kTolGpu, worst_gfwd, worst_gbwd, kTolGolden);
  check(n_cases > 250 && worst_fwd <= kTolGpu && worst_bwd <= kTolGpu && worst_gfwd <= kTolGolden && worst_gbwd <= kTolGolden, msg);
}

// ---- generic CPU/GPU parity of a graph built from `build` ---------------------------------------------------------
// Params with the given values (trainable or frozen), y = build(...), loss = mse(y, t) with a random target. y and
// every gradient are compared. With no trainable input the program is forward-only and y is the "loss".
struct Parity { double fwd = 0, bwd = 0, oracle = 0; int grads = 0; };

static Parity parity_run(cl::Device& dev, const std::vector<Tensor>& ins, const std::vector<char>& tr, const Builder& build, const Tensor* oracle = nullptr, double bwd_floor = 1e-30) {
  Graph g;
  std::vector<int> ids;
  bool any = false;
  for (size_t i = 0; i < ins.size(); ++i) {
    ids.push_back(g.param(ins[i].shape(), "in" + std::to_string(i), tr[i] != 0));
    any = any || tr[i];
  }
  const int y = build(g, ids);
  const std::vector<int64_t> yshape = g.node(y).shape;
  int t = -1, loss = y;
  if (any) {
    t = g.input(yshape, "t");
    loss = g.mse(y, t);
  }
  Executor cpu(compile(g, loss, {y}, 16, any));
  AdrenoExecutor gpu(compile(g, loss, {y}, AdrenoExecutor::program_alignment_floats(dev), any), dev);
  for (size_t i = 0; i < ins.size(); ++i) { cpu.param(ids[i]) = ins[i]; gpu.set_param(ids[i], ins[i]); }
  if (any) {
    const Tensor target = Tensor::randn(yshape, 9, 0.7f);
    cpu.set_input(t, target);
    gpu.set_input(t, target);
  }
  cpu.run();
  gpu.run();
  Parity p;
  const Tensor yc = copy_value(cpu, y, yshape), yg = gpu.read(y);
  p.fwd = max_rel_err(yg, yc);
  if (oracle) p.oracle = max_rel_err(yg, *oracle);
  if (any)
    for (auto& [pn, gn] : cpu.program().param_grads) {
      p.bwd = std::max(p.bwd, max_rel_err(gpu.read(gn), copy_value(cpu, gn, g.node(pn).shape), nullptr, bwd_floor));
      ++p.grads;
    }
  return p;
}

// A named group of parity runs, reported as one line (and one line per failing run).
struct Group {
  std::string name;
  int runs = 0, bad = 0, grads = 0;
  double fwd = 0, bwd = 0;
  double tol_bwd = kTolGpu;  // gradients only: see the softmax group for the one place where this is wider
  double bwd_floor = 1e-30;  // gradients only: absolute floor of the relative metric, see max_rel_err (only for gradients that are 0 by cancellation)
  explicit Group(std::string n) : name(std::move(n)) {}
  void run(cl::Device& dev, const std::string& what, const std::vector<Tensor>& ins, const std::vector<char>& tr, const Builder& build) {
    ++runs;
    try {
      const Parity p = parity_run(dev, ins, tr, build, nullptr, bwd_floor);
      fwd = std::max(fwd, p.fwd); bwd = std::max(bwd, p.bwd); grads += p.grads;
      if (!(p.fwd <= kTolGpu && p.bwd <= tol_bwd)) {
        ++bad;
        check(false, name + " / " + what + ": GPU differs from the CPU, forward " + std::to_string(p.fwd) + " backward " + std::to_string(p.bwd));
      }
    } catch (const std::exception& e) {
      ++bad;
      check(false, name + " / " + what + ": " + e.what());
    }
  }
  void run(cl::Device& dev, const std::string& what, const std::vector<Tensor>& ins, const Builder& build) {
    run(dev, what, ins, std::vector<char>(ins.size(), 1), build);
  }
  void finish() const {
    char msg[200];
    std::snprintf(msg, sizeof msg, "%s: %d runs, %d gradients, worst fwd %.1e (limit %.0e) bwd %.1e (limit %.0e)", name.c_str(), runs, grads, fwd, kTolGpu, bwd, tol_bwd);
    check(bad == 0 && runs > 0, msg);
  }
};

using Sh = std::vector<int64_t>;
static std::string tag(const Sh& s) { return tn_shape_str(s); }

static Tensor positive_tensor(Rng& r, const Sh& shape) {
  Tensor t(shape);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = 0.3f + 3.0f * r.uni();
  return t;
}

// ---- 2. random shapes: GPU vs the naive reference (forward) and vs the CPU (forward + gradients) ----------------------------
static void test_random_cases(cl::Device& dev) {
  const auto cases = random_cases(2024, 400);
  Group G("gpu random-shape cases (rank 1-5)");
  int bad_oracle = 0;
  double worst_oracle = 0.0;
  for (const RandCase& c : cases) {
    G.run(dev, c.name, c.inputs, c.trainable, c.build);
    try {
      const Tensor want = c.oracle();
      Graph g;
      std::vector<int> ids;
      for (const Tensor& t : c.inputs) ids.push_back(g.param(t.shape(), "in", false));
      const int y = c.build(g, ids);
      AdrenoExecutor gpu(compile(g, y, {y}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
      for (size_t i = 0; i < ids.size(); ++i) gpu.set_param(ids[i], c.inputs[i]);
      gpu.run();
      const double e = max_rel_err(gpu.read(y), want);
      worst_oracle = std::max(worst_oracle, e);
      if (!(e <= kTolGpu)) { ++bad_oracle; check(false, "gpu random " + c.name + ": forward differs from the naive reference by " + std::to_string(e)); }
    } catch (const std::exception& e) {
      ++bad_oracle;
      check(false, "gpu random " + c.name + ": " + e.what());
    }
  }
  G.finish();
  char msg[200];
  std::snprintf(msg, sizeof msg, "gpu random-shape forward matches the naive reference on all %zu cases, worst %.1e", cases.size(), worst_oracle);
  check(bad_oracle == 0, msg);
}

// ---- 3. reductions: sizes around the 64-lane boundary, ties across lanes ----------------------------------------------------
static int reduce_op(Graph& g, int kind, int x, const std::vector<int>& axes, bool keep) {
  switch (kind) {
    case 0: return g.reduce_sum(x, axes, keep);
    case 1: return g.reduce_mean(x, axes, keep);
    case 2: return g.reduce_max(x, axes, keep);
    default: return g.reduce_min(x, axes, keep);
  }
}

static void test_reductions(cl::Device& dev) {
  Group G("gpu reductions (R around the 64-lane boundary, ties)");
  Rng r(11);
  const char* names[] = {"sum", "mean", "max", "min"};
  const int Rs[] = {1, 2, 3, 31, 32, 33, 63, 64, 65, 66, 100, 127, 128, 129, 255, 256, 257, 1000, 4099, 20011};
  for (int R : Rs) {
    const Tensor x = rand_tensor(r, {5, R}), q = quantized_tensor(r, {3, R}), m = rand_tensor(r, {R, 7}), c = rand_tensor(r, {3, R, 5}), a = rand_tensor(r, {2, R, 3});
    for (int kind = 0; kind < 4; ++kind) {
      const std::string n = std::string(names[kind]) + " R=" + std::to_string(R);
      const bool keep = (R & 1) != 0;
      G.run(dev, n + " last axis", {x}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {1}, keep); });
      G.run(dev, n + " last axis, many ties", {q}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {1}, !keep); });
      G.run(dev, n + " first axis", {m}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {0}, keep); });
      G.run(dev, n + " middle axis", {c}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {1}, keep); });
      G.run(dev, n + " axes {0,2} of [2,R,3]", {a}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {0, 2}, keep); });
      G.run(dev, n + " all axes", {x}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {}, false); });
      G.run(dev, n + " all axes, ties", {q}, [=](Graph& g, const std::vector<int>& in) { return reduce_op(g, kind, in[0], {}, true); });
    }
    G.run(dev, "var R=" + std::to_string(R), {x}, [=](Graph& g, const std::vector<int>& in) { return g.var(in[0], {1}, false, R > 1); });
    G.run(dev, "var all axes R=" + std::to_string(R), {m}, [](Graph& g, const std::vector<int>& in) { return g.var(in[0], {}, true, true); });
    // argmax is forward-only: the index of the FIRST maximum (ties across lanes must still resolve to the lowest index)
    G.run(dev, "argmax R=" + std::to_string(R) + " ties", {q}, {0}, [](Graph& g, const std::vector<int>& in) { return g.reduce_argmax(in[0], {1}); });
    G.run(dev, "argmax R=" + std::to_string(R), {x}, {0}, [](Graph& g, const std::vector<int>& in) { return g.reduce_argmax(in[0], {1}, true); });
  }
  // every element equal: the whole gradient goes to the first element
  for (int R : {64, 129, 1000}) {
    G.run(dev, "max of equal elements R=" + std::to_string(R), {Tensor({2, R}, 1.5f)}, [](Graph& g, const std::vector<int>& in) { return g.reduce_max(in[0], {1}); });
    G.run(dev, "min of equal elements R=" + std::to_string(R), {Tensor({2, R}, -0.5f)}, [](Graph& g, const std::vector<int>& in) { return g.reduce_min(in[0], {1}); });
  }
  G.finish();

  // explicit check of the tie rule on the device, not only parity with the CPU: gradient lands on the first maximum
  for (int R : {70, 64, 200}) {
    Graph g;
    const int p = g.param({2, R}, "x");
    const int y = g.reduce_max(p, {1});
    const int s = g.reduce_sum(g.mul(y, g.input({2}, "w")));
    const int tgt = g.input({1}, "t");
    const int loss = g.mse(s, tgt);
    AdrenoExecutor gpu(compile(g, loss, {y, s}, AdrenoExecutor::program_alignment_floats(dev)), dev);
    Tensor x({2, R}, 1.0f);                       // row 0: tie between element 3, 40 and R-1; row 1: all equal
    x[3] = x[40] = x[static_cast<size_t>(R - 1)] = 2.0f;
    gpu.set_param(p, x);
    int w_id = -1;
    for (int i = 0; i < static_cast<int>(g.size()); ++i) if (g.node(i).op == Op::Input && g.node(i).name == "w") w_id = i;
    gpu.set_input(w_id, Tensor({2}, std::vector<float>{1.0f, 1.0f}));
    gpu.set_input(tgt, Tensor({1}, 0.0f));
    gpu.run();
    const float sv = gpu.read(s)[0];  // 3
    gpu.set_input(tgt, Tensor({1}, sv - 1.0f));
    gpu.run();
    Tensor dx;
    for (auto& [pn, gn] : gpu.program().param_grads) if (pn == p) dx = gpu.read(gn);
    const double seed = 2.0 * (static_cast<double>(gpu.read(s)[0]) - (sv - 1.0));
    bool ok = dx.numel() == static_cast<size_t>(2 * R);
    for (int i = 0; ok && i < 2 * R; ++i) {
      const double want = (i == 3 || i == R) ? seed : 0.0;  // row 0: first max is element 3; row 1: element 0 (flat index R)
      ok = std::fabs(dx[static_cast<size_t>(i)] - want) < 1e-5;
    }
    check(ok && std::fabs(seed - 2.0) < 1e-4, "gpu reduce_max R=" + std::to_string(R) + ": the whole gradient goes to the first of the tied maxima");
  }
}

// ---- 4. softmax / log_softmax: column counts 1..70 and larger, few and many rows -------------------------------------------
static void test_softmax(cl::Device& dev) {
  Group G("gpu softmax / log_softmax (thread-per-row and group-per-row paths)");
  // The softmax gradient y (dy - sum(dy y)) is a difference of nearly equal numbers whenever dy is nearly constant over a
  // row, so with rows of 2-3 columns the float32 rounding of the dot product (the CPU sums in double, the GPU in float)
  // reaches 2e-4 on the metric of max_rel_err. Measured against a float64 recomputation for the worst such case
  // (rows=67, cols=2): CPU 1.2e-4, GPU 2.9e-4, i.e. both are at the noise floor of the metric; 5e-4 separates that from real bugs
  // (a wrong kernel gives O(1)); the forward outputs are still held to 2e-4, and the PyTorch goldens to 3e-4.
  G.tol_bwd = 5e-4;
  Rng r(21);
  std::vector<int> cols;
  for (int c = 1; c <= 70; ++c) cols.push_back(c);
  for (int c : {100, 127, 128, 129, 255, 256, 257, 500, 1000, 2049}) cols.push_back(c);
  for (int C : cols) {
    for (int rows : {3, 67}) {
      // logits spread over +-3 or +-9; every third case is also shifted by +-100 (exp(100) overflows without the max subtraction).
      // (Spreads of +-60 saturate softmax to one-hot rows, whose gradient is pure float32 cancellation noise: not comparable.)
      Tensor x = rand_tensor(r, {rows, C}, (C + rows) % 2 == 0 ? 1.0f : 3.0f);
      if ((C + rows) % 3 == 0) for (size_t i = 0; i < x.numel(); ++i) x[i] += (i / static_cast<size_t>(C)) % 2 ? 100.0f : -100.0f;
      const std::string n = "rows=" + std::to_string(rows) + " cols=" + std::to_string(C);
      G.run(dev, "softmax " + n, {x}, [](Graph& g, const std::vector<int>& in) { return g.softmax(in[0]); });
      G.run(dev, "log_softmax " + n, {x}, [](Graph& g, const std::vector<int>& in) { return g.log_softmax(in[0]); });
    }
  }
  // rank 3 and 5, and an additive mask of -1e9 (attention scores): masked entries must get probability 0 and no NaN
  G.run(dev, "softmax [4,5,33]", {rand_tensor(r, {4, 5, 33}, 3.0f)}, [](Graph& g, const std::vector<int>& in) { return g.softmax(in[0]); });
  G.run(dev, "log_softmax 5-d", {rand_tensor(r, {2, 3, 2, 3, 70}, 3.0f)}, [](Graph& g, const std::vector<int>& in) { return g.log_softmax(in[0]); });
  for (int C : {7, 64, 130}) {
    Tensor mask({6, C});
    for (int64_t i = 0; i < 6; ++i)
      for (int64_t j = 0; j < C; ++j) mask[static_cast<size_t>(i * C + j)] = (j > i * 3 % C || (i == 5)) ? -1e9f : 0.0f;  // row 5 fully masked
    G.run(dev, "masked softmax cols=" + std::to_string(C), {rand_tensor(r, {6, C}, 2.0f), mask}, {1, 0},
          [](Graph& g, const std::vector<int>& in) { return g.softmax(g.badd(in[0], in[1])); });
  }
  G.finish();
}

// ---- 5. activations and elementwise math on element counts that are not multiples of the work-group size ------------
struct Un { const char* name; bool positive; std::function<int(Graph&, int)> f; };

static std::vector<Un> unaries() {
  return {
      {"sigmoid", false, [](Graph& g, int x) { return g.sigmoid(x); }},
      {"hardsigmoid", false, [](Graph& g, int x) { return g.hardsigmoid(x); }},
      {"hardswish", false, [](Graph& g, int x) { return g.hardswish(x); }},
      {"relu6", false, [](Graph& g, int x) { return g.relu6(x); }},
      {"leaky_relu", false, [](Graph& g, int x) { return g.leaky_relu(x, 0.2f); }},
      {"gelu_tanh", false, [](Graph& g, int x) { return g.gelu_tanh(x); }},
      {"quick_gelu", false, [](Graph& g, int x) { return g.quick_gelu(x); }},
      {"softplus", false, [](Graph& g, int x) { return g.softplus(x); }},
      {"softplus beta=2 thr=5", false, [](Graph& g, int x) { return g.softplus(x, 2.0f, 5.0f); }},
      {"elu", false, [](Graph& g, int x) { return g.elu(x, 1.3f); }},
      {"mish", false, [](Graph& g, int x) { return g.mish(x); }},
      {"exp", false, [](Graph& g, int x) { return g.exp(x); }},
      {"log", true, [](Graph& g, int x) { return g.log(x); }},
      {"sqrt", true, [](Graph& g, int x) { return g.sqrt(x); }},
      {"rsqrt", true, [](Graph& g, int x) { return g.rsqrt(x); }},
      {"neg", false, [](Graph& g, int x) { return g.neg(x); }},
      {"abs", false, [](Graph& g, int x) { return g.abs(x); }},
      {"square", false, [](Graph& g, int x) { return g.square(x); }},
      {"pow_scalar 3", false, [](Graph& g, int x) { return g.pow_scalar(x, 3.0f); }},
      {"pow_scalar 2.5", true, [](Graph& g, int x) { return g.pow_scalar(x, 2.5f); }},
      {"pow_scalar 0.5", true, [](Graph& g, int x) { return g.pow_scalar(x, 0.5f); }},
      {"pow_scalar -1.5", true, [](Graph& g, int x) { return g.pow_scalar(x, -1.5f); }},
      {"clamp", false, [](Graph& g, int x) { return g.clamp(x, -0.5f, 0.75f); }},
  };
}

static void test_elementwise(cl::Device& dev) {
  Group G("gpu activations and elementwise math");
  Rng r(31);
  for (const Un& u : unaries())
    for (const Sh& shape : {Sh{7}, Sh{3, 5, 7}, Sh{63}, Sh{64}, Sh{65}, Sh{100003}}) {
      const Tensor x = u.positive ? positive_tensor(r, shape) : rand_tensor(r, shape, 2.0f);
      G.run(dev, std::string(u.name) + " " + tag(shape), {x}, [f = u.f](Graph& g, const std::vector<int>& in) { return f(g, in[0]); });
    }
  // extreme inputs: saturation of the sigmoid family, softplus above its threshold, exp/log range, large squares
  const Tensor wide({18}, std::vector<float>{-100, -20, -6, -3, -2.9f, -1, -0.5f, 0, 0.5f, 1, 2.9f, 3, 3.1f, 6, 6.1f, 20, 21, 100});
  for (const Un& u : unaries())
    if (!u.positive && std::string(u.name) != "exp" && std::string(u.name).rfind("pow_scalar", 0) != 0)
      G.run(dev, std::string(u.name) + " special values", {wide}, [f = u.f](Graph& g, const std::vector<int>& in) { return f(g, in[0]); });
  G.run(dev, "exp up to 30", {Tensor({6}, std::vector<float>{-80, -10, 0, 1, 20, 30})}, [](Graph& g, const std::vector<int>& in) { return g.exp(in[0]); });
  G.run(dev, "exp up to 80 (forward only: its square would overflow the mse loss)", {Tensor({6}, std::vector<float>{-80, -10, 0, 1, 20, 80})}, {0},
        [](Graph& g, const std::vector<int>& in) { return g.exp(in[0]); });
  G.finish();
}

// ---- 6. broadcast binary ops (NumPy rules, up to 5-D) --------------------------------------------------------------------
static void test_broadcast(cl::Device& dev) {
  Group G("gpu broadcast binary ops");
  Rng r(41);
  const std::vector<std::pair<Sh, Sh>> pairs = {
      {{2, 1, 5, 1, 7}, {1, 3, 1, 4, 7}}, {{1, 257, 1, 33}, {64, 1, 17, 1}}, {{100003}, {1}}, {{1}, {100003}}, {{300, 300}, {300, 1}},
      {{300, 300}, {1, 300}}, {{4, 5, 6}, {6}}, {{1}, {3, 1, 5}}, {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, {{1, 1, 1, 1, 1}, {5, 4, 3, 2, 6}},
      {{2, 3, 1, 5, 1}, {1, 1, 4, 1, 3}}, {{8, 1, 9}, {7, 1}}, {{129, 1}, {1, 65}}, {{3, 4, 2, 70}, {3, 1, 1, 70}}, {{3, 4, 2, 70}, {1, 4, 1, 1}}};
  for (const auto& [sa, sb] : pairs) {
    const std::string t = tag(sa) + " x " + tag(sb);
    const Tensor a = nonzero_tensor(r, sa), b = nonzero_tensor(r, sb);
    G.run(dev, "badd " + t, {a, b}, [](Graph& g, const std::vector<int>& in) { return g.badd(in[0], in[1]); });
    G.run(dev, "bsub " + t, {a, b}, [](Graph& g, const std::vector<int>& in) { return g.bsub(in[0], in[1]); });
    G.run(dev, "bmul " + t, {a, b}, [](Graph& g, const std::vector<int>& in) { return g.bmul(in[0], in[1]); });
    G.run(dev, "bdiv " + t, {a, b}, [](Graph& g, const std::vector<int>& in) { return g.bdiv(in[0], in[1]); });
    G.run(dev, "bmul, only the first operand trainable " + t, {a, b}, {1, 0}, [](Graph& g, const std::vector<int>& in) { return g.bmul(in[0], in[1]); });
    G.run(dev, "bdiv, only the second operand trainable " + t, {a, b}, {0, 1}, [](Graph& g, const std::vector<int>& in) { return g.bdiv(in[0], in[1]); });
  }
  G.run(dev, "sub [100003]", {rand_tensor(r, {100003}), rand_tensor(r, {100003})}, [](Graph& g, const std::vector<int>& in) { return g.sub(in[0], in[1]); });
  G.run(dev, "div [65,3]", {rand_tensor(r, {65, 3}), nonzero_tensor(r, {65, 3})}, [](Graph& g, const std::vector<int>& in) { return g.div(in[0], in[1]); });
  // x / x: the gradient is dy/x - dy/x = 0 by cancellation. The CPU divides exactly (y = 1, the two terms cancel to 0), a GPU whose
  // division is not correctly rounded (Adreno: y = 1 - 2^-24 now and then) leaves one rounding step, about 2e-9 against terms of
  // about 1e-2 (the first run on a phone gave exactly 2^-29 on a metric floor of 1e-30, i.e. 1.9e21). So the floor is set to the scale of the
  // terms (1e-4: 2e-8 absolute passes; a wrong sign or a missing term leaves a gradient of about 1e-2 and fails by 5 orders of magnitude).
  G.bwd_floor = 1e-4;
  G.run(dev, "bdiv x / x", {nonzero_tensor(r, {3, 70})}, [](Graph& g, const std::vector<int>& in) { return g.bdiv(in[0], in[0]); });
  G.bwd_floor = 1e-30;
  G.run(dev, "expand [3,1,4] -> [2,3,5,4]", {rand_tensor(r, {3, 1, 4})}, [](Graph& g, const std::vector<int>& in) { return g.expand(in[0], {2, 3, 5, 4}); });
  G.run(dev, "expand [1,257,1] -> [9,257,70]", {rand_tensor(r, {1, 257, 1})}, [](Graph& g, const std::vector<int>& in) { return g.expand(in[0], {9, 257, 70}); });
  G.finish();
}

// ---- 7. shape ops on large and awkward shapes ------------------------------------------------------------------------------
static void test_shape_ops(cl::Device& dev) {
  Group G("gpu shape ops (permute, concat, slice, split, pad, flip, roll, cumsum)");
  Rng r(51);
  // permute
  struct P { Sh shape; std::vector<int> perm; };
  for (const P& p : std::vector<P>{{{3, 5, 7, 11, 13}, {4, 2, 0, 3, 1}}, {{3, 5, 7, 11, 13}, {1, 0, 2, 3, 4}}, {{97, 65, 33}, {2, 0, 1}}, {{97, 65, 33}, {1, 2, 0}},
                                   {{300, 129}, {1, 0}}, {{2, 3, 4, 5, 6}, {0, 1, 2, 3, 4}}, {{2, 1, 4, 1, 6}, {4, 3, 2, 1, 0}}, {{64, 64}, {1, 0}}, {{1, 5, 17}, {2, 1, 0}}})
    G.run(dev, "permute " + tag(p.shape), {rand_tensor(r, p.shape)}, [perm = p.perm](Graph& g, const std::vector<int>& in) { return g.permute(in[0], perm); });
  // concat
  G.run(dev, "concat axis 1 [7,513,33]+[7,129,33]+[7,64,33]", {rand_tensor(r, {7, 513, 33}), rand_tensor(r, {7, 129, 33}), rand_tensor(r, {7, 64, 33})},
        [](Graph& g, const std::vector<int>& in) { return g.concat(in, 1); });
  G.run(dev, "concat axis 0", {rand_tensor(r, {40, 50, 3}), rand_tensor(r, {17, 50, 3})}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, 0); });
  G.run(dev, "concat last axis", {rand_tensor(r, {40, 50, 3}), rand_tensor(r, {40, 50, 61}), rand_tensor(r, {40, 50, 1})}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, -1); });
  G.run(dev, "concat axis 3 of 5-d", {rand_tensor(r, {2, 3, 4, 5, 6}), rand_tensor(r, {2, 3, 4, 9, 6})}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, 3); });
  G.run(dev, "concat of one input", {rand_tensor(r, {70, 3})}, [](Graph& g, const std::vector<int>& in) { return g.concat(in, 0); });
  G.run(dev, "concat of 6 inputs", {rand_tensor(r, {5, 3}), rand_tensor(r, {5, 70}), rand_tensor(r, {5, 1}), rand_tensor(r, {5, 64}), rand_tensor(r, {5, 2}), rand_tensor(r, {5, 129})},
        [](Graph& g, const std::vector<int>& in) { return g.concat(in, 1); });
  // slice and split
  G.run(dev, "slice axis 1 [7,1000,33]", {rand_tensor(r, {7, 1000, 33})}, [](Graph& g, const std::vector<int>& in) { return g.slice(in[0], 1, 17, 777); });
  G.run(dev, "slice last axis", {rand_tensor(r, {7, 1000, 33})}, [](Graph& g, const std::vector<int>& in) { return g.slice(in[0], 2, 5, 20); });
  G.run(dev, "slice axis 0", {rand_tensor(r, {300, 70})}, [](Graph& g, const std::vector<int>& in) { return g.slice(in[0], 0, 100, 65); });
  G.run(dev, "slice of 5-d", {rand_tensor(r, {3, 4, 5, 6, 7})}, [](Graph& g, const std::vector<int>& in) { return g.slice(in[0], 3, 1, 4); });
  G.run(dev, "split 3 pieces, two used", {rand_tensor(r, {9, 130})}, [](Graph& g, const std::vector<int>& in) {
    const auto parts = g.split(in[0], 1, {2, 100, 28});
    return g.add(g.reshape(parts[0], {18}), g.reshape(g.slice(parts[2], 1, 0, 2), {18}));
  });
  // pad
  G.run(dev, "pad_const [5,301,17]", {rand_tensor(r, {5, 301, 17})}, [](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], {{0, 0}, {3, 5}, {2, 0}}, 0.0f); });
  G.run(dev, "pad_const 4-d, value -1.5", {rand_tensor(r, {3, 6, 7, 5})}, [](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], {{1, 2}, {3, 1}, {0, 4}, {2, 2}}, -1.5f); });
  G.run(dev, "pad_const 1-d", {rand_tensor(r, {70})}, [](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], {{64, 65}}, 0.25f); });
  G.run(dev, "pad_const 5-d", {rand_tensor(r, {2, 3, 2, 3, 2})}, [](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], {{1, 1}, {0, 1}, {1, 0}, {2, 0}, {0, 3}}, 2.0f); });
  // flip, roll
  G.run(dev, "flip axis 1 [33,257]", {rand_tensor(r, {33, 257})}, [](Graph& g, const std::vector<int>& in) { return g.flip(in[0], 1); });
  G.run(dev, "flip axis 0 [33,257]", {rand_tensor(r, {33, 257})}, [](Graph& g, const std::vector<int>& in) { return g.flip(in[0], 0); });
  G.run(dev, "flip middle axis of 5-d", {rand_tensor(r, {2, 3, 5, 4, 3})}, [](Graph& g, const std::vector<int>& in) { return g.flip(in[0], 2); });
  G.run(dev, "roll axis 0 by 123", {rand_tensor(r, {1000, 33})}, [](Graph& g, const std::vector<int>& in) { return g.roll(in[0], 123, 0); });
  G.run(dev, "roll axis 1 by -5", {rand_tensor(r, {1000, 33})}, [](Graph& g, const std::vector<int>& in) { return g.roll(in[0], -5, 1); });
  G.run(dev, "roll axis 2 of 5-d", {rand_tensor(r, {2, 3, 7, 4, 3})}, [](Graph& g, const std::vector<int>& in) { return g.roll(in[0], 3, 2); });
  G.run(dev, "roll by 0", {rand_tensor(r, {70, 3})}, [](Graph& g, const std::vector<int>& in) { return g.roll(in[0], 0, 0); });
  // cumsum
  G.run(dev, "cumsum [3,1000] axis 1", {rand_tensor(r, {3, 1000})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1); });
  G.run(dev, "cumsum reverse [3,1000]", {rand_tensor(r, {3, 1000})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1, true); });
  G.run(dev, "cumsum [1000,7] axis 0", {rand_tensor(r, {1000, 7})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 0); });
  G.run(dev, "cumsum reverse [4,300,5] axis 1", {rand_tensor(r, {4, 300, 5})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1, true); });
  G.run(dev, "cumsum of one long row", {rand_tensor(r, {1, 4099})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1); });
  G.run(dev, "cumsum, many short rows", {rand_tensor(r, {1001, 2})}, [](Graph& g, const std::vector<int>& in) { return g.cumsum(in[0], 1); });
  G.finish();
}

// ---- 8. composed blocks and a training run on the device --------------------------------------------------------------------------
static void test_composed(cl::Device& dev) {
  Group G("gpu composed blocks");
  Rng r(61);
  // squeeze-excitation block, bigger than the golden one
  for (const auto& dims : std::vector<std::vector<int64_t>>{{2, 8, 5, 5}, {3, 16, 9, 7}, {1, 4, 33, 2}}) {
    const int64_t N = dims[0], C = dims[1], mid = std::max<int64_t>(2, C / 4);
    G.run(dev, "squeeze-excitation " + tag(dims),
          {rand_tensor(r, dims), rand_tensor(r, {C, mid}, 0.5f), rand_tensor(r, {mid}, 0.2f), rand_tensor(r, {mid, C}, 0.5f), rand_tensor(r, {C}, 0.2f)},
          [=](Graph& g, const std::vector<int>& in) {
            const int pooled = g.reshape(g.reduce_mean(in[0], {2, 3}, true), {N, C});
            const int h = g.relu(g.add_bias(g.matmul(pooled, in[1]), in[2]));
            const int gate = g.hardsigmoid(g.add_bias(g.matmul(h, in[3]), in[4]));
            return g.bmul(in[0], g.reshape(gate, {N, C, 1, 1}));
          });
  }
  // channel shuffle: reshape -> permute -> reshape
  for (int64_t groups : {2, 4}) {
    const Sh s = {3, 8, 5, 5};
    G.run(dev, "channel shuffle groups=" + std::to_string(groups), {rand_tensor(r, s)}, [=](Graph& g, const std::vector<int>& in) {
      const int rs = g.reshape(in[0], {3, groups, 8 / groups, 5, 5});
      return g.reshape(g.permute(rs, {0, 2, 1, 3, 4}), {3, 8, 5, 5});
    });
  }
  // attention-like chain: scores + causal mask -> softmax -> concat with its running sum -> slice
  Tensor mask({17, 17});
  for (int64_t i = 0; i < 17; ++i) for (int64_t j = 0; j < 17; ++j) mask[static_cast<size_t>(i * 17 + j)] = j > i ? -1e9f : 0.0f;
  G.run(dev, "chain: softmax(scores + mask), concat with cumsum, slice", {rand_tensor(r, {4, 17, 17}, 2.0f), mask}, {1, 0}, [](Graph& g, const std::vector<int>& in) {
    const int p = g.softmax(g.badd(in[0], in[1]));
    const int c = g.concat({p, g.cumsum(p, 2)}, 2);
    return g.slice(c, 2, 5, 20);
  });
  G.finish();
}

static void test_training(cl::Device& dev) {
  SeNet net;
  Executor cpu(compile(net.g, net.loss));
  AdrenoExecutor gpu(compile(net.g, net.loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (int i = 0; i < static_cast<int>(net.g.size()); ++i)
    if (net.g.node(i).op == Op::Param) { cpu.param(i) = net.init(i); gpu.set_param(i, net.init(i)); }
  cpu.set_input(net.x, net.xs); gpu.set_input(net.x, net.xs);
  cpu.set_input(net.y, net.ys); gpu.set_input(net.y, net.ys);
  cpu.run();
  gpu.run();
  double worst = std::fabs(cpu.loss() - gpu.loss()) / std::max(1.0f, std::fabs(cpu.loss()));
  for (auto& [pn, gn] : cpu.program().param_grads) worst = std::max(worst, max_rel_err(gpu.read(gn), copy_value(cpu, gn, net.g.node(pn).shape)));
  char msg[200];
  std::snprintf(msg, sizeof msg, "gpu conv + hardswish + squeeze-excitation + max-pool net: loss and all gradients match the CPU, worst %.1e", worst);
  check(worst <= kTolGpu, msg);

  gpu.use_sgd({0.05f, 0.9f, 0.0f});
  const float first = gpu.train_step();
  float last = first;
  for (int i = 0; i < 250; ++i) last = gpu.train_step();
  std::snprintf(msg, sizeof msg, "gpu training of the same net: loss %.3f -> %.4f", first, last);
  check(last < 0.3f * first && std::isfinite(last), msg);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s (sub-buffer alignment %zu B)\n", dev->name().c_str(), dev->sub_buffer_align_bytes());
  try {
    const Golden gd = load_golden();
    test_goldens(*dev, gd);
  } catch (const std::exception& e) {
    check(false, std::string("gpu goldens: ") + e.what());
  }
  test_random_cases(*dev);
  test_reductions(*dev);
  test_softmax(*dev);
  test_elementwise(*dev);
  test_broadcast(*dev);
  test_shape_ops(*dev);
  test_composed(*dev);
  test_training(*dev);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
