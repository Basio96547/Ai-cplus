// aic:gpu
// OpenCL tests of nn/recurrent (LSTM / GRU) in both implementations, unrolled nodes and the fused RnnSeq op (kernels in
// backends/adreno/kernels_rnn_src.cpp). Any OpenCL runtime works (incl. PoCL); exits 2 without a device.
//   * every golden case of tests/data/recurrent (float64 PyTorch: outputs, final states, gradients of x, all weights, h0, c0) on the
//     GPU executor, unrolled and fused, and the same cases against the CPU executor
//   * awkward shapes made up here (batch not a multiple of the 4 rows of a work-group, hidden size 1, 33, and 130 > the 128 lanes,
//     variable lengths including length 0, with and without h0 / c0 / bias, 1-2 layers, both directions): GPU fused == CPU fused ==
//     CPU unrolled == GPU unrolled, forward values and every gradient
//   * padded steps leak nothing on the device either (bit-exact against garbage in the padded positions)
//   * kernel launches, graph size and time of a 2-layer BiLSTM stack at T = 100, B = 16: unrolled vs fused (numbers are printed;
//     on PoCL the times are a CPU's, not an Adreno's)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "nn/recurrent.h"
#include "runtime/executor.h"
#include "tests/golden_io.h"
#include "tests/rnn_golden.h"

using namespace aic;
using namespace aic::test;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static constexpr double kTolRef = 5e-4;  // GPU float32 vs float64 torch, relative to the largest reference value
static constexpr double kTolCpu = 5e-4;  // GPU vs CPU executor (both float32; different summation order)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0.0;
}

struct Outs {
  Tensor y, h_n, c_n;
  std::map<std::string, Tensor> grads;
};

static void put_param(Executor& e, int n, const Tensor& t) { e.param(n) = t; }
static void put_param(AdrenoExecutor& e, int n, const Tensor& t) { e.set_param(n, t); }
static Tensor get_value(Executor& e, int node, const std::vector<int64_t>& shape) {
  Tensor t(shape);
  std::copy(e.value(node), e.value(node) + t.numel(), t.data());
  return t;
}
static Tensor get_value(AdrenoExecutor& e, int node, const std::vector<int64_t>&) { return e.read(node); }

// Two runs on the same batch with the target of the scalar loss chosen so that d loss / d s = 1 (see tests/rnn_golden.h), then the
// outputs and the gradients of every parameter (zero for a parameter that never enters the graph).
template <class Ex> static Outs run_case(Ex& ex, const RnnBuilt& b) {
  for (const auto& [n, t] : b.params) put_param(ex, n, t);
  for (const auto& [n, t] : b.inputs) ex.set_input(n, t);
  const auto val = [&](int node) { return get_value(ex, node, ex.program().graph.node(node).shape); };  // gradient nodes exist only in the compiled graph
  ex.set_input(b.target, Tensor({1}, 0.0f));
  ex.run();
  const float s = val(b.s)[0];
  const float tgt = s - 0.5f;
  ex.set_input(b.target, Tensor({1}, tgt));
  ex.run();
  const double fac = 2.0 * (static_cast<double>(val(b.s)[0]) - static_cast<double>(tgt));
  Outs o;
  o.y = val(b.out.y);
  o.h_n = val(b.out.h_n);
  if (b.out.c_n >= 0) o.c_n = val(b.out.c_n);
  std::map<int, int> grad_of;
  for (const auto& pg : ex.program().param_grads) grad_of[pg.first] = pg.second;
  for (const auto& [key, node] : b.grad_names) {
    Tensor gr(b.g.node(node).shape);
    if (grad_of.count(node)) {
      const Tensor g = val(grad_of[node]);
      for (size_t i = 0; i < gr.numel(); ++i) gr[i] = static_cast<float>(g[i] / fac);
    }
    o.grads[key] = gr;
  }
  return o;
}

static std::vector<int> keep_of(const RnnBuilt& b) {
  std::vector<int> k{b.s, b.out.y, b.out.h_n};
  if (b.out.c_n >= 0) k.push_back(b.out.c_n);
  return k;
}
static Outs run_cpu(const RnnBuilt& b) {
  Executor ex(compile(b.g, b.loss, keep_of(b), 16, true));
  return run_case(ex, b);
}
static Outs run_gpu(cl::Device& dev, const RnnBuilt& b) {
  AdrenoExecutor ex(compile(b.g, b.loss, keep_of(b), AdrenoExecutor::program_alignment_floats(dev), true), dev);
  return run_case(ex, b);
}

static double rel(const Tensor& got, const Tensor& ref) { return rel_err(got.data(), ref.data(), ref.numel()); }

struct Diff {
  double worst = 0.0;
  std::string where;
  void note(double e, const std::string& w) {
    if (!(e <= worst)) { worst = std::isnan(e) ? 1e30 : e; where = w; }
  }
};
static Diff diff(const Outs& a, const Outs& ref) {
  Diff d;
  d.note(rel(a.y, ref.y), "y");
  d.note(rel(a.h_n, ref.h_n), "h_n");
  if (ref.c_n.numel()) d.note(rel(a.c_n, ref.c_n), "c_n");
  for (const auto& [k, g] : ref.grads) d.note(rel(a.grads.at(k), g), k);
  return d;
}
static Diff diff_golden(const Outs& a, const GoldenSet& G, const GCase& c) {
  Diff d;
  d.note(rel(a.y, G.get(c, "y")), "y");
  d.note(rel(a.h_n, G.get(c, "h_n")), "h_n");
  if (a.c_n.numel()) d.note(rel(a.c_n, G.get(c, "c_n")), "c_n");
  for (const auto& [k, g] : a.grads) d.note(rel(g, G.get(c, k)), k);
  return d;
}

static void test_goldens(cl::Device& dev, const GoldenSet& G, bool fused) {
  double w_ref = 0, w_cpu = 0;
  int bad = 0;
  for (const GCase& c : G.cases) {
    const RnnBuilt b = build_rnn_case(G, c, fused);
    const Outs gpu = run_gpu(dev, b), cpu = run_cpu(b);
    const Diff dr = diff_golden(gpu, G, c), dc = diff(gpu, cpu);
    w_ref = std::max(w_ref, dr.worst);
    w_cpu = std::max(w_cpu, dc.worst);
    if (!(dr.worst < kTolRef) || !(dc.worst < kTolCpu)) {
      ++bad;
      std::printf("      %s %s: vs torch %.3e (%s), vs CPU executor %.3e (%s)\n", fused ? "fused" : "unrolled", c.name.c_str(), dr.worst, dr.where.c_str(), dc.worst, dc.where.c_str());
    }
  }
  char msg[240];
  std::snprintf(msg, sizeof msg, "%s on the GPU: %zu golden cases, worst error vs float64 PyTorch %.2e (limit %.0e), vs CPU executor %.2e (limit %.0e)",
                fused ? "fused" : "unrolled", G.cases.size(), w_ref, kTolRef, w_cpu, kTolCpu);
  check(bad == 0, msg);
}

struct RC {
  nn::RnnKind kind;
  int I, H, L;
  bool bi, bias;
  int B, T;
  bool lens, h0, c0;
};

// The graph of tests/rnn_golden.h for made-up data: random weights, inputs, variable lengths, loss weights.
static RnnBuilt build_random(const RC& rc, bool fused, uint64_t seed) {
  RnnBuilt b;
  nn::RnnConfig& cfg = b.cfg;
  cfg.kind = rc.kind; cfg.input_size = rc.I; cfg.hidden_size = rc.H; cfg.num_layers = rc.L; cfg.bidirectional = rc.bi; cfg.bias = rc.bias;
  cfg.batch = rc.B; cfg.seq = rc.T; cfg.fused = fused;
  Graph& g = b.g;
  const int B = rc.B, T = rc.T, H = rc.H, LD = rc.L * cfg.directions();
  nn::RnnInput in;
  in.x = b.x = g.param({B, T, rc.I}, "x", true);
  b.params.emplace_back(b.x, Tensor::randn({B, T, rc.I}, seed + 1, 1.0f));
  b.grad_names["dx"] = b.x;
  if (rc.lens) {
    in.mask = b.mask = g.input({B, T}, "mask");
    std::vector<int> lens(static_cast<size_t>(B));
    for (int i = 0; i < B; ++i) lens[static_cast<size_t>(i)] = (i * 7 + 2) % (T + 1);
    Tensor m({B, T});
    nn::fill_length_mask(m.data(), lens, T);
    b.inputs.emplace_back(b.mask, m);
  }
  if (rc.h0) {
    in.h0 = b.h0 = g.param({LD, B, H}, "h0", true);
    b.params.emplace_back(b.h0, Tensor::randn({LD, B, H}, seed + 2, 0.5f));
    b.grad_names["dh0"] = b.h0;
  }
  if (rc.c0 && rc.kind == nn::RnnKind::Lstm) {
    in.c0 = b.c0 = g.param({LD, B, H}, "c0", true);
    b.params.emplace_back(b.c0, Tensor::randn({LD, B, H}, seed + 3, 0.5f));
    b.grad_names["dc0"] = b.c0;
  }
  b.out = nn::build_rnn(g, cfg, in);
  for (const auto& [name, node] : b.out.params) {
    b.params.emplace_back(node, nn::rnn_init_param(g.node(node).shape, H, (std::hash<std::string>{}(name) & 0xFFFF) + seed));
    b.grad_names["g." + name] = node;
  }
  uint64_t ws = seed + 10;
  const auto term = [&](int value, const char* wname) {
    const int w = g.input(g.node(value).shape, wname);
    b.inputs.emplace_back(w, Tensor::randn(g.node(value).shape, ws++, 1.0f));
    return g.reduce_sum(g.mul(value, w));
  };
  b.s = g.add(term(b.out.y, "wy"), term(b.out.h_n, "wh"));
  if (b.out.c_n >= 0) b.s = g.add(b.s, term(b.out.c_n, "wc"));
  b.target = g.input({1}, "target");
  b.loss = g.mse(b.s, b.target);
  return b;
}

static std::string describe(const RC& rc) {
  char buf[200];
  std::snprintf(buf, sizeof buf, "%s %s L=%d I=%d H=%d B=%d T=%d%s%s%s%s", rc.kind == nn::RnnKind::Lstm ? "lstm" : "gru", rc.bi ? "bi" : "uni", rc.L, rc.I, rc.H, rc.B, rc.T,
                rc.lens ? " lens" : "", rc.h0 ? " h0" : "", rc.c0 ? " c0" : "", rc.bias ? "" : " nobias");
  return buf;
}

static void test_awkward_shapes(cl::Device& dev) {
  using nn::RnnKind;
  const std::vector<RC> cases = {
      {RnnKind::Lstm, 3, 5, 1, false, true, 1, 1, false, false, false},   // T = 1, B = 1
      {RnnKind::Gru, 3, 5, 1, false, true, 1, 1, true, true, false},
      {RnnKind::Lstm, 4, 6, 2, true, true, 3, 7, true, true, true},       // B < 4 (a partial work-group)
      {RnnKind::Gru, 4, 6, 2, true, true, 3, 7, true, true, true},
      {RnnKind::Gru, 3, 5, 1, false, false, 5, 9, true, false, false},    // no bias, B = 5 (second group has one row)
      {RnnKind::Lstm, 3, 5, 1, true, false, 4, 6, false, true, true},     // exactly one full group, no bias
      {RnnKind::Lstm, 5, 33, 1, true, true, 9, 6, true, true, true},      // B = 9: three groups, the last with one row
      {RnnKind::Gru, 5, 33, 2, true, true, 6, 5, true, true, false},
      {RnnKind::Lstm, 6, 130, 1, true, true, 5, 6, true, false, true},    // H = 130 > 128 lanes: every lane owns two units
      {RnnKind::Gru, 6, 130, 1, false, true, 4, 5, false, true, false},
      {RnnKind::Lstm, 8, 1, 1, false, true, 2, 4, true, true, true},      // H = 1: 127 of 128 lanes idle
      {RnnKind::Gru, 8, 1, 2, true, true, 7, 3, true, false, false},
      {RnnKind::Lstm, 16, 256, 1, true, true, 16, 20, true, false, false},  // the OCR hidden size
      {RnnKind::Gru, 16, 256, 2, true, true, 16, 12, true, true, false},
  };
  double worst = 0;
  int bad = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    const RC& rc = cases[i];
    const RnnBuilt bu = build_random(rc, false, 100 + i), bf = build_random(rc, true, 100 + i);
    const Outs cpu_u = run_cpu(bu), cpu_f = run_cpu(bf), gpu_u = run_gpu(dev, bu), gpu_f = run_gpu(dev, bf);
    const Diff d1 = diff(gpu_f, cpu_f), d2 = diff(gpu_f, cpu_u), d3 = diff(gpu_u, cpu_u), d4 = diff(cpu_f, cpu_u);
    const double w = std::max({d1.worst, d2.worst, d3.worst, d4.worst});
    worst = std::max(worst, w);
    if (!(w < kTolCpu)) {
      ++bad;
      std::printf("      %s: gpu fused vs cpu fused %.2e (%s), gpu fused vs cpu unrolled %.2e (%s), gpu unrolled vs cpu unrolled %.2e (%s), cpu fused vs unrolled %.2e (%s)\n",
                  describe(rc).c_str(), d1.worst, d1.where.c_str(), d2.worst, d2.where.c_str(), d3.worst, d3.where.c_str(), d4.worst, d4.where.c_str());
    }
  }
  char msg[200];
  std::snprintf(msg, sizeof msg, "%zu awkward shapes: GPU fused == CPU fused == CPU unrolled == GPU unrolled, outputs and all gradients (worst %.2e, limit %.0e)", cases.size(), worst, kTolCpu);
  check(bad == 0, msg);
}

// A padded step must not change the state and must output exactly 0 on the device as well; garbage there changes nothing, bit for bit.
static void test_padding_leaks_nothing(cl::Device& dev) {
  for (const auto kind : {nn::RnnKind::Lstm, nn::RnnKind::Gru}) {
    for (const bool fused : {false, true}) {
      nn::RnnConfig cfg;
      cfg.kind = kind; cfg.input_size = 3; cfg.hidden_size = 4; cfg.num_layers = 2; cfg.bidirectional = true; cfg.batch = 3; cfg.seq = 6; cfg.fused = fused;
      Graph g;
      const int x = g.input({3, 6, 3}, "x"), mask = g.input({3, 6}, "mask"), h0 = g.input({4, 3, 4}, "h0");
      nn::RnnInput in{x, mask, h0, kind == nn::RnnKind::Lstm ? g.input({4, 3, 4}, "c0") : -1};
      const nn::RnnOutput o = nn::build_rnn(g, cfg, in);
      std::vector<int> keep{o.y, o.h_n};
      if (o.c_n >= 0) keep.push_back(o.c_n);
      AdrenoExecutor ex(compile(g, o.h_n, keep, AdrenoExecutor::program_alignment_floats(dev), false), dev);
      for (const auto& [name, node] : o.params) ex.set_param(node, nn::rnn_init_param(g.node(node).shape, 4, std::hash<std::string>{}(name) & 0xFFFF));
      const Tensor xv = Tensor::randn({3, 6, 3}, 5), hv = Tensor::randn({4, 3, 4}, 6, 0.5f), cv = Tensor::randn({4, 3, 4}, 7, 0.5f);
      Tensor mv({3, 6});
      nn::fill_length_mask(mv.data(), {6, 2, 0}, 6);
      const auto run = [&](const Tensor& xin) {
        ex.set_input(x, xin); ex.set_input(mask, mv); ex.set_input(h0, hv);
        if (in.c0 >= 0) ex.set_input(in.c0, cv);
        ex.run();
        return std::make_pair(ex.read(o.y), ex.read(o.h_n));
      };
      const auto [y1, h1] = run(xv);
      Tensor xg = xv;
      for (int b = 1; b < 3; ++b) for (int t = (b == 1 ? 2 : 0); t < 6; ++t) for (int i = 0; i < 3; ++i) xg[(static_cast<size_t>(b) * 6 + static_cast<size_t>(t)) * 3 + static_cast<size_t>(i)] = 1e3f * (t + 1) + 7.0f;
      const auto [y2, h2] = run(xg);
      bool same = true, zeros = true, init = true;
      for (size_t i = 0; i < y1.numel(); ++i) same = same && y1[i] == y2[i];
      for (size_t i = 0; i < h1.numel(); ++i) same = same && h1[i] == h2[i];
      for (int t = 2; t < 6; ++t) for (int d = 0; d < 8; ++d) zeros = zeros && y1[(static_cast<size_t>(1) * 6 + static_cast<size_t>(t)) * 8 + static_cast<size_t>(d)] == 0.0f;
      for (int t = 0; t < 6; ++t) for (int d = 0; d < 8; ++d) zeros = zeros && y1[(static_cast<size_t>(2) * 6 + static_cast<size_t>(t)) * 8 + static_cast<size_t>(d)] == 0.0f;
      for (int l = 0; l < 4; ++l) for (int k = 0; k < 4; ++k) init = init && h1[(static_cast<size_t>(l) * 3 + 2) * 4 + static_cast<size_t>(k)] == hv[(static_cast<size_t>(l) * 3 + 2) * 4 + static_cast<size_t>(k)];
      const std::string tag = std::string(kind == nn::RnnKind::Lstm ? "lstm" : "gru") + (fused ? " fused" : " unrolled") + " on the GPU";
      check(same, tag + ": garbage in padded steps changes neither outputs nor final states (bit-exact)");
      check(zeros && init, tag + ": padded steps output exactly 0, a sequence of length 0 keeps its initial state");
    }
  }
}

struct Measured {
  size_t nodes = 0, launches = 0;
  double arena_mb = 0, ms = 0, loss = 0, compile_ms = 0;
};

// Forward + backward of a stack at OCR size on the device: graph size, kernel launches per step, wall time per step.
static Measured measure(cl::Device& dev, bool fused, int T, int B, int H, int I, int L, bool bi) {
  nn::RnnConfig cfg;
  cfg.kind = nn::RnnKind::Lstm; cfg.input_size = I; cfg.hidden_size = H; cfg.num_layers = L; cfg.bidirectional = bi; cfg.batch = B; cfg.seq = T; cfg.fused = fused;
  Graph g;
  const int x = g.param({B, T, I}, "x", true);
  const nn::RnnOutput o = nn::build_rnn(g, cfg, {x});
  const int tg = g.input({B, T, static_cast<int64_t>(H) * cfg.directions()}, "t");
  const int loss = g.mse(o.y, tg);
  Measured m;
  double t0 = now_s();
  Program p = compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev), true);
  m.compile_ms = (now_s() - t0) * 1e3;
  m.nodes = p.graph.size();
  m.arena_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / 1e6;
  AdrenoExecutor ex(std::move(p), dev);
  ex.set_param(x, Tensor::randn({B, T, I}, 3, 1.0f));
  for (const auto& [name, node] : o.params) ex.set_param(node, nn::rnn_init_param(g.node(node).shape, H, std::hash<std::string>{}(name) & 0xFFFF));
  ex.set_input(tg, Tensor::randn({B, T, static_cast<int64_t>(H) * cfg.directions()}, 4, 0.3f));
  ex.run();
  (void)ex.loss();  // warm-up: kernel compilation
  const size_t l0 = ex.launches();
  const int reps = 3;
  t0 = now_s();
  for (int i = 0; i < reps; ++i) { ex.run(); m.loss = ex.loss(); }
  m.ms = (now_s() - t0) * 1e3 / reps;
  m.launches = (ex.launches() - l0) / reps;
  return m;
}

static void test_measurements(cl::Device& dev) {
  const int T = 100, B = 16, H = 128, I = 128, L = 2;
  const Measured u = measure(dev, false, T, B, H, I, L, true), f = measure(dev, true, T, B, H, I, L, true);
  std::printf("     2-layer BiLSTM, T=%d B=%d H=%d I=%d, forward + backward on the device:\n", T, B, H, I);
  std::printf("       unrolled: %6zu nodes, %6zu kernel launches/step, %8.1f ms/step, arena %6.1f MB, compile %.1f ms\n", u.nodes, u.launches, u.ms, u.arena_mb, u.compile_ms);
  std::printf("       fused   : %6zu nodes, %6zu kernel launches/step, %8.1f ms/step, arena %6.1f MB, compile %.1f ms   (peak RSS of the process so far %.0f MB)\n", f.nodes, f.launches, f.ms, f.arena_mb, f.compile_ms, peak_rss_mb());
  check(f.launches * 20 < u.launches && f.nodes * 20 < u.nodes, "fused: at least 20x fewer graph nodes and kernel launches than unrolled");
  check(std::fabs(f.loss - u.loss) <= 1e-3 * std::max(1e-3, std::fabs(u.loss)), "fused and unrolled give the same loss at T=100 (" + std::to_string(f.loss) + " vs " + std::to_string(u.loss) + ")");
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    const GoldenSet G = load_golden_set("recurrent");
    std::printf("[golden cases on the GPU]\n");
    test_goldens(*dev, G, false);
    test_goldens(*dev, G, true);
    std::printf("[awkward shapes]\n");
    test_awkward_shapes(*dev);
    std::printf("[padding]\n");
    test_padding_leaks_nothing(*dev);
    std::printf("[launches and time]\n");
    test_measurements(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_fail ? "\n%d FAILED\n" : "\nall passed\n", g_fail);
  return g_fail ? 1 : 0;
}
