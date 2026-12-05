// aic:gpu
// OpenCL tests of the loss family: every golden case of tests/data/loss and a set of awkward shapes run on the GPU executor
// and on the CPU executor; the loss, the kept values and every gradient must agree (<= 2e-4), and the GPU is also compared
// with the float64 PyTorch goldens. End-to-end recipes (distillation, DPO on a tiny decoder) train on the GPU.
// Needs an OpenCL device (any runtime, incl. PoCL); exits 2 without one.
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "nn/llama.h"
#include "tests/gradcheck.h"
#include "tests/loss_ref.h"

using namespace aic;
namespace L = aic::test::loss;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static constexpr double kGpuTol = 2e-4;

using Leaves = std::vector<std::pair<int, Tensor>>;

// Runs one graph on both executors; returns the worst GPU-vs-CPU error over the loss, kept values and gradients.
struct Both {
  double vs_cpu = 0.0;
  bool grads_present = true;
  std::unique_ptr<Executor> cpu;
  std::unique_ptr<AdrenoExecutor> gpu;
};
static Both run_both(cl::Device& dev, const Graph& g, int loss, const Leaves& params, const Leaves& inputs, const std::vector<int>& keep,
                     double floor_frac = 1e-3) {
  Both b;
  b.cpu = std::make_unique<Executor>(compile(g, loss, keep));
  b.gpu = std::make_unique<AdrenoExecutor>(compile(g, loss, keep, AdrenoExecutor::program_alignment_floats(dev)), dev);
  for (auto& [n, t] : params) { b.cpu->param(n) = t; b.gpu->set_param(n, t); }
  for (auto& [n, t] : inputs) { b.cpu->set_input(n, t); b.gpu->set_input(n, t); }
  b.cpu->run();
  b.gpu->run();
  const auto cmp = [&](int node) {
    const Tensor gv = b.gpu->read(node);
    const double e = L::rel_err(gv.data(), b.cpu->value(node), gv.numel(), floor_frac);
    if (!(e < kGpuTol)) {
      double mx = 0.0, ad = 0.0;
      for (size_t i = 0; i < gv.numel(); ++i) {
        mx = std::max(mx, std::fabs(static_cast<double>(b.cpu->value(node)[i])));
        ad = std::max(ad, std::fabs(static_cast<double>(gv.data()[i]) - b.cpu->value(node)[i]));
      }
      std::printf("      node %d (%s, %zu values): GPU vs CPU %.2e (max |CPU| %.3e, max abs difference %.3e)\n", node,
                  op_name(b.cpu->program().graph.node(node).op), gv.numel(), e, mx, ad);
    }
    b.vs_cpu = std::max(b.vs_cpu, e);
  };
  cmp(loss);
  for (int k : keep) cmp(k);
  for (auto& pg : b.cpu->program().param_grads) cmp(pg.second);
  b.grads_present = b.cpu->program().param_grads.size() == params.size();
  return b;
}

static std::map<std::string, double> g_worst_cpu, g_worst_ref;

static void golden_case(cl::Device& dev, const L::Golden& G, const L::Case& c, bool packed) {
  L::Built b = L::build_case(G, c, packed);
  std::vector<int> keep;
  for (auto& o : b.outs) keep.push_back(o.second);
  Both r = run_both(dev, b.g, b.loss, b.params, b.inputs, keep);
  // GPU against PyTorch as well
  double vs_ref = 0.0;
  const auto cmp_ref = [&](const Tensor& got, const Tensor& want) { vs_ref = std::max(vs_ref, L::rel_err(got.data(), want.data(), want.numel())); };
  if (b.loss_is_golden) cmp_ref(r.gpu->read(b.loss), G.get(c, "loss"));
  for (auto& [name, node] : b.outs) cmp_ref(r.gpu->read(node), G.get(c, name));
  for (auto& [name, pn] : b.grads) {
    int gn = -1;
    for (auto& pg : r.gpu->program().param_grads) if (pg.first == pn) gn = pg.second;
    if (gn < 0) { r.grads_present = false; continue; }
    const Tensor got = r.gpu->read(gn);
    if (packed) {
      const Tensor a = G.get(c, "dpi_c"), q = G.get(c, "dpi_r");
      vs_ref = std::max(vs_ref, L::rel_err(got.data(), a.data(), a.numel()));
      vs_ref = std::max(vs_ref, L::rel_err(got.data() + a.numel(), q.data(), q.numel()));
    } else cmp_ref(got, G.get(c, name));
  }
  g_worst_cpu[c.op] = std::max(g_worst_cpu[c.op], r.vs_cpu);
  g_worst_ref[c.op] = std::max(g_worst_ref[c.op], vs_ref);
  char msg[200];
  std::snprintf(msg, sizeof msg, "gpu %-30s%s vs CPU %.2e, vs PyTorch %.2e", c.name.c_str(), packed ? " (packed)" : "         ", r.vs_cpu, vs_ref);
  const bool ok = r.grads_present && r.vs_cpu < kGpuTol && vs_ref < 5e-4;
  if (!ok && b.loss_is_golden)
    std::printf("      loss: GPU %.9g, CPU %.9g, PyTorch float64 %.9g\n", static_cast<double>(r.gpu->read(b.loss).data()[0]),
                static_cast<double>(r.cpu->value(b.loss)[0]), static_cast<double>(G.get(c, "loss").data()[0]));
  check(ok, msg);
}

static void test_goldens(cl::Device& dev, const L::Golden& G) {
  for (const L::Case& c : G.cases) {
    golden_case(dev, G, c, false);
    if (c.op == "dpo") golden_case(dev, G, c, true);
  }
  std::printf("     worst GPU error per op (vs CPU executor | vs float64 PyTorch):\n");
  for (auto& [op, e] : g_worst_cpu) std::printf("       %-18s %.2e | %.2e\n", op.c_str(), e, g_worst_ref[op]);
}

// ---- parity on awkward shapes and composite programs -------------------------------------------------------------------
static Tensor labels_for(int64_t R, int64_t V, int seed, bool with_ignored) {
  Tensor t({R});
  for (int64_t i = 0; i < R; ++i) t[i] = (with_ignored && i % 4 == 1) ? -1.0f : static_cast<float>((i * 131 + seed) % V);
  return t;
}
static void parity(cl::Device& dev, const char* name, const std::function<int(Graph&, Leaves&, Leaves&, std::vector<int>&)>& build, double tol = kGpuTol, double floor_frac = 1e-3) {
  Graph g;
  Leaves p, in;
  std::vector<int> keep;
  const int loss = build(g, p, in, keep);
  Both r = run_both(dev, g, loss, p, in, keep, floor_frac);
  char msg[200];
  std::snprintf(msg, sizeof msg, "%-52s GPU vs CPU %.2e", name, r.vs_cpu);
  check(r.grads_present && r.vs_cpu < tol, msg);
}
static int leaf_param(Graph& g, Leaves& l, std::vector<int64_t> shape, const char* name, uint64_t seed, float scale = 1.0f) {
  const int id = g.param(shape, name);
  l.emplace_back(id, Tensor::randn(shape, seed, scale));
  return id;
}
static int leaf_input(Graph& g, Leaves& l, std::vector<int64_t> shape, const char* name, Tensor v) {
  const int id = g.input(shape, name);
  l.emplace_back(id, std::move(v));
  return id;
}

static void test_shapes(cl::Device& dev) {
  // vocab / row counts around the 256-lane work-group: smaller, equal, larger, prime
  for (int64_t V : {1, 2, 7, 255, 256, 257, 1000, 32001}) {
    for (int64_t R : {1, 5}) {
      char name[96];
      std::snprintf(name, sizeof name, "softmax_ce_ls + kl + seq_logprob  R=%lld V=%lld", (long long)R, (long long)V);
      parity(dev, name, [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>& keep) {
        const int x = leaf_param(g, p, {R, V}, "x", 100 + static_cast<uint64_t>(V), 6.0f);
        const int t = leaf_input(g, in, {R, V}, "t", Tensor::randn({R, V}, 101, 6.0f));
        const int l = leaf_input(g, in, {R}, "l", labels_for(R, V, 3, true));
        const int sv = leaf_input(g, in, {R}, "s", Tensor::randn({R}, 102));
        const int seq = g.seq_logprob(x, l, 1);
        keep.push_back(seq);
        return g.add(g.add(g.softmax_ce_ls(x, l, 0.1f), g.scale(g.kl_div_logits(x, t, 1.5f), 0.7f)), g.scale(g.mse(seq, sv), 0.01f));
      });
    }
  }
  for (int64_t D : {1, 3, 255, 257, 1024}) {
    char name[96];
    std::snprintf(name, sizeof name, "l2_normalize, triplet, cosine_embedding  D=%lld", (long long)D);
    // D = 1: the cosine of two scalars is the constant +-1, so the gradient of the cosine terms is exactly 0 and the CPU
    // (double accumulation) returns 0, while float32 returns the difference of two equal terms of size 1/|a| (about 1e-7 of
    // them; measured 2.5e-7 absolute against a largest gradient entry of 0.4). Entries below 1% of the largest one are
    // judged against that floor there (the other widths keep the default 0.1%).
    parity(dev, name, [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>& keep) {
      const int64_t B = 5;
      const int a = leaf_param(g, p, {B, D}, "a", 200 + static_cast<uint64_t>(D)), q = leaf_param(g, p, {B, D}, "p", 201), n = leaf_param(g, p, {B, D}, "n", 202);
      Tensor y({B}); for (int i = 0; i < B; ++i) y[i] = i % 2 ? -1.0f : 1.0f;
      const int yi = leaf_input(g, in, {B}, "y", y);
      keep.push_back(g.l2_normalize(a));
      return g.add(g.add(g.triplet_loss(a, q, n, 1.0f), g.triplet_loss(a, q, n, 0.5f, true)), g.cosine_embedding_loss(a, n, yi, 0.1f));
    }, kGpuTol, D == 1 ? 1e-2 : 1e-3);
  }
  for (int64_t B : {1, 2, 3, 64, 300}) {
    char name[96];
    std::snprintf(name, sizeof name, "info_nce symmetric / one-sided / bank  B=%lld", (long long)B);
    parity(dev, name, [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
      const int64_t D = 24;
      const int a = leaf_param(g, p, {B, D}, "a", 300 + static_cast<uint64_t>(B)), b = leaf_param(g, p, {B, D}, "b", 301);
      const int bank = leaf_input(g, in, {37, D}, "bank", Tensor::randn({37, D}, 302));
      return g.add(g.add(g.info_nce(a, b, 0.05f), g.info_nce(a, b, 0.3f, false)), g.info_nce_bank(a, b, bank, 0.1f));
    });
  }
  parity(dev, "bce(+pos_weight) + huber + smooth_l1 on 1003 elements", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
    const int64_t R = 17, C = 59;  // 1003 = 17 * 59: not a multiple of any group size
    const int x = leaf_param(g, p, {R, C}, "x", 400, 4.0f), t = leaf_param(g, p, {R, C}, "t", 401, 0.5f);
    Tensor tgt = Tensor::randn({R, C}, 402, 0.5f);
    for (size_t i = 0; i < tgt.numel(); ++i) tgt[i] = 0.5f + 0.5f * std::tanh(tgt[i]);
    p.back().second = tgt;  // soft targets in [0,1]
    Tensor pw = Tensor::randn({C}, 403, 0.5f);
    for (size_t i = 0; i < pw.numel(); ++i) pw[i] = std::fabs(pw[i]) + 0.3f;
    const int pwi = leaf_input(g, in, {C}, "pw", pw);
    const int y = leaf_param(g, p, {R, C}, "y", 404, 1.5f);
    return g.add(g.add(g.bce_with_logits(x, t, pwi), g.huber_loss(x, y, 0.8f)), g.smooth_l1(x, y, 0.5f));
  });
  parity(dev, "dpo (unpacked) over two seq_logprob batches", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
    const int64_t R = 24, V = 301, T = 6;
    const int c = leaf_param(g, p, {R, V}, "chosen", 500, 3.0f), r = leaf_param(g, p, {R, V}, "rejected", 501, 3.0f);
    const int l = leaf_input(g, in, {R}, "l", labels_for(R, V, 7, true));
    const int rc = leaf_input(g, in, {4}, "rc", Tensor::randn({4}, 502, 3.0f)), rr = leaf_input(g, in, {4}, "rr", Tensor::randn({4}, 503, 3.0f));
    return g.dpo_loss(g.seq_logprob(c, l, T), g.seq_logprob(r, l, T), rc, rr, 0.4f, 0.05f);
  });
  parity(dev, "dpo_loss_packed over one seq_logprob batch", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
    const int64_t R = 24, V = 301, T = 6;
    const int x = leaf_param(g, p, {R, V}, "x", 510, 3.0f);
    const int l = leaf_input(g, in, {R}, "l", labels_for(R, V, 9, true));
    const int ref = leaf_input(g, in, {4}, "ref", Tensor::randn({4}, 511, 3.0f));
    return g.dpo_loss_packed(g.seq_logprob(x, l, T), ref, 0.9f);
  });
  parity(dev, "weighted sum with softmax_ce / mse leaves + frozen input", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
    const int x = leaf_param(g, p, {9, 5}, "x", 520), w = leaf_param(g, p, {5, 7}, "w", 521);
    const int logits = g.matmul(x, w);
    const int l = leaf_input(g, in, {9}, "l", labels_for(9, 7, 1, true));
    const int tgt = leaf_input(g, in, {9, 7}, "tgt", Tensor::randn({9, 7}, 522));
    return g.add(g.add(g.scale(g.softmax_ce(logits, l), 0.2f), g.scale(g.mse(logits, tgt), 2.0f)), g.scale(g.kl_div_logits(logits, tgt, 2.0f), 0.3f));
  });
}

// ---- hostile values: GPU must not fault and must treat bad labels / masks exactly like the CPU --------------------------
static void test_hostile(cl::Device& dev) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const int64_t R = 6, V = 33;
  Tensor lab({R}, std::vector<float>{0.0f, -1.0f, static_cast<float>(V), 1e9f, nan, static_cast<float>(V - 1)});
  Tensor mask({R}, std::vector<float>{1.0f, 0.0f, nan, -3.0f, 2.0f, 1.0f});
  parity(dev, "labels outside [0,V), NaN labels / masks: GPU == CPU", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>& keep) {
    const int x = leaf_param(g, p, {R, V}, "x", 600, 2.0f);
    const int t = leaf_input(g, in, {R, V}, "t", Tensor::randn({R, V}, 601, 2.0f));
    const int l = leaf_input(g, in, {R}, "l", lab), m = leaf_input(g, in, {R}, "m", mask);
    const int seq = g.seq_logprob(x, l, 2);
    keep.push_back(seq);
    return g.add(g.add(g.softmax_ce_ls(x, l, 0.2f), g.kl_div_logits(x, t, 0.7f, m)), g.mse(seq, leaf_input(g, in, {3}, "tt", Tensor({3}))));
  });
  // ordinary finite logits but extreme magnitudes (stability): +-50 at temperature 0.05, huge ties
  parity(dev, "logits +-50 at T = 0.05, constant rows (ties)", [&](Graph& g, Leaves& p, Leaves& in, std::vector<int>&) {
    Tensor s = Tensor::randn({4, 300}, 610, 30.0f), te = Tensor::randn({4, 300}, 611, 30.0f);
    for (size_t i = 0; i < s.numel(); ++i) { s[i] = std::max(-50.0f, std::min(50.0f, s[i])); te[i] = std::max(-50.0f, std::min(50.0f, te[i])); }
    for (int c = 0; c < 300; ++c) { s[2 * 300 + c] = 7.0f; te[3 * 300 + c] = -3.0f; }
    const int x = g.param({4, 300}, "x"); p.emplace_back(x, s);
    const int t = leaf_input(g, in, {4, 300}, "t", te);
    return g.kl_div_logits(x, t, 0.05f);
  }, 1e-3);  // exponents reach 2000: float32 rounding of the temperature-scaled differences is the limit here
}

// ---- end-to-end on the GPU -----------------------------------------------------------------------------------------------
static void test_gpu_recipes(cl::Device& dev) {
  // distillation of a small student from a fixed teacher: loss falls, student and teacher agree
  const int64_t B = 48, IN = 8, HID = 16, OUT = 4;
  Graph g;
  const int x = g.input({B, IN}, "x"), teacher = g.input({B, OUT}, "teacher"), labels = g.input({B}, "labels");
  const int w1 = g.param({IN, HID}, "w1"), b1 = g.param({HID}, "b1"), w2 = g.param({HID, OUT}, "w2"), b2 = g.param({OUT}, "b2");
  const int logits = g.add_bias(g.matmul(g.tanh(g.add_bias(g.matmul(x, w1), b1)), w2), b2);
  const int loss = g.add(g.scale(g.softmax_ce_ls(logits, labels, 0.1f), 0.5f), g.scale(g.kl_div_logits(logits, teacher, 2.0f), 0.5f));
  AdrenoExecutor gpu(compile(g, loss, {logits}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  const Tensor xin = Tensor::randn({B, IN}, 700);
  Tensor tl({B, OUT}), lab({B});
  const Tensor tw = Tensor::randn({IN, OUT}, 701, 1.0f);
  for (int64_t r = 0; r < B; ++r) {
    int best = 0;
    for (int c = 0; c < OUT; ++c) {
      float s = 0; for (int k = 0; k < IN; ++k) s += xin[r * IN + k] * tw[k * OUT + c];
      tl[r * OUT + c] = 3.0f * s;
      if (tl[r * OUT + c] > tl[r * OUT + best]) best = c;
    }
    lab[r] = static_cast<float>(best);
  }
  const std::pair<int, Tensor> ps[] = {{w1, Tensor::randn({IN, HID}, 702, 0.5f)}, {b1, Tensor({HID})}, {w2, Tensor::randn({HID, OUT}, 703, 0.5f)}, {b2, Tensor({OUT})}};
  for (auto& [n, t] : ps) gpu.set_param(n, t);
  gpu.set_input(x, xin); gpu.set_input(teacher, tl); gpu.set_input(labels, lab);
  gpu.use_sgd({0.2f, 0.9f, 0.0f});
  float first = 0, last = 0;
  for (int s = 0; s < 120; ++s) { last = gpu.train_step(); if (s == 0) first = last; }
  const Tensor lg = gpu.read(logits);
  int agree = 0;
  for (int64_t r = 0; r < B; ++r) {
    int bs = 0;
    for (int c = 1; c < OUT; ++c) if (lg[r * OUT + c] > lg[r * OUT + bs]) bs = c;
    agree += bs == static_cast<int>(lab[r]);
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "GPU training with 0.5*ce_ls + 0.5*kl: loss %.3f -> %.3f, accuracy %.2f", first, last, static_cast<double>(agree) / B);
  check(std::isfinite(last) && last < 0.4f * first && agree >= 0.9 * B, msg);

  // DPO on a tiny decoder (one batched pass over [chosen; rejected])
  nn::LlamaConfig c;
  c.vocab = 24; c.hidden = 16; c.layers = 1; c.heads = 4; c.kv_heads = 2; c.inter = 32;
  const int pairs = 3, T = 6, prompt = 2;
  c.batch = 2 * pairs; c.seq = T;
  nn::LlamaModel m = nn::build_llama(c);
  const int seq = m.g.seq_logprob(m.logits, m.labels, T);
  const int ref = m.g.input({2 * pairs}, "ref");
  const float beta = 0.5f;
  const int dloss = m.g.dpo_loss_packed(seq, ref, beta);
  AdrenoExecutor dg(compile(m.g, dloss, {seq}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  Executor dc(compile(m.g, dloss, {seq}));
  for (auto& [name, id] : m.params) {
    Tensor t = Tensor::randn(m.g.node(id).shape, 300 + static_cast<uint64_t>(id) * 13, 0.3f);
    for (size_t i = 0; i < t.numel(); ++i) t[i] = half_to_float(float_to_half(t[i]));  // the GPU stores frozen weights as fp16
    if (name.find("layernorm") != std::string::npos || name.find("model.norm") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f + 0.2f * t[i];
    dg.set_param(id, t); dc.param(id) = t;
  }
  Tensor ids({2 * pairs * T}), lbl({2 * pairs * T});
  for (int s = 0; s < 2 * pairs; ++s) {
    const bool chosen = s < pairs;
    for (int t = 0; t < T; ++t) ids[s * T + t] = static_cast<float>(t < prompt ? (s % pairs * 3 + t * 5 + 1) % c.vocab : (chosen ? (s * 7 + t * 3 + 2) : (s * 5 + t * 11 + 9)) % c.vocab);
    for (int t = 0; t < T; ++t) lbl[s * T + t] = (t + 1 < T && t + 1 >= prompt) ? ids[s * T + t + 1] : -1.0f;
  }
  Tensor refv({2 * pairs});
  dg.set_input(m.ids, ids); dg.set_input(m.labels, lbl); dg.set_input(ref, refv);
  dc.set_input(m.ids, ids); dc.set_input(m.labels, lbl); dc.set_input(ref, refv);
  dg.run(); dc.run();
  double worst_seq = 0.0;
  const Tensor sg = dg.read(seq);
  for (int i = 0; i < 2 * pairs; ++i) worst_seq = std::max<double>(worst_seq, std::fabs(sg[i] - dc.value(seq)[i]) / std::max(1.0f, std::fabs(dc.value(seq)[i])));
  double worst_grad = 0.0;
  for (auto& [pn, gn] : dc.program().param_grads) {
    const Tensor gg = dg.read(gn);
    worst_grad = std::max(worst_grad, L::rel_err(gg.data(), dc.value(gn), gg.numel()));
  }
  std::snprintf(msg, sizeof msg, "tiny Llama + seq_logprob + dpo_loss_packed: GPU == CPU (seq_logprob %.1e, every parameter gradient %.1e)", worst_seq, worst_grad);
  check(worst_seq < 2e-3 && worst_grad < 1e-2, msg);
  for (int i = 0; i < 2 * pairs; ++i) refv[i] = sg[i];
  dg.set_input(ref, refv);
  dg.use_sgd({0.5f, 0.0f, 0.0f});
  const float l0 = dg.train_step();  // loss at policy == reference (before the update of this step)
  float lastd = l0;
  for (int s = 0; s < 25; ++s) lastd = dg.train_step();
  dg.run();
  const Tensor s1 = dg.read(seq);
  double margin = 0.0;
  for (int i = 0; i < pairs; ++i) margin += beta * ((s1[i] - refv[i]) - (s1[pairs + i] - refv[pairs + i]));
  margin /= pairs;
  std::snprintf(msg, sizeof msg, "GPU DPO: loss %.4f (= ln 2) -> %.4f, margin chosen-rejected 0 -> %.2f", l0, lastd, margin);
  check(std::fabs(l0 - std::log(2.0f)) < 1e-4 && margin > 0.5 && lastd < 0.8f * l0, msg);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    std::printf("[loss goldens on the GPU]\n");
    const L::Golden G = L::load_golden();
    test_goldens(*dev, G);
    std::printf("[loss shapes]\n");
    test_shapes(*dev);
    std::printf("[loss hostile values]\n");
    test_hostile(*dev);
    std::printf("[loss recipes on the GPU]\n");
    test_gpu_recipes(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    return 1;
  }
  const int total = g_fail + test::g_failures;
  std::printf(total ? "\n%d FAILED\n" : "\nall passed\n", total);
  return total ? 1 : 0;
}
