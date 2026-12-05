// aic:gpu
// Phase 3 tests: transformer ops and LoRA, on the CPU executor and (when OpenCL exists) the GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

#include "backends/adreno/adreno_executor.h"
#include "nn/llama.h"
#include "tests/gradcheck.h"
#include "train/optimizer.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const char* name) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", name); if (!ok) ++g_failures; }

// ---- helpers ------------------------------------------------------------------------------
static void init_model(Executor* cpu, AdrenoExecutor* gpu, nn::LlamaModel& m, const nn::LlamaConfig& c, uint64_t seed) {
  for (auto& [name, id] : m.params) {
    const Node& n = m.g.node(id);
    Tensor t = Tensor::randn(n.shape, seed + static_cast<uint64_t>(id) * 13, 0.3f);
    for (size_t i = 0; i < t.numel(); ++i) t[i] = half_to_float(float_to_half(t[i]));  // the GPU stores frozen weights as fp16
    if (name.find("layernorm") != std::string::npos || name.find("model.norm") != std::string::npos)
      for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f + 0.2f * t[i];
    if (cpu) cpu->param(id) = t;
    if (gpu) gpu->set_param(id, t);
  }
  if (c.num_classes > 0) return;  // classification tests bind their own inputs
  const int R = c.batch * c.seq;
  Tensor ids({R}), labels({R});
  for (int i = 0; i < R; ++i) { ids[i] = static_cast<float>((i * 5 + 1) % c.vocab); labels[i] = static_cast<float>((i * 5 + 6) % c.vocab); }
  if (cpu) { cpu->set_input(m.ids, ids); cpu->set_input(m.labels, labels); }
  if (gpu) { gpu->set_input(m.ids, ids); gpu->set_input(m.labels, labels); }
}

static void gradcheck_cpu(const char* label, Executor& ex, double eps, size_t max_params_checked) {
  ex.run();
  std::vector<std::pair<int, Tensor>> analytic;
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor g(ex.param(pn).shape());
    std::copy(ex.value(gn), ex.value(gn) + g.numel(), g.data());
    analytic.emplace_back(pn, std::move(g));
  }
  size_t done = 0;
  for (auto& [pn, g] : analytic) {
    if (done++ >= max_params_checked) break;
    char name[128];
    std::snprintf(name, sizeof name, "%s d%s", label, ex.program().graph.node(pn).name.c_str());
    Tensor orig = ex.param(pn);
    gradcheck(name, orig, [&](const Tensor& t) { ex.param(pn) = t; ex.run(); return static_cast<double>(ex.loss()); }, g, eps, 3e-2);
    ex.param(pn) = orig;
  }
}

// ---- 1. each new op against numerical gradients (small graphs) -------------------------------
static void test_op_gradients() {
  auto run = [](const char* name, auto&& build) {
    Graph g;
    int loss = build(g);
    Executor ex(compile(g, loss));
    for (int i = 0; i < static_cast<int>(g.size()); ++i) {
      if (g.node(i).op == Op::Param) ex.param(i) = Tensor::randn(g.node(i).shape, 100 + i, 0.8f);
      if (g.node(i).op == Op::Input) ex.set_input(i, Tensor::randn(g.node(i).shape, 200 + i, 1.0f));
    }
    gradcheck_cpu(name, ex, 1e-3, 99);
  };
  run("rmsnorm", [](Graph& g) {
    int x = g.param({5, 6}, "x"), w = g.param({6}, "w"), t = g.input({5, 6}, "t");
    return g.mse(g.rmsnorm(x, w, 1e-5f), t);
  });
  run("rope", [](Graph& g) {
    int x = g.param({6, 8}, "x"), t = g.input({6, 8}, "t");  // T=3, 2 heads of D=4
    return g.mse(g.rope(x, 3, 2, 4, 10000.0f), t);
  });
  run("silu*mul+scale+add", [](Graph& g) {
    int a = g.param({4, 5}, "a"), b = g.param({4, 5}, "b"), t = g.input({4, 5}, "t");
    return g.mse(g.add(g.scale(g.mul(g.silu(a), b), 0.7f), a), t);
  });
  run("attention (GQA, causal)", [](Graph& g) {
    int q = g.param({6, 8}, "q"), k = g.param({6, 4}, "k"), v = g.param({6, 4}, "v"), t = g.input({6, 8}, "t");
    return g.mse(g.attention(q, k, v, 3, 2, 1, 4), t);  // 2 sequences of T=3, H=2, KV=1, D=4
  });
  run("attention (H=KV, T=4)", [](Graph& g) {
    int q = g.param({4, 6}, "q"), k = g.param({4, 6}, "k"), v = g.param({4, 6}, "v"), t = g.input({4, 6}, "t");
    return g.mse(g.attention(q, k, v, 4, 3, 3, 2), t);
  });
}

static void test_attention_is_causal() {
  // Changing a later token must not change earlier outputs (and rows of other sequences are independent).
  Graph g;
  int q = g.param({6, 4}, "q"), k = g.input({6, 4}, "k"), v = g.input({6, 4}, "v"), t = g.input({6, 4}, "t");
  int o = g.attention(q, k, v, 3, 1, 1, 4);  // 2 sequences of T=3
  const int loss = g.mse(o, t);  // (not inside the compile() call: argument evaluation order is unspecified)
  Executor ex(compile(g, loss, {o}));
  ex.param(q) = Tensor::randn({6, 4}, 1);
  Tensor kk = Tensor::randn({6, 4}, 2), vv = Tensor::randn({6, 4}, 3);
  ex.set_input(k, kk); ex.set_input(v, vv); ex.set_input(t, Tensor({6, 4}));
  ex.run();
  Tensor before({6, 4}); std::copy(ex.value(o), ex.value(o) + 24, before.data());
  for (int d = 0; d < 4; ++d) { kk[2 * 4 + d] += 5.0f; vv[2 * 4 + d] -= 5.0f; }  // perturb token 2 of sequence 0
  ex.set_input(k, kk); ex.set_input(v, vv);
  ex.run();
  bool early_same = true, other_seq_same = true, last_changed = false;
  for (int r = 0; r < 6; ++r) for (int d = 0; d < 4; ++d) {
    const bool eq = before[r * 4 + d] == ex.value(o)[r * 4 + d];
    if (r < 2) early_same = early_same && eq;
    if (r >= 3) other_seq_same = other_seq_same && eq;
    if (r == 2 && !eq) last_changed = true;
  }
  check(early_same && other_seq_same && last_changed, "attention is causal and sequences are independent");
}

// ---- 2. tiny Llama: LoRA gradients and frozen-base behaviour -----------------------------------
static void test_llama_gradients() {
  nn::LlamaConfig c; c.lora_rank = 2; c.lora_attn = true; c.lora_mlp = true; c.layers = 1;
  nn::LlamaModel m = nn::build_llama(c);
  Executor ex(compile(m.g, m.loss));
  init_model(&ex, nullptr, m, c, 5);
  check(ex.program().param_grads.size() == m.lora_params.size(), "only LoRA adapters receive gradients (base frozen)");
  gradcheck_cpu("llama(lora)", ex, 1e-3, 5);  // first 5 adapters: spot check keeps the test fast
  // the full-finetune variant: all base params (except tied embedding) get gradients
  nn::LlamaConfig f = c; f.lora_rank = 0;
  nn::LlamaModel mf = nn::build_llama(f);
  Executor exf(compile(mf.g, mf.loss));
  init_model(&exf, nullptr, mf, f, 6);
  gradcheck_cpu("llama(full)", exf, 1e-3, 4);
}

// ---- 3. GPU parity on the whole model -------------------------------------------------------
static void test_llama_gpu_parity(cl::Device& dev, const char* label, nn::LlamaConfig c, bool paced = false, size_t* launches_out = nullptr) {
  nn::LlamaModel m = nn::build_llama(c);
  Executor cpu(compile(m.g, m.loss));
  AdrenoExecutor gpu(compile(m.g, m.loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  if (paced) gpu.set_pacing({0.5, 0.5});  // tiny slices: forces many GEMM slices and many pauses
  init_model(&cpu, &gpu, m, c, 9);
  // make LoRA B non-zero so every adapter has a non-trivial gradient
  const size_t l0 = gpu.launches();
  cpu.run(); gpu.run();
  if (launches_out) *launches_out = gpu.launches() - l0;
  double worst = std::fabs(cpu.loss() - gpu.loss()) / std::max(1.0f, std::fabs(cpu.loss()));
  for (auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn); const float* cg = cpu.value(gn);
    for (size_t i = 0; i < gg.numel(); ++i)
      worst = std::max<double>(worst, std::fabs(cg[i] - gg[i]) / std::max(1.0f, std::fabs(cg[i]) + std::fabs(gg[i])));
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "GPU == CPU on %s: loss %.4f, max rel err %.1e", label, cpu.loss(), worst);
  check(worst < 3e-3 && !cpu.program().param_grads.empty(), msg);
}

// ---- 3b. KV-cache decoding == full forward ----------------------------------------------------------
// Feeds a sequence token by token through the decode graph (CPU, and GPU when given) and compares the logits of
// every position with the logits the full-sequence graph produces for that position.
static void test_decode_matches_full(cl::Device* dev, const char* label, nn::LlamaConfig c, int T) {
  nn::LlamaConfig fc = c; fc.batch = 1; fc.seq = T; fc.last_row_logits = false;
  nn::LlamaModel fm = nn::build_llama(fc);
  Executor full(compile(fm.g, fm.loss, {fm.logits}, 16, false));
  init_model(&full, nullptr, fm, fc, 31);
  nn::LlamaConfig dc = c; dc.decode_ctx = T + 3;
  nn::LlamaModel dm = nn::build_llama(dc);
  Executor cd(compile(dm.g, dm.loss, {}, 16, false));
  std::unique_ptr<AdrenoExecutor> gd;
  if (dev) gd = std::make_unique<AdrenoExecutor>(compile(dm.g, dm.loss, {}, AdrenoExecutor::program_alignment_floats(*dev), false), *dev);
  for (auto& [name, id] : dm.params) {
    const Tensor& t = full.param(fm.params.at(name));
    cd.param(id) = t;
    if (gd) gd->set_param(id, t);
  }
  Tensor ids({T});
  for (int i = 0; i < T; ++i) ids[i] = static_cast<float>((i * 5 + 1) % c.vocab);
  full.set_input(fm.ids, ids); full.set_input(fm.labels, Tensor({T}, 0.0f));
  full.run();
  const float* fl = full.value(fm.logits);
  double worst_cpu = 0, worst_gpu = 0;
  for (int t = 0; t < T; ++t) {
    Tensor id1({1}, ids[t]), pos({1}, static_cast<float>(t));
    cd.set_input(dm.ids, id1); cd.set_input(dm.pos, pos); cd.run();
    const float* dl = cd.value(dm.logits);
    Tensor gl;
    if (gd) { gd->set_input(dm.ids, id1); gd->set_input(dm.pos, pos); gd->run(); gl = gd->read(dm.logits); }
    for (int v = 0; v < c.vocab; ++v) {
      const float ref = fl[static_cast<size_t>(t) * c.vocab + v];
      worst_cpu = std::max<double>(worst_cpu, std::fabs(ref - dl[v]) / std::max(1.0f, std::fabs(ref)));
      if (gd) worst_gpu = std::max<double>(worst_gpu, std::fabs(ref - gl[static_cast<size_t>(v)]) / std::max(1.0f, std::fabs(ref)));
    }
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "KV-cache decode == full forward (CPU) on %s: max rel err %.1e", label, worst_cpu);
  check(worst_cpu < 1e-3, msg);  // long contexts: float vs double softmax sums differ at ~1e-4
  if (gd) {
    std::snprintf(msg, sizeof msg, "KV-cache decode == full forward (GPU) on %s: max rel err %.1e", label, worst_gpu);
    check(worst_gpu < 3e-3, msg);
  }
}

// ---- 4. training: LoRA overfits a tiny sequence, base weights untouched ------------------------------
static void test_lora_training_cpu() {
  nn::LlamaConfig c; c.lora_rank = 4; c.lora_alpha = 16;
  nn::LlamaModel m = nn::build_llama(c);
  Executor ex(compile(m.g, m.loss));
  init_model(&ex, nullptr, m, c, 21);
  for (int id : m.lora_params) {  // LoRA convention: A random, B zero
    const std::string& nm = m.g.node(id).name;
    if (nm.find("lora_B") != std::string::npos) ex.param(id) = Tensor(m.g.node(id).shape, 0.0f);
  }
  std::vector<Tensor> base_before;
  for (auto& [nm, id] : m.params) if (nm.find("lora") == std::string::npos) base_before.push_back(ex.param(id));
  auto opt = make_adamw(ex.program(), {0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = train_step(ex, *opt);
  float last = first;
  for (int i = 0; i < 300; ++i) last = train_step(ex, *opt);
  size_t k = 0; bool same = true;
  for (auto& [nm, id] : m.params) if (nm.find("lora") == std::string::npos) {
    const Tensor& b = base_before[k++];
    for (size_t i = 0; i < b.numel(); ++i) same = same && b[i] == ex.param(id)[i];
  }
  char msg[120];
  std::snprintf(msg, sizeof msg, "CPU LoRA training: loss %.3f -> %.4f (ln V = %.3f)", first, last, std::log(32.0));
  check(last < 0.5f * first && last < 1.0f, msg);
  check(same, "base weights bit-identical after LoRA training");
}

static void test_lora_training_gpu(cl::Device& dev) {
  nn::LlamaConfig c; c.lora_rank = 4; c.lora_alpha = 16;
  nn::LlamaModel m = nn::build_llama(c);
  AdrenoExecutor gpu(compile(m.g, m.loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
  init_model(nullptr, &gpu, m, c, 21);
  for (int id : m.lora_params)
    if (m.g.node(id).name.find("lora_B") != std::string::npos) gpu.set_param(id, Tensor(m.g.node(id).shape, 0.0f));
  gpu.use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = gpu.train_step();
  float last = first;
  for (int i = 0; i < 300; ++i) last = gpu.train_step();
  char msg[120];
  std::snprintf(msg, sizeof msg, "GPU LoRA training: loss %.3f -> %.4f", first, last);
  check(last < 0.5f * first && last < 1.0f, msg);
}

// Gradient accumulation over two micro-batches == one batch of both; grad_norm() == host norm; apply_update(scale) scales the step.
static void test_grad_accumulation(cl::Device& dev) {
  nn::LlamaConfig c4; c4.lora_rank = 4; c4.lora_alpha = 16; c4.layers = 2; c4.batch = 4; c4.seq = 8;
  nn::LlamaConfig c2 = c4; c2.batch = 2;
  nn::LlamaModel m4 = nn::build_llama(c4), m2 = nn::build_llama(c2);
  const int64_t al = AdrenoExecutor::program_alignment_floats(dev);
  AdrenoExecutor full(compile(m4.g, m4.loss, {}, al), dev), micro(compile(m2.g, m2.loss, {}, al), dev);
  auto init_by_name = [&](AdrenoExecutor& ex, nn::LlamaModel& m) {  // same values in both graphs: seeded by parameter name
    for (auto& [name, id] : m.params) {
      Tensor t = Tensor::randn(m.g.node(id).shape, std::hash<std::string>{}(name) % 100003 + 1, 0.3f);
      for (size_t i = 0; i < t.numel(); ++i) t[i] = half_to_float(float_to_half(t[i]));
      if (name.find("layernorm") != std::string::npos || name.find("model.norm") != std::string::npos)
        for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f + 0.2f * t[i];
      ex.set_param(id, t);
    }
  };
  init_by_name(full, m4); init_by_name(micro, m2);
  full.use_sgd({0.1f, 0.0f, 0.0f}); micro.use_sgd({0.1f, 0.0f, 0.0f});
  const int rows = c4.batch * c4.seq, half = rows / 2;
  Tensor ids({rows}), labels({rows});
  for (int i = 0; i < rows; ++i) { ids[i] = static_cast<float>((i * 7 + 2) % c4.vocab); labels[i] = static_cast<float>((i * 3 + 5) % c4.vocab); }
  full.set_input(m4.ids, ids); full.set_input(m4.labels, labels);
  full.run();
  double host_norm2 = 0;
  std::vector<Tensor> before, expect;
  for (auto& [pn, gn] : full.program().param_grads) {
    Tensor g = full.read(gn), p0 = full.get_param(pn), e = p0;
    for (size_t i = 0; i < g.numel(); ++i) { host_norm2 += static_cast<double>(g[i]) * g[i]; e[i] = p0[i] - 0.1f * g[i]; }
    expect.push_back(e);
  }
  for (int part = 0; part < 2; ++part) {
    Tensor i2({half}), l2({half});
    for (int i = 0; i < half; ++i) { i2[i] = ids[part * half + i]; l2[i] = labels[part * half + i]; }
    micro.set_input(m2.ids, i2); micro.set_input(m2.labels, l2);
    micro.run(); micro.accumulate_grads(0.5f);
  }
  const double gn = micro.grad_norm();
  char msg[140];
  std::snprintf(msg, sizeof msg, "grad_norm of 2 accumulated micro-batches == host norm of the full batch: %.5f vs %.5f", gn, std::sqrt(host_norm2));
  check(std::fabs(gn - std::sqrt(host_norm2)) < 2e-3 * std::max(1.0, gn), msg);
  micro.apply_update(1.0f);
  double worst = 0; size_t k = 0;
  for (auto& [pn, g2] : micro.program().param_grads) {
    // parameters are matched by name between the two graphs
    const std::string& nm = m2.g.node(pn).name;
    Tensor got = micro.get_param(pn), want = expect[0];
    size_t idx = 0; for (auto& [pn4, g4] : full.program().param_grads) { if (m4.g.node(pn4).name == nm) { want = expect[idx]; break; } ++idx; }
    for (size_t i = 0; i < got.numel(); ++i) worst = std::max<double>(worst, std::fabs(got[i] - want[i]));
    ++k;
  }
  std::snprintf(msg, sizeof msg, "accumulated step == full-batch step (%zu tensors, max abs diff %.1e)", k, worst);
  check(worst < 2e-5, msg);
}

// Sequence classification: GPU == CPU (loss and every gradient incl. the head), and the head + LoRA learn a toy task.
static void test_classifier(cl::Device* dev) {
  nn::LlamaConfig c; c.layers = 2; c.batch = 4; c.seq = 8; c.lora_rank = 4; c.num_classes = 3;
  nn::LlamaModel m = nn::build_llama(c);
  const int R = c.batch * c.seq;
  Tensor ids({R}), labels({c.batch}), pool({c.batch, R}, 0.0f);
  for (int b = 0; b < c.batch; ++b) {
    const int len = 3 + b;  // last-token pooling of different lengths
    for (int t = 0; t < c.seq; ++t) ids[b * c.seq + t] = static_cast<float>((b * 7 + t * 3 + 1) % c.vocab);
    pool[static_cast<size_t>(b * R + b * c.seq + len - 1)] = 1.0f;
    labels[b] = static_cast<float>(b % c.num_classes);
  }
  Executor cpu(compile(m.g, m.loss));
  init_model(&cpu, nullptr, m, c, 41);
  cpu.set_input(m.ids, ids); cpu.set_input(m.labels, labels); cpu.set_input(m.pool, pool);
  cpu.run();
  check(cpu.program().param_grads.size() == m.lora_params.size() + 1, "classifier: LoRA adapters and the head receive gradients, base frozen");
  if (!dev) return;
  AdrenoExecutor gpu(compile(m.g, m.loss, {m.logits}, AdrenoExecutor::program_alignment_floats(*dev)), *dev);
  init_model(nullptr, &gpu, m, c, 41);
  gpu.set_input(m.ids, ids); gpu.set_input(m.labels, labels); gpu.set_input(m.pool, pool);
  gpu.run();
  double worst = std::fabs(cpu.loss() - gpu.loss()) / std::max(1.0f, std::fabs(cpu.loss()));
  for (auto& [pn, gn] : cpu.program().param_grads) {
    Tensor gg = gpu.read(gn); const float* cg = cpu.value(gn);
    for (size_t i = 0; i < gg.numel(); ++i) worst = std::max<double>(worst, std::fabs(cg[i] - gg[i]) / std::max(1.0f, std::fabs(cg[i]) + std::fabs(gg[i])));
  }
  char msg[140];
  std::snprintf(msg, sizeof msg, "classifier GPU == CPU: loss %.4f, max rel err %.1e", cpu.loss(), worst);
  check(worst < 3e-3, msg);
  gpu.use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  float first = gpu.train_step(), last = first;
  for (int i = 0; i < 150; ++i) last = gpu.train_step();
  Tensor lg = gpu.read(m.logits);
  int correct = 0;
  for (int b = 0; b < c.batch; ++b) {
    int best = 0;
    for (int k = 1; k < c.num_classes; ++k) if (lg[static_cast<size_t>(b * c.num_classes + k)] > lg[static_cast<size_t>(b * c.num_classes + best)]) best = k;
    correct += best == static_cast<int>(labels[b]);
  }
  std::snprintf(msg, sizeof msg, "classifier trains on the GPU: loss %.3f -> %.4f, %d/%d correct", first, last, correct, c.batch);
  check(last < 0.3f * first && correct == c.batch, msg);
}

// Logits computed for a single chosen row must equal that row of the full logits (CPU and GPU).
static void test_last_row_logits(cl::Device* dev) {
  nn::LlamaConfig c; c.layers = 2; c.batch = 2; c.seq = 8; c.lora_rank = 0;
  nn::LlamaModel full = nn::build_llama(c);
  nn::LlamaConfig l = c; l.last_row_logits = true;
  nn::LlamaModel last = nn::build_llama(l);
  Executor ef(compile(full.g, full.loss, {full.logits}, 16, false)), el(compile(last.g, last.loss, {last.logits}, 16, false));
  std::unique_ptr<AdrenoExecutor> gl;
  if (dev) gl = std::make_unique<AdrenoExecutor>(compile(last.g, last.loss, {last.logits}, AdrenoExecutor::program_alignment_floats(*dev), false), *dev);
  init_model(&ef, nullptr, full, c, 77);
  for (auto& [name, id] : last.params) {
    el.param(id) = ef.param(full.params.at(name));
    if (gl) gl->set_param(id, ef.param(full.params.at(name)));
  }
  ef.run();
  const int rows[2] = {3, 8 + 5};  // one position per sequence
  Tensor pos({2}), lab({2}, 0.0f), ids({16});
  for (int i = 0; i < 2; ++i) pos[i] = static_cast<float>(rows[i]);
  for (int i = 0; i < 16; ++i) ids[i] = static_cast<float>((i * 5 + 1) % c.vocab);
  for (Executor* e : {&el}) { e->set_input(last.ids, ids); e->set_input(last.pos, pos); e->set_input(last.labels, lab); e->run(); }
  double worst = 0, worst_gpu = 0;
  for (int i = 0; i < 2; ++i) for (int v = 0; v < c.vocab; ++v) {
    const double want = ef.value(full.logits)[static_cast<size_t>(rows[i]) * c.vocab + v];
    worst = std::max(worst, std::fabs(el.value(last.logits)[static_cast<size_t>(i) * c.vocab + v] - want));
  }
  if (gl) {
    gl->set_input(last.ids, ids); gl->set_input(last.pos, pos); gl->set_input(last.labels, lab); gl->run();
    Tensor g = gl->read(last.logits);
    for (int i = 0; i < 2; ++i) for (int v = 0; v < c.vocab; ++v)
      worst_gpu = std::max<double>(worst_gpu, std::fabs(g[static_cast<size_t>(i) * c.vocab + v] - ef.value(full.logits)[static_cast<size_t>(rows[i]) * c.vocab + v]));
  }
  check(worst < 1e-5 && worst_gpu < 1e-3, gl ? "last-row logits == same rows of full logits (CPU and GPU)" : "last-row logits == same rows of full logits (CPU)");
}

static void test_fp16_conversion() {
  bool ok = float_to_half(1.0f) == 0x3C00 && float_to_half(-2.0f) == 0xC000 && float_to_half(65504.0f) == 0x7BFF &&
            float_to_half(1e6f) == 0x7C00 && float_to_half(0.0f) == 0 && float_to_half(1e-9f) == 0;
  ok = ok && half_to_float(0x3C00) == 1.0f && half_to_float(0x0001) == std::ldexp(1.0f, -24) && half_to_float(0xC000) == -2.0f;
  ok = ok && float_to_half(1.0f + std::ldexp(1.0f, -11)) == 0x3C00;                                   // tie rounds to even (down)
  ok = ok && float_to_half(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x3C02;                            // tie rounds to even (up)
  float worst = 0;                                                                                     // round trip within half an ulp
  for (int i = 1; i < 20000; ++i) { const float v = 0.0003f * static_cast<float>(i); worst = std::max(worst, std::fabs(half_to_float(float_to_half(v)) - v) / v); }
  check(ok && worst < 5e-4f, "fp16 conversion: exact values, ties-to-even, round trip < 2^-11");
}

int main() {
  test_fp16_conversion();
  test_last_row_logits(nullptr);
  test_op_gradients();
  test_attention_is_causal();
  test_llama_gradients();
  test_lora_training_cpu();
  { nn::LlamaConfig a; a.lora_rank = 2; a.layers = 1; test_decode_matches_full(nullptr, "tiny LoRA (CPU only)", a, 6); }
  { nn::LlamaConfig a; a.lora_rank = 2; a.layers = 1; a.qkv_bias = true; test_decode_matches_full(nullptr, "Qwen2-style q/k/v bias (CPU only)", a, 6); }
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); } catch (const std::exception& e) { std::printf("SKIP GPU tests: %s\n", e.what()); }
  if (dev) {
    std::printf("device: %s\n", dev->name().c_str());
    nn::LlamaConfig a; a.lora_rank = 2; a.layers = 1; a.batch = 2; a.seq = 3;       // R=6: generic GEMM paths
    test_llama_gpu_parity(*dev, "tiny (R=6, odd shapes)", a);
    nn::LlamaConfig b; b.lora_rank = 4; b.layers = 2; b.batch = 2; b.seq = 8;        // R=16: blocked/NT GEMM paths
    test_llama_gpu_parity(*dev, "small (R=16, aligned)", b);
    nn::LlamaConfig qb = b; qb.qkv_bias = true;
    test_llama_gpu_parity(*dev, "Qwen2-style q/k/v bias", qb);
    { nn::LlamaConfig a2; a2.lora_rank = 2; a2.layers = 1; a2.qkv_bias = true; test_decode_matches_full(dev.get(), "Qwen2-style q/k/v bias", a2, 6); }
    nn::LlamaConfig f = b; f.lora_rank = 0;
    test_llama_gpu_parity(*dev, "full finetune (R=16)", f);
    nn::LlamaConfig d128; d128.vocab = 64; d128.hidden = 256; d128.heads = 2; d128.kv_heads = 1; d128.inter = 64;
    d128.layers = 1; d128.batch = 2; d128.seq = 96; d128.lora_rank = 4;                 // head_dim 128, T > 64 (several lane chunks)
    test_llama_gpu_parity(*dev, "attention head_dim=128, T=96", d128);
    nn::LlamaConfig d64 = d128; d64.hidden = 192; d64.heads = 3; d64.seq = 80; d64.batch = 1;  // GQA group of 3, head_dim 64
    test_llama_gpu_parity(*dev, "attention head_dim=64, GQA 3:1, T=80", d64);
    nn::LlamaConfig s8 = d64; s8.lora_rank = 8;                                           // skinny kernel N=8, K=192
    test_llama_gpu_parity(*dev, "skinny LoRA r=8 (K=192)", s8);
    nn::LlamaConfig s16 = d128; s16.lora_rank = 16;                                       // skinny kernel N=16, K=256
    test_llama_gpu_parity(*dev, "skinny LoRA r=16 (K=256)", s16);
    // Graphics-friendly pacing: tiny slice budget forces big GEMMs to be cut into row slices and many pauses;
    // the result must still equal the CPU reference, and slicing must really have added launches.
    nn::LlamaConfig big; big.vocab = 512; big.hidden = 256; big.heads = 4; big.kv_heads = 2; big.inter = 512;
    big.layers = 1; big.batch = 4; big.seq = 128; big.lora_rank = 8;                     // GEMMs of 100+ MFLOP
    size_t l_full = 0, l_paced = 0;
    test_llama_gpu_parity(*dev, "big GEMMs, full speed", big, false, &l_full);
    test_llama_gpu_parity(*dev, "big GEMMs, paced + sliced (share 0.5)", big, true, &l_paced);
    char pm[120]; std::snprintf(pm, sizeof pm, "pacing sliced the big GEMMs (%zu -> %zu kernel launches)", l_full, l_paced);
    check(l_paced > l_full, pm);
    nn::LlamaConfig odd = b; odd.seq = 7; odd.batch = 3;                                  // slice boundaries with odd row counts
    test_llama_gpu_parity(*dev, "tiny shapes, paced", odd, true);
    test_decode_matches_full(&*dev, "tiny LoRA", a, 5);
    nn::LlamaConfig dg = d128; dg.lora_rank = 4;                                        // GQA 2:1, head_dim 128, LoRA, N%4 GEMV shapes
    test_decode_matches_full(&*dev, "head_dim=128 LoRA, 70 steps", dg, 70);
    nn::LlamaConfig dn = b; dn.lora_rank = 0;
    test_decode_matches_full(&*dev, "full weights", dn, 9);
    test_classifier(&*dev);
    test_grad_accumulation(*dev);
    test_last_row_logits(&*dev);
    test_lora_training_gpu(*dev);
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
