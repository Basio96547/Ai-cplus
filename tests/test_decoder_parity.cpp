// Decoder parity: the Llama-family builder (nn/llama.cpp) on the CPU executor against REAL Hugging Face transformers.
// Fixtures (tests/data/decoder_<name>/, made by scripts/make_decoder_fixture.py): tiny random-init models of the real
// transformers classes (Llama / SmolLM2, untied head, Qwen2, Qwen3, llama3 + linear rope scaling, attention / mlp bias,
// bf16 and f16 checkpoints) with HF's logits, greedy continuation and masked loss. The GPU twin is
// tests/test_decoder_parity_gpu.cpp. There are no pretrained weights here: this verifies architecture, tensor names, rope and numerics
// of random models, not how a real pretrained checkpoint behaves.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "engine/model_config.h"
#include "io/safetensors.h"
#include "nn/llama.h"
#include "runtime/executor.h"
#include "tests/decoder_fixture.h"
#include "train/optimizer.h"

using namespace aic;
using namespace aic::test;

static int g_failures = 0;
static void check(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++g_failures; }
static std::string fmt(const char* f, double a = 0, double b = 0, double c = 0) { char buf[256]; std::snprintf(buf, sizeof buf, f, a, b, c); return buf; }

// Logits: float32 on both sides, so the only difference is summation order: 1e-4 absolute is ~100x the largest observed
// error and ~10000x smaller than what any structural mistake (a missing norm, a wrong rope angle) causes (>= 1).
// bf16 / f16 checkpoints are exactly representable in float32; HF is run in float32 on the stored values, as this engine does,
// so they get the same tolerance.
constexpr double kLogitTol = 1e-4;
constexpr double kLossTol = 2e-5;

// ---- a CPU model: graph + executor + checkpoint weights, built the way the engine builds a Runner -------------------------
struct CpuModel {
  nn::LlamaConfig cfg;
  nn::LlamaModel m;
  std::unique_ptr<Executor> ex;
};

enum class Load { Strict, Lenient };

// Lenient: for negative controls, which run a deliberately wrong graph on the same weights (parameters the graph does not
// have are simply not read, parameters the file lacks are left at zero).
static void load_weights(CpuModel& M, const std::string& dir, Load mode) {
  if (mode == Load::Strict) {
    engine::load_llama_weights(M.m, M.cfg, dir, [&](int id, const Tensor& t) { M.ex->param(id) = t; });
    return;
  }
  io::SafetensorsFile st(dir + "/model.safetensors");
  for (const auto& [name, id] : M.m.params) if (st.has(name)) M.ex->param(id) = st.load(name);
}

static CpuModel make_cpu(const std::string& dir, const nn::LlamaConfig& cfg, bool backward, Load mode = Load::Strict) {
  CpuModel M;
  M.cfg = cfg;
  M.m = nn::build_llama(cfg);
  M.ex = std::make_unique<Executor>(compile(M.m.g, M.m.loss, {M.m.logits}, 16, backward));  // logits stay readable (the engine keeps them for classification too)
  load_weights(M, dir, mode);
  return M;
}

static size_t argmax_first(const float* row, int n) {  // engine::sample_token at temperature 0: the first maximum wins
  size_t best = 0;
  for (int v = 1; v < n; ++v) if (row[v] > row[best]) best = static_cast<size_t>(v);
  return best;
}

static std::vector<float> run_logits(const std::string& dir, nn::LlamaConfig cfg, const std::vector<int>& ids, Load mode = Load::Strict) {
  cfg.batch = 1; cfg.seq = static_cast<int>(ids.size()); cfg.last_row_logits = false; cfg.decode_ctx = 0;
  CpuModel M = make_cpu(dir, cfg, false, mode);
  Tensor in({static_cast<int64_t>(ids.size())});
  for (size_t i = 0; i < ids.size(); ++i) in[i] = static_cast<float>(ids[i]);
  M.ex->set_input(M.m.ids, in);
  M.ex->set_input(M.m.labels, Tensor({static_cast<int64_t>(ids.size())}, 0.0f));
  M.ex->run();
  const float* lg = M.ex->value(M.m.logits);
  return std::vector<float>(lg, lg + ids.size() * static_cast<size_t>(cfg.vocab));
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double w = 0;
  for (size_t i = 0; i < a.size(); ++i) w = std::max(w, static_cast<double>(std::fabs(a[i] - b[i])));
  return a.size() == b.size() ? w : 1e30;
}

// ---- what each fixture's config.json must be read as ---------------------------------------------------------------------
struct Expect { const char* name; const char* model_type; bool tie, qkv, o, mlp, qk; int head_dim; float theta; int rope_kind; };
static const Expect kExpect[] = {
    {"smollm2",      "llama", true,  false, false, false, false, 8,  1e5f, RopeScaling::None},
    {"llama_untied", "llama", false, false, false, false, false, 8,  1e4f, RopeScaling::None},
    {"qwen2",        "qwen2", true,  true,  false, false, false, 12, 1e6f, RopeScaling::None},
    {"qwen3",        "qwen3", true,  false, false, false, true,  16, 1e6f, RopeScaling::None},
    {"llama3_rope",  "llama", true,  false, false, false, false, 16, 5e5f, RopeScaling::Llama3},
    {"linear_rope",  "llama", true,  false, false, false, false, 8,  1e4f, RopeScaling::Linear},
    {"llama_bias",   "llama", true,  true,  true,  true,  false, 8,  1e4f, RopeScaling::None},
    {"qwen3_bf16",   "qwen3", true,  false, false, false, true,  16, 1e6f, RopeScaling::None},
    {"qwen2_f16",    "qwen2", true,  true,  false, false, false, 8,  1e6f, RopeScaling::None},
};
static const Expect& expect_of(const std::string& n) { for (const Expect& e : kExpect) if (n == e.name) return e; throw std::runtime_error("no expectation for " + n); }

static void test_config(const DecoderFixture& f) {
  const nn::LlamaConfig c = engine::read_llama_config(f.dir);
  const Expect& e = expect_of(f.name);
  const bool ok = c.model_type == e.model_type && c.tie_embeddings == e.tie && c.qkv_bias == e.qkv && c.o_bias == e.o && c.mlp_bias == e.mlp && c.qk_norm == e.qk &&
                  c.head_dim() == e.head_dim && c.rope_theta == e.theta && c.rope.kind == e.rope_kind && c.vocab == f.vocab && c.layers == 2;
  check(ok, f.name + ": config.json is read as " + e.model_type + (e.tie ? ", tied" : ", untied lm_head") + (e.qk ? ", q/k norm" : "") +
                ", head_dim " + std::to_string(e.head_dim) + ", rope kind " + std::to_string(e.rope_kind));
  if (f.name == "qwen3" || f.name == "qwen3_bf16") check(c.head_dim() != c.hidden / c.heads, f.name + ": explicit head_dim differs from hidden / heads (" + std::to_string(c.head_dim()) + " vs " + std::to_string(c.hidden / c.heads) + ")");
}

static void test_logits(const DecoderFixture& f) {
  const nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  double worst = 0; size_t count = 0;
  for (const auto& s : f.seqs) {
    worst = std::max(worst, max_abs_diff(run_logits(f.dir, cfg, s.ids), s.logits));
    count += s.logits.size();
  }
  check(worst < kLogitTol, f.name + fmt(": logits of %.0f sequences match HF: max abs error %.2e (tolerance 1e-4)", static_cast<double>(f.seqs.size()), worst) + " over " + std::to_string(count) + " values");
  if (f.dtype != "float32") {
    // HF computing natively in bf16 / f16 is a different (noisier) function; ours must sit as close to it as HF's own float32 run does
    double w = 0;
    for (const auto& s : f.seqs) w = std::max(w, max_abs_diff(run_logits(f.dir, cfg, s.ids), s.native));
    char msg[256];
    std::snprintf(msg, sizeof msg, ": vs HF computing natively in %s: max abs diff %.4f (HF float32 vs HF native: %.4f, the dtype's own compute noise)", f.dtype.c_str(), w, f.native_noise);
    check(!f.seqs[0].native.empty() && w <= 1.1 * f.native_noise + 1e-3, f.name + msg);
  }
}

// Tokens one at a time through the KV-cache decode graph, like engine::generate with kv_cache = true. Returns the continuation.
static std::vector<int> greedy_cached(const std::string& dir, nn::LlamaConfig cfg, std::vector<int> ids, int new_tokens, std::vector<std::vector<float>>* rows = nullptr) {
  const int need = static_cast<int>(ids.size()) + new_tokens;
  const int ctx = std::max(32, (need + 15) / 16 * 16);  // engine::generate's context sizing
  cfg.batch = 1; cfg.decode_ctx = ctx; cfg.last_row_logits = false;
  CpuModel M = make_cpu(dir, cfg, false);
  size_t fed = 0; const size_t n0 = ids.size();
  while (static_cast<int>(ids.size() - n0) < new_tokens) {
    while (fed < ids.size()) {
      M.ex->set_input(M.m.ids, Tensor({1}, static_cast<float>(ids[fed])));
      M.ex->set_input(M.m.pos, Tensor({1}, static_cast<float>(fed)));
      M.ex->run();
      ++fed;
    }
    const float* lg = M.ex->value(M.m.logits);
    if (rows) rows->emplace_back(lg, lg + cfg.vocab);
    ids.push_back(static_cast<int>(argmax_first(lg, cfg.vocab)));
  }
  return std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(n0), ids.end());
}

// The whole sequence is recomputed for every token and only the last row's logits are formed (kv_cache = false in engine::generate).
static std::vector<int> greedy_full(const std::string& dir, nn::LlamaConfig cfg, std::vector<int> ids, int new_tokens) {
  const int ctx = std::max(32, (static_cast<int>(ids.size()) + new_tokens + 15) / 16 * 16);
  cfg.batch = 1; cfg.seq = ctx; cfg.last_row_logits = true; cfg.decode_ctx = 0;
  CpuModel M = make_cpu(dir, cfg, false);
  M.ex->set_input(M.m.labels, Tensor({1}, 0.0f));
  const size_t n0 = ids.size();
  for (int k = 0; k < new_tokens; ++k) {
    Tensor in({ctx}, 0.0f);
    for (size_t i = 0; i < ids.size(); ++i) in[i] = static_cast<float>(ids[i]);
    M.ex->set_input(M.m.ids, in);
    M.ex->set_input(M.m.pos, Tensor({1}, static_cast<float>(ids.size() - 1)));
    M.ex->run();
    ids.push_back(static_cast<int>(argmax_first(M.ex->value(M.m.logits), cfg.vocab)));
  }
  return std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(n0), ids.end());
}

static void test_generation(const DecoderFixture& f) {
  const nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  const std::vector<int> a = greedy_cached(f.dir, cfg, f.prompt, 8), b = greedy_full(f.dir, cfg, f.prompt, 8);
  check(a == f.continuation, f.name + ": greedy continuation (KV-cache decode graph, as engine::generate) == HF generate()");
  check(b == f.continuation, f.name + ": greedy continuation (full recompute with last-row logits) == HF generate()");
  // every decode step against HF's full-sequence logits: the cache must reproduce position-wise logits, not just the argmax
  double worst = 0;
  for (const auto& s : f.seqs) {
    nn::LlamaConfig c = cfg; c.batch = 1; c.decode_ctx = 32;
    CpuModel M = make_cpu(f.dir, c, false);
    for (size_t t = 0; t < s.ids.size(); ++t) {
      M.ex->set_input(M.m.ids, Tensor({1}, static_cast<float>(s.ids[t])));
      M.ex->set_input(M.m.pos, Tensor({1}, static_cast<float>(t)));
      M.ex->run();
      const float* lg = M.ex->value(M.m.logits);
      for (int v = 0; v < cfg.vocab; ++v) worst = std::max(worst, static_cast<double>(std::fabs(lg[v] - s.logits[t * static_cast<size_t>(cfg.vocab) + static_cast<size_t>(v)])));
    }
  }
  check(worst < kLogitTol, f.name + fmt(": KV-cache decode logits at every position match HF: max abs error %.2e", worst));
}

static void test_loss(const DecoderFixture& f) {
  nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  cfg.batch = static_cast<int>(f.loss_ids.size()); cfg.seq = static_cast<int>(f.loss_ids[0].size());
  CpuModel M = make_cpu(f.dir, cfg, false);
  M.ex->set_input(M.m.ids, flat_ids(f.loss_ids));
  const Tensor lab = engine_labels(f.loss_labels);
  M.ex->set_input(M.m.labels, lab);
  M.ex->run();
  size_t valid = 0; for (size_t i = 0; i < lab.numel(); ++i) valid += lab[i] >= 0;
  const double err = std::fabs(M.ex->loss() - f.loss);
  check(err < kLossTol && valid < lab.numel(), f.name + fmt(": masked cross-entropy (-100 labels) equals HF's loss: %.6f vs %.6f", M.ex->loss(), f.loss) + " (" + std::to_string(valid) + " of " + std::to_string(lab.numel()) + " positions count)");
  // with every label masked the SFT loss ignores the whole batch instead of dividing by zero
  M.ex->set_input(M.m.labels, Tensor(lab.shape(), -1.0f));
  M.ex->run();
  check(M.ex->loss() == 0.0f, f.name + ": a fully masked batch has loss 0 (no NaN)");
}

static void test_rope_table(const DecoderFixture& f) {
  if (f.inv_freq.empty()) return;
  const nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  double worst = 0; int changed = 0;
  for (int i = 0; i < f.rope_head_dim / 2; ++i) {
    const float mine = rope_inv_freq(i, f.rope_head_dim, cfg.rope_theta, cfg.rope), plain = rope_inv_freq(i, f.rope_head_dim, cfg.rope_theta, RopeScaling{});
    worst = std::max(worst, std::fabs(static_cast<double>(mine) / f.inv_freq[static_cast<size_t>(i)] - 1.0));
    changed += std::fabs(mine - plain) > 1e-3 * plain;
  }
  check(worst < 2e-6 && changed == f.rope_head_dim / 2, f.name + fmt(": rope inverse frequencies equal the real rotary embedding's table (max rel diff %.1e)", worst) + ", all " + std::to_string(changed) + " pairs differ from plain RoPE");
}

// A model that leaves out the feature the fixture exists for must be far off: proves the fixture weights are discriminative
// (HF's own number is f.discrimination), so the tight tolerance above really verifies that detail.
static void test_negative_controls(const DecoderFixture& f) {
  const nn::LlamaConfig good = engine::read_llama_config(f.dir);
  const auto& s = f.seqs[1];
  struct Ctl { const char* what; std::function<void(nn::LlamaConfig&)> mutate; };
  std::vector<Ctl> ctl;
  if (good.qk_norm) ctl.push_back({"no q_norm / k_norm", [](nn::LlamaConfig& c) { c.qk_norm = false; }});
  if (!good.tie_embeddings) ctl.push_back({"tied head instead of lm_head", [](nn::LlamaConfig& c) { c.tie_embeddings = true; }});
  if (good.qkv_bias) ctl.push_back({"no q/k/v bias", [](nn::LlamaConfig& c) { c.qkv_bias = false; }});
  if (good.o_bias) ctl.push_back({"no o_proj bias", [](nn::LlamaConfig& c) { c.o_bias = false; }});
  if (good.mlp_bias) ctl.push_back({"no mlp bias", [](nn::LlamaConfig& c) { c.mlp_bias = false; }});
  if (good.rope.kind != RopeScaling::None) ctl.push_back({"plain rope instead of the scaled one", [](nn::LlamaConfig& c) { c.rope = RopeScaling{}; }});
  if (good.rope.kind == RopeScaling::None) ctl.push_back({"rope_theta 10000 instead of the configured one", [](nn::LlamaConfig& c) { c.rope_theta = c.rope_theta == 10000.0f ? 100.0f : 10000.0f; }});
  for (const Ctl& k : ctl) {
    nn::LlamaConfig c = good; k.mutate(c);
    const double err = max_abs_diff(run_logits(f.dir, c, s.ids, Load::Lenient), s.logits);
    check(err > 0.05 && err > 500 * kLogitTol, f.name + ": negative control '" + k.what + fmt("' is off by %.2f (HF's own ablation: %.2f)", err, f.discrimination));
  }
  if (good.head_dim() != good.hidden / good.heads) {
    nn::LlamaConfig c = good; c.head_dim_override = 0;
    bool threw = false; try { make_cpu(f.dir, c, false); } catch (const std::exception&) { threw = true; }
    check(threw, f.name + ": negative control 'head_dim derived as hidden / heads' cannot even load the checkpoint (shape mismatch)");
  }
}

// Biases / q_norm in the checkpoint that the config does not announce are refused, never ignored.
static void test_loader_refusals(const DecoderFixture& f) {
  const nn::LlamaConfig good = engine::read_llama_config(f.dir);
  auto refuses = [&](const std::function<void(nn::LlamaConfig&)>& mutate) {
    nn::LlamaConfig c = good; mutate(c); c.batch = 1; c.seq = 4;
    nn::LlamaModel m = nn::build_llama(c);
    bool threw = false;
    try { engine::load_llama_weights(m, c, f.dir, [](int, const Tensor&) {}); } catch (const std::exception& e) { threw = std::string(e.what()).find("refusing") != std::string::npos; }
    return threw;
  };
  if (good.qkv_bias) check(refuses([](nn::LlamaConfig& c) { c.qkv_bias = false; }), f.name + ": a checkpoint with q/k/v biases under a config without them is refused");
  if (good.o_bias) check(refuses([](nn::LlamaConfig& c) { c.o_bias = false; }), f.name + ": a checkpoint with an o_proj bias under a config without it is refused");
  if (good.mlp_bias) check(refuses([](nn::LlamaConfig& c) { c.mlp_bias = false; }), f.name + ": a checkpoint with mlp biases under a config without them is refused");
  if (good.qk_norm) check(refuses([](nn::LlamaConfig& c) { c.qk_norm = false; }), f.name + ": a checkpoint with q_norm / k_norm under a config without them is refused");
}

// ---- training on the new variants --------------------------------------------------------------------------------------
static void init_lora(CpuModel& M, uint64_t seed) {  // A random, B zero: the adapter starts as an exact no-op
  for (int id : M.m.lora_params) {
    const Node& n = M.m.g.node(id);
    M.ex->param(id) = n.name.find("lora_B") != std::string::npos ? Tensor(n.shape, 0.0f) : Tensor::randn(n.shape, ++seed * 7919, 1.0f / std::sqrt(3.0f * static_cast<float>(n.shape[0])));
  }
}

static void test_lora_training(const DecoderFixture& f) {
  nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  cfg.batch = static_cast<int>(f.loss_ids.size()); cfg.seq = static_cast<int>(f.loss_ids[0].size());
  cfg.lora_rank = 4; cfg.lora_alpha = 8;
  CpuModel M = make_cpu(f.dir, cfg, true);
  init_lora(M, 5);
  M.ex->set_input(M.m.ids, flat_ids(f.loss_ids));
  M.ex->set_input(M.m.labels, engine_labels(f.loss_labels));
  std::vector<Tensor> base_before;
  for (const auto& [nm, id] : M.m.params) if (nm.find("lora") == std::string::npos) base_before.push_back(M.ex->param(id));
  auto opt = make_adamw(M.ex->program(), {0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = train_step(*M.ex, *opt);
  float last = first;
  for (int i = 0; i < 80; ++i) last = train_step(*M.ex, *opt);
  size_t k = 0; bool same = true;
  for (const auto& [nm, id] : M.m.params) if (nm.find("lora") == std::string::npos) { const Tensor& b = base_before[k++]; for (size_t i = 0; i < b.numel(); ++i) same = same && b[i] == M.ex->param(id)[i]; }
  check(std::fabs(first - f.loss) < 1e-4 && M.ex->program().param_grads.size() == M.m.lora_params.size(),
        f.name + fmt(": LoRA step 0 sees HF's loss (%.5f vs %.5f) and only the adapters get gradients", first, f.loss));
  check(last < 0.4f * first && same, f.name + fmt(": LoRA training (masked SFT labels) loss %.3f -> %.4f, base weights bit-identical", first, last));
}

static void test_head_only_training(const DecoderFixture& f) {
  nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  const int B = 4, S = static_cast<int>(f.loss_ids[0].size()), C = 3;
  cfg.batch = B; cfg.seq = S; cfg.num_classes = C; cfg.head_only = true; cfg.lora_rank = 0;
  CpuModel M = make_cpu(f.dir, cfg, true);
  M.ex->param(M.m.score) = Tensor::randn({C, cfg.hidden}, 7, 0.02f);
  std::vector<std::vector<int>> rows = f.loss_ids;
  rows.push_back(std::vector<int>(rows[0].rbegin(), rows[0].rend()));
  Tensor pool({B, B * S}, 0.0f), lab({B});
  const int cls[4] = {0, 1, 2, 1};
  for (int b = 0; b < B; ++b) { pool[static_cast<size_t>(b * B * S + b * S + (3 + b))] = 1.0f; lab[static_cast<size_t>(b)] = static_cast<float>(cls[b]); }  // last-token pooling at different lengths
  M.ex->set_input(M.m.ids, flat_ids(rows)); M.ex->set_input(M.m.labels, lab); M.ex->set_input(M.m.pool, pool);
  auto opt = make_adamw(M.ex->program(), {0.05f, 0.9f, 0.999f, 1e-8f, 0.0f});
  const float first = train_step(*M.ex, *opt);
  float last = first;
  for (int i = 0; i < 150; ++i) last = train_step(*M.ex, *opt);
  M.ex->run();
  const float* lg = M.ex->value(M.m.logits);
  int correct = 0;
  for (int b = 0; b < B; ++b) correct += static_cast<int>(argmax_first(lg + b * C, C)) == cls[b];
  check(M.ex->program().param_grads.size() == 1 && last < 0.3f * first && correct == B,
        f.name + fmt(": head-only (frozen base, only score.weight trains) loss %.3f -> %.4f", first, last) + ", " + std::to_string(correct) + "/4 correct");
}

// Numerical gradient of the loss w.r.t. a sample of one parameter vs the autodiff gradient (full fine-tuning graph).
static void gradcheck_param(const DecoderFixture& f, const std::string& param, size_t stride, const char* why) {
  nn::LlamaConfig cfg = engine::read_llama_config(f.dir);
  cfg.batch = static_cast<int>(f.loss_ids.size()); cfg.seq = static_cast<int>(f.loss_ids[0].size()); cfg.lora_rank = 0;
  CpuModel M = make_cpu(f.dir, cfg, true);
  M.ex->set_input(M.m.ids, flat_ids(f.loss_ids));
  M.ex->set_input(M.m.labels, engine_labels(f.loss_labels));
  M.ex->run();
  const int pn = M.m.params.at(param);
  int gn = -1;
  for (const auto& [p, g] : M.ex->program().param_grads) if (p == pn) gn = g;
  if (gn < 0) { check(false, f.name + ": " + param + " has no gradient"); return; }
  const Tensor w = M.ex->param(pn);
  std::vector<float> analytic(M.ex->value(gn), M.ex->value(gn) + w.numel());
  double worst = 0, biggest = 0; size_t n = 0;
  const double eps = 2e-3;
  std::vector<double> numeric;
  for (size_t i = 0; i < w.numel(); i += stride, ++n) {
    Tensor p = w;
    p[i] = w[i] + static_cast<float>(eps); M.ex->param(pn) = p; M.ex->run(); const double lp = M.ex->loss();
    p[i] = w[i] - static_cast<float>(eps); M.ex->param(pn) = p; M.ex->run(); const double lm = M.ex->loss();
    numeric.push_back((lp - lm) / (2 * eps));
    biggest = std::max(biggest, std::fabs(numeric.back()));
  }
  M.ex->param(pn) = w;
  // error measured against the largest sampled gradient (float32 losses carry ~1e-4 of finite-difference noise)
  size_t k = 0;
  for (size_t i = 0; i < w.numel(); i += stride, ++k) worst = std::max(worst, std::fabs(numeric[k] - analytic[i]) / std::max(biggest, 1e-3));
  check(worst < 2e-2 && biggest > 0.04, f.name + ": gradient of " + param + " (" + why + ") vs finite differences" + fmt(": max error %.1e of the largest sampled gradient", worst) + fmt(" (%.2f)", biggest) + " over " + std::to_string(n) + " entries");
}

// ---- config.json edge cases (no files needed) ---------------------------------------------------------------------------
static bool throws_with(const std::function<void()>& fn, const std::string& needle) {
  try { fn(); } catch (const std::exception& e) { return std::string(e.what()).find(needle) != std::string::npos; }
  return false;
}
static nn::LlamaConfig from_text(const std::string& body, const std::string& dir = "") {
  return engine::llama_config_from_json(io::parse_json("{\"vocab_size\":96,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":64" + (body.empty() ? "" : "," + body) + "}"), dir);
}

static void test_config_edge_cases(const std::string& untied_dir, const std::string& tied_dir) {
  std::printf("config.json edge cases\n");
  const nn::LlamaConfig q = from_text("\"model_type\":\"qwen3\"");
  check(q.qk_norm && q.head_dim() == 128 && q.head_dim_override == 128 && !q.qkv_bias, "qwen3 without head_dim: 128 like transformers' Qwen3Config default, q/k norm on, no bias");
  check(throws_with([] { from_text("\"model_type\":\"gemma3_text\""); }, "model_type gemma3_text is not supported yet"), "gemma3_text stays refused with its clear message");
  check(throws_with([] { from_text("\"model_type\":\"gemma3\""); }, "model_type gemma3 is not supported yet"), "gemma3 stays refused with its clear message");
  check(throws_with([] { from_text("\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4}"); }, "yarn"), "rope_scaling yarn is refused naming the type");
  check(throws_with([] { from_text("\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8,\"low_freq_factor\":4,\"high_freq_factor\":1,\"original_max_position_embeddings\":8}"); }, "llama3 needs"), "llama3 with high_freq_factor <= low_freq_factor is refused");
  check(throws_with([] { from_text("\"hidden_act\":\"gelu\""); }, "hidden_act"), "an activation other than silu is refused");
  check(throws_with([] { from_text("\"use_sliding_window\":true"); }, "sliding"), "sliding-window attention is refused");
  check(throws_with([] { from_text("\"layer_types\":[\"full_attention\",\"sliding_attention\"]"); }, "sliding"), "layer_types with sliding attention are refused");
  check(throws_with([] { from_text("\"head_dim\":7"); }, "even"), "an odd head_dim is refused (rotate-half needs pairs)");
  check(throws_with([] { from_text("\"head_dim\":256"); }, "128"), "head_dim above the GPU attention limit is refused");
  check(throws_with([] { engine::llama_config_from_json(io::parse_json("{\"model_type\":\"llama\"}"), ""); }, "missing Llama fields"), "a config without sizes is refused");
  const nn::LlamaConfig hub = from_text("\"rope_theta\":500000.0,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8,\"low_freq_factor\":1,\"high_freq_factor\":4,\"original_max_position_embeddings\":8192}");
  const nn::LlamaConfig tf5 = from_text("\"rope_parameters\":{\"rope_type\":\"llama3\",\"rope_theta\":500000.0,\"factor\":8,\"low_freq_factor\":1,\"high_freq_factor\":4,\"original_max_position_embeddings\":8192}");
  check(hub.rope == tf5.rope && hub.rope.kind == RopeScaling::Llama3 && hub.rope_theta == 500000.0f && tf5.rope_theta == 500000.0f, "rope_scaling + rope_theta and the transformers-5 rope_parameters layout mean the same");
  const nn::LlamaConfig legacy = from_text("\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}");
  check(legacy.rope.kind == RopeScaling::Linear && legacy.rope.factor == 2.0f && legacy.rope_theta == 10000.0f, "legacy rope_scaling {type: linear} is understood");
  const nn::LlamaConfig nul = from_text("\"rope_scaling\":null,\"rope_theta\":1000000.0,\"head_dim\":null");
  check(nul.rope.kind == RopeScaling::None && nul.rope_theta == 1e6f && nul.head_dim() == 8, "null rope_scaling / head_dim fall back to plain rope and hidden / heads");
  const nn::LlamaConfig bias = from_text("\"model_type\":\"llama\",\"attention_bias\":true,\"mlp_bias\":true");
  const nn::LlamaConfig qw2 = from_text("\"model_type\":\"qwen2\"");
  check(bias.qkv_bias && bias.o_bias && bias.mlp_bias && qw2.qkv_bias && !qw2.o_bias && !qw2.mlp_bias, "attention_bias biases q/k/v/o, qwen2 biases q/k/v only, mlp_bias biases the MLP");
  check(from_text("\"tie_word_embeddings\":true").tie_embeddings && !from_text("\"tie_word_embeddings\":false").tie_embeddings && from_text("").tie_embeddings, "tie_word_embeddings true / false / absent (no checkpoint: tied)");
  check(!from_text("", untied_dir).tie_embeddings && from_text("", tied_dir).tie_embeddings, "tie_word_embeddings absent: a stored lm_head.weight decides");
  check(std::fabs(from_text("").rms_eps - 1e-6f) < 1e-12f, "rms_norm_eps defaults to 1e-6 like transformers");
}

int main() {
  const std::vector<std::string> names = decoder_fixture_names();
  std::vector<DecoderFixture> fx;
  for (const auto& n : names) fx.push_back(load_decoder_fixture(n));
  for (const DecoderFixture& f : fx) {
    std::printf("== decoder_%s (%s, vocab %d, %zu sequences, HF min greedy margin %.2f)\n", f.name.c_str(), f.dtype.c_str(), f.vocab, f.seqs.size(), f.min_margin);
    test_config(f);
    test_logits(f);
    test_generation(f);
    test_loss(f);
    test_rope_table(f);
    test_negative_controls(f);
    test_loader_refusals(f);
    test_lora_training(f);
    test_head_only_training(f);
  }
  std::printf("== gradients of the new pieces (full fine-tuning graph)\n");
  const auto& by = [&](const char* n) -> const DecoderFixture& { for (const auto& f : fx) if (f.name == n) return f; throw std::runtime_error("no fixture"); };
  gradcheck_param(by("qwen3"), "model.layers.0.self_attn.q_norm.weight", 1, "per-head RMSNorm before rope");
  gradcheck_param(by("qwen3"), "model.layers.1.self_attn.k_norm.weight", 1, "per-head RMSNorm before rope");
  gradcheck_param(by("qwen3"), "model.layers.0.self_attn.q_proj.weight", 97, "explicit head_dim, through q_norm and rope");
  gradcheck_param(by("qwen3"), "model.layers.1.self_attn.o_proj.weight", 61, "explicit head_dim: o_proj reads heads * head_dim");
  gradcheck_param(by("llama_untied"), "lm_head.weight", 97, "separate output head");
  gradcheck_param(by("llama3_rope"), "model.layers.0.self_attn.q_proj.weight", 211, "through llama3-scaled rope (inverse rotation in backward)");
  gradcheck_param(by("llama3_rope"), "model.layers.1.self_attn.k_proj.weight", 101, "through llama3-scaled rope");
  gradcheck_param(by("linear_rope"), "model.layers.0.self_attn.q_proj.weight", 61, "through linearly scaled rope");
  gradcheck_param(by("llama_bias"), "model.layers.0.self_attn.o_proj.bias", 1, "o_proj bias");
  gradcheck_param(by("llama_bias"), "model.layers.1.mlp.down_proj.bias", 1, "mlp bias");
  test_config_edge_cases(by("llama_untied").dir, by("smollm2").dir);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
