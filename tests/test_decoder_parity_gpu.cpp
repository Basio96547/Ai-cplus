// aic:gpu
// GPU twin of tests/test_decoder_parity.cpp: the same real-transformers fixtures (tests/data/decoder_<name>/) through the
// OpenCL executor and through the engine's own entry points (read config -> make_runner -> load_base -> generate loop,
// engine::train, engine::generate). Needs an OpenCL device (any runtime, incl. PoCL).
// No pretrained weights are involved: this checks architecture, tensor names and numerics of random models.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "engine/engine.h"
#include "engine/model_config.h"
#include "io/safetensors.h"
#include "tests/decoder_fixture.h"

using namespace aic;
using namespace aic::test;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_failures = 0;
static void check(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); if (!ok) ++g_failures; }
static std::string fmt(const char* f, double a = 0, double b = 0, double c = 0) { char buf[256]; std::snprintf(buf, sizeof buf, f, a, b, c); return buf; }

// GPU vs HF: the GPU keeps frozen linear weights as fp16 (half the memory traffic) whenever a matmul takes the fast path, so
// float32 checkpoints are rounded to 11 bits of mantissa (relative 2^-11 = 4.9e-4 per weight; weights here are N(0, 0.1..0.3)).
// That perturbs logits by ~1e-2 on these models; any structural mistake moves them by >= 1 (the fixtures' "discrimination"),
// so 0.05 is far from both. For f16 / bf16 checkpoints the stored values are exactly representable in fp16, so only
// accumulation order remains and the tolerance is 2e-3.
static double hf_tolerance(const DecoderFixture& f) { return f.dtype == "float32" ? 0.05 : 2e-3; }
// GPU vs the CPU executor given the very same (fp16-rounded) weights: float32 accumulation order and OpenCL's exp / pow / cos only.
constexpr double kSameWeightsTol = 2e-3;
constexpr double kLossTol = 0.01;  // mean over 14 targets of a log-softmax whose logits move by <= 0.05

static double max_abs_diff(const float* a, const float* b, size_t n) {
  double w = 0;
  for (size_t i = 0; i < n; ++i) w = std::max(w, static_cast<double>(std::fabs(a[i] - b[i])));
  return w;
}

static Tensor ids_tensor(const std::vector<int>& ids, size_t pad_to = 0) {
  Tensor t({static_cast<int64_t>(std::max(ids.size(), pad_to))}, 0.0f);
  for (size_t i = 0; i < ids.size(); ++i) t[i] = static_cast<float>(ids[i]);
  return t;
}

// ---- engine path: config -> Runner (GPU executor + checkpoint weights) -> logits / greedy / loss --------------------------------
static void test_runner_logits(Session& ses, const DecoderFixture& f) {
  const nn::LlamaConfig base = read_llama_config(f.dir);
  double worst = 0;
  for (const auto& s : f.seqs) {
    nn::LlamaConfig cfg = base; cfg.batch = 1; cfg.seq = static_cast<int>(s.ids.size());
    Runner r = make_runner(ses, f.dir, cfg, false);
    r.gpu->set_input(r.model.ids, ids_tensor(s.ids));
    r.gpu->set_input(r.model.labels, Tensor({cfg.seq}, 0.0f));
    r.gpu->run();
    const Tensor lg = r.gpu->read(r.model.logits);
    worst = std::max(worst, max_abs_diff(lg.data(), s.logits.data(), s.logits.size()));
  }
  check(worst < hf_tolerance(f), f.name + fmt(": GPU logits (make_runner, as the engine loads a model) match HF: max abs error %.2e", worst) + fmt(" (tolerance %.0e)", hf_tolerance(f)));
}

// CPU executor and GPU executor on identical weights (rounded to fp16 so the GPU's fp16 storage is lossless): checks the kernels
// (q_norm/k_norm via reshape + rmsnorm, scaled rope, biases, head_dim != hidden/heads, untied head) without the fp16 noise.
static void test_same_weights(cl::Device& dev, const DecoderFixture& f) {
  const nn::LlamaConfig base = read_llama_config(f.dir);
  double worst = 0;
  for (const auto& s : f.seqs) {
    nn::LlamaConfig cfg = base; cfg.batch = 1; cfg.seq = static_cast<int>(s.ids.size());
    nn::LlamaModel m = nn::build_llama(cfg);
    Executor cpu(compile(m.g, m.loss, {m.logits}, 16, false));
    AdrenoExecutor gpu(compile(m.g, m.loss, {m.logits}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
    load_llama_weights(m, cfg, f.dir, [&](int id, const Tensor& t) {
      Tensor r = t;
      for (size_t i = 0; i < r.numel(); ++i) r[i] = half_to_float(float_to_half(r[i]));
      cpu.param(id) = r; gpu.set_param(id, r);
    });
    const Tensor in = ids_tensor(s.ids), lab({cfg.seq}, 0.0f);
    cpu.set_input(m.ids, in); cpu.set_input(m.labels, lab); gpu.set_input(m.ids, in); gpu.set_input(m.labels, lab);
    cpu.run(); gpu.run();
    const Tensor lg = gpu.read(m.logits);
    worst = std::max(worst, max_abs_diff(lg.data(), cpu.value(m.logits), lg.numel()));
  }
  check(worst < kSameWeightsTol, f.name + fmt(": GPU == CPU executor on identical weights: max abs error %.2e", worst) + fmt(" (tolerance %.0e)", kSameWeightsTol));
}

// The loops of engine::generate (without the tokenizer): KV-cache decode, and full recompute with last-row logits.
static std::vector<int> greedy(Session& ses, const DecoderFixture& f, bool cached, std::vector<std::vector<float>>* rows = nullptr) {
  nn::LlamaConfig cfg = read_llama_config(f.dir);
  std::vector<int> ids = f.prompt;
  const int new_tokens = static_cast<int>(f.continuation.size());
  const int ctx = std::max(32, (static_cast<int>(ids.size()) + new_tokens + 15) / 16 * 16);
  cfg.batch = 1;
  if (cached) cfg.decode_ctx = ctx; else { cfg.seq = ctx; cfg.last_row_logits = true; }
  Runner r = make_runner(ses, f.dir, cfg, false);
  const size_t n0 = ids.size();
  if (cached) {
    size_t fed = 0;
    while (static_cast<int>(ids.size() - n0) < new_tokens) {
      while (fed < ids.size()) {
        r.gpu->set_input(r.model.ids, Tensor({1}, static_cast<float>(ids[fed])));
        r.gpu->set_input(r.model.pos, Tensor({1}, static_cast<float>(fed)));
        r.gpu->run();
        ++fed;
      }
      const Tensor row = r.gpu->read_rows(r.model.logits, 0, 1);
      if (rows) rows->emplace_back(row.data(), row.data() + row.numel());
      ids.push_back(static_cast<int>(sample_token(row, 0.0f)));
    }
  } else {
    r.gpu->set_input(r.model.labels, Tensor({1}, 0.0f));
    while (static_cast<int>(ids.size() - n0) < new_tokens) {
      r.gpu->set_input(r.model.ids, ids_tensor(ids, static_cast<size_t>(cfg.seq)));
      r.gpu->set_input(r.model.pos, Tensor({1}, static_cast<float>(ids.size() - 1)));
      r.gpu->run();
      const Tensor row = r.gpu->read_rows(r.model.logits, 0, 1);
      if (rows) rows->emplace_back(row.data(), row.data() + row.numel());
      ids.push_back(static_cast<int>(sample_token(row, 0.0f)));
    }
  }
  return std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(n0), ids.end());
}

static void test_generation(Session& ses, const DecoderFixture& f) {
  check(greedy(ses, f, true) == f.continuation, f.name + ": GPU greedy continuation (KV-cache decode, engine::sample_token) == HF generate()");
  check(greedy(ses, f, false) == f.continuation, f.name + ": GPU greedy continuation (full recompute, last-row logits) == HF generate()");
  // per-token decode logits against HF's full-sequence logits at the same positions
  nn::LlamaConfig cfg = read_llama_config(f.dir);
  cfg.batch = 1; cfg.decode_ctx = 32;
  Runner r = make_runner(ses, f.dir, cfg, false);
  const auto& s = f.seqs[1];
  double worst = 0;
  for (size_t t = 0; t < s.ids.size(); ++t) {
    r.gpu->set_input(r.model.ids, Tensor({1}, static_cast<float>(s.ids[t])));
    r.gpu->set_input(r.model.pos, Tensor({1}, static_cast<float>(t)));
    r.gpu->run();
    const Tensor row = r.gpu->read_rows(r.model.logits, 0, 1);
    worst = std::max(worst, max_abs_diff(row.data(), s.logits.data() + t * static_cast<size_t>(cfg.vocab), row.numel()));
  }
  check(worst < hf_tolerance(f), f.name + fmt(": GPU KV-cache decode logits at every position match HF: max abs error %.2e", worst));
}

static void test_loss(Session& ses, const DecoderFixture& f) {
  nn::LlamaConfig cfg = read_llama_config(f.dir);
  cfg.batch = static_cast<int>(f.loss_ids.size()); cfg.seq = static_cast<int>(f.loss_ids[0].size());
  Runner r = make_runner(ses, f.dir, cfg, false);
  r.gpu->set_input(r.model.ids, flat_ids(f.loss_ids));
  const Tensor lab = engine_labels(f.loss_labels);
  r.gpu->set_input(r.model.labels, lab);
  r.gpu->run();
  const double err = std::fabs(r.gpu->loss() - f.loss);
  check(err < kLossTol, f.name + fmt(": GPU masked cross-entropy (-100 labels) equals HF's loss: %.5f vs %.5f", r.gpu->loss(), f.loss));
  r.gpu->set_input(r.model.labels, Tensor(lab.shape(), -1.0f));
  r.gpu->run();
  check(r.gpu->loss() == 0.0f, f.name + ": GPU: a fully masked batch has loss 0 (no NaN)");
}

// ---- training on the GPU with the fixtures' weights --------------------------------------------------------------------------
static void test_gpu_training(Session& ses, const DecoderFixture& f) {
  nn::LlamaConfig cfg = read_llama_config(f.dir);
  cfg.batch = static_cast<int>(f.loss_ids.size()); cfg.seq = static_cast<int>(f.loss_ids[0].size()); cfg.lora_rank = 4; cfg.lora_alpha = 8;
  Runner r = make_runner(ses, f.dir, cfg, true);
  init_lora(r);
  r.gpu->use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 0.0f});
  r.gpu->set_input(r.model.ids, flat_ids(f.loss_ids));
  r.gpu->set_input(r.model.labels, engine_labels(f.loss_labels));
  const float first = r.gpu->train_step();
  float last = first;
  for (int i = 0; i < 60; ++i) last = r.gpu->train_step();
  check(std::fabs(first - f.loss) < kLossTol && last < 0.4f * first, f.name + fmt(": GPU LoRA training (masked SFT labels): step-0 loss %.4f (HF %.4f)", first, f.loss) + fmt(" -> %.4f", last));

  // head-only: a frozen base with a trainable classification head (the engine's freeze_base mode, here trained in-graph)
  nn::LlamaConfig hc = read_llama_config(f.dir);
  const int B = 4, S = static_cast<int>(f.loss_ids[0].size()), C = 3;
  hc.batch = B; hc.seq = S; hc.num_classes = C; hc.head_only = true; hc.lora_rank = 0;
  Runner h = make_runner(ses, f.dir, hc, true);
  h.gpu->set_param(h.model.score, Tensor::randn({C, hc.hidden}, 7, 0.02f));
  h.gpu->use_adamw({0.05f, 0.9f, 0.999f, 1e-8f, 0.0f});
  std::vector<std::vector<int>> rows = f.loss_ids;
  rows.push_back(std::vector<int>(rows[0].rbegin(), rows[0].rend()));
  Tensor pool({B, B * S}, 0.0f), lab({B});
  const int cls[4] = {0, 1, 2, 1};
  for (int b = 0; b < B; ++b) { pool[static_cast<size_t>(b * B * S + b * S + (3 + b))] = 1.0f; lab[static_cast<size_t>(b)] = static_cast<float>(cls[b]); }
  h.gpu->set_input(h.model.ids, flat_ids(rows)); h.gpu->set_input(h.model.labels, lab); h.gpu->set_input(h.model.pool, pool);
  const float f0 = h.gpu->train_step();
  float f1 = f0;
  for (int i = 0; i < 150; ++i) f1 = h.gpu->train_step();
  h.gpu->run();
  const Tensor lg = h.gpu->read(h.model.logits);
  int correct = 0;
  for (int b = 0; b < B; ++b) { int best = 0; for (int k = 1; k < C; ++k) if (lg[static_cast<size_t>(b * C + k)] > lg[static_cast<size_t>(b * C + best)]) best = k; correct += best == cls[b]; }
  check(h.gpu->program().param_grads.size() == 1 && f1 < 0.3f * f0 && correct == B, f.name + fmt(": GPU head-only training (only score.weight trains): loss %.3f -> %.4f", f0, f1) + ", " + std::to_string(correct) + "/4 correct");
}

// ---- the whole engine (tokenizer, train(), generate()) on new variants, with small byte-level models made here -----------------
// Same recipe as engine::make_tiny_model (random weights, byte-level vocabulary); `config` is the model's config.json body.
static void write_tiny(const std::string& dir, const std::string& config_json, bool qwen_tokenizer) {
  fs::create_directories(dir);
  std::ofstream(dir + "/config.json") << config_json;
  std::ofstream(dir + "/vocab.json") << io::Tokenizer::byte_level_vocab_json();
  std::ofstream(dir + "/merges.txt") << "#version: 0.2\n";
  if (qwen_tokenizer)
    std::ofstream(dir + "/tokenizer.json") << "{\"added_tokens\":[{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}],\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":"
        "[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\"}]}}";
  const nn::LlamaConfig c = read_llama_config(dir);  // the same reader the engine uses decides which tensors exist
  nn::LlamaModel m = nn::build_llama(c);
  std::vector<std::pair<std::string, Tensor>> ts;
  uint64_t seed = 1;
  for (auto& [name, id] : m.params) {
    Tensor t = Tensor::randn(m.g.node(id).shape, seed++ * 104729, 0.08f);
    if (name.find("norm") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f;
    ts.emplace_back(name, std::move(t));
  }
  io::write_safetensors(dir + "/model.safetensors", ts);
}

static void test_engine_variant(Session& ses, const std::string& root, const std::string& label, const std::string& config_json, bool qwen) {
  std::printf("== engine on a small %s model (byte-level tokenizer, random weights)\n", label.c_str());
  const std::string dir = root + "/" + label;
  write_tiny(dir, config_json, qwen);
  { std::ofstream t(root + "/text.txt"); for (int i = 0; i < 80; ++i) t << "the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.\n"; }
  { std::ofstream t(root + "/cls.tsv"); for (int i = 0; i < 40; ++i) { t << "ham\thello friend how are you today\n"; t << "spam\tbuy cheap pills now win money\n"; } }
  { std::ofstream t(root + "/sft.tsv"); for (int i = 0; i < 60; ++i) t << "what is two plus two?\tfour\n" << "say hello\thello there\n"; }
  Control ctl;
  TrainSpec lm; lm.model_dir = dir; lm.text_file = root + "/text.txt"; lm.out_dir = root + "/ad_lm_" + label; lm.steps = 40; lm.seq = 32; lm.batch = 2; lm.lr = 5e-3; lm.thermal = "off";
  const TrainResult a = train(ses, lm, nullptr, ctl);
  check(!a.cancelled && a.loss_after < a.loss_before, label + fmt(": train() LoRA on text: loss %.3f -> %.3f", a.loss_before, a.loss_after));
  TrainSpec sft; sft.model_dir = dir; sft.sft_file = root + "/sft.tsv"; sft.out_dir = root + "/ad_sft_" + label; sft.steps = 120; sft.seq = 48; sft.batch = 4; sft.lr = 1e-2; sft.rank = 16; sft.thermal = "off";
  const TrainResult s = train(ses, sft, nullptr, ctl);
  check(s.sft && s.loss_after < 0.7 * s.loss_before, label + fmt(": train() SFT (loss on responses only): loss %.3f -> %.3f", s.loss_before, s.loss_after));
  GenSpec g; g.model_dir = dir; g.adapter_dir = sft.out_dir; g.prompt = "say hello"; g.max_new = 14;
  const GenResult c1 = generate(ses, g, nullptr, ctl);
  g.kv_cache = false;
  const GenResult c2 = generate(ses, g, nullptr, ctl);
  // The SFT adapter teaches "say hello" -> "hello there" + EOS, so both paths stop at EOS before max_new: they must stop at the
  // same token, produce the same text, and that text must be the learned response (not merely "the same garbage").
  check(c1.new_tokens > 0 && c1.new_tokens < g.max_new && c1.new_tokens == c2.new_tokens && c1.text == c2.text && c1.text.find("hello there") != std::string::npos,
        label + fmt(": generate(): KV-cache and full-sequence decoding agree and produce the SFT response (%d new tokens)", c1.new_tokens));
  TrainSpec cl; cl.model_dir = dir; cl.data_file = root + "/cls.tsv"; cl.out_dir = root + "/ad_cls_" + label; cl.steps = 80; cl.seq = 32; cl.batch = 4; cl.lr = 3e-3; cl.thermal = "off";
  const TrainResult c = train(ses, cl, nullptr, ctl);
  check(c.classification && c.accuracy_after > 0.9, label + fmt(": train() classification with LoRA: accuracy %.2f", c.accuracy_after));
  TrainSpec ho = cl; ho.out_dir = root + "/ad_head_" + label; ho.freeze_base = true; ho.steps = 100;
  const TrainResult h = train(ses, ho, nullptr, ctl);
  check(h.head_only && h.accuracy_after > 0.9, label + fmt(": train() head-only (freeze_base, features once, head fit on the host): accuracy %.2f", h.accuracy_after));
  const auto res = classify(ses, dir, ho.out_dir, {"buy cheap pills now win money", "hello friend how are you today"});
  check(res.size() == 2 && res[0].scores[0].label == "spam" && res[1].scores[0].label == "ham", label + ": classify() with the head-only result");
}

int main() {
  std::unique_ptr<Session> ses;
  try { ses = std::make_unique<Session>(open_session()); } catch (const std::exception& e) { std::printf("SKIP GPU decoder parity: %s\n", e.what()); return 0; }
  std::printf("device: %s\n", ses->dev->name().c_str());
  for (const auto& n : decoder_fixture_names()) {
    const DecoderFixture f = load_decoder_fixture(n);
    std::printf("== decoder_%s (%s)\n", f.name.c_str(), f.dtype.c_str());
    test_runner_logits(*ses, f);
    test_same_weights(*ses->dev, f);
    test_generation(*ses, f);
    test_loss(*ses, f);
  }
  for (const char* n : {"qwen3", "llama3_rope", "llama_untied", "qwen2_f16"}) {
    const DecoderFixture f = load_decoder_fixture(n);
    std::printf("== training on the GPU: decoder_%s\n", n);
    test_gpu_training(*ses, f);
  }
  const std::string root = (fs::temp_directory_path() / "aic_decoder_parity").string();
  fs::remove_all(root);
  fs::create_directories(root);
  test_engine_variant(*ses, root, "qwen3_explicit_head_dim",
                      "{\"model_type\":\"qwen3\",\"vocab_size\":257,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":16,"
                      "\"intermediate_size\":64,\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"tie_word_embeddings\":true}", true);
  test_engine_variant(*ses, root, "llama3_rope_untied",
                      "{\"model_type\":\"llama\",\"vocab_size\":257,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"intermediate_size\":64,"
                      "\"rms_norm_eps\":1e-5,\"rope_theta\":500000.0,\"tie_word_embeddings\":false,\"rope_scaling\":{\"rope_type\":\"llama3\",\"factor\":8.0,\"low_freq_factor\":1.0,"
                      "\"high_freq_factor\":4.0,\"original_max_position_embeddings\":32}}", false);
  std::error_code ec; fs::remove_all(root, ec);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
