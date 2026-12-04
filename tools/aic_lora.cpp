// aic_lora: LoRA fine-tuning, evaluation and text generation for Llama-style models (SmolLM2, ...)
// entirely on the OpenCL device (Adreno on Snapdragon phones).
//
//   aic_lora train    --model DIR --text FILE [--out DIR] [--adapter DIR] [--steps N] [--rank R] [--alpha A]
//                     [--lr X] [--batch B] [--seq S] [--seed N] [--accum N] [--clip G] [--power any|plugged]
//                     classification: --data FILE (lines: label<TAB>text) instead of --text, [--pool last|mean]
//   aic_lora eval     --model DIR --text FILE [--adapter DIR] [--seq S] [--batches N]
//   aic_lora generate --model DIR --prompt TEXT [--adapter DIR] [--tokens N] [--seq S] [--temp T] [--cache on|off]
//                     [--thermal auto|off|log] [--temp-soft C] [--temp-hard C] [--cpu-soft C] [--cpu-hard C] [--min-duty F]   (thermal pacing, default auto)
//   (all GPU modes)   [--gpu-share F] [--slice-ms MS]   graphics-friendly pacing: keep the GPU F busy (default 0.75, 1 = full speed;
//                     profile defaults to 1), work in ~MS bursts (default 6) so the display / other apps never starve;
//                     env AIC_GPU_PRIORITY=normal skips the low-priority context hint
//   aic_lora predict  --model DIR --adapter DIR (--text TEXT | --file FILE)   (classify with a model trained by train --data)
//   aic_lora power                                                         (battery / charger state)
//   aic_lora thermal                                                       (list readable temperature sensors)
//   aic_lora profile  --model DIR [--rank R] [--batch B] [--seq S] [--forward]   (per-op GPU time of one step)
//   aic_lora make-tiny --out DIR        (writes a small random model for smoke tests)
//
// DIR holds config.json, model.safetensors, vocab.json, merges.txt (a Hugging Face model folder).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "io/tokenizer.h"
#include "nn/llama.h"
#include "nn/lora_io.h"
#include "runtime/thermal.h"
#include <sys/resource.h>
#include <thread>

using namespace aic;
namespace fs = std::filesystem;

namespace {

struct Args {
  std::string mode;
  std::map<std::string, std::string> kv;
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  double num(const std::string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : std::atof(it->second.c_str()); }
  bool has(const std::string& k) const { return kv.count(k) != 0; }
};

Args parse_args(int argc, char** argv) {
  Args a;
  if (argc >= 2) a.mode = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument: " + k);
    if (std::string(argv[i]) == "--forward") { a.kv["forward"] = "1"; continue; }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
    a.kv[k.substr(2)] = argv[++i];
  }
  return a;
}

uint64_t g_rng = 88172645463325252ull;
uint64_t next_rand() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }

nn::LlamaConfig read_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/config.json"));
  nn::LlamaConfig c;
  c.vocab = static_cast<int>(j.num("vocab_size", 0));
  c.hidden = static_cast<int>(j.num("hidden_size", 0));
  c.layers = static_cast<int>(j.num("num_hidden_layers", 0));
  c.heads = static_cast<int>(j.num("num_attention_heads", 0));
  c.kv_heads = static_cast<int>(j.num("num_key_value_heads", c.heads));
  c.inter = static_cast<int>(j.num("intermediate_size", 0));
  c.rms_eps = static_cast<float>(j.num("rms_norm_eps", 1e-5));
  c.rope_theta = static_cast<float>(j.num("rope_theta", 10000.0));
  if (c.vocab <= 0 || c.hidden <= 0 || c.layers <= 0 || c.heads <= 0 || c.inter <= 0) throw std::runtime_error("config.json: missing Llama fields");
  const io::Json* tie = j.get("tie_word_embeddings");
  if (tie && tie->type == io::Json::Type::Bool && !tie->b) throw std::runtime_error("models with an untied lm_head are not supported yet");
  if (c.hidden / c.heads > 128) throw std::runtime_error("head_dim > 128 is not supported by the GPU attention kernels");
  return c;
}

// Creates the executor and uploads the base weights (one tensor at a time).
struct Runner {
  nn::LlamaConfig cfg;
  nn::LlamaModel model;
  std::unique_ptr<AdrenoExecutor> gpu;
};

void load_base(Runner& r, const std::string& dir) {
  const std::string path = dir + "/model.safetensors";
  if (!fs::exists(path)) throw std::runtime_error(path + " not found (sharded checkpoints are not supported yet)");
  io::SafetensorsFile st(path);
  for (auto& [name, id] : r.model.params) {
    if (name.find(".lora_") != std::string::npos || name == "score.weight") continue;
    if (!st.has(name)) throw std::runtime_error("checkpoint is missing " + name);
    Tensor t = st.load(name);
    if (t.shape() != r.model.g.node(id).shape) throw std::runtime_error("shape mismatch for " + name);
    r.gpu->set_param(id, t);
  }
}

AdrenoExecutor::Pacing g_pacing;  // set from --gpu-share / --slice-ms before any runner is made

Runner make_runner(cl::Device& dev, const std::string& dir, nn::LlamaConfig cfg, bool with_backward) {
  Runner r;
  r.cfg = cfg;
  r.model = nn::build_llama(cfg);
  std::vector<int> keep;
  if (!with_backward || cfg.num_classes > 0) keep.push_back(r.model.logits);
  r.gpu = std::make_unique<AdrenoExecutor>(
      compile(r.model.g, r.model.loss, keep, AdrenoExecutor::program_alignment_floats(dev), with_backward), dev);
  r.gpu->set_pacing(g_pacing);
  load_base(r, dir);
  return r;
}

void init_lora(Runner& r) {  // A ~ N(0, 1/(3*in)), B = 0: the adapter starts as an exact no-op
  uint64_t seed = static_cast<uint64_t>(g_rng % 1000003);
  for (int id : r.model.lora_params) {
    const Node& n = r.model.g.node(id);
    if (n.name.find("lora_B") != std::string::npos) r.gpu->set_param(id, Tensor(n.shape, 0.0f));
    else r.gpu->set_param(id, Tensor::randn(n.shape, ++seed * 7919, 1.0f / std::sqrt(3.0f * static_cast<float>(n.shape[0]))));
  }
}

void apply_adapter(Runner& r, const std::string& adapter_dir) {
  for (auto& [name, t] : nn::load_lora(adapter_dir, r.cfg, r.model)) r.gpu->set_param(r.model.params.at(name), t);
}

void read_adapter_config(const std::string& dir, nn::LlamaConfig& c) {
  const io::Json j = io::parse_json(io::read_file(dir + "/adapter_config.json"));
  c.lora_rank = static_cast<int>(j.num("r", 0));
  c.lora_alpha = static_cast<float>(j.num("lora_alpha", 16));
  const io::Json* tm = j.get("target_modules");
  c.lora_attn = c.lora_mlp = false;
  if (tm) for (const io::Json& m : tm->a) {
    if (m.s == "q_proj") c.lora_attn = true;
    if (m.s == "gate_proj") c.lora_mlp = true;
  }
  if (c.lora_rank <= 0) throw std::runtime_error("adapter_config.json: bad rank");
}

std::vector<int> tokenize_file(const io::Tokenizer& tok, const std::string& file) {
  std::vector<int> ids = tok.encode(io::read_file(file));
  return ids;
}

void fill_batch(const std::vector<int>& toks, size_t lo, size_t hi, int B, int S, bool random, size_t& cursor, Tensor& ids, Tensor& labels) {
  for (int b = 0; b < B; ++b) {
    const size_t span = hi - lo - static_cast<size_t>(S) - 1;
    size_t start;
    if (random) start = lo + next_rand() % (span + 1);
    else { start = lo + cursor; cursor = (cursor + static_cast<size_t>(S)) % (span + 1); }
    for (int i = 0; i < S; ++i) {
      ids[static_cast<size_t>(b * S + i)] = static_cast<float>(toks[start + static_cast<size_t>(i)]);
      labels[static_cast<size_t>(b * S + i)] = static_cast<float>(toks[start + static_cast<size_t>(i) + 1]);
    }
  }
}

float eval_loss(Runner& r, const std::vector<int>& toks, size_t lo, size_t hi, int batches) {
  const int B = r.cfg.batch, S = r.cfg.seq;
  Tensor ids({B * S}), labels({B * S});
  size_t cursor = 0;
  double sum = 0;
  for (int i = 0; i < batches; ++i) {
    fill_batch(toks, lo, hi, B, S, false, cursor, ids, labels);
    r.gpu->set_input(r.model.ids, ids);
    r.gpu->set_input(r.model.labels, labels);
    r.gpu->run();
    sum += r.gpu->loss();
  }
  return static_cast<float>(sum / batches);
}

double cpu_seconds() {  // user + system CPU time of this process, all threads
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return static_cast<double>(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + 1e-6 * static_cast<double>(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ---- text classification (--data FILE with "label<TAB>text" lines) ----
struct ClsData {
  std::vector<std::vector<int>> x;   // token ids per example (truncated to seq, never empty)
  std::vector<int> y;                // class index
  std::vector<std::string> names;    // class names, sorted
};

ClsData load_cls_data(const io::Tokenizer& tok, const std::string& file, int seq) {
  std::ifstream f(file);
  if (!f) throw std::runtime_error("cannot open " + file);
  std::vector<std::pair<std::string, std::string>> rows;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t tab = line.find('\t');
    if (tab == std::string::npos || tab == 0) continue;
    rows.emplace_back(line.substr(0, tab), line.substr(tab + 1));
  }
  ClsData d;
  std::map<std::string, int> ids;
  for (const auto& r : rows) ids.emplace(r.first, 0);
  for (auto& kv : ids) { kv.second = static_cast<int>(d.names.size()); d.names.push_back(kv.first); }
  for (const auto& r : rows) {
    std::vector<int> t = tok.encode(r.second);
    if (t.empty()) t.push_back(tok.eos_id());
    if (static_cast<int>(t.size()) > seq) t.resize(static_cast<size_t>(seq));
    d.x.push_back(std::move(t));
    d.y.push_back(ids[r.first]);
  }
  return d;
}

// Fills one batch: sequences right-padded with eos (causal attention keeps real tokens unaffected) and the pooling
// matrix selecting the last real token (or averaging all real tokens).
void fill_cls_batch(const ClsData& d, const std::vector<size_t>& idx, size_t first, int B, int S, bool mean_pool, int eos,
                    Tensor& ids, Tensor& labels, Tensor& pool) {
  pool = Tensor({B, B * S}, 0.0f);
  for (int b = 0; b < B; ++b) {
    const size_t e = idx[(first + static_cast<size_t>(b)) % idx.size()];
    const auto& t = d.x[e];
    for (int i = 0; i < S; ++i) ids[static_cast<size_t>(b * S + i)] = static_cast<float>(i < static_cast<int>(t.size()) ? t[static_cast<size_t>(i)] : eos);
    labels[static_cast<size_t>(b)] = static_cast<float>(d.y[e]);
    const int len = static_cast<int>(t.size());
    if (mean_pool) for (int i = 0; i < len; ++i) pool[static_cast<size_t>(b * B * S + b * S + i)] = 1.0f / static_cast<float>(len);
    else pool[static_cast<size_t>(b * B * S + b * S + len - 1)] = 1.0f;
  }
}

// Loss and accuracy over the examples idx[lo, hi).
std::pair<double, double> cls_eval(Runner& r, const ClsData& d, const std::vector<size_t>& idx, size_t lo, size_t hi, bool mean_pool, int eos) {
  const int B = r.cfg.batch, S = r.cfg.seq, C = r.cfg.num_classes;
  Tensor ids({B * S}), labels({B}), pool;
  double loss = 0; size_t correct = 0, n = 0;
  std::vector<size_t> sub(idx.begin() + static_cast<std::ptrdiff_t>(lo), idx.begin() + static_cast<std::ptrdiff_t>(hi));
  for (size_t i = 0; i < sub.size(); i += static_cast<size_t>(B)) {
    fill_cls_batch(d, sub, i, B, S, mean_pool, eos, ids, labels, pool);
    r.gpu->set_input(r.model.ids, ids); r.gpu->set_input(r.model.labels, labels); r.gpu->set_input(r.model.pool, pool);
    r.gpu->run();
    const Tensor lg = r.gpu->read(r.model.logits);
    for (int b = 0; b < B && i + static_cast<size_t>(b) < sub.size(); ++b) {
      int best = 0; double mx = lg[static_cast<size_t>(b * C)], z = 0;
      for (int k = 1; k < C; ++k) if (lg[static_cast<size_t>(b * C + k)] > lg[static_cast<size_t>(b * C + best)]) best = k;
      mx = lg[static_cast<size_t>(b * C + best)];
      for (int k = 0; k < C; ++k) z += std::exp(lg[static_cast<size_t>(b * C + k)] - mx);
      loss += std::log(z) - (lg[static_cast<size_t>(b * C + static_cast<int>(labels[static_cast<size_t>(b)]))] - mx);
      correct += best == static_cast<int>(labels[static_cast<size_t>(b)]); ++n;
    }
  }
  return {loss / static_cast<double>(n), static_cast<double>(correct) / static_cast<double>(n)};
}

int cmd_train(const Args& a, cl::Device& dev) {
  const std::string dir = a.str("model");
  nn::LlamaConfig cfg = read_config(dir);
  cfg.batch = static_cast<int>(a.num("batch", 2));
  cfg.seq = static_cast<int>(a.num("seq", 128));
  cfg.lora_rank = static_cast<int>(a.num("rank", 8));
  cfg.lora_alpha = static_cast<float>(a.num("alpha", 2.0 * cfg.lora_rank));
  if (a.has("adapter")) read_adapter_config(a.str("adapter"), cfg);
  g_rng ^= static_cast<uint64_t>(a.num("seed", 1)) * 0x9E3779B97F4A7C15ull;
  io::Tokenizer tok = io::Tokenizer::from_dir(dir);
  const bool cls = a.has("data");  // text classification instead of language modelling
  const bool mean_pool = a.str("pool", "last") == "mean";
  ClsData cd; std::vector<size_t> order; size_t cls_hold = 0, cls_train = 0;
  std::vector<int> toks; size_t hold = 0, train_hi = 0, need = 0;
  if (cls) {
    cd = load_cls_data(tok, a.str("data"), cfg.seq);
    if (cd.names.size() < 2) throw std::runtime_error("--data needs at least two different labels (lines: label<TAB>text)");
    if (cd.x.size() < 8) throw std::runtime_error("--data needs at least 8 examples");
    cfg.num_classes = static_cast<int>(cd.names.size());
    order.resize(cd.x.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[next_rand() % (i + 1)]);
    cls_hold = order.size() >= 20 ? order.size() / 10 : 0;
    cls_train = order.size() - cls_hold;
    std::printf("examples: %zu (train %zu, held-out %zu), %d classes:", order.size(), cls_train, cls_hold, cfg.num_classes);
    for (const auto& n : cd.names) std::printf(" %s", n.c_str());
    std::printf("\nbatch %d x seq %d  LoRA r=%d alpha=%g  pooling: %s\n", cfg.batch, cfg.seq, cfg.lora_rank, cfg.lora_alpha, mean_pool ? "mean" : "last token");
  } else {
    toks = tokenize_file(tok, a.str("text"));
    need = static_cast<size_t>(cfg.seq) + 2;
    if (toks.size() < need) throw std::runtime_error("text is too short: " + std::to_string(toks.size()) + " tokens, need at least " + std::to_string(need));
    for (int t : toks) if (t >= cfg.vocab) throw std::runtime_error("tokenizer produced an id outside the model vocabulary");
    hold = toks.size() / 10 > need ? toks.size() / 10 : 0;  // last 10% held out when there is enough text
    train_hi = toks.size() - hold;
    std::printf("tokens: %zu (train %zu, held-out %zu)  batch %d x seq %d  LoRA r=%d alpha=%g\n", toks.size(), train_hi, hold, cfg.batch, cfg.seq, cfg.lora_rank, cfg.lora_alpha);
  }

  auto t0 = std::chrono::steady_clock::now();
  Runner r = make_runner(dev, dir, cfg, true);
  if (a.has("adapter")) apply_adapter(r, a.str("adapter")); else init_lora(r);
  if (cls) {  // the classification head starts small and random (or comes from a previous run)
    const std::string hp = a.str("adapter") + "/classifier.safetensors";
    if (a.has("adapter") && fs::exists(hp)) r.gpu->set_param(r.model.score, io::SafetensorsFile(hp).load("score.weight"));
    else r.gpu->set_param(r.model.score, Tensor::randn(r.model.g.node(r.model.score).shape, 12345 + g_rng % 1000, 0.02f));
  }
  std::printf("model loaded in %.1fs (%zu trainable LoRA tensors)\n", seconds_since(t0), r.model.lora_params.size());

  const int steps = static_cast<int>(a.num("steps", 100));
  const float base_lr = static_cast<float>(a.num("lr", 5e-4));
  const int warm = std::max(1, steps / 10);
  const int log_every = static_cast<int>(a.num("log", std::max(1, steps / 20)));
  r.gpu->use_adamw({base_lr, 0.9f, 0.999f, 1e-8f, 0.0f});
  const size_t eval_lo = hold ? train_hi : 0, eval_hi = hold ? toks.size() : toks.size();
  const int eval_batches = static_cast<int>(a.num("eval-batches", 4));
  const int eos = tok.eos_id();
  float before = 0;
  if (cls) {
    const size_t lo = cls_hold ? cls_train : 0;
    const auto e = cls_eval(r, cd, order, lo, order.size(), mean_pool, eos);
    before = static_cast<float>(e.first);
    std::printf("%s loss before training: %.4f  accuracy %.1f%%\n", cls_hold ? "held-out" : "training-set", e.first, 100 * e.second);
  } else {
    before = eval_loss(r, toks, eval_lo, eval_hi, eval_batches);
    std::printf("%s loss before training: %.4f\n", hold ? "held-out" : "text", before);
  }

  ThermalConfig tc;
  tc.enabled = a.str("thermal", "auto") != "off";
  tc.observe_only = a.str("thermal", "auto") == "log";
  tc.soft_gpu = a.num("temp-soft", tc.soft_gpu); tc.hard_gpu = a.num("temp-hard", tc.hard_gpu);
  tc.soft_cpu = a.num("cpu-soft", tc.soft_cpu); tc.hard_cpu = a.num("cpu-hard", tc.hard_cpu);
  tc.min_duty = a.num("min-duty", tc.min_duty);
  ThermalGovernor gov = ThermalGovernor::for_system(tc);
  if (!tc.enabled) std::printf("thermal governor: off\n");
  else if (tc.observe_only) std::printf("thermal governor: log only (%d sensors), no pacing\n", gov.sensor_count());
  else if (gov.sensor_count() > 0) std::printf("thermal governor: on, %d sensors readable (GPU %.0f..%.0fC, CPU %.0f..%.0fC, min duty %.0f%%)\n", gov.sensor_count(), tc.soft_gpu, tc.hard_gpu, tc.soft_cpu, tc.hard_cpu, 100 * tc.min_duty);
  else std::printf("thermal governor: on, no readable sensors -> pacing from step-time feedback only\n");

  const int B = cfg.batch, S = cfg.seq;
  const int accum = std::max(1, static_cast<int>(a.num("accum", 1)));  // micro-batches per optimizer step
  const bool power_plugged_only = a.str("power", "any") == "plugged";  // only train while a charger is connected
  const double clip = a.num("clip", 0.0);                              // max global gradient norm (0 = off)
  if (accum > 1 || clip > 0) std::printf("effective batch %d x %d = %d sequences per step%s\n", B, accum, B * accum, clip > 0 ? ", gradient clipping on" : "");
  Tensor ids({B * S}), labels({cls ? B : B * S}), pool;
  size_t cursor = 0, cls_pos = 0;
  std::vector<size_t> train_idx(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cls_train));
  double acc = 0, acc_compute = 0, acc_duty = 0, acc_gnorm = 0; int cnt = 0, gcnt = 0, clipped = 0;
  double cpu_mark = cpu_seconds();
  t0 = std::chrono::steady_clock::now();
  auto tlog = t0;
  for (int step = 0; step < steps; ++step) {
    const float f = step < warm ? static_cast<float>(step + 1) / static_cast<float>(warm)
                                : 0.1f + 0.45f * (1.0f + std::cos(3.14159265f * static_cast<float>(step - warm) / static_cast<float>(std::max(1, steps - warm))));
    r.gpu->set_lr(base_lr * f);
    if (power_plugged_only) {  // wait for a charger instead of draining the battery
      bool told = false;
      while (!read_power_state().plugged) {
        if (!told) { std::printf("no charger connected: waiting (--power any to train on battery)\n"); std::fflush(stdout); told = true; }
        std::this_thread::sleep_for(std::chrono::seconds(5));
      }
    }
    const auto step_t0 = std::chrono::steady_clock::now();
    float loss = 0;
    if (accum == 1 && clip <= 0) {
      if (cls) { fill_cls_batch(cd, train_idx, cls_pos, B, S, mean_pool, eos, ids, labels, pool); cls_pos += static_cast<size_t>(B); r.gpu->set_input(r.model.pool, pool); }
      else fill_batch(toks, 0, train_hi, B, S, true, cursor, ids, labels);
      r.gpu->set_input(r.model.ids, ids);
      r.gpu->set_input(r.model.labels, labels);
      loss = r.gpu->train_step();
    } else {  // accumulate `accum` micro-batches into one optimizer step, optionally clipping the global gradient norm
      for (int mb = 0; mb < accum; ++mb) {
        if (cls) { fill_cls_batch(cd, train_idx, cls_pos, B, S, mean_pool, eos, ids, labels, pool); cls_pos += static_cast<size_t>(B); r.gpu->set_input(r.model.pool, pool); }
        else fill_batch(toks, 0, train_hi, B, S, true, cursor, ids, labels);
        r.gpu->set_input(r.model.ids, ids);
        r.gpu->set_input(r.model.labels, labels);
        r.gpu->run();
        r.gpu->accumulate_grads(1.0f / static_cast<float>(accum));
        loss += r.gpu->loss() / static_cast<float>(accum);
      }
      float scale = 1.0f;
      if (clip > 0) {
        const double gn = r.gpu->grad_norm();
        if (!std::isfinite(gn)) throw std::runtime_error("gradient norm became non-finite at step " + std::to_string(step) + ": lower --lr");
        acc_gnorm += gn; ++gcnt;
        if (gn > clip) { scale = static_cast<float>(clip / gn); ++clipped; }
      }
      r.gpu->apply_update(scale);
    }
    const double step_ms = 1000 * seconds_since(step_t0);
    if (tc.enabled) {
      const double sleep_ms = gov.after_step(step_ms, seconds_since(t0));
      if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
      acc_duty += gov.duty();
    }
    acc_compute += step_ms;
    if (!std::isfinite(loss)) throw std::runtime_error("loss became non-finite at step " + std::to_string(step) + ": lower --lr");
    acc += loss; ++cnt;
    if ((step + 1) % log_every == 0 || step + 1 == steps) {
      const double dt = seconds_since(tlog);
      std::printf("step %4d/%d  loss %.4f  lr %.2e  %.0f ms/step (compute %.0f)  %.0f tok/s", step + 1, steps, acc / cnt, base_lr * f, 1000 * dt / cnt, acc_compute / cnt, cnt * B * S * accum / dt);
      if (gcnt) std::printf("  gnorm %.2f (clipped %d/%d)", acc_gnorm / gcnt, clipped, gcnt);
      if (tc.enabled) {
        std::printf("  duty %.0f%%", 100 * acc_duty / cnt);
        const char* nm[3] = {"gpu", "cpu", "skin"};
        for (int k = 0; k < 3; ++k) { const double t = gov.hottest(static_cast<ThermalClass>(k)); if (!std::isnan(t)) std::printf(" %s %.0fC", nm[k], t); }
      }
      const PowerState ps = read_power_state();
      if (ps.known) {
        std::printf("  batt %d%% %s", ps.capacity, ps.status.c_str());
        if (!std::isnan(ps.current_ma)) std::printf(" %+.0fmA", ps.current_ma);
      }
      const double cpu_now = cpu_seconds();
      std::printf("  host cpu %.0f%%\n", 100 * (cpu_now - cpu_mark) / dt);
      cpu_mark = cpu_now;
      std::fflush(stdout);
      acc = 0; acc_compute = 0; acc_duty = 0; acc_gnorm = 0; cnt = 0; gcnt = 0; clipped = 0; tlog = std::chrono::steady_clock::now();
    }
  }
  if (cls) {
    const size_t lo = cls_hold ? cls_train : 0;
    const auto e = cls_eval(r, cd, order, lo, order.size(), mean_pool, eos);
    std::printf("%s loss after training: %.4f  accuracy %.1f%%  (loss before %.4f)  total %.1fs\n", cls_hold ? "held-out" : "training-set", e.first, 100 * e.second, before, seconds_since(t0));
  } else {
    const float after = eval_loss(r, toks, eval_lo, eval_hi, eval_batches);
    std::printf("%s loss after training: %.4f  (before %.4f)  total %.1fs\n", hold ? "held-out" : "text", after, before, seconds_since(t0));
  }

  const std::string out = a.str("out", "adapter_out");
  std::map<std::string, Tensor> vals;
  for (int id : r.model.lora_params) vals[r.model.g.node(id).name] = r.gpu->get_param(id);
  nn::save_lora(out, cfg, dir, vals);
  if (cls) {  // the head and what the class ids mean, next to the PEFT adapter
    io::write_safetensors(out + "/classifier.safetensors", {{"score.weight", r.gpu->get_param(r.model.score)}});
    std::ofstream cj(out + "/classifier.json");
    cj << "{\n  \"seq\": " << cfg.seq << ",\n  \"pool\": \"" << (mean_pool ? "mean" : "last") << "\",\n  \"labels\": [";
    for (size_t i = 0; i < cd.names.size(); ++i) cj << (i ? ", " : "") << "\"" << cd.names[i] << "\"";
    cj << "]\n}\n";
  }
  std::printf("adapter saved to %s/ (PEFT format)\n", out.c_str());
  return 0;
}

int cmd_eval(const Args& a, cl::Device& dev) {
  const std::string dir = a.str("model");
  nn::LlamaConfig cfg = read_config(dir);
  cfg.batch = 1;
  cfg.seq = static_cast<int>(a.num("seq", 128));
  if (a.has("adapter")) read_adapter_config(a.str("adapter"), cfg);
  io::Tokenizer tok = io::Tokenizer::from_dir(dir);
  std::vector<int> toks = tokenize_file(tok, a.str("text"));
  if (toks.size() < static_cast<size_t>(cfg.seq) + 2) throw std::runtime_error("text is too short for --seq");
  Runner r = make_runner(dev, dir, cfg, false);
  if (a.has("adapter")) apply_adapter(r, a.str("adapter"));
  const int nb = static_cast<int>(std::min<double>(a.num("batches", 16), static_cast<double>(toks.size() / static_cast<size_t>(cfg.seq))));
  const float l = eval_loss(r, toks, 0, toks.size(), std::max(1, nb));
  std::printf("%zu tokens, %d windows of %d: loss %.4f  perplexity %.2f%s\n", toks.size(), nb, cfg.seq, l, std::exp(l), a.has("adapter") ? "  (with adapter)" : "  (base model)");
  return 0;
}

// Sampling from one row of logits: greedy at temp <= 0, otherwise temperature sampling over the 40 likeliest tokens.
size_t sample_token(const Tensor& row, float temp) {
  const size_t V = row.numel();
  size_t best = 0;
  if (temp <= 0) {
    for (size_t v = 1; v < V; ++v) if (row[v] > row[best]) best = v;
    return best;
  }
  std::vector<size_t> idx(V);
  for (size_t v = 0; v < V; ++v) idx[v] = v;
  const size_t K = std::min<size_t>(40, V);
  std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(K), idx.end(), [&](size_t x, size_t y) { return row[x] > row[y]; });
  std::vector<double> p(K);
  double z = 0;
  for (size_t k = 0; k < K; ++k) { p[k] = std::exp((row[idx[k]] - row[idx[0]]) / temp); z += p[k]; }
  double u = static_cast<double>(next_rand() % 1000003) / 1000003.0 * z;
  best = idx[K - 1];
  for (size_t k = 0; k < K; ++k) { u -= p[k]; if (u <= 0) { best = idx[k]; break; } }
  return best;
}

int cmd_generate(const Args& a, cl::Device& dev) {
  const std::string dir = a.str("model");
  nn::LlamaConfig cfg = read_config(dir);
  cfg.batch = 1;
  if (a.has("adapter")) read_adapter_config(a.str("adapter"), cfg);
  io::Tokenizer tok = io::Tokenizer::from_dir(dir);
  std::vector<int> ids = tok.encode(a.str("prompt"));
  if (ids.empty()) ids.push_back(tok.eos_id());
  const int want_new = static_cast<int>(a.num("tokens", 40));
  const bool cached = a.str("cache", "on") != "off";  // KV cache: one token per run instead of re-reading the whole sequence
  // Size the sequence / cache to what is needed (prompt + new tokens, in multiples of 16).
  const int need = static_cast<int>(ids.size()) + want_new;
  const int ctx = static_cast<int>(a.num("seq", std::min(1024, std::max(32, (need + 15) / 16 * 16))));
  if (static_cast<int>(ids.size()) >= ctx) throw std::runtime_error("prompt is longer than --seq");
  if (cached) cfg.decode_ctx = ctx;
  else { cfg.seq = ctx; cfg.last_row_logits = true; }  // fallback: whole sequence each token, output head for one row only
  Runner r = make_runner(dev, dir, cfg, false);
  if (a.has("adapter")) apply_adapter(r, a.str("adapter"));
  g_rng ^= static_cast<uint64_t>(a.num("seed", 1)) * 0x9E3779B97F4A7C15ull;
  const int max_new = std::min(want_new, ctx - static_cast<int>(ids.size()));
  const float temp = static_cast<float>(a.num("temp", 0.0));
  const size_t prompt_len = ids.size();
  auto t0 = std::chrono::steady_clock::now();
  double prefill_s = 0;
  int made = 0;
  if (cached) {
    // Feed every token once (prompt, then each sampled token) at its own position; only the last prompt token and
    // the sampled ones need their logits read back.
    size_t fed = 0;
    while (made < max_new) {
      while (fed < ids.size()) {
        r.gpu->set_input(r.model.ids, Tensor({1}, static_cast<float>(ids[fed])));
        r.gpu->set_input(r.model.pos, Tensor({1}, static_cast<float>(fed)));
        r.gpu->run();
        ++fed;
      }
      if (made == 0) prefill_s = seconds_since(t0);
      const size_t best = sample_token(r.gpu->read_rows(r.model.logits, 0, 1), temp);
      ids.push_back(static_cast<int>(best));
      ++made;
      if (static_cast<int>(best) == tok.eos_id()) break;
    }
  } else {
    r.gpu->set_input(r.model.labels, Tensor({1}, 0.0f));
    for (; made < max_new; ++made) {
      Tensor in({cfg.seq}, 0.0f), pos({1});
      for (size_t i = 0; i < ids.size(); ++i) in[i] = static_cast<float>(ids[i]);
      pos[0] = static_cast<float>(ids.size() - 1);
      r.gpu->set_input(r.model.ids, in);
      r.gpu->set_input(r.model.pos, pos);
      r.gpu->run();
      const size_t best = sample_token(r.gpu->read_rows(r.model.logits, 0, 1), temp);
      ids.push_back(static_cast<int>(best));
      if (static_cast<int>(best) == tok.eos_id()) { ++made; break; }
    }
  }
  std::printf("%s\n", tok.decode(ids).c_str());
  const double total = seconds_since(t0);
  if (cached) std::fprintf(stderr, "[%d new tokens, KV cache %d, prompt %zu tokens in %.2fs, then %.1f tok/s]\n", made, ctx, prompt_len, prefill_s,
                           (made - 1) / std::max(1e-9, total - prefill_s));
  else std::fprintf(stderr, "[%d new tokens, seq %d (no cache), %.2fs, %.1f tok/s]\n", made, cfg.seq, total, made / std::max(1e-9, total));
  return 0;
}

// Classifies --text "..." (or every line of --file FILE) with a model trained by `train --data`.
int cmd_predict(const Args& a, cl::Device& dev) {
  const std::string dir = a.str("model"), ad = a.str("adapter");
  if (ad.empty()) throw std::runtime_error("--adapter DIR (a classification run's output) is required");
  const io::Json cj = io::parse_json(io::read_file(ad + "/classifier.json"));
  const io::Json* labels = cj.get("labels");
  const io::Json* pj = cj.get("pool");
  if (!labels || labels->a.empty()) throw std::runtime_error(ad + "/classifier.json has no labels");
  nn::LlamaConfig cfg = read_config(dir);
  cfg.batch = 1;
  cfg.seq = static_cast<int>(cj.num("seq", 128));
  cfg.num_classes = static_cast<int>(labels->a.size());
  read_adapter_config(ad, cfg);
  const bool mean_pool = pj && pj->s == "mean";
  io::Tokenizer tok = io::Tokenizer::from_dir(dir);
  Runner r = make_runner(dev, dir, cfg, false);
  apply_adapter(r, ad);
  r.gpu->set_param(r.model.score, io::SafetensorsFile(ad + "/classifier.safetensors").load("score.weight"));
  std::vector<std::string> texts;
  if (a.has("file")) { std::ifstream f(a.str("file")); std::string l; while (std::getline(f, l)) if (!l.empty()) texts.push_back(l); }
  else texts.push_back(a.str("text"));
  const int C = cfg.num_classes;
  for (const std::string& text : texts) {
    ClsData d; d.names.resize(static_cast<size_t>(C));
    std::vector<int> t = tok.encode(text);
    if (t.empty()) t.push_back(tok.eos_id());
    if (static_cast<int>(t.size()) > cfg.seq) t.resize(static_cast<size_t>(cfg.seq));
    d.x.push_back(t); d.y.push_back(0);
    Tensor ids({cfg.seq}), lab({1}), pool;
    fill_cls_batch(d, {0}, 0, 1, cfg.seq, mean_pool, tok.eos_id(), ids, lab, pool);
    r.gpu->set_input(r.model.ids, ids); r.gpu->set_input(r.model.labels, lab); r.gpu->set_input(r.model.pool, pool);
    r.gpu->run();
    const Tensor lg = r.gpu->read(r.model.logits);
    std::vector<std::pair<double, int>> p;
    double mx = lg[0], z = 0;
    for (int k = 1; k < C; ++k) mx = std::max<double>(mx, lg[static_cast<size_t>(k)]);
    for (int k = 0; k < C; ++k) z += std::exp(lg[static_cast<size_t>(k)] - mx);
    for (int k = 0; k < C; ++k) p.emplace_back(std::exp(lg[static_cast<size_t>(k)] - mx) / z, k);
    std::sort(p.rbegin(), p.rend());
    std::printf("%s", labels->a[static_cast<size_t>(p[0].second)].s.c_str());
    for (size_t k = 0; k < p.size() && k < 3; ++k) std::printf("%s %s %.1f%%", k ? "," : "  (", labels->a[static_cast<size_t>(p[k].second)].s.c_str(), 100 * p[k].first);
    std::printf(")%s%s\n", texts.size() > 1 ? "  <- " : "", texts.size() > 1 ? text.c_str() : "");
  }
  return 0;
}

int cmd_profile(const Args& a, cl::Device& dev) {
  const std::string dir = a.str("model");
  nn::LlamaConfig cfg = read_config(dir);
  cfg.batch = static_cast<int>(a.num("batch", 2));
  cfg.seq = static_cast<int>(a.num("seq", 128));
  cfg.lora_rank = static_cast<int>(a.num("rank", 8));
  cfg.lora_alpha = 2.0f * static_cast<float>(cfg.lora_rank);
  const bool fwd = a.has("forward");
  Runner r = make_runner(dev, dir, cfg, !fwd);
  init_lora(r);
  Tensor ids({cfg.batch * cfg.seq}, 5.0f), labels({cfg.batch * cfg.seq}, 7.0f);
  r.gpu->set_input(r.model.ids, ids);
  r.gpu->set_input(r.model.labels, labels);
  r.gpu->run(); r.gpu->loss();  // warm-up (kernel compilation, caches)
  auto t0 = std::chrono::steady_clock::now();
  const size_t l0 = r.gpu->launches();
  r.gpu->run(); r.gpu->loss();
  const double plain_ms = 1000 * seconds_since(t0);
  const size_t launches = r.gpu->launches() - l0;
  r.gpu->set_profile(true);
  r.gpu->run(); r.gpu->loss();
  const auto& ms = r.gpu->node_ms();
  const Graph& pg = r.gpu->program().graph;
  std::map<std::string, std::pair<double, int>> by_op, by_mm;
  double total = 0, ovh = 1e9;  // ovh: per-node synchronisation cost, estimated as the fastest node
  for (size_t i = 0; i < ms.size(); ++i) {
    const Node& n = pg.node(static_cast<int>(i));
    if (n.op == Op::Input || n.op == Op::Param) continue;
    total += ms[i]; ovh = std::min(ovh, ms[i]);
    auto& e = by_op[op_name(n.op)]; e.first += ms[i]; ++e.second;
    if (n.op == Op::MatMul) {
      const auto& sa = pg.node(n.in[0]).shape;
      const int64_t M = n.attr[0] ? sa[1] : sa[0], K = n.attr[0] ? sa[0] : sa[1];
      auto& m = by_mm["MatMul M=" + std::to_string(M) + " K=" + std::to_string(K) + " N=" + std::to_string(n.shape[1]) + (n.attr[0] ? " ta" : "") + (n.attr[1] ? " tb" : "")];
      m.first += ms[i]; ++m.second;
    }
  }
  std::printf("%s step, batch %d x seq %d: %.1f ms unprofiled, %.1f ms with per-node sync (sync overhead ~%.2f ms/node), %zu kernel launches\n", fwd ? "forward" : "train", cfg.batch, cfg.seq, plain_ms, total, ovh, launches);
  auto print = [&](const char* title, std::map<std::string, std::pair<double, int>>& m, size_t top) {
    std::vector<std::pair<std::string, std::pair<double, int>>> v(m.begin(), m.end());
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second.first > y.second.first; });
    std::printf("\n%s\n", title);
    for (size_t i = 0; i < v.size() && i < top; ++i)
      std::printf("  %-44s %8.1f ms (net %7.1f)  x%d\n", v[i].first.c_str(), v[i].second.first, v[i].second.first - ovh * v[i].second.second, v[i].second.second);
  };
  print("time by op:", by_op, 12);
  print("matmul by shape:", by_mm, 10);
  return 0;
}

// Prints the token ids of every string in a JSON array file (one line per string): for checking the tokenizer
// against the Hugging Face one (scripts/check_tokenizer.py).
int cmd_tokenize(const Args& a) {
  io::Tokenizer tok = io::Tokenizer::from_dir(a.str("model"));
  const io::Json arr = io::parse_json(io::read_file(a.str("text")));
  for (const io::Json& j : arr.a) {
    for (int id : tok.encode(j.s)) std::printf("%d ", id);
    std::printf("\n");
  }
  return 0;
}

int cmd_power() {
  const PowerState p = read_power_state();
  if (!p.known) { std::printf("battery state is not readable here (the OS hides /sys/class/power_supply from this process)\n"); return 0; }
  std::printf("battery %d%%  status: %s  charger connected: %s", p.capacity, p.status.c_str(), p.plugged ? "yes" : "no");
  if (!std::isnan(p.current_ma)) std::printf("  battery current: %+.0f mA (%s)", p.current_ma, p.current_ma < -5 ? "draining" : p.current_ma > 5 ? "charging" : "idle: the phone runs from the charger");
  std::printf("\n");
  return 0;
}

int cmd_thermal() {
  const auto sensors = discover_thermal_sensors();
  if (sensors.empty()) { std::printf("no readable temperature sensors (the OS hides them from this process); the governor will use step-time feedback only\n"); return 0; }
  std::printf("%zu readable sensors:\n", sensors.size());
  for (const auto& s : sensors) { double c = 0; read_thermal_sensor(s, &c); std::printf("  %-28s %-5s %5.1f C\n", s.name.c_str(), s.cls == ThermalClass::Skin ? "skin" : s.cls == ThermalClass::Gpu ? "gpu" : "cpu", c); }
  return 0;
}

int cmd_make_tiny(const Args& a) {
  const std::string out = a.str("out", "tiny_model");
  fs::create_directories(out);
  nn::LlamaConfig c;
  c.vocab = 257; c.rope_theta = 10000.0f;
  c.hidden = static_cast<int>(a.num("hidden", 32)); c.layers = static_cast<int>(a.num("layers", 2));
  c.heads = static_cast<int>(a.num("heads", 4)); c.kv_heads = static_cast<int>(a.num("kv", 2)); c.inter = static_cast<int>(a.num("inter", 64));
  std::ofstream(out + "/config.json") << "{\"vocab_size\": 257, \"hidden_size\": " << c.hidden << ", \"num_hidden_layers\": " << c.layers
                                      << ", \"num_attention_heads\": " << c.heads << ", \"num_key_value_heads\": " << c.kv_heads
                                      << ", \"intermediate_size\": " << c.inter << ", \"rms_norm_eps\": 1e-5, \"rope_theta\": 10000.0, "
                                         "\"tie_word_embeddings\": true}\n";
  std::ofstream(out + "/vocab.json") << io::Tokenizer::byte_level_vocab_json();
  std::ofstream(out + "/merges.txt") << "#version: 0.2\n";
  nn::LlamaModel m = nn::build_llama(c);
  std::vector<std::pair<std::string, Tensor>> ts;
  uint64_t seed = 1;
  for (auto& [name, id] : m.params) {
    const Node& n = m.g.node(id);
    Tensor t = Tensor::randn(n.shape, seed++ * 104729, 0.08f);
    if (name.find("layernorm") != std::string::npos || name.find("model.norm") != std::string::npos)
      for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f;
    ts.emplace_back(name, std::move(t));
  }
  io::write_safetensors(out + "/model.safetensors", ts);
  std::printf("tiny random model written to %s/\n", out.c_str());
  return 0;
}

void usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  aic_lora train    --model DIR --text FILE [--out DIR] [--adapter DIR] [--steps N] [--rank R] [--alpha A] [--lr X] [--batch B] [--seq S] [--accum N] [--clip G]\n"
               "  aic_lora eval     --model DIR --text FILE [--adapter DIR] [--seq S] [--batches N]\n"
               "  aic_lora generate --model DIR --prompt TEXT [--adapter DIR] [--tokens N] [--seq S] [--temp T]\n"
               "  aic_lora make-tiny --out DIR\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse_args(argc, argv);
    if (a.mode == "make-tiny") return cmd_make_tiny(a);
    if (a.mode == "thermal") return cmd_thermal();
    if (a.mode == "power") return cmd_power();
    if (a.mode == "tokenize") return cmd_tokenize(a);
    if (a.mode != "train" && a.mode != "eval" && a.mode != "generate" && a.mode != "profile" && a.mode != "predict") { usage(); return 1; }
    if (!a.has("model")) throw std::runtime_error("--model DIR is required");
    if (a.mode != "generate" && a.mode != "profile" && a.mode != "predict" && !a.has("text") && !(a.mode == "train" && a.has("data"))) throw std::runtime_error("--text FILE is required");
    if (a.mode == "generate" && !a.has("prompt")) throw std::runtime_error("--prompt TEXT is required");
    std::unique_ptr<cl::Device> dev;
    try { dev = std::make_unique<cl::Device>(); } catch (const std::exception& e) { std::fprintf(stderr, "no OpenCL device: %s\n", e.what()); return 2; }
    std::printf("device: %s\n", dev->name().c_str());
    g_pacing.share = a.num("gpu-share", a.mode == "profile" ? 1.0 : 0.75);
    g_pacing.slice_ms = a.num("slice-ms", 6.0);
    if (g_pacing.share < 0.999) std::printf("graphics-friendly mode: GPU kept ~%.0f%% busy in ~%.0f ms bursts, GPU priority: %s (--gpu-share 1 = full speed)\n", 100 * std::max(0.2, g_pacing.share), g_pacing.slice_ms, dev->priority_status().c_str());
    else std::printf("graphics-friendly mode: off (full speed), GPU priority: %s\n", dev->priority_status().c_str());
    if (a.mode == "train") return cmd_train(a, *dev);
    if (a.mode == "eval") return cmd_eval(a, *dev);
    if (a.mode == "profile") return cmd_profile(a, *dev);
    if (a.mode == "predict") return cmd_predict(a, *dev);
    return cmd_generate(a, *dev);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
