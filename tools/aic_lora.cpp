// aic_lora: LoRA fine-tuning, evaluation and text generation for Llama-style models (SmolLM2, ...)
// entirely on the OpenCL device (Adreno on Snapdragon phones).
//
//   aic_lora train    --model DIR --text FILE [--out DIR] [--adapter DIR] [--steps N] [--rank R] [--alpha A]
//                     [--lr X] [--batch B] [--seq S] [--seed N] [--accum N] [--clip G] [--power any|plugged]
//                     classification: --data FILE (lines: label<TAB>text) instead of --text, [--pool last|mean] [--freeze-base: train only the head]
//                     instruction tuning: --sft FILE (lines: prompt<TAB>response, loss on the response only)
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

#include <algorithm>
#include <csignal>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "engine/engine.h"
#include "io/audio.h"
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
    if (std::string(argv[i]) == "--forward" || std::string(argv[i]) == "--freeze-base" || std::string(argv[i]) == "--qkv-bias") { a.kv[k.substr(2)] = "1"; continue; }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
    a.kv[k.substr(2)] = argv[++i];
  }
  return a;
}


using namespace aic::engine;

Control g_control;  // Ctrl-C asks the running operation to stop cleanly (no adapter is saved)
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }  // the second Ctrl-C ends the process at once

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) std::printf("%s\n", e.text.c_str());
    else if (e.kind == Event::Kind::Token) { std::printf("%s", e.text.c_str()); std::fflush(stdout); }
  };
}

int cmd_train(const Args& a, Session& s) {
  TrainSpec t;
  t.model_dir = a.str("model"); t.out_dir = a.str("out", "adapter_out"); t.adapter_dir = a.str("adapter");
  t.text_file = a.str("text"); t.data_file = a.str("data"); t.sft_file = a.str("sft"); t.freeze_base = a.has("freeze-base"); t.head_lr = a.num("head-lr", 0.05); t.head_l2 = a.num("head-l2", 1e-3);
  t.steps = static_cast<int>(a.num("steps", 100)); t.rank = static_cast<int>(a.num("rank", 8));
  t.batch = static_cast<int>(a.num("batch", 2)); t.seq = static_cast<int>(a.num("seq", 128));
  t.accum = static_cast<int>(a.num("accum", 1)); t.eval_batches = static_cast<int>(a.num("eval-batches", 4));
  t.log_every = static_cast<int>(a.num("log", 0));
  t.alpha = a.num("alpha", 0); t.lr = a.num("lr", 5e-4); t.clip = a.num("clip", 0);
  t.seed = static_cast<uint64_t>(a.num("seed", 1));
  t.mean_pool = a.str("pool", "last") == "mean";
  t.thermal = a.str("thermal", "auto");
  auto opt = [&](const char* k) { return a.has(k) ? a.num(k, 0) : kNaN; };
  t.temp_soft = opt("temp-soft"); t.temp_hard = opt("temp-hard"); t.cpu_soft = opt("cpu-soft"); t.cpu_hard = opt("cpu-hard"); t.min_duty = opt("min-duty");
  t.plugged_only = a.str("power", "any") == "plugged";
  t.pause_above_c = a.num("pause-above", 0);
  t.min_battery_pct = static_cast<int>(a.num("min-battery", 0));
  train(s, t, console_sink(), g_control);
  return g_control.cancelled() ? 130 : 0;
}

int cmd_generate(const Args& a, Session& s) {
  GenSpec g;
  g.model_dir = a.str("model"); g.adapter_dir = a.str("adapter"); g.prompt = a.str("prompt");
  g.max_new = static_cast<int>(a.num("tokens", 40)); g.context = static_cast<int>(a.num("seq", 0));
  g.temperature = a.num("temp", 0.0); g.seed = static_cast<uint64_t>(a.num("seed", 1));
  g.kv_cache = a.str("cache", "on") != "off";
  const GenResult r = generate(s, g, nullptr, g_control);
  std::printf("%s\n", r.text.c_str());
  if (g.kv_cache) std::fprintf(stderr, "[%d new tokens, KV cache, prompt %d tokens in %.2fs, then %.1f tok/s]\n", r.new_tokens, r.prompt_tokens, r.prefill_s, r.tokens_per_s);
  else std::fprintf(stderr, "[%d new tokens (no cache), %.2fs, %.1f tok/s]\n", r.new_tokens, r.seconds, r.tokens_per_s);
  return 0;
}

// Classifies --text "..." (or every line of --file FILE) with a model trained by `train --data`.
int cmd_predict(const Args& a, Session& s) {
  std::vector<std::string> texts;
  if (a.has("file")) { std::ifstream f(a.str("file")); std::string l; while (std::getline(f, l)) if (!l.empty()) texts.push_back(l); }
  else texts.push_back(a.str("text"));
  for (const Classification& c : classify(s, a.str("model"), a.str("adapter"), texts)) {
    std::printf("%s", c.scores[0].label.c_str());
    for (size_t k = 0; k < c.scores.size() && k < 3; ++k) std::printf("%s %s %.1f%%", k ? "," : "  (", c.scores[k].label.c_str(), 100 * c.scores[k].probability);
    std::printf(")%s%s\n", texts.size() > 1 ? "  <- " : "", texts.size() > 1 ? c.text.c_str() : "");
  }
  return 0;
}

int cmd_eval(const Args& a, Session& dev) {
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


int cmd_profile(const Args& a, Session& dev) {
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

// melspec --wav FILE --preset whisper80|whisper128|kws40|panns64 --out FILE.f32 [--pad SECONDS]
// WAV -> mono -> the preset's sample rate -> features; writes float32 little endian [rows, frames] and prints the shape.
// --pad N pads or trims the signal to N seconds first (Whisper encoders want 30).
int cmd_melspec(const Args& a) {
  if (!a.has("wav") || !a.has("out")) throw std::runtime_error("usage: aic_lora melspec --wav FILE --preset whisper80|whisper128|kws40|panns64 --out FILE.f32 [--pad SECONDS]");
  const std::string preset = a.str("preset", "whisper80");
  io::MelConfig cfg;
  if (preset == "whisper80") cfg = io::MelConfig::whisper80();
  else if (preset == "whisper128") cfg = io::MelConfig::whisper128();
  else if (preset == "kws40") cfg = io::MelConfig::kws40();
  else if (preset == "panns64") cfg = io::MelConfig::panns64();
  else throw std::runtime_error("unknown --preset " + preset + " (whisper80, whisper128, kws40, panns64)");
  const io::Wav wav = io::read_wav(a.str("wav"));
  if (wav.truncated) std::fprintf(stderr, "warning: %s ends before the size its header declares; using the %.2f s that exist\n", a.str("wav").c_str(), wav.seconds());
  if (wav.seconds() > 3600) throw std::runtime_error("audio longer than one hour: cut it first (features would need hundreds of MB)");
  std::vector<float> x = io::mixdown_mono(wav);
  if (wav.sample_rate != cfg.sample_rate) x = io::resample(x, wav.sample_rate, cfg.sample_rate);
  if (a.has("pad")) {
    const double sec = a.num("pad", 0);
    if (!(sec > 0 && sec <= 3600)) throw std::runtime_error("--pad must be a number of seconds in (0, 3600]");
    x = io::pad_or_trim(x, static_cast<size_t>(sec * cfg.sample_rate + 0.5));
  }
  const io::AudioFeatures f = io::MelSpectrogram(cfg).compute(x);
  std::ofstream out(a.str("out"), std::ios::binary);
  out.write(reinterpret_cast<const char*>(f.data.data()), static_cast<std::streamsize>(f.data.size() * sizeof(float)));  // little-endian hosts only (ARM, x86)
  if (!out) throw std::runtime_error("cannot write " + a.str("out"));
  std::printf("%s: %s, %d Hz x %d ch -> mono %d Hz %.2f s -> float32 [%d, %d] -> %s\n", a.str("wav").c_str(), preset.c_str(), wav.sample_rate, wav.channels, cfg.sample_rate, static_cast<double>(x.size()) / cfg.sample_rate, f.rows, f.frames, a.str("out").c_str());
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
  make_tiny_model(out, static_cast<int>(a.num("hidden", 32)), static_cast<int>(a.num("layers", 2)), static_cast<int>(a.num("heads", 4)),
                  static_cast<int>(a.num("kv", 2)), static_cast<int>(a.num("inter", 64)), a.has("qkv-bias"));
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
    if (a.mode == "melspec") return cmd_melspec(a);
    if (a.mode != "train" && a.mode != "eval" && a.mode != "generate" && a.mode != "profile" && a.mode != "predict") { usage(); return 1; }
    if (!a.has("model")) throw std::runtime_error("--model DIR is required");
    if (a.mode != "generate" && a.mode != "profile" && a.mode != "predict" && !a.has("text") && !(a.mode == "train" && (a.has("data") || a.has("sft")))) throw std::runtime_error("--text FILE is required");
    if (a.mode == "generate" && !a.has("prompt")) throw std::runtime_error("--prompt TEXT is required");
    const double share = a.num("gpu-share", a.mode == "profile" ? 1.0 : 0.75), slice = a.num("slice-ms", 6.0);
    Session session;
    try { session = open_session(share, slice); } catch (const std::exception& e) { std::fprintf(stderr, "no OpenCL device: %s\n", e.what()); return 2; }
    std::printf("device: %s\n", session.dev->name().c_str());
    if (share < 0.999) std::printf("graphics-friendly mode: GPU kept ~%.0f%% busy in ~%.0f ms bursts, GPU priority: %s (--gpu-share 1 = full speed)\n", 100 * std::max(0.2, share), slice, session.dev->priority_status().c_str());
    else std::printf("graphics-friendly mode: off (full speed), GPU priority: %s\n", session.dev->priority_status().c_str());
    if (a.mode == "train" || a.mode == "generate") std::signal(SIGINT, on_sigint);
    if (a.mode == "train") return cmd_train(a, session);
    if (a.mode == "eval") return cmd_eval(a, session);
    if (a.mode == "profile") return cmd_profile(a, session);
    if (a.mode == "predict") return cmd_predict(a, session);
    return cmd_generate(a, session);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
