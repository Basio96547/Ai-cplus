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
//   aic_lora imgprep  --image FILE --preset imagenet|clip|half|raw01 [--size N] --out FILE.f32   (PNG / BMP / PNM photo -> float32 tensor)
//   aic_lora imgcls-train / imgcls-predict   MobileNetV3 image classifier: fine-tune on your photos, classify (options in engine/imgcls_cli.h)
//
// Sentence embeddings (multilingual MiniLM / e5-small folder: config.json, model.safetensors, tokenizer.json):
//   aic_lora embed        --model DIR (--text TEXT | --file FILE) [--prefix "query: "] [--max-len N] [--normalize 1|0] [--out FILE.json]
//                         [--delta DIR: use the encoder fine-tuned by train-encoder (also for memory-add / memory-search / embed-eval);
//                          texts are then cut at the seq it was trained with, like predict-encoder does, unless --max-len says otherwise;
//                          a memory file is bound to the exact weights of that folder, not to its name]
//                         prints the vectors' head and, for several texts, the cosine similarity of every pair
//   aic_lora memory-add   --model DIR --memory FILE --file FILE [--passage-prefix P] [--reindex 1]   (lines: id<TAB>text, or just text)
//   aic_lora memory-search --model DIR --memory FILE --query TEXT [--k 5] [--min-score S] [--query-prefix P]
//   aic_lora embed-eval   --model DIR --data FILE.tsv [--prefix P] [--max-len N] [--knn K]   (lines: label<TAB>text: leave-one-out nearest-neighbour
//                         accuracy of the embeddings, texts/s and peak memory)
//   aic_lora train-sr | train-denoise | train-seg | apply-sr | apply-denoise | apply-seg   (FSRCNN / ESPCN / DnCNN / U-Net: see engine/imgnet_cli.h)
//   e5 folders (name contains "e5") get "query: " / "passage: " automatically; --prefix / --query-prefix / --passage-prefix override.
//
// Speech recognition (Whisper tiny / base / small, multilingual and .en; see engine/whisper_cli.cpp):
//   aic_lora transcribe --model DIR (--wav FILE | --tone SECONDS) [--language ar] [--task transcribe|translate] [--max-new N] [--device gpu|cpu]
//   aic_lora make-tiny-whisper --out DIR        (a small random checkpoint for smoke tests)
// BERT-family encoder fine-tuning (classification / NER / contrastive embeddings), see engine/encoder_train_cli.h:
//   aic_lora train-encoder --model DIR --task cls|ner|embed --data FILE [--out DIR] ...    aic_lora predict-encoder --model DIR --result DIR --text TEXT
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
#include <cctype>
#include <csignal>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "engine/audio_cli.h"
#include "engine/embed.h"
#include "engine/engine.h"
#include "engine/imgnet_cli.h"
#include "engine/esm_cli.h"
#include "engine/imgcls_cli.h"
#include "engine/image_cli.h"
#include "engine/points_cli.h"
#include "engine/semantic_memory.h"
#include "engine/whisper.h"
#include "io/audio.h"
#include "io/image.h"
#include "io/image_decode.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "io/tokenizer.h"
#include "io/unigram.h"
#include "io/wordpiece.h"
#include "nn/llama.h"
#include "nn/lora_io.h"
#include "runtime/thermal.h"
#include "engine/encoder_train_cli.h"
#include <sys/resource.h>
#include <thread>
#include "engine/ocr_cli.h"
#include "engine/graph_train_cli.h"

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

int tokenize_wordpiece(const Args& a);  // BERT WordPiece folders, below

// Prints the token ids of every string in a JSON array file (one line per string): for checking the tokenizer
// against the Hugging Face one (scripts/check_tokenizer.py).
// A SentencePiece-Unigram model dir (XLM-R family, tokenizer.json only) is detected by itself; --for-model N then prints
// <s> ids </s> cut to N ids in total (Hugging Face truncation max_length=N) instead of the bare ids.
int cmd_tokenize(const Args& a) {
  if (io::is_unigram_dir(a.str("model"))) {
    const io::UnigramTokenizer tok = io::UnigramTokenizer::from_dir(a.str("model"));
    const io::Json arr = io::parse_json(io::read_file(a.str("text")));
    const int n = static_cast<int>(a.num("for-model", 0));
    for (const io::Json& j : arr.a) {
      for (int id : a.has("for-model") ? tok.encode_for_model(j.s, n) : tok.encode(j.s)) std::printf("%d ", id);
      std::printf("\n");
    }
    return 0;
  }
  if (io::is_wordpiece_dir(a.str("model"))) return tokenize_wordpiece(a);
  if (a.has("for-model")) throw std::runtime_error("--for-model needs a SentencePiece-Unigram model dir (tokenizer.json with model.type Unigram)");
  io::Tokenizer tok = io::Tokenizer::from_dir(a.str("model"));
  const io::Json arr = io::parse_json(io::read_file(a.str("text")));
  for (const io::Json& j : arr.a) {
    for (int id : tok.encode(j.s)) std::printf("%d ", id);
    std::printf("\n");
  }
  return 0;
}

// WordPiece (BERT family): ids without [CLS]/[SEP]; with --for-model N, [CLS] ids [SEP] cut to N tokens (what the model is fed).
int tokenize_wordpiece(const Args& a) {
  const io::WordPieceTokenizer tok = io::WordPieceTokenizer::from_dir(a.str("model"));
  const io::Json arr = io::parse_json(io::read_file(a.str("text")));
  const int max_len = a.has("for-model") ? static_cast<int>(a.num("for-model", 0)) : 0;
  for (const io::Json& j : arr.a) {
    for (int id : max_len > 0 ? tok.encode_for_model(j.s, max_len) : tok.encode(j.s)) std::printf("%d ", id);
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

// Photo -> the float32 tensor a vision model takes (raw little-endian CHW floats, no header); prints the shape.
// PNG, BMP, PNM and JPEG (phone photos are rotated upright from their EXIF orientation).
int cmd_imgprep(const Args& a) {
  if (!a.has("image") || !a.has("out")) throw std::runtime_error("imgprep needs --image FILE and --out FILE.f32");
  io::Preset preset;
  if (!io::parse_preset(a.str("preset", "imagenet"), &preset)) throw std::runtime_error("--preset must be imagenet, clip, half or raw01");
  const io::Image img = io::decode_image_file(a.str("image"));
  const Tensor t = io::preprocess(img, preset, static_cast<int>(a.num("size", 224)));
  std::ofstream f(a.str("out"), std::ios::binary);
  f.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.numel() * sizeof(float)));
  if (!f) throw std::runtime_error("cannot write " + a.str("out"));
  std::printf("%dx%d px, %d channel(s) -> shape [%lld, %lld, %lld] float32 (CHW), %zu bytes -> %s\n", img.width, img.height, img.channels,
              static_cast<long long>(t.dim(0)), static_cast<long long>(t.dim(1)), static_cast<long long>(t.dim(2)), t.numel() * sizeof(float), a.str("out").c_str());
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

// ---- sentence embeddings -----------------------------------------------------------------------------------
std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> out;
  std::string l;
  while (std::getline(f, l)) {
    if (out.empty() && l.rfind("\xEF\xBB\xBF", 0) == 0) l.erase(0, 3);
    while (!l.empty() && (l.back() == '\r' || l.back() == '\n')) l.pop_back();
    if (!l.empty()) out.push_back(l);
  }
  return out;
}

bool is_e5(const std::string& model_dir) {
  std::string n = fs::path(model_dir).filename().string();
  if (n.empty()) n = fs::path(model_dir).parent_path().filename().string();  // trailing slash
  std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return n.find("e5") != std::string::npos;
}

EmbedOptions embed_options(const Args& a) {
  EmbedOptions o;
  if (a.has("max-len") && a.num("max-len", 0) < 3) throw std::runtime_error("--max-len must be at least 3 (<s>, one token, </s>)");
  o.max_len = static_cast<int>(a.num("max-len", o.max_len));  // absent: 128, or with --delta the seq the result was trained with
  o.rows = static_cast<int>(a.num("rows", o.rows));
  o.normalize = a.num("normalize", 1) != 0;
  o.delta_dir = a.str("delta");  // a train-encoder result folder: the fine-tuned encoder
  return o;
}

double cosine(const std::vector<float>& x, const std::vector<float>& y) {
  double d = 0, nx = 0, ny = 0;
  for (size_t i = 0; i < x.size(); ++i) { d += static_cast<double>(x[i]) * y[i]; nx += static_cast<double>(x[i]) * x[i]; ny += static_cast<double>(y[i]) * y[i]; }
  return nx > 0 && ny > 0 ? d / std::sqrt(nx * ny) : 0;
}

int cmd_embed(const Args& a, Session& s) {
  std::vector<std::string> texts;
  if (a.has("file")) texts = read_lines(a.str("file"));
  else if (a.has("text")) texts.push_back(a.str("text"));
  if (texts.empty()) throw std::runtime_error("give --text TEXT or --file FILE (one text per line)");
  const std::string prefix = a.has("prefix") ? a.str("prefix") : is_e5(a.str("model")) ? "query: " : "";
  const auto t0 = std::chrono::steady_clock::now();
  Embedder e(s, a.str("model"), embed_options(a));
  const double load_s = seconds_since(t0);
  const auto t1 = std::chrono::steady_clock::now();
  const auto v = e.embed(texts, prefix);
  const double s_embed = seconds_since(t1);
  std::printf("dimension %d, max_len %d, prefix \"%s\"; loaded in %.2fs, %zu texts embedded in %.2fs (first call includes kernel compilation)\n", e.dim(), e.max_len(), prefix.c_str(), load_s, texts.size(), s_embed);
  for (size_t i = 0; i < v.size() && i < 20; ++i) {
    std::printf("[%zu] %s\n     [", i, texts[i].substr(0, 60).c_str());
    for (size_t k = 0; k < 6 && k < v[i].size(); ++k) std::printf("%s%.4f", k ? ", " : "", static_cast<double>(v[i][k]));
    std::printf(", ...]\n");
  }
  if (v.size() >= 2 && v.size() <= 8) {
    std::printf("cosine similarity:\n");
    for (size_t i = 0; i < v.size(); ++i) { for (size_t k = 0; k < v.size(); ++k) std::printf(" %6.3f", cosine(v[i], v[k])); std::printf("\n"); }
  }
  if (a.has("out")) {
    std::ofstream f(a.str("out"));
    if (!f) throw std::runtime_error("cannot write " + a.str("out"));
    f << "{\"dim\":" << e.dim() << ",\"vectors\":[";
    for (size_t i = 0; i < v.size(); ++i) {
      f << (i ? ",[" : "[");
      for (size_t k = 0; k < v[i].size(); ++k) { char b[40]; std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v[i][k])); f << (k ? "," : "") << b; }
      f << "]";
    }
    f << "]}\n";
    std::printf("vectors written to %s\n", a.str("out").c_str());
  }
  return 0;
}

MemoryOptions memory_options(const Args& a) {
  MemoryOptions m;
  m.path = a.str("memory");
  const bool e5 = is_e5(a.str("model"));
  m.query_prefix = a.has("query-prefix") ? a.str("query-prefix") : e5 ? "query: " : "";
  m.passage_prefix = a.has("passage-prefix") ? a.str("passage-prefix") : e5 ? "passage: " : "";
  return m;
}

int cmd_memory_add(const Args& a, Session& s) {
  if (!a.has("memory") || !a.has("file")) throw std::runtime_error("memory-add needs --memory FILE and --file FILE");
  Embedder e(s, a.str("model"), embed_options(a));
  SemanticMemory mem(e, memory_options(a), a.num("reindex", 0) != 0);
  std::vector<SemanticMemory::Item> items;
  size_t n = 0;
  for (const std::string& l : read_lines(a.str("file"))) {
    ++n;
    const size_t tab = l.find('\t');
    if (tab == std::string::npos) items.push_back({"line" + std::to_string(n), l});
    else items.push_back({l.substr(0, tab), l.substr(tab + 1)});
  }
  const auto t0 = std::chrono::steady_clock::now();
  mem.add(items);
  std::printf("%zu texts added in %.2fs; the memory %s holds %zu items\n", items.size(), seconds_since(t0), a.str("memory").c_str(), mem.size());
  return 0;
}

int cmd_memory_search(const Args& a, Session& s) {
  if (!a.has("memory") || !a.has("query")) throw std::runtime_error("memory-search needs --memory FILE and --query TEXT");
  Embedder e(s, a.str("model"), embed_options(a));
  SemanticMemory mem(e, memory_options(a), a.num("reindex", 0) != 0);
  const auto t0 = std::chrono::steady_clock::now();
  const auto hits = mem.search(a.str("query"), static_cast<size_t>(std::max(1.0, a.num("k", 5))), static_cast<float>(a.num("min-score", -2)));
  std::printf("%zu of %zu items, %.0f ms\n", hits.size(), mem.size(), 1000 * seconds_since(t0));
  for (const auto& h : hits) std::printf("  %.3f  %-16s %s\n", static_cast<double>(h.score), h.id.c_str(), h.text.substr(0, 90).c_str());
  return 0;
}

// Leave-one-out nearest-neighbour accuracy on a labelled file: how well do the vectors separate the classes, without any training?
int cmd_embed_eval(const Args& a, Session& s) {
  std::vector<std::string> labels, texts;
  for (const std::string& l : read_lines(a.str("data"))) {
    const size_t tab = l.find('\t');
    if (tab == std::string::npos || tab == 0) continue;
    labels.push_back(l.substr(0, tab));
    texts.push_back(l.substr(tab + 1));
  }
  if (texts.size() < 4) throw std::runtime_error("--data needs lines \"label<TAB>text\" (at least 4)");
  std::map<std::string, int> per_label;
  for (const std::string& l : labels) ++per_label[l];
  if (per_label.size() < 2) throw std::runtime_error("--data holds a single label");
  const std::string prefix = a.has("prefix") ? a.str("prefix") : is_e5(a.str("model")) ? "query: " : "";
  const auto t0 = std::chrono::steady_clock::now();
  Embedder e(s, a.str("model"), embed_options(a));
  const double load_s = seconds_since(t0);
  const auto t1 = std::chrono::steady_clock::now();
  const auto v = e.embed(texts, prefix);
  const double embed_s = seconds_since(t1);
  const size_t N = v.size(), K = static_cast<size_t>(std::max(1.0, a.num("knn", 5)));
  size_t hit1 = 0, hitk = 0;
  for (size_t i = 0; i < N; ++i) {
    std::vector<std::pair<double, size_t>> sim;
    for (size_t k = 0; k < N; ++k) if (k != i) sim.push_back({cosine(v[i], v[k]), k});
    std::sort(sim.begin(), sim.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
    hit1 += labels[sim[0].second] == labels[i];
    std::map<std::string, double> vote;
    for (size_t r = 0; r < K && r < sim.size(); ++r) vote[labels[sim[r].second]] += std::max(0.0, sim[r].first);
    std::string best;
    double bw = -1;
    for (const auto& [lab, w] : vote) if (w > bw) { bw = w; best = lab; }
    hitk += best == labels[i];
  }
  std::printf("examples: %zu, labels:", N);
  for (const auto& [l, c] : per_label) std::printf(" %s=%d", l.c_str(), c);
  std::printf("\nprefix \"%s\", dimension %d, max_len %d\n", prefix.c_str(), e.dim(), e.max_len());
  std::printf("nearest-neighbour accuracy (leave-one-out): 1-NN %.1f%%, %zu-NN %.1f%%\n", 100.0 * static_cast<double>(hit1) / static_cast<double>(N), K, 100.0 * static_cast<double>(hitk) / static_cast<double>(N));
  std::printf("speed: %.1f texts/s (%.2fs for %zu texts, first call includes kernel compilation), model load %.2fs\n", static_cast<double>(N) / embed_s, embed_s, N, load_s);
  std::printf("peak memory: %.0f MB\n", peak_rss_mb());
  return 0;
}

void usage() {
  std::fprintf(stderr,
               "usage:\n"
               "  aic_lora train    --model DIR --text FILE [--out DIR] [--adapter DIR] [--steps N] [--rank R] [--alpha A] [--lr X] [--batch B] [--seq S] [--accum N] [--clip G]\n"
               "  aic_lora eval     --model DIR --text FILE [--adapter DIR] [--seq S] [--batches N]\n"
               "  aic_lora generate --model DIR --prompt TEXT [--adapter DIR] [--tokens N] [--seq S] [--temp T]\n"
               "  aic_lora embed --model DIR (--text TEXT | --file FILE)   |  memory-add / memory-search / embed-eval (see the header of tools/aic_lora.cpp)\n"
               "  aic_lora train-sr|train-denoise|train-seg|apply-sr|apply-denoise|apply-seg ...   (image networks, see engine/imgnet_cli.h)\n"
               "  aic_lora make-synthetic-points | train-points | predict-points   (PointNet on 3D point clouds, see engine/points_cli.h)\n"
               "  aic_lora make-tiny --out DIR\n"
               "  aic_lora esm-embed | esm-train-head | esm-predict | esm-score | esm-make-tiny | esm-make-data   (protein / DNA language models; aic_lora esm-help)\n"
               "  aic_lora imgprep  --image FILE --preset imagenet|clip|half|raw01 [--size N] --out FILE.f32\n"
               "  aic_lora train-ocr / predict-ocr   text-line OCR (CRNN + CTC), see engine/ocr_cli.h\n"
               "  aic_lora imgcls-train --model DIR --data TSV|FOLDER [--out DIR] [--mode head|full]  |  imgcls-predict --model DIR --image FILE ...  (see engine/imgcls_cli.h)\n"
               "  aic_lora gen-graph | train-graph | predict-graph   (graph neural networks, see engine/graph_train_cli.h)\n"
               "%s", engine::image_command_usage());
  std::fprintf(stderr, "%s", aic::engine::encoder_usage());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && is_imgnet_command(argv[1])) return imgnet_cli(argc, argv);
  try {
    if (argc >= 2 && engine::is_esm_command(argv[1])) return engine::run_esm_command(argc, argv);  // esm-*: own option parser (engine/esm_cli.h)
    if (argc >= 2 && (std::string(argv[1]) == "transcribe" || std::string(argv[1]) == "make-tiny-whisper"))  // Whisper speech recognition: engine/whisper_cli.cpp
      return aic::engine::whisper_cli(std::vector<std::string>(argv + 1, argv + argc), std::cout, std::cerr);
    if (argc >= 2 && std::string(argv[1]).rfind("imgcls-", 0) == 0) return engine::imgcls_cli(argc, argv);  // imgcls-train / imgcls-predict (engine/imgcls_cli.h)
    if (argc >= 2 && aic::engine::is_encoder_command(argv[1])) return aic::engine::run_encoder_command(argc, argv);  // own flag parser (--cpu has no value)
    const Args a = parse_args(argc, argv);
    if (a.mode == "make-tiny") return cmd_make_tiny(a);
    if (a.mode == "thermal") return cmd_thermal();
    if (a.mode == "power") return cmd_power();
    if (a.mode == "tokenize") return cmd_tokenize(a);
    if (int rc = 0; audio_cli(a.mode, a.kv, &rc, open_gpu_audio_backend)) return rc;  // train-audio / predict-audio / embed-audio / make-synthetic-audio (engine/audio_cli.h)
    if (a.mode == "imgprep") return cmd_imgprep(a);
    if (a.mode == "melspec") return cmd_melspec(a);
    if (a.mode == "train-ocr" || a.mode == "predict-ocr") return aic::engine::ocr_cli(a.mode, a.kv);  // text-line OCR (engine/ocr_cli.h)
    if (engine::is_image_command(a.mode)) return engine::run_image_command(a.mode, a.kv);  // CLIP / ViT (engine/image_cli.cpp)
    if (aic::engine::is_graph_command(a.mode)) return aic::engine::graph_cli(a.mode, a.kv);  // gen-graph | train-graph | predict-graph (engine/graph_train_cli.h)
    if (a.mode == "make-synthetic-points" || a.mode == "train-points" || a.mode == "predict-points") return engine::points_cli(a.mode, a.kv);  // PointNet: engine/points_cli.h
    const bool embed_mode = a.mode == "embed" || a.mode == "memory-add" || a.mode == "memory-search" || a.mode == "embed-eval";
    if (a.mode != "train" && a.mode != "eval" && a.mode != "generate" && a.mode != "profile" && a.mode != "predict" && !embed_mode) { usage(); return 1; }
    if (!a.has("model")) throw std::runtime_error("--model DIR is required");
    if (a.mode == "embed-eval" && !a.has("data")) throw std::runtime_error("--data FILE.tsv (label<TAB>text) is required");
    if (!embed_mode && a.mode != "generate" && a.mode != "profile" && a.mode != "predict" && !a.has("text") && !(a.mode == "train" && (a.has("data") || a.has("sft")))) throw std::runtime_error("--text FILE is required");
    if (a.mode == "generate" && !a.has("prompt")) throw std::runtime_error("--prompt TEXT is required");
    const double share = a.num("gpu-share", a.mode == "profile" || a.mode == "embed-eval" ? 1.0 : 0.75), slice = a.num("slice-ms", 6.0);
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
    if (a.mode == "embed") return cmd_embed(a, session);
    if (a.mode == "memory-add") return cmd_memory_add(a, session);
    if (a.mode == "memory-search") return cmd_memory_search(a, session);
    if (a.mode == "embed-eval") return cmd_embed_eval(a, session);
    return cmd_generate(a, session);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
