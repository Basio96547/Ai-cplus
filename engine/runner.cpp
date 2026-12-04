#include "engine/runner.h"

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>

#include "io/json.h"
#include "io/safetensors.h"
#include "nn/lora_io.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {
// Per thread: a job runs on its own thread, so concurrent sessions never share (or race on) the generator.
constexpr uint64_t kRngStart = 88172645463325252ull;
thread_local uint64_t g_rng = kRngStart;
}
uint64_t next_rand() { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }
void mix_seed(uint64_t seed) { g_rng = kRngStart ^ (seed * 0x9E3779B97F4A7C15ull); }  // same seed, same run, whatever ran before
uint64_t rng_state() { return g_rng; }

Session open_session(double gpu_share, double slice_ms) {
  Session s;
  s.dev = std::make_unique<cl::Device>();
  s.pacing.share = gpu_share;
  s.pacing.slice_ms = slice_ms;
  return s;
}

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
  const io::Json* mt = j.get("model_type");
  c.qkv_bias = mt && mt->s == "qwen2";  // Qwen2 / Qwen2.5 carry biases on q, k, v
  if (c.qkv_bias && !fs::exists(dir + "/tokenizer.json")) throw std::runtime_error(dir + "/tokenizer.json is missing: Qwen models need it (pre-tokenizer style and special tokens); sh scripts/get_model.sh downloads it");
  if (mt && (mt->s == "qwen3" || mt->s == "gemma3_text" || mt->s == "gemma3")) throw std::runtime_error("model_type " + mt->s + " is not supported yet (extra norms / explicit head_dim)");
  if (j.get("head_dim") && static_cast<int>(j.num("head_dim", 0)) != c.hidden / c.heads) throw std::runtime_error("config.json: explicit head_dim different from hidden/heads is not supported yet");
  if (c.vocab <= 0 || c.hidden <= 0 || c.layers <= 0 || c.heads <= 0 || c.inter <= 0) throw std::runtime_error("config.json: missing Llama fields");
  const io::Json* tie = j.get("tie_word_embeddings");
  if (tie && tie->type == io::Json::Type::Bool && !tie->b) throw std::runtime_error("models with an untied lm_head are not supported yet");
  if (c.hidden / c.heads > 128) throw std::runtime_error("head_dim > 128 is not supported by the GPU attention kernels");
  return c;
}

void load_base(Runner& r, const std::string& dir) {
  const std::string path = dir + "/model.safetensors";
  if (!fs::exists(path)) throw std::runtime_error(path + " not found (sharded checkpoints are not supported yet)");
  io::SafetensorsFile st(path);
  if (!r.cfg.qkv_bias && st.has("model.layers.0.self_attn.q_proj.bias"))
    throw std::runtime_error("the checkpoint has q/k/v biases (Qwen2-style) but config.json does not say model_type \"qwen2\": refusing to ignore them silently");
  for (auto& [name, id] : r.model.params) {
    if (name.find(".lora_") != std::string::npos || name == "score.weight") continue;
    if (!st.has(name)) throw std::runtime_error("checkpoint is missing " + name);
    Tensor t = st.load(name);
    if (t.shape() != r.model.g.node(id).shape) throw std::runtime_error("shape mismatch for " + name);
    r.gpu->set_param(id, t);
  }
}

Runner make_runner(Session& session, const std::string& dir, nn::LlamaConfig cfg, bool with_backward) {
  Runner r;
  r.cfg = cfg;
  r.model = nn::build_llama(cfg);
  std::vector<int> keep;
  if (!with_backward || cfg.num_classes > 0) keep.push_back(r.model.logits);
  if (cfg.num_classes > 0 && cfg.head_only) keep.push_back(r.model.pooled);  // features are read back for head training
  r.gpu = std::make_unique<AdrenoExecutor>(
      compile(r.model.g, r.model.loss, keep, AdrenoExecutor::program_alignment_floats(*session.dev), with_backward), *session.dev);
  r.gpu->set_pacing(session.pacing);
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

double peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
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

ClsData load_cls_data(const io::Tokenizer& tok, const std::string& file, int seq) {
  std::ifstream f(file);
  if (!f) throw std::runtime_error("cannot open " + file);
  std::vector<std::pair<std::string, std::string>> rows;
  std::string line;
  bool first = true;
  while (std::getline(f, line)) {
    if (first) { first = false; if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3); }  // UTF-8 BOM (Excel / Windows exports)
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

SftData load_sft_data(const io::Tokenizer& tok, const std::string& file, int seq) {
  std::ifstream f(file);
  if (!f) throw std::runtime_error("cannot open " + file);
  SftData d;
  std::string line;
  bool first = true;
  while (std::getline(f, line)) {
    if (first) { first = false; if (line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3); }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::string prompt, resp;
    bool parsed = false;
    if (line[0] == '{') {  // JSON line {"prompt":..,"response":..}; anything else that merely starts with a brace is a TSV line
      try {
        const io::Json j = io::parse_json(line);
        const io::Json* p = j.get("prompt"); const io::Json* r = j.get("response");
        if (p && r && p->type == io::Json::Type::Str && r->type == io::Json::Type::Str) { prompt = p->s; resp = r->s; parsed = true; }
      } catch (const std::exception&) {}
    }
    if (!parsed) {
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      prompt = line.substr(0, tab); resp = line.substr(tab + 1);
    }
    std::vector<int> t = tok.encode(prompt);
    const size_t pl = t.size();
    for (int x : tok.encode(resp)) t.push_back(x);
    t.push_back(tok.eos_id());
    if (pl == 0 || pl > static_cast<size_t>(seq)) { ++d.dropped; continue; }  // the prompt alone fills the window: nothing of the response fits
    if (t.size() > static_cast<size_t>(seq) + 1) t.resize(static_cast<size_t>(seq) + 1);
    d.ids.push_back(std::move(t));
    d.prompt_len.push_back(pl);
  }
  return d;
}

void fill_sft_batch(const SftData& d, const std::vector<size_t>& idx, size_t first, int B, int S, int eos, Tensor& ids, Tensor& labels) {
  for (int b = 0; b < B; ++b) {
    const size_t e = idx[(first + static_cast<size_t>(b)) % idx.size()];
    const auto& t = d.ids[e];
    const size_t pl = d.prompt_len[e];
    for (int i = 0; i < S; ++i) {
      const size_t u = static_cast<size_t>(i);
      ids[static_cast<size_t>(b * S + i)] = static_cast<float>(u < t.size() ? t[u] : eos);
      // position i predicts token i+1: only response tokens (index >= prompt length) are learned
      labels[static_cast<size_t>(b * S + i)] = (u + 1 >= pl && u + 1 < t.size()) ? static_cast<float>(t[u + 1]) : -1.0f;
    }
  }
}

double sft_eval(Runner& r, const SftData& d, const std::vector<size_t>& idx, size_t lo, size_t hi, int eos) {
  const int B = r.cfg.batch, S = r.cfg.seq;
  Tensor ids({B * S}), labels({B * S});
  double sum = 0; size_t n = 0;
  std::vector<size_t> sub(idx.begin() + static_cast<std::ptrdiff_t>(lo), idx.begin() + static_cast<std::ptrdiff_t>(hi));
  for (size_t at = 0; at < sub.size(); at += static_cast<size_t>(B)) {
    const size_t take = std::min<size_t>(static_cast<size_t>(B), sub.size() - at);
    fill_sft_batch(d, sub, at, B, S, eos, ids, labels);
    for (size_t b = take; b < static_cast<size_t>(B); ++b)  // a short last batch: mask the repeated rows
      for (int i = 0; i < S; ++i) labels[b * static_cast<size_t>(S) + static_cast<size_t>(i)] = -1.0f;
    r.gpu->set_input(r.model.ids, ids);
    r.gpu->set_input(r.model.labels, labels);
    r.gpu->run();
    size_t valid = 0;  // weight each batch by its number of learned tokens: a true per-token mean
    for (size_t i = 0; i < labels.numel(); ++i) valid += labels[i] >= 0;
    sum += static_cast<double>(r.gpu->loss()) * static_cast<double>(valid);
    n += valid;
  }
  return sum / static_cast<double>(std::max<size_t>(n, 1));
}

void make_tiny_model(const std::string& out, int hidden, int layers, int heads, int kv_heads, int inter, bool qkv_bias) {
  std::filesystem::create_directories(out);
  nn::LlamaConfig c;
  c.vocab = 257; c.rope_theta = 10000.0f;
  c.qkv_bias = qkv_bias; c.hidden = hidden; c.layers = layers; c.heads = heads; c.kv_heads = kv_heads; c.inter = inter;
  std::ofstream(out + "/config.json") << "{\"model_type\": \"" << (qkv_bias ? "qwen2" : "llama") << "\", \"vocab_size\": 257, \"hidden_size\": " << c.hidden << ", \"num_hidden_layers\": " << c.layers
                                      << ", \"num_attention_heads\": " << c.heads << ", \"num_key_value_heads\": " << c.kv_heads
                                      << ", \"intermediate_size\": " << c.inter << ", \"rms_norm_eps\": 1e-5, \"rope_theta\": 10000.0, "
                                         "\"tie_word_embeddings\": true}\n";
  std::ofstream(out + "/vocab.json") << io::Tokenizer::byte_level_vocab_json();
  std::ofstream(out + "/merges.txt") << "#version: 0.2\n";
  if (qkv_bias)  // a Qwen-style model needs its tokenizer.json too: the Qwen2 pre-tokenizer and the end token
    std::ofstream(out + "/tokenizer.json") << "{\"added_tokens\":[{\"id\":0,\"content\":\"<|endoftext|>\",\"special\":true}],\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":"
        "[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"},\"behavior\":\"Isolated\"}]}}";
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
}

}  // namespace aic::engine
