// aic:cpu-only (no OpenCL: linked into the CPU test suite)
#include "engine/model_config.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

bool json_bool(const io::Json& j, const char* key, bool fallback) {
  const io::Json* v = j.get(key);
  return v && v->type == io::Json::Type::Bool ? v->b : fallback;
}
std::string json_str(const io::Json& j, const char* key) {
  const io::Json* v = j.get(key);
  return v && v->type == io::Json::Type::Str ? v->s : std::string();
}
// A whole-number field in [0, hi]; absent or not a number (null) -> fallback. Anything else is an error: converting a double
// outside the range of int is undefined behaviour, and a corrupt "hidden_size": 1e30 must not turn into a giant allocation.
int json_int(const io::Json& j, const char* key, int fallback, int hi) {
  const io::Json* v = j.get(key);
  if (!v || v->type != io::Json::Type::Num) return fallback;
  if (!(v->n >= 0.0) || !(v->n <= static_cast<double>(hi)) || v->n != std::floor(v->n))
    throw std::runtime_error(std::string("config.json: ") + key + " must be a whole number between 0 and " + std::to_string(hi));
  return static_cast<int>(v->n);
}
// A real-number field in [lo, hi] (NaN, infinity and out-of-range values are refused); absent or not a number -> fallback.
double json_real(const io::Json& j, const char* key, double fallback, double lo, double hi) {
  const io::Json* v = j.get(key);
  if (!v || v->type != io::Json::Type::Num) return fallback;
  if (!(v->n >= lo) || !(v->n <= hi)) throw std::runtime_error(std::string("config.json: ") + key + " is out of range");
  return v->n;
}

// rope_scaling (old layout) or rope_parameters (transformers 5): the object that carries rope_type and its factors.
RopeScaling read_rope_scaling(const io::Json& rp) {
  std::string type = json_str(rp, "rope_type");
  if (type.empty()) type = json_str(rp, "type");  // legacy key
  if (type.empty() || type == "default") return {};
  const double factor = json_real(rp, "factor", 0.0, 0.0, 1e6);
  if (type == "linear") {
    if (!(factor >= 1.0)) throw std::runtime_error("config.json: rope_scaling linear needs a factor >= 1");
    return RopeScaling::linear(static_cast<float>(factor));
  }
  if (type == "llama3") {
    const double lo = json_real(rp, "low_freq_factor", 0.0, 0.0, 1e6), hi = json_real(rp, "high_freq_factor", 0.0, 0.0, 1e6);
    const double orig = json_real(rp, "original_max_position_embeddings", 0.0, 0.0, 1e12);
    if (!(factor >= 1.0) || !(lo > 0.0) || !(hi > lo) || !(orig > 0.0))
      throw std::runtime_error("config.json: rope_scaling llama3 needs factor >= 1, 0 < low_freq_factor < high_freq_factor and original_max_position_embeddings");
    return RopeScaling::llama3(static_cast<float>(factor), static_cast<float>(lo), static_cast<float>(hi), static_cast<float>(orig));
  }
  throw std::runtime_error("config.json: rope_scaling type \"" + type + "\" is not supported yet (supported: default, linear, llama3)");
}

}  // namespace

nn::LlamaConfig llama_config_from_json(const io::Json& j, const std::string& dir) {
  nn::LlamaConfig c;
  // generous sanity limits (the largest dense open models: vocab 262k, hidden 18k, 126 layers, 128 heads, intermediate 53k)
  c.vocab = json_int(j, "vocab_size", 0, 1 << 22);
  c.hidden = json_int(j, "hidden_size", 0, 1 << 17);
  c.layers = json_int(j, "num_hidden_layers", 0, 1024);
  c.heads = json_int(j, "num_attention_heads", 0, 4096);
  c.kv_heads = json_int(j, "num_key_value_heads", c.heads, 4096);
  c.inter = json_int(j, "intermediate_size", 0, 1 << 20);
  c.rms_eps = static_cast<float>(json_real(j, "rms_norm_eps", 1e-6, 0.0, 1.0));  // 1e-6: the transformers default of every supported family
  c.model_type = json_str(j, "model_type");
  const std::string& mt = c.model_type;
  if (mt == "gemma3_text" || mt == "gemma3") throw std::runtime_error("model_type " + mt + " is not supported yet (extra norms / explicit head_dim)");
  if (c.vocab <= 0 || c.hidden <= 0 || c.layers <= 0 || c.heads <= 0 || c.inter <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads)
    throw std::runtime_error("config.json: missing Llama fields");

  // head_dim: explicit values win (Qwen3: 128 when absent, as in transformers); the attention width heads * head_dim may differ from hidden_size
  const int hd = json_int(j, "head_dim", mt == "qwen3" ? 128 : 0, 1 << 20);
  if (hd > 0) c.head_dim_override = hd;
  else if (c.hidden % c.heads) throw std::runtime_error("config.json: hidden_size is not divisible by num_attention_heads and there is no head_dim");
  if (c.head_dim() % 2) throw std::runtime_error("config.json: head_dim must be even (rotary embedding)");
  if (c.head_dim() > 128) throw std::runtime_error("head_dim > 128 is not supported by the GPU attention kernels");

  const std::string act = json_str(j, "hidden_act");
  if (!act.empty() && act != "silu") throw std::runtime_error("config.json: hidden_act \"" + act + "\" is not supported (only silu)");
  if (json_bool(j, "use_sliding_window", false)) throw std::runtime_error("config.json: sliding-window attention is not supported yet");
  if (const io::Json* lt = j.get("layer_types")) for (const io::Json& t : lt->a) if (t.s != "full_attention") throw std::runtime_error("config.json: layer type \"" + t.s + "\" (sliding-window attention) is not supported yet");
  if (json_real(j, "partial_rotary_factor", 1.0, -1e300, 1e300) != 1.0) throw std::runtime_error("config.json: partial_rotary_factor != 1 is not supported");

  // rope: base from rope_parameters (transformers 5) or rope_theta (every checkpoint on the Hub today); scaling from either object
  c.rope_theta = 10000.0f;
  for (const char* key : {"rope_scaling", "rope_parameters"}) {
    const io::Json* rp = j.get(key);
    if (!rp || rp->type != io::Json::Type::Obj) continue;
    c.rope_theta = static_cast<float>(json_real(*rp, "rope_theta", c.rope_theta, 0.0, 1e15));
    const RopeScaling s = read_rope_scaling(*rp);
    if (s.kind != RopeScaling::None) c.rope = s;
  }
  c.rope_theta = static_cast<float>(json_real(j, "rope_theta", c.rope_theta, 0.0, 1e15));
  if (!(c.rope_theta > 1.0f) || !std::isfinite(c.rope_theta)) throw std::runtime_error("config.json: bad rope_theta");

  // biases: Qwen2 always biases q/k/v; attention_bias biases q/k/v and o_proj (Llama, Qwen3)
  const bool attn_bias = json_bool(j, "attention_bias", false);
  c.qkv_bias = mt == "qwen2" || attn_bias;
  c.o_bias = attn_bias;
  c.mlp_bias = json_bool(j, "mlp_bias", false);
  c.qk_norm = mt == "qwen3";

  // tied output head. HF defaults the flag to false, but old configs omit it for tied models: then look at what the checkpoint stores
  const io::Json* tie = j.get("tie_word_embeddings");
  if (tie && tie->type == io::Json::Type::Bool) c.tie_embeddings = tie->b;
  else if (!dir.empty() && fs::exists(dir + "/model.safetensors")) c.tie_embeddings = !io::SafetensorsFile(dir + "/model.safetensors").has("lm_head.weight");
  return c;
}

nn::LlamaConfig read_llama_config(const std::string& dir) {
  return llama_config_from_json(io::parse_json(io::read_file(dir + "/config.json")), dir);
}

void load_llama_weights(const nn::LlamaModel& model, const nn::LlamaConfig& cfg, const std::string& dir, const ParamSetter& set) {
  const std::string path = dir + "/model.safetensors";
  if (!fs::exists(path)) throw std::runtime_error(path + " not found (sharded checkpoints are not supported yet)");
  io::SafetensorsFile st(path);
  if (!cfg.qkv_bias && st.has("model.layers.0.self_attn.q_proj.bias"))
    throw std::runtime_error("the checkpoint has q/k/v biases but config.json says neither model_type \"qwen2\" nor attention_bias: refusing to ignore them silently");
  if (!cfg.o_bias && st.has("model.layers.0.self_attn.o_proj.bias")) throw std::runtime_error("the checkpoint has an o_proj bias but config.json does not say attention_bias: refusing to ignore it silently");
  if (!cfg.mlp_bias && st.has("model.layers.0.mlp.gate_proj.bias")) throw std::runtime_error("the checkpoint has MLP biases but config.json does not say mlp_bias: refusing to ignore them silently");
  if (!cfg.qk_norm && st.has("model.layers.0.self_attn.q_norm.weight")) throw std::runtime_error("the checkpoint has q_norm / k_norm weights (Qwen3-style) but config.json does not say model_type \"qwen3\": refusing to ignore them silently");
  for (const auto& [name, id] : model.params) {
    if (name.find(".lora_") != std::string::npos || name == "score.weight") continue;
    if (!st.has(name)) throw std::runtime_error("checkpoint is missing " + name);
    Tensor t = st.load(name);
    if (t.shape() != model.g.node(id).shape) throw std::runtime_error("shape mismatch for " + name);
    set(id, t);
  }
}

}  // namespace aic::engine
