#include "nn/lora_io.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "io/json.h"
#include "io/safetensors.h"

namespace aic::nn {

namespace {
Tensor transpose(const Tensor& t) {
  const int64_t r = t.dim(0), c = t.dim(1);
  Tensor o({c, r});
  for (int64_t i = 0; i < r; ++i) for (int64_t j = 0; j < c; ++j) o[static_cast<size_t>(j * r + i)] = t[static_cast<size_t>(i * c + j)];
  return o;
}
std::string peft_key(const std::string& ours) { return "base_model.model." + ours + ".weight"; }
}  // namespace

void save_lora(const std::string& dir, const LlamaConfig& cfg, const std::string& base_model, const std::map<std::string, Tensor>& values) {
  std::filesystem::create_directories(dir);
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, t] : values) out.emplace_back(peft_key(name), transpose(t));
  io::write_safetensors(dir + "/adapter_model.safetensors", out);
  std::ofstream f(dir + "/adapter_config.json");
  f << "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": \"" << base_model
    << "\",\n  \"r\": " << cfg.lora_rank << ",\n  \"lora_alpha\": " << cfg.lora_alpha
    << ",\n  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"target_modules\": [";
  bool first = true;
  auto add = [&](bool on, const char* names) { if (on) { f << (first ? "" : ", ") << names; first = false; } };
  add(cfg.lora_attn, "\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\"");
  add(cfg.lora_mlp, "\"gate_proj\", \"up_proj\", \"down_proj\"");
  f << "]\n}\n";
}

std::map<std::string, Tensor> load_lora(const std::string& dir, const LlamaConfig& cfg, const LlamaModel& model) {
  io::SafetensorsFile st(dir + "/adapter_model.safetensors");
  std::map<std::string, Tensor> out;
  for (int id : model.lora_params) {
    const Node& n = model.g.node(id);
    if (!st.has(peft_key(n.name))) throw std::runtime_error("adapter is missing " + n.name);
    Tensor t = transpose(st.load(peft_key(n.name)));
    if (t.shape() != n.shape) throw std::runtime_error("adapter shape mismatch for " + n.name + " (rank " + std::to_string(cfg.lora_rank) + " expected)");
    out[n.name] = std::move(t);
  }
  return out;
}

}  // namespace aic::nn
