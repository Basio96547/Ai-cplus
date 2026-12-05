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

void save_peft(const std::string& dir, const PeftInfo& info, const std::map<std::string, Tensor>& values) {
  std::filesystem::create_directories(dir);
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, t] : values) out.emplace_back(peft_key(name), transpose(t));
  io::write_safetensors(dir + "/adapter_model.safetensors", out);
  std::ofstream f(dir + "/adapter_config.json");
  f << "{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"" << info.task_type << "\",\n  \"base_model_name_or_path\": \"" << info.base_model
    << "\",\n  \"r\": " << info.rank << ",\n  \"lora_alpha\": " << info.alpha
    << ",\n  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"target_modules\": [";
  for (size_t i = 0; i < info.target_modules.size(); ++i) f << (i ? ", " : "") << '"' << info.target_modules[i] << '"';
  f << "]\n}\n";
}

std::map<std::string, Tensor> load_peft(const std::string& dir, const std::vector<std::pair<std::string, std::vector<int64_t>>>& expected) {
  io::SafetensorsFile st(dir + "/adapter_model.safetensors");
  std::map<std::string, Tensor> out;
  for (const auto& [name, shape] : expected) {
    if (!st.has(peft_key(name))) throw std::runtime_error("adapter is missing " + name);
    Tensor t = transpose(st.load(peft_key(name)));
    if (t.shape() != shape) throw std::runtime_error("adapter shape mismatch for " + name + " (a different LoRA rank than the model was built with)");
    out[name] = std::move(t);
  }
  return out;
}

std::map<std::string, Tensor> load_peft_all(const std::string& dir) {
  io::SafetensorsFile st(dir + "/adapter_model.safetensors");
  const std::string pre = "base_model.model.", suf = ".weight";
  std::map<std::string, Tensor> out;
  for (const auto& [key, info] : st.tensors()) {
    if (key.size() <= pre.size() + suf.size() || key.compare(0, pre.size(), pre) != 0 || key.compare(key.size() - suf.size(), suf.size(), suf) != 0 || info.shape.size() != 2)
      throw std::runtime_error(dir + "/adapter_model.safetensors: unexpected tensor " + key);
    out[key.substr(pre.size(), key.size() - pre.size() - suf.size())] = transpose(st.load(key));
  }
  return out;
}

PeftInfo read_peft_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/adapter_config.json"));
  PeftInfo info;
  info.rank = static_cast<int>(j.num("r", 0));
  info.alpha = static_cast<float>(j.num("lora_alpha", 0));
  if (const io::Json* t = j.get("task_type")) info.task_type = t->s;
  if (const io::Json* b = j.get("base_model_name_or_path")) info.base_model = b->s;
  if (const io::Json* m = j.get("target_modules")) for (const io::Json& e : m->a) info.target_modules.push_back(e.s);
  if (info.rank < 1 || !(info.alpha > 0)) throw std::runtime_error(dir + "/adapter_config.json: r and lora_alpha must be positive");
  return info;
}

void save_lora(const std::string& dir, const LlamaConfig& cfg, const std::string& base_model, const std::map<std::string, Tensor>& values) {
  PeftInfo info;
  info.base_model = base_model;
  info.rank = cfg.lora_rank;
  info.alpha = cfg.lora_alpha;
  if (cfg.lora_attn) info.target_modules.insert(info.target_modules.end(), {"q_proj", "k_proj", "v_proj", "o_proj"});
  if (cfg.lora_mlp) info.target_modules.insert(info.target_modules.end(), {"gate_proj", "up_proj", "down_proj"});
  save_peft(dir, info, values);
}

std::map<std::string, Tensor> load_lora(const std::string& dir, const LlamaConfig& cfg, const LlamaModel& model) {
  (void)cfg;
  std::vector<std::pair<std::string, std::vector<int64_t>>> expected;
  for (int id : model.lora_params) expected.emplace_back(model.g.node(id).name, model.g.node(id).shape);
  return load_peft(dir, expected);
}

}  // namespace aic::nn
