#pragma once
// Saves/loads LoRA adapters in the PEFT layout, so they can be used with Hugging Face tooling:
//   key   base_model.model.<layer>.lora_A.weight  [r, in]   (our A is stored [in, r])
//         base_model.model.<layer>.lora_B.weight  [out, r]  (our B is stored [r, out])
//   plus adapter_config.json next to adapter_model.safetensors.
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/tensor.h"
#include "nn/llama.h"

namespace aic::nn {

// `values` maps our parameter names (…lora_A / …lora_B) to their current values.
void save_lora(const std::string& dir, const LlamaConfig& cfg, const std::string& base_model,
               const std::map<std::string, Tensor>& values);
// Returns our-layout tensors by our parameter names. Throws if rank/shape disagree with `cfg`.
std::map<std::string, Tensor> load_lora(const std::string& dir, const LlamaConfig& cfg, const LlamaModel& model);

// The same PEFT layout for any model (the BERT encoders use it for their query / value adapters): our names are the
// graph's parameter names ("<module path>.lora_A"), the saved keys "base_model.model.<module path>.lora_A.weight".
struct PeftInfo {
  std::string task_type = "CAUSAL_LM", base_model;
  int rank = 0;
  float alpha = 0;
  std::vector<std::string> target_modules;  // e.g. "query", "value"
};
void save_peft(const std::string& dir, const PeftInfo& info, const std::map<std::string, Tensor>& values);
// `expected`: (our name, our shape) of every adapter tensor the graph has. Throws std::runtime_error when one is missing or has
// another shape (a different rank), so a mismatched adapter never loads silently.
std::map<std::string, Tensor> load_peft(const std::string& dir, const std::vector<std::pair<std::string, std::vector<int64_t>>>& expected);
// Every adapter tensor of the folder by our names (for merging into a base weight without a graph).
std::map<std::string, Tensor> load_peft_all(const std::string& dir);
// r, lora_alpha and target_modules of adapter_config.json (throws std::runtime_error when unreadable or invalid).
PeftInfo read_peft_config(const std::string& dir);

}  // namespace aic::nn
