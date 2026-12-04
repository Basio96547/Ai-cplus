#pragma once
// Saves/loads LoRA adapters in the PEFT layout, so they can be used with Hugging Face tooling:
//   key   base_model.model.<layer>.lora_A.weight  [r, in]   (our A is stored [in, r])
//         base_model.model.<layer>.lora_B.weight  [out, r]  (our B is stored [r, out])
//   plus adapter_config.json next to adapter_model.safetensors.
#include <map>
#include <string>

#include "core/tensor.h"
#include "nn/llama.h"

namespace aic::nn {

// `values` maps our parameter names (…lora_A / …lora_B) to their current values.
void save_lora(const std::string& dir, const LlamaConfig& cfg, const std::string& base_model,
               const std::map<std::string, Tensor>& values);
// Returns our-layout tensors by our parameter names. Throws if rank/shape disagree with `cfg`.
std::map<std::string, Tensor> load_lora(const std::string& dir, const LlamaConfig& cfg, const LlamaModel& model);

}  // namespace aic::nn
