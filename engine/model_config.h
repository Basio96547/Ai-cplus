#pragma once
// Reading a Hugging Face decoder checkpoint (config.json + model.safetensors) into the Llama-family builder (nn/llama.h).
// Pure host code, no OpenCL: shared by the engine (GPU runner) and by the CPU parity tests.
#include <functional>
#include <string>

#include "core/tensor.h"
#include "io/json.h"
#include "nn/llama.h"

namespace aic::engine {

// Maps a config.json object onto LlamaConfig (batch / seq / LoRA fields keep their defaults). Handles model_type llama,
// qwen2, qwen3 and anything shaped like them: explicit head_dim, attention_bias / mlp_bias, tie_word_embeddings (when the
// key is absent the checkpoint header in `dir` decides: a stored lm_head.weight means untied), rope_theta and rope scaling
// ("linear", "llama3"; both the `rope_scaling` and the newer `rope_parameters` layout). Throws std::runtime_error with a
// readable message for anything it cannot reproduce (gemma3, sliding-window attention, yarn / longrope rope scaling,
// activations other than silu, ...).
nn::LlamaConfig llama_config_from_json(const io::Json& config, const std::string& dir);
nn::LlamaConfig read_llama_config(const std::string& dir);  // dir/config.json

// Reads every base weight of `model` (all parameters except LoRA adapters and the classification head) from
// dir/model.safetensors (F32 / BF16 / F16 are converted to float) and hands it to `set(node, tensor)`. Refuses checkpoints
// whose optional parts (biases, q_norm / k_norm) disagree with the config instead of silently ignoring them.
using ParamSetter = std::function<void(int node, const Tensor&)>;
void load_llama_weights(const nn::LlamaModel& model, const nn::LlamaConfig& cfg, const std::string& dir, const ParamSetter& set);

}  // namespace aic::engine
