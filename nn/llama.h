#pragma once
// Llama-style decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings) built as an
// ordinary Graph, with optional LoRA adapters on the linear layers. Parameter names follow the
// Hugging Face Llama/SmolLM2 checkpoints so weights can be loaded by name.
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"

namespace aic::nn {

struct LlamaConfig {
  int vocab = 32, hidden = 16, layers = 2, heads = 4, kv_heads = 2, inter = 32;
  int batch = 2, seq = 8;               // the graph is static: batch*seq rows per step
  float rms_eps = 1e-5f, rope_theta = 10000.0f;
  // LoRA: rank 0 disables it. When enabled the base weights are frozen and only adapters train.
  int lora_rank = 0;
  float lora_alpha = 16.0f;
  bool lora_attn = true;                // q, k, v, o projections
  bool lora_mlp = true;                 // gate, up, down projections
  // Inference only (compile with with_backward=false): compute logits for one row per sequence, chosen by the
  // `pos` input (absolute row index), instead of for every position. Labels then have one entry per sequence.
  bool last_row_logits = false;
  int head_dim() const { return hidden / heads; }
};

struct LlamaModel {
  Graph g;
  int ids = -1, labels = -1, logits = -1, loss = -1, pos = -1;
  std::map<std::string, int> params;    // all parameters by name (base + adapters)
  std::vector<int> lora_params;         // adapter parameter nodes, in creation order
};

// Base weights are frozen when lora_rank > 0, and trainable otherwise (except the tied embedding,
// which is always frozen: its backward is not implemented).
LlamaModel build_llama(const LlamaConfig& cfg);

}  // namespace aic::nn
