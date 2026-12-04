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
  bool qkv_bias = false;    // Qwen2-style bias on the q/k/v projections (frozen)
  bool head_only = false;   // no adapter and a frozen base: only the classification head `score.weight` trains
  float lora_alpha = 16.0f;
  bool lora_attn = true;                // q, k, v, o projections
  bool lora_mlp = true;                 // gate, up, down projections
  // Inference only (compile with with_backward=false): compute logits for one row per sequence, chosen by the
  // `pos` input (absolute row index), instead of for every position. Labels then have one entry per sequence.
  bool last_row_logits = false;
  // Inference only (compile with with_backward=false, loss = logits): one-token decode step with a KV cache of
  // `decode_ctx` positions per layer. Inputs: ids[1], pos[1] (position of this token) and the cache Inputs
  // (LlamaModel::kcache/vcache). batch and seq are ignored. Logits are [1, vocab].
  int decode_ctx = 0;
  // Sequence classification: instead of the language-model head, pool the final hidden states of each sequence
  // (selection matrix input `pool` [batch, batch*seq]: one-hot at the last token, or 1/len over the tokens) and apply a
  // trainable linear head `score.weight` [num_classes, hidden]. Labels are [batch] class ids.
  int num_classes = 0;
  int head_dim() const { return hidden / heads; }
};

struct LlamaModel {
  Graph g;
  std::vector<int> kcache, vcache;      // decode graphs: per-layer cache inputs [decode_ctx, kv_heads*head_dim]
  int pool = -1, score = -1;            // classification graphs: pooling-matrix input, head parameter
  int ids = -1, labels = -1, logits = -1, loss = -1, pos = -1;
  int pooled = -1;                      // classification: pooled hidden states [batch, hidden] (the features the head reads)
  std::map<std::string, int> params;    // all parameters by name (base + adapters)
  std::vector<int> lora_params;         // adapter parameter nodes, in creation order
};

// Base weights are frozen when lora_rank > 0, and trainable otherwise (except the tied embedding,
// which is always frozen: its backward is not implemented).
LlamaModel build_llama(const LlamaConfig& cfg);

}  // namespace aic::nn
