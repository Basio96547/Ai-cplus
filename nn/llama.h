#pragma once
// Llama-style decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied or separate output head) built as an
// ordinary Graph, with optional LoRA adapters on the linear layers. Parameter names follow the
// Hugging Face Llama / SmolLM2 / Qwen2 / Qwen3 checkpoints so weights can be loaded by name.
// Covered variants (all verified against the real transformers classes, tests/test_decoder_parity.cpp):
//   Llama / SmolLM2 (GQA)      Qwen2 (q/k/v bias)      Qwen3 (per-head q_norm / k_norm, explicit head_dim)
//   Llama-3.x rope_scaling "llama3" and "linear"       attention_bias / mlp_bias       untied lm_head
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/rope.h"

namespace aic::nn {

struct LlamaConfig {
  int vocab = 32, hidden = 16, layers = 2, heads = 4, kv_heads = 2, inter = 32;
  int batch = 2, seq = 8;               // the graph is static: batch*seq rows per step
  float rms_eps = 1e-5f, rope_theta = 10000.0f;
  RopeScaling rope;                     // HF rope_scaling (linear / llama3); default: plain RoPE
  std::string model_type;               // informational (config.json "model_type"); the flags below drive the graph
  int head_dim_override = 0;            // explicit config.json head_dim (q projection width = heads * head_dim may differ from hidden); 0: hidden / heads
  bool qk_norm = false;                 // Qwen3: RMSNorm over head_dim on every q and k head, before RoPE (`self_attn.q_norm` / `k_norm`)
  bool o_bias = false;                  // HF attention_bias also biases o_proj (qkv_bias alone is the Qwen2 layout)
  bool mlp_bias = false;                // HF mlp_bias: biases on gate / up / down
  bool tie_embeddings = true;           // false: separate `lm_head.weight` [vocab, hidden] (trainable only in full fine-tuning)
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
  int head_dim() const { return head_dim_override > 0 ? head_dim_override : hidden / heads; }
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
