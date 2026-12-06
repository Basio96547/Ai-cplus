#pragma once
// BERT-family sentence encoder (post-LayerNorm layers, learned absolute positions, GELU) built as an ordinary
// Graph for inference. Covers the multilingual MiniLM / e5-small models: "bert" and "xlm-roberta" checkpoints.
// Parameter names follow the Hugging Face checkpoints (without the optional "bert." / "roberta." prefix).
//
// The embedding lookup is NOT in the graph: the word table of a multilingual model is ~400 MB, far more than the
// 12 encoder layers (~85 MB), and a sentence touches a few dozen rows. The host reads those rows from the
// safetensors file, adds position and token-type embeddings and feeds the sum as the input `emb`.
#include <map>
#include <string>

#include "core/graph.h"

namespace aic::nn {

struct BertConfig {
  int vocab = 0, hidden = 384, layers = 12, heads = 12, inter = 1536, max_pos = 512;
  int type_vocab = 2;       // rows of the token-type table (BERT 2, XLM-R 1); only the training build (nn/bert_train.h) reads it
  int pos_offset = 0;       // 0 for BERT; 2 for RoBERTa / XLM-R (position ids start after the padding index)
  float ln_eps = 1e-12f;
  int batch = 1, seq = 128; // the graph is static: batch*seq rows
  int head_dim() const { return hidden / heads; }
};

struct BertModel {
  Graph g;
  int emb = -1;       // Input [batch*seq, hidden]: word + position + token-type embeddings (summed on the host)
  int lens = -1;      // Input [batch]: number of real tokens per sequence (the rest is padding)
  int pool = -1;      // Input [batch, batch*seq]: mean-pooling matrix (1/len over the real tokens of each row)
  int hidden_out = -1;  // [batch*seq, hidden] final hidden states
  int pooled = -1;      // [batch, hidden] sentence vectors (mean over the real tokens)
  std::map<std::string, int> params;
};

BertModel build_bert(const BertConfig& cfg);
// The training build of the same encoder (trainable subsets, LoRA, task heads) is in nn/bert_train.h.

// Reads config.json of a BERT / XLM-R checkpoint. Throws a readable error for anything the encoder does not
// implement (other activations, relative positions, ...) instead of silently computing something else.
BertConfig read_bert_config(const std::string& model_dir);

}  // namespace aic::nn
