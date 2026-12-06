#pragma once
// ESM-2 protein language models and InstaDeep Nucleotide Transformer (DNA) encoders: Hugging Face `EsmModel` /
// `EsmForMaskedLM` checkpoints (model_type "esm") built as an ordinary Graph for inference.
//
// Architecture (all checked against transformers' modeling_esm.py, tests/test_esm.cpp):
//   * pre-LayerNorm layers: x += Attn(LN(x)); x += FFN(LN(x)); a final LayerNorm (encoder.emb_layer_norm_after)
//   * rotary position embeddings (rotate-half layout, base rope_theta, positions 0..T-1 of the padded row) or, for
//     ESM-1b style checkpoints, learned absolute positions (padding_idx + 1 + index) added on the host
//   * the query is scaled by head_dim^-0.5 BEFORE the rotation in HF; rotation and scaling are both linear, so
//     attn_bidir (which scales the scores) computes the same numbers
//   * exact-erf GELU, bidirectional attention with a key padding mask (attn_bidir + lens)
//   * token dropout ("mask-dropout"): <mask> embeddings are zeroed and every embedding of the sequence is scaled by
//     (1 - mask_ratio_train) / (1 - observed mask fraction); done on the host together with the embedding lookup
//   * optional masked-LM head (dense, GELU, LayerNorm, tied decoder + bias) for scoring variants
//
// The word table is NOT in the graph: the host looks the rows up (vocabularies are tiny, 33 for ESM-2 and about 4100 for
// the 6-mer DNA models), applies token dropout and the absolute positions and feeds the sum as the input `emb`.
//
// Unsupported configurations (decoders, ESMFold, SwiGLU feed-forward of Nucleotide Transformer v2, other position
// embedding types, non-standard rotary frequencies stored in a checkpoint) are refused with a readable error instead of
// being computed wrongly.
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/safetensors.h"

namespace aic::nn {

struct EsmConfig {
  int vocab = 0, hidden = 0, layers = 0, heads = 0, inter = 0;
  int max_pos = 1026;            // max_position_embeddings
  float ln_eps = 1e-12f;
  bool rotary = true;            // position_embedding_type == "rotary" (otherwise "absolute")
  float rope_theta = 10000.0f;
  bool emb_ln_before = false;    // emb_layer_norm_before (ESM-1b yes, ESM-2 no)
  bool token_dropout = false;
  float mask_ratio_train = 0.12f;  // 0.15 * 0.8, hard-coded in HF for every ESM model
  int pad_id = 1, mask_id = -1;
  // static graph shape
  int batch = 1, seq = 128;
  // masked-LM head: 0 = none, -1 = logits for every row [batch*seq, vocab], n > 0 = logits of n rows picked by the input `sel`
  int lm_rows = 0;

  int head_dim() const { return hidden / heads; }
  // The OpenCL attention kernel (attn_bidir) handles at most this many positions per row; the CPU executor is held to the same
  // limit so that both devices accept the same inputs.
  static constexpr int kMaxRowTokens = 1024;
  // Default row length (with <cls> and, where the tokenizer adds one, <eos>) the checkpoint was built for: the positions
  // max_position_embeddings leaves after the padding offset (1024 for ESM-2, 1000 for Nucleotide Transformer), never more than
  // kMaxRowTokens. This is the length the usual HF recipe (truncation=True, max_length=...) uses; a rotary model has no
  // position table, so for it this is only the default, see hard_max_tokens().
  int max_tokens() const;
  // Longest row the model can be run on: the position table for absolute positions (more would read outside it), kMaxRowTokens
  // for rotary models (HF runs a rotary model at any length; max_position_embeddings only says what it was trained on).
  int hard_max_tokens() const { return rotary ? kMaxRowTokens : max_tokens(); }
};

// Reads config.json. Throws std::runtime_error for anything the encoder does not implement.
EsmConfig read_esm_config(const std::string& model_dir);
EsmConfig parse_esm_config(const std::string& json_text);

struct EsmModel {
  Graph g;
  int emb = -1;         // Input [batch*seq, hidden]: embeddings after token dropout / positions (host)
  int lens = -1;        // Input [batch]: tokens per row (the rest is padding)
  int pool = -1;        // Input [batch, batch*seq]: pooling weights (esm_fill_inputs)
  int sel = -1;         // Input [lm_rows]: row index per gathered logits row, negative = zero row (only when lm_rows > 0)
  int hidden_out = -1;  // [batch*seq, hidden]: final hidden states (after emb_layer_norm_after)
  int pooled = -1;      // [batch, hidden]: pool @ hidden_out
  int logits = -1;      // [R or lm_rows, vocab] or -1
  std::map<std::string, int> params;  // EsmModel names without "esm." (lm_head.* keep their names)
};

EsmModel build_esm(const EsmConfig& cfg);

// What the host needs besides the graph parameters.
struct EsmHostTables {
  Tensor words;      // [vocab, hidden]
  Tensor positions;  // [max_pos, hidden], only for absolute positions
};

// The tensors of one checkpoint (model.safetensors). Accepts EsmModel names ("embeddings...") and the prefixed names of
// EsmForMaskedLM / EsmForSequenceClassification / EsmForTokenClassification ("esm.embeddings..."); the decoder of the
// masked-LM head is the tied word table unless lm_head.decoder.weight is stored. Missing tensors and shape mismatches
// are reported by name.
class EsmWeights {
 public:
  EsmWeights(const std::string& safetensors_path, const EsmConfig& cfg);
  bool has_lm_head() const { return has_lm_head_; }
  Tensor param(const std::string& graph_name, const std::vector<int64_t>& shape) const;  // a graph parameter, shape checked
  // Same checks as param() without reading the tensor: lets a loader verify a whole checkpoint against a configuration before any
  // graph or buffer is sized from that configuration.
  void check(const std::string& graph_name, const std::vector<int64_t>& shape) const;
  const EsmHostTables& tables() const { return tables_; }
  const std::string& prefix() const { return prefix_; }
  // Largest relative deviation of the rotary frequencies STORED in the checkpoint from the ones rope_theta gives (0 when it stores none).
  // Old checkpoints keep them rounded to fp16 / bf16 (up to about 2.5e-3 relative); the angles are always computed from rope_theta,
  // as transformers >= 5 does. A larger deviation is a different rotary base and is refused.
  double rotary_stored_deviation() const { return rotary_dev_; }
 private:
  std::string resolve(const std::string& graph_name, const std::vector<int64_t>& shape) const;
  io::SafetensorsFile st_;
  EsmConfig cfg_;
  std::string prefix_;
  bool has_lm_head_ = false, decoder_stored_ = false;
  double rotary_dev_ = 0;
  EsmHostTables tables_;
};

// How a row is reduced to one vector.
enum class EsmPool { MeanResidues, Cls, MeanAll };

// Host side of one padded batch: ids[b] are the token ids of row b (<cls> ... <eos>, at most cfg.seq of them, at most
// cfg.batch rows; the remaining rows stay empty). special[id] != 0 marks ids that are not residues (<cls>, <eos>, <pad>,
// <unk>, <mask>, ...). `lm_sel[i]` (used when cfg.lm_rows > 0) is the flat row index (b * seq + token) whose logits the
// i-th gathered row wants; unused entries stay -1 (a zero row). Fills emb / lens / pool / sel with the shapes of the
// model's inputs.
struct EsmInputs { Tensor emb, lens, pool, sel; };
EsmInputs esm_fill_inputs(const EsmConfig& cfg, const EsmHostTables& tables, const std::vector<char>& special,
                          const std::vector<std::vector<int>>& ids, EsmPool pooling, const std::vector<int>& lm_sel = {});

}  // namespace aic::nn
