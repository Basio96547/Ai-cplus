#pragma once
// Training build of the BERT-family encoder of nn/bert.h (multilingual-e5-small, MiniLM, MARBERT, ...): the same layers, but
//   * every weight is a Param, trainable or not according to a subset (all / last N layers / head only / LayerNorm + biases),
//   * optional LoRA adapters (rank r) on the query and value projections, named like nn/llama's ("<module>.lora_A / .lora_B"),
//   * position and token-type embeddings and the embedding LayerNorm live in the graph (so they can train),
//   * three task heads: sequence classification, token classification (NER), contrastive sentence embeddings.
// The WORD table does not: it is ~96 MB (e5-small, 250k x 384) to 400 MB and stays on disk. The host reads the rows a batch needs
// (WordRows) and feeds them as the input `word`, so the word embeddings are never trained; that is a deliberate scope limit, not
// something a flag turns on. There is no dropout anywhere in the engine, so every loss here is the supervised, deterministic one
// (no SimCSE-style dropout views: positive pairs must come from the data).
// Behaviour with real pretrained weights is unverified here: the tests use random-init models and a float64 PyTorch reference.
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "nn/bert.h"

namespace aic::nn {

enum class BertTask {
  Features,  // no head and no loss: hidden states and pooled vectors only (inference, tests, manual losses)
  Cls,       // pooled vector -> linear head `classifier` -> softmax_ce_ls over labels [nseq]
  Token,     // every token -> linear head `classifier` -> softmax_ce_ls over labels [rows] (label < 0 or >= classes is ignored)
  Embed,     // in-batch-negative InfoNCE on the pooled vectors of anchors and positives (+ hard negatives)
};
enum class BertPool { Mean, Cls };
enum class BertSubset {
  All,       // every encoder weight except the word table
  LastN,     // the last `last_layers` layers (all of their tensors); embeddings and lower layers frozen
  HeadOnly,  // no encoder weight (the head, and the LoRA adapters when asked for)
  NormBias,  // every LayerNorm weight / bias and every dense bias (BitFit + LayerNorm)
};

struct BertTrainSpec {
  BertTask task = BertTask::Cls;
  BertSubset subset = BertSubset::LastN;
  int last_layers = 2;        // BertSubset::LastN; a value >= layers is the same as All
  int lora_rank = 0;          // > 0: LoRA on query and value of the layers below (the base weights stay as `subset` says)
  float lora_alpha = 0;       // 0: 2 * rank. delta = (alpha / rank) * x A B, B starts at 0 so the adapter is an exact no-op
  BertPool pool = BertPool::Mean;
  int num_classes = 0;        // Cls, Token
  float label_smoothing = 0;  // Cls, Token
  float temperature = 0.05f;  // Embed
  bool hard_negatives = false;  // Embed: the batch is [anchors; positives; hard negatives] (3 groups) instead of [anchors; positives]
  bool symmetric = true;        // Embed without hard negatives: anchor->positive and positive->anchor (with them: anchor->{positives, negatives})
  bool with_backward = true;    // false: the graph is meant for compile(..., with_backward=false): no param is trainable
  // Last, so positional aggregate initialisation of the fields above keeps working.
  int lora_first_layer = -1;    // adapters on layers >= this; -1: by subset (LastN: the last last_layers layers, every other subset: all layers)
};

struct BertTrainModel {
  Graph g;
  BertConfig cfg;             // cfg.batch = sequences per run (Embed: groups * pairs), cfg.seq = padded length
  BertTrainSpec spec;
  int word = -1;              // Input [rows, hidden]: the word-embedding rows of every token (host-gathered, WordRows::fill)
  int lens = -1;              // Input [batch]: real tokens per sequence
  int pool = -1;              // Input [batch, rows]: mean (1/len) or CLS (one-hot at token 0) pooling matrix (fill_pool)
  int labels = -1;            // Cls: Input [batch] class ids; Token: Input [rows] class ids, -1 = ignored; otherwise -1
  int hidden_out = -1;        // [rows, hidden]
  int pooled = -1;            // [batch, hidden]
  int logits = -1;            // Cls [batch, classes]; Token [rows, classes]; otherwise -1
  int loss = -1;              // [1]; -1 for Features
  int head_w = -1, head_b = -1;
  int pairs = 0;              // Embed: sequences per group
  int first_lora_layer = 0;
  std::map<std::string, int> params;  // all parameters by canonical name (HF names without the model prefix) + LoRA + head
  std::vector<int> lora_params;       // adapter nodes, creation order (A, B per module)
  std::vector<int> trainable;         // every trainable node: base subset, head, adapters
};

// cfg.batch / cfg.seq pick the static shape. Throws std::invalid_argument for settings that make no sense (no trainable
// parameter with with_backward, classes < 2 for the classification heads, a batch that is not a multiple of the groups, ...).
BertTrainModel build_bert_train(const BertConfig& cfg, const BertTrainSpec& spec);

// "all" | "last" | "head" | "norm" (the CLI names); throws std::runtime_error for anything else.
BertSubset parse_subset(const std::string& name);
const char* subset_name(BertSubset s);

// ---- checkpoint access -------------------------------------------------------------------------------------------------------
// One model.safetensors of a "bert" / "roberta" / "xlm-roberta" checkpoint, read by canonical name: the optional "bert." /
// "roberta." / "xlm_roberta." prefix is detected once, and LayerNorm tensors named gamma / beta (old checkpoints) are found
// under weight / bias.
class BertCheckpoint {
 public:
  explicit BertCheckpoint(const std::string& model_dir);  // throws std::runtime_error (missing file, no word table)
  ~BertCheckpoint();
  BertCheckpoint(const BertCheckpoint&) = delete;
  BertCheckpoint& operator=(const BertCheckpoint&) = delete;
  bool has(const std::string& name) const;
  Tensor load(const std::string& name) const;                           // throws when missing
  Tensor load_rows(const std::string& name, const std::vector<int>& rows) const;
  int64_t word_rows() const;                                            // rows of the word table
  const std::string& prefix() const;
  const std::string& dir() const;
  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

// The word-embedding rows of every token id a data set uses, read once from the checkpoint and kept in memory (a few MB for a
// thousand sentences), so a training step never touches the disk.
class WordRows {
 public:
  WordRows(const BertCheckpoint& ck, const std::vector<int>& ids, int hidden);  // ids may repeat; throws for an id outside the table
  // word[(b * seq + t) * hidden ...] = word row of ids[b][t] for t < ids[b].size(); padded rows 0. Throws for an unknown id.
  void fill(const std::vector<const std::vector<int>*>& seqs, int seq, Tensor& word) const;

 private:
  int hidden_;
  std::unordered_map<int, std::vector<float>> rows_;
};

// lens and pool inputs of a batch of sequences (mean pooling: 1/len on the real tokens; CLS: 1 on token 0). Empty sequences
// get lens 0 and a zero pooling row (their pooled vector is 0).
void fill_lens_pool(const std::vector<const std::vector<int>*>& seqs, int seq, BertPool pool, Tensor& lens, Tensor& pool_matrix);

// Hands every base parameter of the model to `set(node, value)`: the checkpoint tensor, replaced by the delta's when the delta
// holds that name. Adapters and the head are not touched (initialise them with init_adapters / init_head or load them).
class BertDelta;
void load_base_params(const BertCheckpoint& ck, const BertTrainModel& m, const BertDelta* delta, const std::function<void(int, const Tensor&)>& set);
// A ~ N(0, 1/(3 in)) per adapter (seeded by `seed` and the module), B = 0.
void init_adapters(const BertTrainModel& m, uint64_t seed, const std::function<void(int, const Tensor&)>& set);
// Head: weight N(0, 0.02), bias 0.
void init_head(const BertTrainModel& m, uint64_t seed, const std::function<void(int, const Tensor&)>& set);

// ---- saved training results ---------------------------------------------------------------------------------------------------
// A trained encoder is stored as a delta over the untouched base checkpoint, in one folder:
//   encoder_delta.safetensors   only the base tensors that changed, by canonical name (absent when none trained)
//   adapter_model.safetensors + adapter_config.json   LoRA adapters in the PEFT layout (nn/lora_io), when lora_rank > 0
//   head.safetensors            classifier.weight / classifier.bias (Cls, Token)
// The word table is never part of it.
// `get(node)` returns the current value of a parameter. A trainable base tensor is written only when it differs bitwise from the
// checkpoint's (so a head-only or LoRA run writes no encoder_delta at all, and a last-2-layers run writes just those layers).
// `carry`: the delta this run started from (or nullptr): its tensors that this run does not train are written again unchanged.
// Returns the names of the base tensors written.
std::vector<std::string> save_encoder_delta(const std::string& dir, const std::string& base_model, const BertCheckpoint& ck, const BertTrainModel& m,
                                            const std::function<Tensor(int)>& get, const BertDelta* carry = nullptr);
// head.safetensors of a saved folder (classifier.weight / classifier.bias), empty map when there is none.
std::map<std::string, Tensor> load_head(const std::string& dir);

class BertDelta {
 public:
  explicit BertDelta(const std::string& dir);  // reads what exists; throws std::runtime_error for an unreadable / inconsistent folder
  bool replaces(const std::string& name) const { return changed_.count(name) != 0; }
  const Tensor& changed(const std::string& name) const { return changed_.at(name); }
  int lora_rank() const { return rank_; }
  float lora_alpha() const { return alpha_; }
  const std::map<std::string, Tensor>& changed_tensors() const { return changed_; }
  // The adapter tensors of a model built with the same rank, by our names (throws when the folder holds none or another rank).
  std::map<std::string, Tensor> adapters(const BertTrainModel& m) const;
  // Folds what the delta says about base tensor `name` into `w` (loaded from the checkpoint): replaced by the saved tensor, or for
  // a query / value `.weight` with an adapter merged: W += (alpha / r) * (A B)^T. Used by the inference embedder.
  void apply(const std::string& name, Tensor& w) const;
  static bool exists(const std::string& dir);  // true when the folder holds an encoder_delta.safetensors or an adapter
  // 16 hex digits identifying exactly what apply() does: every changed tensor and adapter tensor (name, shape, bits) and the LoRA rank /
  // alpha. Equal for two folders with the same content wherever they are and whatever they are called, different as soon as one weight is.
  std::string fingerprint() const;

 private:
  std::map<std::string, Tensor> changed_;
  std::map<std::string, Tensor> lora_;  // our names
  int rank_ = 0;
  float alpha_ = 0;
};

}  // namespace aic::nn
