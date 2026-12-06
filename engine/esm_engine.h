#pragma once
// Device-independent core of the ESM-2 / Nucleotide Transformer embedder: tokenise, bucket by length, run the encoder
// graph (nn/esm) on a pluggable backend, pool, merge long-sequence windows, and score point mutations with the masked-LM
// head. The OpenCL backend and the convenience class `EsmEmbedder` live in engine/esm_embed.h; the CPU backend here is the
// reference executor (slow, used by tests and when no OpenCL device exists).
//
// Length strategy ("bucketed"): a batch is one static graph, so every row is padded to the bucket length. Rows are sorted by
// token count and put in the smallest bucket of {16, 32, 64, 128, 256, 512, ... , max_tokens} that holds them, `rows`
// (batch * seq) tokens per GPU run: a 30-residue peptide costs the 32-token graph, not the 1024-token one. Every bucket is its
// own compiled graph with its own copy of the weights (the devices cannot share parameter buffers between programs), so the
// graph cache is bounded by memory: before a graph is built the least recently used ones are dropped until the new graph
// (weights + planned activation arena) fits `weight_budget_mb` - at least the graph in use always stays. A mixed-length input
// therefore never holds more than the budget (plus one graph larger than the budget), however many buckets it visits;
// `single_bucket` is the extreme: one graph of max_tokens rows, one copy of the weights.
//
// End token: transformers' EsmTokenizer appends <eos>, except where the folder says "eos_token": null (the Nucleotide
// Transformer v1 repositories). The engine follows the folder (io/esm_tokenizer.h), so a row is <cls> residues <eos> or just
// <cls> residues, and "max_tokens" counts what is really in the row.
//
// Long sequences: the encoder was trained on at most max_tokens (1024 for ESM-2, 1000 for Nucleotide Transformer) tokens
// including the specials. By default a longer sequence is TRUNCATED to its first max_tokens - specials residues (what the usual
// HF recipe `truncation=True, max_length=1024` does) and `EsmEmbedding::truncated` says so. With Long::Window the sequence
// is cut into overlapping windows of that many residues (stride half a window, the last window ends at the sequence end);
// every window is embedded on its own and a residue's vector is the mean over the windows that contain it. The mean-pooled
// vector is then the mean over residues; the <cls> vector of a windowed sequence is the first window's. EsmPool::MeanAll
// (the mean over every token) is not defined for merged windows: a windowed sequence gets the mean over residues and
// `EsmEmbedding::pool_all_is_residue_mean` says so.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/esm_tokenizer.h"
#include "nn/esm.h"
#include "runtime/executor.h"

namespace aic::engine {

// One compiled encoder graph on some device.
class EsmDevice {
 public:
  virtual ~EsmDevice() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;
  virtual Tensor read(int node) = 0;                                // a kept node (pooled / hidden_out / logits)
  virtual Tensor read_rows(int node, int64_t row0, int64_t rows) = 0;
};

struct EsmBackend {
  std::string name;
  int64_t align_floats = 16;  // Program memory-plan alignment the device needs
  std::function<std::unique_ptr<EsmDevice>(Program)> make;
};
EsmBackend esm_cpu_backend();  // the reference executor

struct EsmOptions {
  enum class Long { Truncate, Window };
  // Cap on one row including <cls> and <eos>; 0 = the checkpoint's default (config max_tokens(): the position table minus the padding
  // offset, at most 1024). A larger value is refused: an absolute-position model has no rows beyond its table, and no model gets
  // more than EsmConfig::kMaxRowTokens (the OpenCL attention kernel). A rotary model may be run beyond what its config says it was
  // trained on (HF does not stop it either), up to that kernel limit.
  int max_tokens = 0;
  int rows = 4096;             // tokens (batch * seq) per run: bounds activation memory
  bool uppercase = true;       // fold residue letters to upper case (HF would turn a lower-case word into one <unk>); <...> tokens are kept
  bool normalize = false;      // unit-length pooled vectors
  Long long_mode = Long::Truncate;
  int window_stride = 0;       // residues between window starts (0 = half a window)
  size_t weight_budget_mb = 512;   // compiled graphs (weights + activation arena) kept as long as they fit this budget; 0 = only the graph in use
  std::vector<int> buckets;    // row lengths in tokens; empty = 16, 32, 64, ... up to max_tokens
  bool single_bucket = false;  // one graph of max_tokens rows for everything (one copy of the weights; short rows are padded to it)
};

struct EsmEmbedding {
  std::vector<float> pooled;  // [hidden]: mean over residues, <cls> or mean over all tokens (empty when only residues were asked)
  Tensor residues;            // [tokens, hidden] per-residue vectors (only when asked)
  int tokens = 0;             // sequence tokens embedded (after truncation)
  int original_tokens = 0;    // tokens the text has
  bool truncated = false;
  int windows = 1;            // rows the text was embedded in (more than 1 only with Long::Window)
  bool pool_all_is_residue_mean = false;  // EsmPool::MeanAll was asked, the text was windowed, and `pooled` is the mean over residues instead
};

struct EsmMutation { char wt = 0; int pos = 0; char mut = 0; };  // pos is 1-based, as in "A123G"
// "A123G", several separated by ':' or ',' ("A123G:K45R"). Throws std::runtime_error with the offending text.
std::vector<EsmMutation> parse_esm_mutations(const std::string& spec);

class EsmEngine {
 public:
  // model_dir: config.json, model.safetensors, vocab.txt (a Hugging Face ESM / Nucleotide Transformer folder).
  EsmEngine(const std::string& model_dir, EsmBackend backend, EsmOptions options = {});
  ~EsmEngine();
  EsmEngine(const EsmEngine&) = delete;
  EsmEngine& operator=(const EsmEngine&) = delete;

  const nn::EsmConfig& config() const;
  const io::EsmTokenizer& tokenizer() const;
  const EsmOptions& options() const;
  int dim() const;
  // Largest relative deviation of the rotary frequencies stored in the checkpoint from rope_theta's (16-bit rounding in old checkpoints; 0 if none stored).
  double rotary_stored_deviation() const;
  int max_tokens() const;        // effective row limit
  bool has_lm_head() const;
  // Identifies cached embeddings and trained heads: what the numbers depend on, never where the folder is. Layers x hidden, the row
  // limit, long-sequence mode and its effective window stride, case folding, normalisation, the end-token policy, the size and a
  // sampled hash of model.safetensors, and a hash of the configuration (every field the encoder reads) and of the vocabulary.
  std::string tag() const;

  // Token ids of a text without <cls>/<eos>, after the case folding of EsmOptions::uppercase (what embed() and scoring tokenise).
  std::vector<int> encode_residues(const std::string& text) const;

  // One entry per text, in order. `pooling` selects the pooled vector; per_residue also returns every token's final hidden state.
  std::vector<EsmEmbedding> embed(const std::vector<std::string>& texts, nn::EsmPool pooling = nn::EsmPool::MeanResidues, bool per_residue = false);

  // ---- masked-LM scoring (protein models with an lm_head; one-letter vocabularies only) -----------------------------
  // log p(token | rest) with position p masked, for every residue p: [residues, vocab]. One forward pass per residue.
  Tensor masked_marginals(const std::string& sequence);
  // Masked-marginal score (Meier et al. 2021): sum over the mutated positions of log p(mut) - log p(wt) with that position
  // masked in the wild-type sequence. Positive = the model prefers the mutant. `variants` are mutation specs for parse_esm_mutations.
  std::vector<double> score_variants(const std::string& wild_type, const std::vector<std::string>& variants);
  // Same thing under the name the literature uses.
  std::vector<double> variant_effect(const std::string& wild_type, const std::vector<std::string>& variants) { return score_variants(wild_type, variants); }

  // graphs_resident / resident_bytes: graphs held now and their weights + activation arena; peak_resident_bytes: the largest total
  // reached once a graph was allocated (never more than max(budget, the largest single graph)).
  struct Stats { size_t runs = 0, graphs_built = 0, rows = 0; double device_seconds = 0; size_t graphs_resident = 0, resident_bytes = 0, peak_resident_bytes = 0; };
  const Stats& stats() const;

  struct Impl;
 private:
  std::unique_ptr<Impl> p_;
};

// ---- test / demo helpers ------------------------------------------------------------------------------------------
// Writes a random model folder (config.json, model.safetensors with the Hugging Face EsmForMaskedLM names, vocab.txt) so that
// smoke tests, demos and the real-size memory test need no download. `vocab` empty = the ESM-2 alphabet (33 tokens).
// nt_v1 writes the layout of the real InstaDeep Nucleotide Transformer v1 repositories: vocab.txt of 4107 lines (<unk> <pad>
// <mask> <cls>, the 4096 6-mers in A,T,C,G order, A T C G N, <eos> <bos>) but an embedding table of 4105 rows (nothing for <eos> and
// <bos>), plus tokenizer_config.json with "eos_token": null and a special_tokens_map.json without eos_token. The caller picks the
// rest (the real configs are absolute positions, token_dropout, max_pos 1002, ln_eps 1e-12).
struct EsmRandomSpec {
  int hidden = 64, layers = 2, heads = 4, inter = 128, max_pos = 1026;
  bool rotary = true, token_dropout = true, emb_ln_before = false, lm_head = true;
  bool nt_v1 = false;
  float ln_eps = 1e-5f;
  uint64_t seed = 1;
  std::vector<std::string> vocab;
};
void write_random_esm_model(const std::string& dir, const EsmRandomSpec& spec);
std::vector<std::string> esm2_alphabet();  // the 33 tokens of facebook/esm2_* vocab.txt
std::vector<std::string> nt_v1_vocabulary();  // the 4107 lines of the Nucleotide Transformer v1 vocab.txt (see EsmRandomSpec::nt_v1)

}  // namespace aic::engine
