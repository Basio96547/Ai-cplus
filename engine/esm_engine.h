#pragma once
// Device-independent core of the ESM-2 / Nucleotide Transformer embedder: tokenise, bucket by length, run the encoder
// graph (nn/esm) on a pluggable backend, pool, merge long-sequence windows, and score point mutations with the masked-LM
// head. The OpenCL backend and the convenience class `EsmEmbedder` live in engine/esm_embed.h; the CPU backend here is the
// reference executor (slow, used by tests and when no OpenCL device exists).
//
// Length strategy ("bucketed"): a batch is one static graph, so every row is padded to the bucket length. Rows are sorted by
// token count and put in the smallest bucket of {16, 32, 64, 128, 256, 512, ... , max_tokens} that holds them, `rows`
// (batch * seq) tokens per GPU run: a 30-residue peptide costs the 32-token graph, not the 1024-token one. Compiled
// graphs are cached (least recently used ones are dropped when their weights exceed `weight_budget_mb`).
//
// Long sequences: the encoder was trained on at most max_tokens (1024 for ESM-2, 1000 for Nucleotide Transformer) tokens
// including <cls> and <eos>. By default a longer sequence is TRUNCATED to its first max_tokens-2 residues (what the usual
// HF recipe `truncation=True, max_length=1024` does) and `EsmEmbedding::truncated` says so. With Long::Window the sequence
// is cut into overlapping windows of max_tokens-2 residues (stride half a window, the last window ends at the sequence end);
// every window is embedded on its own and a residue's vector is the mean over the windows that contain it. The mean-pooled
// vector is then the mean over residues; the <cls> vector of a windowed sequence is the first window's.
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
  int max_tokens = 0;          // cap on one row including <cls> and <eos>; 0 = the checkpoint's limit (config max_tokens())
  int rows = 4096;             // tokens (batch * seq) per run: bounds activation memory
  bool uppercase = true;       // fold residue letters to upper case (HF would turn a lower-case word into one <unk>); <...> tokens are kept
  bool normalize = false;      // unit-length pooled vectors
  Long long_mode = Long::Truncate;
  int window_stride = 0;       // residues between window starts (0 = half a window)
  size_t weight_budget_mb = 1536;  // compiled graphs kept as long as their parameters fit this budget
  std::vector<int> buckets;    // row lengths in tokens; empty = 16, 32, 64, ... up to max_tokens
};

struct EsmEmbedding {
  std::vector<float> pooled;  // [hidden]: mean over residues, <cls> or mean over all tokens (empty when only residues were asked)
  Tensor residues;            // [tokens, hidden] per-residue vectors (only when asked)
  int tokens = 0;             // sequence tokens embedded (after truncation)
  int original_tokens = 0;    // tokens the text has
  bool truncated = false;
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
  int max_tokens() const;        // effective row limit
  bool has_lm_head() const;
  std::string tag() const;       // model folder + size + pooling-relevant settings: identifies cached embeddings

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

  struct Stats { size_t runs = 0, graphs_built = 0, rows = 0; double device_seconds = 0; };
  const Stats& stats() const;

  struct Impl;
 private:
  std::unique_ptr<Impl> p_;
};

// ---- test / demo helpers ------------------------------------------------------------------------------------------
// Writes a random model folder (config.json, model.safetensors with the Hugging Face EsmForMaskedLM names, vocab.txt) so that
// smoke tests, demos and the real-size memory test need no download. `vocab` empty = the ESM-2 alphabet (33 tokens).
struct EsmRandomSpec {
  int hidden = 64, layers = 2, heads = 4, inter = 128, max_pos = 1026;
  bool rotary = true, token_dropout = true, emb_ln_before = false, lm_head = true;
  float ln_eps = 1e-5f;
  uint64_t seed = 1;
  std::vector<std::string> vocab;
};
void write_random_esm_model(const std::string& dir, const EsmRandomSpec& spec);
std::vector<std::string> esm2_alphabet();  // the 33 tokens of facebook/esm2_* vocab.txt

}  // namespace aic::engine
