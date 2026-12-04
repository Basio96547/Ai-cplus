#pragma once
// Shared building blocks of the engine: a device session, model runners (graph + GPU executor + weights),
// data helpers for language-model and classification training, and token sampling.
// Everything here is UI-independent: no printing, no globals besides the shared RNG.
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "io/tokenizer.h"
#include "nn/llama.h"

namespace aic::engine {

// One OpenCL device plus the GPU pacing ("graphics-friendly mode") every runner created from it uses.
struct Session {
  std::unique_ptr<cl::Device> dev;
  AdrenoExecutor::Pacing pacing;
};
Session open_session(double gpu_share = 0.75, double slice_ms = 6.0);  // throws std::runtime_error without a device

// Shared xorshift RNG (batches, shuffling, sampling). mix_seed makes runs reproducible per --seed.
uint64_t next_rand();
void mix_seed(uint64_t seed);
uint64_t rng_state();

struct Runner {
  nn::LlamaConfig cfg;
  nn::LlamaModel model;
  std::unique_ptr<AdrenoExecutor> gpu;
};

nn::LlamaConfig read_config(const std::string& model_dir);                    // config.json (Llama family)
void read_adapter_config(const std::string& adapter_dir, nn::LlamaConfig& c);  // rank / alpha / target modules of a saved adapter
Runner make_runner(Session& session, const std::string& model_dir, nn::LlamaConfig cfg, bool with_backward);
void init_lora(Runner& r);                                                    // A random, B zero: the adapter starts as a no-op
void apply_adapter(Runner& r, const std::string& adapter_dir);

std::vector<int> tokenize_file(const io::Tokenizer& tok, const std::string& file);
void fill_batch(const std::vector<int>& toks, size_t lo, size_t hi, int B, int S, bool random, size_t& cursor, Tensor& ids, Tensor& labels);
float eval_loss(Runner& r, const std::vector<int>& toks, size_t lo, size_t hi, int batches);

// Text classification data: lines "label<TAB>text".
struct ClsData {
  std::vector<std::vector<int>> x;   // token ids per example (truncated to seq, never empty)
  std::vector<int> y;                // class index
  std::vector<std::string> names;    // class names, sorted
};
ClsData load_cls_data(const io::Tokenizer& tok, const std::string& file, int seq);
void fill_cls_batch(const ClsData& d, const std::vector<size_t>& idx, size_t first, int B, int S, bool mean_pool, int eos,
                    Tensor& ids, Tensor& labels, Tensor& pool);
std::pair<double, double> cls_eval(Runner& r, const ClsData& d, const std::vector<size_t>& idx, size_t lo, size_t hi, bool mean_pool, int eos);

// Instruction tuning (SFT): lines "prompt<TAB>response" or JSON {"prompt":..,"response":..}. The loss covers only the
// response (and the end token): prompt positions get label -1, which the loss ignores.
struct SftData {
  std::vector<std::vector<int>> ids;     // prompt + response + eos, at most seq + 1 tokens
  std::vector<size_t> prompt_len;
  size_t dropped = 0;                    // examples whose prompt alone fills the window
};
SftData load_sft_data(const io::Tokenizer& tok, const std::string& file, int seq);
void fill_sft_batch(const SftData& d, const std::vector<size_t>& idx, size_t first, int B, int S, int eos, Tensor& ids, Tensor& labels);
double sft_eval(Runner& r, const SftData& d, const std::vector<size_t>& idx, size_t lo, size_t hi, int eos);  // masked mean loss

// Writes a small random byte-level Llama model (for smoke tests and demos).
void make_tiny_model(const std::string& dir, int hidden = 32, int layers = 2, int heads = 4, int kv_heads = 2, int inter = 64, bool qkv_bias = false);

size_t sample_token(const Tensor& logits_row, float temp);                    // greedy at temp <= 0, else top-40 sampling

double peak_rss_mb();                                                         // peak resident memory of this process (MB), 0 if unknown
double cpu_seconds();                                                         // user + system CPU time of this process
double seconds_since(std::chrono::steady_clock::time_point t0);

}  // namespace aic::engine
