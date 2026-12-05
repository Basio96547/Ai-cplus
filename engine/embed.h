#pragma once
// Sentence embeddings on the phone's GPU: a BERT-family encoder (multilingual MiniLM / e5-small, "bert" or
// "xlm-roberta" checkpoints with a Unigram tokenizer.json) run through the same Graph + OpenCL executor as training.
// Loading is lazy and light: the word table (hundreds of MB) stays on disk, only the rows a text needs are read.
#include <memory>
#include <string>
#include <vector>

#include "engine/runner.h"
#include "engine/semantic_memory.h"

namespace aic::engine {

struct EmbedOptions {
  int max_len = 128;      // tokens per text including <s> and </s>; longer texts are cut
  int rows = 256;         // rows (batch * seq) of one GPU run: bounds activation memory
  bool normalize = true;  // unit-length vectors
  // A result folder of `aic_lora train-encoder` (engine/encoder_train.h): its changed encoder tensors replace the checkpoint's and its
  // LoRA adapter is merged into the query / value weights, and the pooling it was trained with (mean or CLS) is used. Empty: the
  // untouched checkpoint. The word table is never part of such a folder. Any task's result works; only a contrastive one is meant for this.
  std::string delta_dir;
};

class Embedder : public TextEmbedder {
 public:
  Embedder(Session& session, const std::string& model_dir, EmbedOptions options = {});
  ~Embedder() override;
  Embedder(const Embedder&) = delete;
  Embedder& operator=(const Embedder&) = delete;

  int dim() const override;
  std::string tag() const override;  // model folder + size + settings: a memory built with another one is refused
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string& prefix) override;
  int max_len() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace aic::engine
