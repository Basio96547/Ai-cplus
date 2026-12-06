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

constexpr int kDefaultEmbedMaxLen = 128;

struct EmbedOptions {
  // Tokens per text including <s> and </s>; longer texts are cut. 0 (the default): kDefaultEmbedMaxLen, but with a delta_dir the `seq`
  // the result was trained with, so the embedder cuts texts exactly where predict_encoder does and its vectors are the ones the training
  // measured (a text longer than that was never seen longer in training). An explicit value always wins.
  int max_len = 0;
  int rows = 256;         // rows (batch * seq) of one GPU run: bounds activation memory
  bool normalize = true;  // unit-length vectors
  // A result folder of `aic_lora train-encoder` (engine/encoder_train.h): its changed encoder tensors replace the checkpoint's and its
  // LoRA adapter is merged into the query / value weights, and the pooling it was trained with (mean or CLS) is used. Empty: the
  // untouched checkpoint. The word table is never part of such a folder. Any task's result works; only a contrastive one is meant for this.
  // The embedder's tag names the CONTENT of the folder's weights (not its name or place), so a semantic memory built with one fine-tuned
  // encoder is refused by any other, including one trained again into the same folder name with the same settings.
  std::string delta_dir;
};

class Embedder : public TextEmbedder {
 public:
  Embedder(Session& session, const std::string& model_dir, EmbedOptions options = {});
  ~Embedder() override;
  Embedder(const Embedder&) = delete;
  Embedder& operator=(const Embedder&) = delete;

  int dim() const override;
  std::string tag() const override;  // model folder + size + settings (+ a fingerprint of the delta's weights): a memory built with another one is refused
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string& prefix) override;
  int max_len() const;  // the effective value: what EmbedOptions::max_len resolved to, cut to the model's position table

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace aic::engine
