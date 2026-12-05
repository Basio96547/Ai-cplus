#pragma once
// Head-only learning on cached ESM / Nucleotide Transformer embeddings: a linear classifier (softmax) or regressor trained
// with AdamW on frozen sequence embeddings (the standard "linear probe"; the encoder is never touched, so one embedding pass
// serves any number of heads). CPU only, no OpenCL, deterministic for a seed.
//
// Disk formats (both are safetensors files, so Python can open them, and both are validated against hostile input: bounded
// sizes, shapes that must agree with each other, finite numbers):
//   embedding set  "embeddings" [N, D]; optional "labels" [N] (class index or target value); "tag" (bytes of the model tag);
//                  optional "classes" and "names" (UTF-8 bytes, one entry per line); "version" [1]
//   head           "weight" [C, D], "bias" [C] (applied to the RAW embeddings: the training-time standardisation is folded in);
//                  "task" [1] (0 classify, 1 regress); optional "tag", "classes"; "version" [1]
// Files are written to a temporary name and renamed, so a crash never leaves a truncated file under the final name.
#include <cstdint>
#include <string>
#include <vector>

namespace aic::engine {

struct EsmEmbeddingSet {
  std::string tag;                   // EsmEngine::tag() of the model that made the vectors ("" = unknown)
  int64_t n = 0, dim = 0;
  std::vector<float> x;              // [n, dim]
  std::vector<float> y;              // [n]: class index or regression target; empty when the set has no labels
  std::vector<std::string> classes;  // class names, index = class id (classification sets)
  std::vector<std::string> names;    // sequence names (optional, n entries when present)
};

// Throws std::runtime_error with the file name and the reason (not a safetensors file, shape disagreement, non-finite value, ...).
void save_embedding_set(const std::string& path, const EsmEmbeddingSet& set);
EsmEmbeddingSet load_embedding_set(const std::string& path);

enum class HeadTask { Classify, Regress };

struct EsmHead {
  HeadTask task = HeadTask::Classify;
  int64_t dim = 0, outputs = 0;      // outputs: number of classes (>= 2) or 1
  std::vector<float> w;              // [outputs, dim], applies to raw embeddings
  std::vector<float> b;              // [outputs]
  std::vector<std::string> classes;  // classification: class names
  std::string tag;                   // model tag of the embeddings the head was trained on
};

struct HeadOptions {
  HeadTask task = HeadTask::Classify;
  int epochs = 300;
  double lr = 0.02;
  double weight_decay = 1e-3;        // decoupled (AdamW), on the weights only
  int batch = 64;
  double val_fraction = 0.2;         // stratified for classification; 0 = train on everything, keep the last epoch
  int patience = 60;                 // epochs without a better validation score before stopping (0 = never)
  uint64_t seed = 1;
  bool standardize = true;           // z-score every feature (and the regression target) with the training statistics
};

struct HeadReport {
  std::string metric;                // "accuracy" or "spearman"
  int epochs_run = 0, best_epoch = 0;
  int64_t train_n = 0, val_n = 0;
  double train_metric = 0, val_metric = 0;  // val_metric is NaN without a validation split
  double train_loss = 0, val_loss = 0;      // cross entropy / mean squared error of the returned head
};

// Trains `head` on the labelled set. Classification labels must be class indices in [0, classes) with every class present at
// least once (classes.size() >= 2); regression labels must be finite. Throws std::runtime_error on bad input.
HeadReport train_esm_head(const EsmEmbeddingSet& set, const HeadOptions& options, EsmHead& head);

// Raw scores of one embedding: class logits (outputs values) or the predicted value (1 value).
void esm_head_scores(const EsmHead& head, const float* x, float* out);
// Class index of the highest logit (first one on ties); for regression heads 0.
int esm_head_class(const EsmHead& head, const float* x);
// Scores of every row of a set: [n * outputs].
std::vector<float> esm_head_predict(const EsmHead& head, const EsmEmbeddingSet& set);

void save_esm_head(const std::string& path, const EsmHead& head);
EsmHead load_esm_head(const std::string& path);

// ---- metrics --------------------------------------------------------------------------------------------------------
double accuracy_of(const std::vector<int>& predicted, const std::vector<int>& truth);
// Spearman rank correlation (Pearson on average ranks, so ties are handled); NaN when a vector is constant or shorter than 2.
double spearman_of(const std::vector<double>& a, const std::vector<double>& b);
double pearson_of(const std::vector<double>& a, const std::vector<double>& b);

}  // namespace aic::engine
