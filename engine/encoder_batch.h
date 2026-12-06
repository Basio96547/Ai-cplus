#pragma once
// Which examples go into one batch of encoder fine-tuning (engine/encoder_train.h).
//
// Classification and NER take the next examples of a shuffled order. A contrastive batch is different: its loss treats every other row
// as a negative, and the encoder has no dropout, so two texts that tokenize to the same ids embed to exactly the same vector. Such a
// text in two rows is a "negative" with cosine 1 that nothing can push apart: the loss cannot fall below a floor and the model is
// taught to separate identical inputs. The same text is therefore never allowed twice in a batch, in ANY role:
//   anchor / anchor and positive / positive      (the same text with two different partners)
//   anchor / positive of another pair            (chains (A,B),(B,C); both directions of a paraphrase (A,B),(B,A))
//   hard negative / anchor or positive of another pair, and a pair's own hard negative equal to its anchor or positive
// Two pairs may share a hard negative: it is a negative for every row either way.
// Texts are compared as the token ids the encoder sees (after cutting to seq), not as strings: "a  b" and "a b" are the same input.
#include <cstddef>
#include <set>
#include <vector>

#include "engine/encoder_data.h"

namespace aic::engine {

// One pair as ids of distinct token sequences (the same sequence has the same id everywhere in the data set); n = -1: no hard negative.
struct PairKeys {
  int a = 0, p = 0, n = -1;
};

// A pair whose hard negative is its own anchor or positive can never be trained on (its "negative" is a copy of what it must match).
inline bool pair_is_degenerate(const PairKeys& k) { return k.n >= 0 && (k.n == k.a || k.n == k.p); }

// The pairs of one batch and the texts they use.
class PairBatch {
 public:
  bool add(const PairKeys& k);  // false (nothing changes) when the pair has a text that is already in the batch in a conflicting role
  size_t size() const { return size_; }

 private:
  std::set<int> text_;  // anchors and positives
  std::set<int> neg_;   // hard negatives
  size_t size_ = 0;
};

// Splits `items` (indices into `keys`) into batches of at most max_size pairs without a shared text, first fit: an item goes into the
// first batch it fits. Data without shared texts gives consecutive chunks of max_size, in order (what evaluation always did).
std::vector<std::vector<size_t>> split_into_batches(const std::vector<size_t>& items, size_t max_size, const std::vector<PairKeys>& keys);

// An endless stream of batches over a shuffled order of examples: when the order is used up it is shuffled again. With `keys` (the
// contrastive task) a pair that conflicts with the batch built so far is skipped (it comes up again in a later batch). Every batch has
// exactly `batch` examples; next() throws std::runtime_error when the data cannot form one.
class BatchSampler {
 public:
  // `order` is shuffled once here with `rng`. `keys` is indexed like the examples and must outlive the sampler; null: no constraint.
  BatchSampler(std::vector<size_t> order, size_t batch, const std::vector<PairKeys>* keys, Rng& rng);
  std::vector<size_t> next(Rng& rng);

 private:
  std::vector<size_t> order_;
  size_t batch_, cursor_ = 0;
  const std::vector<PairKeys>* keys_;
};

}  // namespace aic::engine
