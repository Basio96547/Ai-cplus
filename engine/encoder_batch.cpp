// aic:cpu-only
#include "engine/encoder_batch.h"

#include <stdexcept>
#include <string>

namespace aic::engine {

bool PairBatch::add(const PairKeys& k) {
  const auto in_text = [&](int t) { return text_.count(t) != 0; };
  const auto in_neg = [&](int t) { return neg_.count(t) != 0; };
  if (in_text(k.a) || in_text(k.p) || in_neg(k.a) || in_neg(k.p)) return false;  // anchor / positive: another row has it as anchor, positive or hard negative
  if (k.n >= 0 && (in_text(k.n) || k.n == k.a || k.n == k.p)) return false;      // hard negative: another row (or this pair) has it as anchor or positive
  text_.insert(k.a);
  text_.insert(k.p);
  if (k.n >= 0) neg_.insert(k.n);
  ++size_;
  return true;
}

std::vector<std::vector<size_t>> split_into_batches(const std::vector<size_t>& items, size_t max_size, const std::vector<PairKeys>& keys) {
  std::vector<std::vector<size_t>> out;
  std::vector<PairBatch> open;
  for (size_t i : items) {
    bool placed = false;
    for (size_t b = 0; b < out.size() && !placed; ++b)
      if (out[b].size() < max_size && open[b].add(keys.at(i))) { out[b].push_back(i); placed = true; }
    if (placed) continue;
    out.push_back({i});  // a new batch takes the pair even when it conflicts with itself (callers drop such pairs beforehand)
    open.emplace_back();
    open.back().add(keys.at(i));
  }
  return out;
}

BatchSampler::BatchSampler(std::vector<size_t> order, size_t batch, const std::vector<PairKeys>* keys, Rng& rng) : order_(std::move(order)), batch_(batch), keys_(keys) {
  rng.shuffle(order_);
}

std::vector<size_t> BatchSampler::next(Rng& rng) {
  if (order_.empty()) throw std::runtime_error("no training examples");
  std::vector<size_t> idx;
  const auto draw = [&] {
    if (cursor_ >= order_.size()) { rng.shuffle(order_); cursor_ = 0; }
    return order_[cursor_++];
  };
  if (!keys_) {
    while (idx.size() < batch_) idx.push_back(draw());
    return idx;
  }
  // Taking the pairs that fit, one after the other, can end in a batch that is too small although a full one exists (a chain of pairs
  // (A,B),(B,C),... has batches of half its length, and a bad first choice blocks that). One pass over the order that does not fill the
  // batch is therefore thrown away and tried again with a new shuffle; a few dozen random tries find any batch that is not nearly the
  // largest possible one.
  constexpr int kAttempts = 32;
  for (int attempt = 0; attempt < kAttempts; ++attempt) {
    if (attempt > 0) { rng.shuffle(order_); cursor_ = 0; }
    idx.clear();
    PairBatch used;
    for (size_t scanned = 0; idx.size() < batch_ && scanned < order_.size(); ++scanned) {
      const size_t i = draw();
      if (used.add(keys_->at(i))) idx.push_back(i);  // a pair that shares a text with the batch waits for another batch
    }
    if (idx.size() == batch_) return idx;
  }
  throw std::runtime_error("cannot assemble a batch of " + std::to_string(batch_) +
                           " pairs in which no text occurs twice (as anchor, positive or hard negative): the training pairs share texts with each other too much; lower --batch or remove the overlap");
}

}  // namespace aic::engine
