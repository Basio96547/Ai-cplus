#pragma once
// Semantic memory: a small persistent store of (id, text, embedding) with cosine-similarity search.
// Brute force on purpose: a phone's memory holds hundreds to a few thousand items, where one pass over
// contiguous floats (a few MB) beats any index structure in code size, build time and failure modes.
// Vectors are L2-normalised on insertion, so a search is one dot product per item.
// Not thread-safe: callers (the C API) serialise access.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aic::engine {

struct MemoryHit {
  std::string id, text;
  float score = 0;  // cosine similarity in [-1, 1]
};

class MemoryIndex {
 public:
  explicit MemoryIndex(int dim);  // dim in [1, 65536]

  int dim() const { return dim_; }
  // Opaque label of the embedding model + settings that produced the vectors. Vectors from different models are
  // not comparable even when the dimension matches (MiniLM and e5-small are both 384), so the engine stores a
  // label and refuses to mix; the stored texts allow re-embedding with the new model.
  const std::string& tag() const { return tag_; }
  void set_tag(std::string tag) { tag_ = std::move(tag); }
  size_t size() const { return ids_.size(); }
  bool contains(const std::string& id) const { return find(id) != kNone; }
  // Items in insertion order (for re-embedding or export); i < size().
  const std::string& id_at(size_t i) const { return ids_.at(i); }
  const std::string& text_at(size_t i) const { return texts_.at(i); }
  std::vector<float> vector_at(size_t i) const {  // the stored (unit-length) vector of item i
    if (i >= ids_.size()) throw std::out_of_range("memory index: no such item");
    return std::vector<float>(vecs_.begin() + static_cast<std::ptrdiff_t>(i * static_cast<size_t>(dim_)), vecs_.begin() + static_cast<std::ptrdiff_t>((i + 1) * static_cast<size_t>(dim_)));
  }

  // Adds an item, or replaces the text and vector of the item with the same id (its position is kept).
  // Throws std::invalid_argument for a wrong dimension, a non-finite value or an all-zero vector.
  void add(const std::string& id, const std::string& text, const std::vector<float>& vec);
  bool remove(const std::string& id);  // false when the id is unknown
  void clear();

  // The k most similar items, best first (ties keep insertion order). min_score drops weaker hits.
  std::vector<MemoryHit> search(const std::vector<float>& query, size_t k, float min_score = -2.0f) const;

  // File format: "AICMEM2\n", u32 dim, u32 tag_len, tag, u64 count, then per item u32 id_len, id, u32 text_len,
  // text and dim little-endian float32. save() writes a temporary file and renames it, so a crash never leaves half a file.
  void save(const std::string& path) const;
  static MemoryIndex load(const std::string& path);  // throws std::runtime_error with a readable reason

 private:
  static constexpr size_t kNone = static_cast<size_t>(-1);
  size_t find(const std::string& id) const;
  static std::vector<float> normalised(const std::vector<float>& v, int dim);

  int dim_;
  std::string tag_;
  std::vector<std::string> ids_, texts_;
  std::unordered_map<std::string, size_t> pos_;  // id -> row
  std::vector<float> vecs_;  // size() * dim_, row-major
};

}  // namespace aic::engine
