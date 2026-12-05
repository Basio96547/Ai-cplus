// aic:cpu-only (no OpenCL: linked into the CPU test suite)
#include "engine/semantic_memory.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace aic::engine {

namespace {
// Embeds `texts` in batches of `batch`, validating what the embedder returns so a bad embedder cannot corrupt the index.
std::vector<std::vector<float>> embed_all(TextEmbedder& e, const std::vector<std::string>& texts, const std::string& prefix, size_t batch) {
  std::vector<std::vector<float>> out;
  out.reserve(texts.size());
  batch = std::max<size_t>(batch, 1);
  for (size_t i = 0; i < texts.size(); i += batch) {
    const std::vector<std::string> part(texts.begin() + static_cast<std::ptrdiff_t>(i), texts.begin() + static_cast<std::ptrdiff_t>(std::min(texts.size(), i + batch)));
    std::vector<std::vector<float>> v = e.embed(part, prefix);
    if (v.size() != part.size()) throw std::runtime_error("embedder returned " + std::to_string(v.size()) + " vectors for " + std::to_string(part.size()) + " texts");
    for (auto& x : v) {
      if (x.size() != static_cast<size_t>(e.dim())) throw std::runtime_error("embedder returned a vector of the wrong size");
      out.push_back(std::move(x));
    }
  }
  return out;
}
}  // namespace

std::string SemanticMemory::current_tag() const {
  // the passage prefix changes the stored vectors, so it is part of their identity (the query prefix only acts at search time)
  return embedder_.tag() + "|passage=" + opt_.passage_prefix;
}

SemanticMemory::SemanticMemory(TextEmbedder& embedder, MemoryOptions options, bool reindex_on_mismatch)
    : embedder_(embedder), opt_(std::move(options)), index_(embedder.dim()) {
  if (!opt_.path.empty() && std::filesystem::exists(opt_.path)) {
    MemoryIndex loaded = MemoryIndex::load(opt_.path);
    if (loaded.tag() == current_tag() && loaded.dim() == embedder_.dim()) {
      index_ = std::move(loaded);
      return;
    }
    if (!reindex_on_mismatch)
      throw std::runtime_error(opt_.path + " was made with a different embedding model or settings (\"" + loaded.tag() + "\" instead of \"" + current_tag() +
                               "\"): open it with re-indexing to embed the stored texts again");
    std::vector<std::string> ids, texts;
    for (size_t i = 0; i < loaded.size(); ++i) {
      ids.push_back(loaded.id_at(i));
      texts.push_back(loaded.text_at(i));
    }
    index_.set_tag(current_tag());
    std::vector<std::vector<float>> vecs = embed_all(embedder_, texts, opt_.passage_prefix, opt_.batch);
    for (size_t i = 0; i < ids.size(); ++i) index_.add(ids[i], texts[i], vecs[i]);
    save();
    return;
  }
  index_.set_tag(current_tag());
}

void SemanticMemory::add(const std::vector<Item>& items) {
  if (items.empty()) return;
  std::vector<std::string> texts;
  texts.reserve(items.size());
  for (const Item& it : items) texts.push_back(it.text);
  std::vector<std::vector<float>> vecs = embed_all(embedder_, texts, opt_.passage_prefix, opt_.batch);
  // validate every vector before touching the index, so a bad one cannot leave a half-applied batch
  MemoryIndex staged = index_;
  for (size_t i = 0; i < items.size(); ++i) staged.add(items[i].id, items[i].text, vecs[i]);
  index_ = std::move(staged);
  if (opt_.autosave) save();
}

std::vector<MemoryHit> SemanticMemory::search(const std::string& query, size_t k, float min_score) {
  if (index_.size() == 0) return {};
  std::vector<std::vector<float>> q = embed_all(embedder_, {query}, opt_.query_prefix, 1);
  return index_.search(q[0], k, min_score);
}

bool SemanticMemory::remove(const std::string& id) {
  const bool removed = index_.remove(id);
  if (removed && opt_.autosave) save();
  return removed;
}

void SemanticMemory::clear() {
  index_.clear();
  if (opt_.autosave) save();
}

void SemanticMemory::reindex() {
  std::vector<std::string> ids, texts;
  for (size_t i = 0; i < index_.size(); ++i) {
    ids.push_back(index_.id_at(i));
    texts.push_back(index_.text_at(i));
  }
  std::vector<std::vector<float>> vecs = embed_all(embedder_, texts, opt_.passage_prefix, opt_.batch);
  MemoryIndex fresh(embedder_.dim());
  fresh.set_tag(current_tag());
  for (size_t i = 0; i < ids.size(); ++i) fresh.add(ids[i], texts[i], vecs[i]);
  index_ = std::move(fresh);
  if (opt_.autosave) save();
}

void SemanticMemory::save() const {
  if (!opt_.path.empty()) index_.save(opt_.path);
}

}  // namespace aic::engine
