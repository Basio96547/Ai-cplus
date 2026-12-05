#pragma once
// Semantic memory of the app: remembers texts and finds the ones closest in meaning to a question.
// Sits on MemoryIndex (vectors on disk) and any TextEmbedder (the BERT encoder on the GPU in the app, a fake in
// tests), so everything but the embedding itself is testable on the CPU.
#include <memory>
#include <string>
#include <vector>

#include "engine/memory.h"

namespace aic::engine {

class TextEmbedder {
 public:
  virtual ~TextEmbedder() = default;
  virtual int dim() const = 0;
  // Identifies model + settings (e.g. "multilingual-e5-small|384|12|128"). Vectors with different tags are not comparable.
  virtual std::string tag() const = 0;
  // One vector per text, in order. `prefix` is prepended to every text (e5 models: "query: " / "passage: ").
  virtual std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string& prefix) = 0;
};

struct MemoryOptions {
  std::string path;                  // file of the memory; empty = in memory only
  std::string query_prefix, passage_prefix;
  bool autosave = true;              // write the file after every add / remove
  size_t batch = 16;                 // texts embedded per call (bounds peak memory)
};

class SemanticMemory {
 public:
  struct Item { std::string id, text; };

  // Opens the memory at options.path (created empty when the file does not exist). A file made with another
  // embedding model or passage prefix throws, unless reindex_on_mismatch: then every stored text is embedded again.
  SemanticMemory(TextEmbedder& embedder, MemoryOptions options, bool reindex_on_mismatch = false);

  // Embeds the items as passages (in batches) and stores them; an existing id is replaced. Nothing changes if
  // embedding fails. Saves afterwards when autosave is on.
  void add(const std::vector<Item>& items);
  std::vector<MemoryHit> search(const std::string& query, size_t k = 5, float min_score = -2.0f);
  bool remove(const std::string& id);
  void clear();
  void reindex();                    // embed every stored text again with the current embedder
  void save() const;                 // no-op without a path

  size_t size() const { return index_.size(); }
  bool contains(const std::string& id) const { return index_.contains(id); }
  const std::string& tag() const { return index_.tag(); }

 private:
  std::string current_tag() const;
  TextEmbedder& embedder_;
  MemoryOptions opt_;
  MemoryIndex index_;
};

}  // namespace aic::engine
