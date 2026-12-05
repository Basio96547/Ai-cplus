#pragma once
// Photo search and zero-shot classification on top of any ImageEmbedder / TextEmbedder pair (the CLIP towers in the app, hashed
// fakes in tests), so everything except the embedding itself is testable on the CPU.
//   ImageIndex            photos -> vectors in a MemoryIndex (file on disk), text queries (or a query photo) answered by cosine
//   ZeroShotClassifier    label prompts ("a photo of {}.") -> text vectors once; photos -> softmax(logit_scale * cosine) over the labels
// The two embedders must come from one model (equal tag()): their vectors are only comparable then.
#include <string>
#include <utility>
#include <vector>

#include "engine/image_embed.h"
#include "engine/memory.h"

namespace aic::engine {

struct ImageIndexOptions {
  std::string path;       // file of the index (MemoryIndex format); empty = in memory only
  bool autosave = true;   // write the file after every add / remove
  size_t batch = 8;       // photos decoded and embedded per call: bounds peak memory (decoded photos are big)
};

struct ImageItem {
  std::string id;        // unique key, shown in results (add_files uses the path as given)
  std::string caption;   // optional text stored next to the vector
  io::Image image;
};

struct ImageAddReport {
  size_t added = 0;
  std::vector<std::pair<std::string, std::string>> failed;  // path, reason: unreadable or corrupt photos are skipped, the rest is indexed
};

class ImageIndex {
 public:
  // Opens the index at options.path (created empty when the file does not exist). A file made with another model (tag) or
  // another dimension throws: the photos are not stored, so it cannot be re-indexed.
  ImageIndex(ImageEmbedder& images, TextEmbedder& texts, ImageIndexOptions options = {});

  // Embeds the photos and stores them (an existing id is replaced). Nothing changes when embedding fails.
  void add(const std::vector<ImageItem>& items);
  // Decodes the files (PNG, BMP, PNM, JPEG; JPEGs upright from their EXIF orientation) chunk by chunk and stores them under
  // their paths. A file that cannot be decoded is reported in `failed` and skipped.
  ImageAddReport add_files(const std::vector<std::string>& paths);

  std::vector<MemoryHit> search_text(const std::string& query, size_t k = 5, float min_score = -2.0f);
  std::vector<MemoryHit> search_image(const io::Image& query, size_t k = 5, float min_score = -2.0f);

  bool remove(const std::string& id);
  void clear();
  void save() const;  // no-op without a path
  size_t size() const { return index_.size(); }
  bool contains(const std::string& id) const { return index_.contains(id); }
  const std::string& tag() const { return index_.tag(); }
  const MemoryIndex& memory() const { return index_; }

 private:
  void store(const std::vector<std::string>& ids, const std::vector<std::string>& captions, const std::vector<std::vector<float>>& vecs);
  ImageEmbedder& images_;
  TextEmbedder& texts_;
  ImageIndexOptions opt_;
  MemoryIndex index_;
};

class ZeroShotClassifier {
 public:
  struct Score {
    size_t index = 0;    // position in the label list
    std::string label;
    float prob = 0;      // softmax over all labels of logit_scale * cosine
    float cosine = 0;
  };
  // Every label is put into each template at "{}" ("a photo of {}."); with several templates the unit-length text vectors are
  // averaged and normalised again (the prompt ensembling of the CLIP paper). Throws std::invalid_argument for no labels, an
  // empty template list, or a template without "{}".
  ZeroShotClassifier(ImageEmbedder& images, TextEmbedder& texts, std::vector<std::string> labels, std::vector<std::string> templates = {"a photo of {}."});

  std::vector<std::vector<float>> probabilities(const std::vector<io::Image>& images);  // one row of labels.size() per image
  std::vector<std::vector<Score>> classify(const std::vector<io::Image>& images, size_t topk);  // best first, ties keep label order
  const std::vector<std::string>& labels() const { return labels_; }

 private:
  ImageEmbedder& images_;
  std::vector<std::string> labels_;
  std::vector<std::vector<float>> label_vecs_;  // unit length
};

}  // namespace aic::engine
