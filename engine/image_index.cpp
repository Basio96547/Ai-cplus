// aic:cpu-only (no OpenCL: linked into the CPU test suite)
#include "engine/image_index.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <stdexcept>

#include "io/image_decode.h"

namespace aic::engine {

namespace {

void unit(std::vector<float>& v) {
  double ss = 0;
  for (float x : v) ss += static_cast<double>(x) * x;
  if (!(ss > 0) || !std::isfinite(ss)) throw std::runtime_error("an embedding is zero or not finite");
  const double inv = 1.0 / std::sqrt(ss);
  for (float& x : v) x = static_cast<float>(x * inv);
}

// Why a vector cannot be stored (empty when it can).
std::string bad_vector(const std::vector<float>& v, int dim) {
  if (static_cast<int>(v.size()) != dim) return "image index: the embedder returned a vector of the wrong dimension";
  double ss = 0;
  for (float x : v) {
    if (!std::isfinite(x)) return "image index: the embedder returned a non-finite value";
    ss += static_cast<double>(x) * x;
  }
  if (!(ss > 0)) return "image index: the embedder returned a zero vector";
  return "";
}

void check_embedders(const ImageEmbedder& images, const TextEmbedder& texts) {
  if (images.dim() != texts.dim()) throw std::invalid_argument("image index: the image and text embedders have different dimensions");
  if (images.tag() != texts.tag()) throw std::invalid_argument("image index: the image and text embedders come from different models (" + images.tag() + " / " + texts.tag() + ")");
}

}  // namespace

ImageIndex::ImageIndex(ImageEmbedder& images, TextEmbedder& texts, ImageIndexOptions options)
    : images_(images), texts_(texts), opt_(std::move(options)), index_((check_embedders(images, texts), images.dim())) {
  if (opt_.batch < 1) throw std::invalid_argument("image index: batch must be at least 1");
  index_.set_tag(images_.tag());
  if (!opt_.path.empty() && std::filesystem::exists(opt_.path)) {
    MemoryIndex loaded = MemoryIndex::load(opt_.path);
    if (loaded.dim() != index_.dim() || loaded.tag() != index_.tag())
      throw std::runtime_error("image index " + opt_.path + " was built with another model (" + loaded.tag() + ", dimension " + std::to_string(loaded.dim()) +
                               "), this one is " + index_.tag() + ": the photos are not stored, so it cannot be re-indexed; use another file");
    index_ = std::move(loaded);
  }
}

void ImageIndex::store(const std::vector<std::string>& ids, const std::vector<std::string>& captions, const std::vector<std::vector<float>>& vecs) {
  if (vecs.size() != ids.size()) throw std::runtime_error("image index: the embedder returned " + std::to_string(vecs.size()) + " vectors for " + std::to_string(ids.size()) + " photos");
  // all-or-nothing: validate every vector before touching the index
  for (const auto& v : vecs) {
    const std::string why = bad_vector(v, index_.dim());
    if (!why.empty()) throw std::runtime_error(why);
  }
  for (size_t i = 0; i < ids.size(); ++i) index_.add(ids[i], captions[i].empty() ? ids[i] : captions[i], vecs[i]);
}

void ImageIndex::add(const std::vector<ImageItem>& items) {
  if (items.empty()) return;
  for (const ImageItem& it : items)
    if (it.id.empty()) throw std::invalid_argument("image index: an id must not be empty");
  std::vector<std::string> ids, captions;
  std::vector<std::vector<float>> vecs;
  for (size_t at = 0; at < items.size(); at += opt_.batch) {
    const size_t end = std::min(items.size(), at + opt_.batch);
    std::vector<io::Image> part;
    for (size_t i = at; i < end; ++i) { part.push_back(items[i].image); ids.push_back(items[i].id); captions.push_back(items[i].caption); }
    for (auto& v : images_.embed_images(part)) vecs.push_back(std::move(v));
  }
  store(ids, captions, vecs);
  if (opt_.autosave) save();
}

ImageAddReport ImageIndex::add_files(const std::vector<std::string>& paths) {
  ImageAddReport report;
  using Clock = std::chrono::steady_clock;
  Clock::time_point last_save = Clock::now();
  bool unsaved = false;
  auto write = [&] {
    if (unsaved && opt_.autosave) save();
    unsaved = false;
    last_save = Clock::now();
  };
  try {
    for (size_t at = 0; at < paths.size(); at += opt_.batch) {
      std::vector<io::Image> part;
      std::vector<std::string> names;
      for (size_t i = at; i < std::min(paths.size(), at + opt_.batch); ++i) {
        try {
          part.push_back(io::decode_image_file(paths[i]));
          names.push_back(paths[i]);
        } catch (const std::exception& e) {
          report.failed.emplace_back(paths[i], e.what());
        }
      }
      // a photo the image processor refuses is taken out and the rest embedded; any other failure leaves this call (below)
      std::vector<std::vector<float>> vecs = run_without_rejected(part, names, report.failed, [&](const std::vector<io::Image>& imgs) { return images_.embed_images(imgs); });
      if (vecs.size() != names.size()) throw std::runtime_error("image index: the embedder returned " + std::to_string(vecs.size()) + " vectors for " + std::to_string(names.size()) + " photos");
      std::vector<std::string> ids, captions;
      std::vector<std::vector<float>> good;
      for (size_t k = 0; k < names.size(); ++k) {
        const std::string why = bad_vector(vecs[k], index_.dim());
        if (!why.empty()) { report.failed.emplace_back(names[k], why); continue; }
        ids.push_back(names[k]);
        captions.emplace_back();
        good.push_back(std::move(vecs[k]));
      }
      store(ids, captions, good);  // this batch is in the index now, whatever happens to the next one
      report.added += ids.size();
      if (!ids.empty()) unsaved = true;
      if (unsaved && std::chrono::duration<double>(Clock::now() - last_save).count() >= opt_.checkpoint_seconds) write();
    }
  } catch (...) {
    try { write(); } catch (...) {}  // keep what was embedded before the failure; the original error is the one to report
    throw;
  }
  write();
  return report;
}

std::vector<std::string> ImageIndex::ids() const {
  std::vector<std::string> out;
  out.reserve(index_.size());
  for (size_t i = 0; i < index_.size(); ++i) out.push_back(index_.id_at(i));
  return out;
}

std::vector<float> ImageIndex::vector_at(size_t i) const { return index_.vector_at(i); }

std::vector<MemoryHit> ImageIndex::search_text(const std::string& query, size_t k, float min_score) {
  if (k == 0 || index_.size() == 0) return {};
  const auto v = texts_.embed({query}, "");
  if (v.size() != 1) throw std::runtime_error("image index: the text embedder did not return one vector");
  return index_.search(v[0], k, min_score);
}

std::vector<MemoryHit> ImageIndex::search_image(const io::Image& query, size_t k, float min_score) {
  if (k == 0 || index_.size() == 0) return {};
  const auto v = images_.embed_images({query});
  if (v.size() != 1) throw std::runtime_error("image index: the image embedder did not return one vector");
  return index_.search(v[0], k, min_score);
}

bool ImageIndex::remove(const std::string& id) {
  const bool removed = index_.remove(id);
  if (removed && opt_.autosave) save();
  return removed;
}

void ImageIndex::clear() {
  index_.clear();
  if (opt_.autosave) save();
}

void ImageIndex::save() const {
  if (!opt_.path.empty()) index_.save(opt_.path);
}

ZeroShotClassifier::ZeroShotClassifier(ImageEmbedder& images, TextEmbedder& texts, std::vector<std::string> labels, std::vector<std::string> templates)
    : images_(images), labels_(std::move(labels)) {
  check_embedders(images, texts);
  if (!std::isfinite(images.logit_scale()) || !(images.logit_scale() > 0)) throw std::runtime_error("zero-shot: the model's logit_scale is not a usable factor (" + std::to_string(images.logit_scale()) + ")");
  if (labels_.empty() || labels_.size() > 100000) throw std::invalid_argument("zero-shot: give between 1 and 100000 labels");
  if (templates.empty()) throw std::invalid_argument("zero-shot: give at least one prompt template");
  for (const std::string& t : templates)
    if (t.find("{}") == std::string::npos) throw std::invalid_argument("zero-shot: the template \"" + t + "\" has no {} for the label");
  std::vector<std::string> prompts;
  for (const std::string& l : labels_)
    for (const std::string& t : templates) {
      std::string p = t;
      for (size_t at = p.find("{}"); at != std::string::npos; at = p.find("{}", at + l.size())) p.replace(at, 2, l);
      prompts.push_back(std::move(p));
    }
  const auto vecs = texts.embed(prompts, "");
  if (vecs.size() != prompts.size()) throw std::runtime_error("zero-shot: the text embedder returned the wrong number of vectors");
  for (size_t i = 0; i < labels_.size(); ++i) {
    std::vector<float> mean(static_cast<size_t>(images.dim()), 0.0f);
    for (size_t t = 0; t < templates.size(); ++t) {
      std::vector<float> v = vecs[i * templates.size() + t];
      if (v.size() != mean.size()) throw std::runtime_error("zero-shot: a text vector has the wrong dimension");
      unit(v);
      for (size_t d = 0; d < mean.size(); ++d) mean[d] += v[d];
    }
    unit(mean);
    label_vecs_.push_back(std::move(mean));
  }
}

std::vector<std::vector<float>> ZeroShotClassifier::probabilities(const std::vector<io::Image>& images) {
  std::vector<std::vector<float>> out;
  if (images.empty()) return out;
  const auto vecs = images_.embed_images(images);
  if (vecs.size() != images.size()) throw std::runtime_error("zero-shot: the image embedder returned the wrong number of vectors");
  const double scale = images_.logit_scale();
  for (std::vector<float> v : vecs) {
    unit(v);
    std::vector<double> logits(labels_.size());
    double mx = -INFINITY;
    for (size_t l = 0; l < labels_.size(); ++l) {
      double dot = 0;
      for (size_t d = 0; d < v.size(); ++d) dot += static_cast<double>(v[d]) * label_vecs_[l][d];
      logits[l] = scale * dot;
      mx = std::max(mx, logits[l]);
    }
    double sum = 0;
    for (double& x : logits) { x = std::exp(x - mx); sum += x; }
    std::vector<float> row(labels_.size());
    for (size_t l = 0; l < labels_.size(); ++l) row[l] = static_cast<float>(logits[l] / sum);
    out.push_back(std::move(row));
  }
  return out;
}

std::vector<std::vector<ZeroShotClassifier::Score>> ZeroShotClassifier::classify(const std::vector<io::Image>& images, size_t topk) {
  if (images.empty()) return {};
  return classify_vectors(images_.embed_images(images), topk);
}

std::vector<std::vector<ZeroShotClassifier::Score>> ZeroShotClassifier::classify_vectors(const std::vector<std::vector<float>>& image_vectors, size_t topk) {
  std::vector<std::vector<Score>> out;
  const double scale = images_.logit_scale();
  for (std::vector<float> v : image_vectors) {
    if (v.size() != label_vecs_[0].size()) throw std::runtime_error("zero-shot: an image vector has the wrong dimension");
    unit(v);
    std::vector<Score> s(labels_.size());
    std::vector<double> logits(labels_.size());
    double mx = -INFINITY;
    for (size_t l = 0; l < labels_.size(); ++l) {
      double dot = 0;
      for (size_t d = 0; d < v.size(); ++d) dot += static_cast<double>(v[d]) * label_vecs_[l][d];
      s[l].index = l;
      s[l].label = labels_[l];
      s[l].cosine = static_cast<float>(dot);
      logits[l] = scale * dot;
      mx = std::max(mx, logits[l]);
    }
    double sum = 0;
    for (double& x : logits) { x = std::exp(x - mx); sum += x; }
    for (size_t l = 0; l < labels_.size(); ++l) s[l].prob = static_cast<float>(logits[l] / sum);
    std::stable_sort(s.begin(), s.end(), [](const Score& a, const Score& b) { return a.prob > b.prob; });
    if (s.size() > topk) s.resize(topk);
    out.push_back(std::move(s));
  }
  return out;
}

}  // namespace aic::engine
