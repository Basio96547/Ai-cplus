// aic:cpu-only (no OpenCL: linked into the CPU test suite; the device comes in through the RunnerFactory)
#include "engine/vit_classify.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>

#include "engine/model_tag.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

struct VitClassifier::Impl {
  RunnerFactory factory;
  std::string dir;
  VitOptions opt;
  nn::VitConfig cfg;
  io::ImageProcessorConfig proc;
  bool proc_from_file = false;
  io::SafetensorsFile st;
  std::string prefix;  // "" | "vit." | "deit." : how this checkpoint names the encoder
  int batch = 0;            // images per run: opt.batch, or the automatic choice
  uint64_t weights_fp = 0;  // SafetensorsFile::fingerprint
  std::unique_ptr<nn::VitModel> model;
  std::unique_ptr<GraphRunner> runner;

  static std::string weights_path(const std::string& d) {
    if (fs::exists(d + "/model.safetensors")) return d + "/model.safetensors";
    if (fs::exists(d + "/pytorch_model.bin"))
      throw std::runtime_error(d + " has pytorch_model.bin but no model.safetensors: the engine reads safetensors only (a pickle file is code, not data). "
                               "Convert once on a computer with python: from transformers import AutoModelForImageClassification; "
                               "AutoModelForImageClassification.from_pretrained('" + d + "').save_pretrained('" + d + "', safe_serialization=True)");
    throw std::runtime_error(d + "/model.safetensors not found");
  }

  Impl(RunnerFactory f, const std::string& d, VitOptions o) : factory(std::move(f)), dir(d), opt(o), cfg(nn::read_vit_config(d)), st(weights_path(d)) {
    if (!factory) throw std::invalid_argument("vit: no runner factory");
    if (opt.batch < 0 || opt.batch > 256) throw std::invalid_argument("vit: batch must be in [0, 256] (0 = automatic)");
    weights_fp = st.fingerprint();
    bool found = false;
    for (const char* p : {"", "vit.", "deit."})
      if (st.has(std::string(p) + "embeddings.cls_token")) { prefix = p; found = true; break; }
    if (!found) throw std::runtime_error(dir + "/model.safetensors has no embeddings.cls_token (is this a ViT / DeiT checkpoint?)");
    cfg.pooler = cfg.pooler && st.has(prefix + "pooler.dense.weight");
    if (cfg.num_labels > 0 && !st.has("classifier.weight") && !(cfg.teacher_heads && st.has("cls_classifier.weight")))
      throw std::runtime_error(dir + "/model.safetensors has no classifier head although config.json lists labels");
    batch = opt.batch > 0 ? opt.batch : nn::aligned_batch(cfg.tokens(), 4);
    cfg.batch = batch;
    proc = io::read_image_processor_config(dir, io::ProcessorFamily::Vit, cfg.image, &proc_from_file);
  }

  nn::VitModel& built() {
    if (model) return *model;
    auto m = std::make_unique<nn::VitModel>(nn::build_vit(cfg));
    std::vector<int> keep = {m->cls};
    if (m->pooled >= 0) keep.push_back(m->pooled);
    if (m->logits >= 0) keep.push_back(m->logits);
    runner = factory(m->g, keep);
    // the encoder tensors carry the "vit." / "deit." prefix, the heads do not
    std::map<std::string, int> body, heads;
    for (const auto& [name, id] : m->params) {
      const bool head = name.rfind("classifier", 0) == 0 || name.rfind("cls_classifier", 0) == 0 || name.rfind("distillation_classifier", 0) == 0;
      (head ? heads : body)[name] = id;
    }
    load_runner_params(st, prefix, m->g, body, *runner);
    load_runner_params(st, "", m->g, heads, *runner);
    model = std::move(m);
    return *model;
  }

  // Rows of the kept node `pick` for every pixel tensor.
  std::vector<std::vector<float>> run(const std::vector<Tensor>& px, bool want_logits) {
    std::vector<std::vector<float>> out;
    if (px.empty()) return out;
    const int64_t C = cfg.channels, S = cfg.image;
    for (const Tensor& t : px)
      if (t.shape() != std::vector<int64_t>{C, S, S})
        throw std::invalid_argument("vit: pixel_values must be [" + std::to_string(C) + ", " + std::to_string(S) + ", " + std::to_string(S) + "]");
    if (want_logits && cfg.num_labels == 0) throw std::runtime_error(dir + " has no classifier head: use features()");
    nn::VitModel& m = built();
    const int node = want_logits ? m.logits : (m.pooled >= 0 ? m.pooled : m.cls);
    const size_t per = static_cast<size_t>(C * S * S), B = static_cast<size_t>(batch);
    for (size_t at = 0; at < px.size(); at += B) {
      const size_t n = std::min(B, px.size() - at);
      Tensor in({static_cast<int64_t>(B), C, S, S}, 0.0f);
      for (size_t k = 0; k < n; ++k) std::memcpy(in.data() + k * per, px[at + k].data(), per * sizeof(float));
      runner->set_input(m.pixels, in);
      runner->set_input(m.lens, Tensor({static_cast<int64_t>(B)}, static_cast<float>(cfg.tokens())));
      runner->run();
      const Tensor r = runner->read(node);
      const size_t W = r.numel() / B;
      for (size_t k = 0; k < n; ++k) out.emplace_back(r.data() + k * W, r.data() + (k + 1) * W);
    }
    return out;
  }

  std::vector<Tensor> preprocess(const std::vector<io::Image>& images) const {
    std::vector<Tensor> px;
    px.reserve(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
      try {
        px.push_back(io::process_image(images[i], proc));
      } catch (const std::exception& e) {
        throw ImageRejected(i, e.what());  // a photo the processor refuses: only this one
      }
      if (px.back().shape() != std::vector<int64_t>{cfg.channels, cfg.image, cfg.image})
        throw std::runtime_error("vit: the image processor produces " + std::to_string(px.back().dim(2)) + "x" + std::to_string(px.back().dim(1)) +
                                 " pixels but the model takes " + std::to_string(cfg.image) + "x" + std::to_string(cfg.image) + " (check preprocessor_config.json)");
    }
    return px;
  }
};

VitClassifier::VitClassifier(RunnerFactory factory, const std::string& model_dir, VitOptions options)
    : p_(std::make_unique<Impl>(std::move(factory), model_dir, options)) {}
VitClassifier::~VitClassifier() = default;
const nn::VitConfig& VitClassifier::config() const { return p_->cfg; }
const io::ImageProcessorConfig& VitClassifier::processor() const { return p_->proc; }
bool VitClassifier::processor_from_file() const { return p_->proc_from_file; }
bool VitClassifier::has_classifier() const { return p_->cfg.num_labels > 0; }

int VitClassifier::batch() const { return p_->batch; }

std::string VitClassifier::tag() const {
  const Impl& m = *p_;
  const nn::VitConfig& c = m.cfg;
  char cfg[256];
  std::snprintf(cfg, sizeof cfg, "%d,%d,%d,%d,%d,%d,%d,%.9g,%d,%d,%d,%d,%d,%d,%d", c.hidden, c.layers, c.heads, c.inter, c.image, c.patch, c.channels, static_cast<double>(c.ln_eps),
                static_cast<int>(c.act), c.qkv_bias, c.num_labels, c.pooler, c.pooler_size, c.special_tokens, c.teacher_heads);
  const uint64_t settings = tag_hash(io::describe_image_processor(m.proc), tag_hash(cfg));
  return "vit|" + std::to_string(c.hidden) + "x" + std::to_string(c.layers) + "p" + std::to_string(c.patch) + "|w" + tag_hex(m.weights_fp) + "|s" + tag_hex(settings);
}

std::vector<std::vector<float>> VitClassifier::logits_pixels(const std::vector<Tensor>& px) { return p_->run(px, true); }
std::vector<std::vector<float>> VitClassifier::features_pixels(const std::vector<Tensor>& px) { return p_->run(px, false); }

namespace {
// Preprocessing is per chunk of images: decoded photos are big, tensors are not.
template <class F> std::vector<std::vector<float>> chunked(const std::vector<io::Image>& images, size_t chunk, const VitClassifier::Impl& impl, F run) {
  std::vector<std::vector<float>> out;
  for (size_t at = 0; at < images.size(); at += chunk) {
    const std::vector<io::Image> part(images.begin() + static_cast<std::ptrdiff_t>(at), images.begin() + static_cast<std::ptrdiff_t>(std::min(images.size(), at + chunk)));
    std::vector<Tensor> px;
    try {
      px = impl.preprocess(part);
    } catch (const ImageRejected& r) {
      throw ImageRejected(at + r.index(), r.what());  // the position in the whole list, not in the chunk
    }
    for (auto& v : run(px)) out.push_back(std::move(v));
  }
  return out;
}
}  // namespace

std::vector<std::vector<float>> VitClassifier::logits(const std::vector<io::Image>& images) {
  return chunked(images, static_cast<size_t>(p_->batch), *p_, [&](const std::vector<Tensor>& px) { return p_->run(px, true); });
}
std::vector<std::vector<float>> VitClassifier::features(const std::vector<io::Image>& images) {
  return chunked(images, static_cast<size_t>(p_->batch), *p_, [&](const std::vector<Tensor>& px) { return p_->run(px, false); });
}

std::vector<VitPrediction> top_predictions(const std::vector<float>& logits, const std::vector<std::string>& labels, size_t topk) {
  std::vector<size_t> order(logits.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return logits[a] > logits[b]; });
  double mx = -INFINITY;
  for (float x : logits) mx = std::max(mx, static_cast<double>(x));
  double sum = 0;
  for (float x : logits) sum += std::exp(static_cast<double>(x) - mx);
  std::vector<VitPrediction> out;
  for (size_t i = 0; i < std::min(topk, order.size()); ++i) {
    const size_t id = order[i];
    VitPrediction p;
    p.id = static_cast<int>(id);
    p.label = id < labels.size() ? labels[id] : "LABEL_" + std::to_string(id);
    p.logit = logits[id];
    p.prob = static_cast<float>(std::exp(static_cast<double>(logits[id]) - mx) / sum);
    out.push_back(std::move(p));
  }
  return out;
}

std::vector<std::vector<VitPrediction>> VitClassifier::predict(const std::vector<io::Image>& images, size_t topk) {
  std::vector<std::vector<VitPrediction>> out;
  for (const auto& l : logits(images)) out.push_back(top_predictions(l, p_->cfg.id2label, topk));
  return out;
}

}  // namespace aic::engine
