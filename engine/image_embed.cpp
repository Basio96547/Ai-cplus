// aic:cpu-only (no OpenCL: linked into the CPU test suite; the device comes in through the RunnerFactory)
#include "engine/image_embed.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>

#include "io/clip_tokenizer.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

void normalise(std::vector<float>& v) {
  double ss = 0;
  for (float x : v) ss += static_cast<double>(x) * x;
  if (ss > 0) {
    const double inv = 1.0 / std::sqrt(ss);
    for (float& x : v) x = static_cast<float>(x * inv);
  }
}

std::string weights_path(const std::string& dir) {
  const std::string st = dir + "/model.safetensors";
  if (fs::exists(st)) return st;
  if (fs::exists(dir + "/pytorch_model.bin"))
    throw std::runtime_error(dir + " has pytorch_model.bin but no model.safetensors: the engine reads safetensors only (a pickle file is code, not data). "
                             "Convert once on a computer with python: from transformers import CLIPModel; "
                             "CLIPModel.from_pretrained('" + dir + "').save_pretrained('" + dir + "', safe_serialization=True)");
  throw std::runtime_error(dir + "/model.safetensors not found");
}

}  // namespace

struct ClipEmbedder::Impl {
  RunnerFactory factory;
  std::string dir;
  ClipOptions opt;
  nn::ClipConfig cfg;
  io::ImageProcessorConfig proc;
  bool proc_from_file = false;
  std::unique_ptr<io::ClipTokenizer> tok;
  io::SafetensorsFile st;
  float scale = 100.0f;
  uintmax_t weights_bytes = 0;
  Tensor positions;  // text position_embedding [max_pos, hidden]

  struct Vision {
    nn::ClipVisionModel m;
    std::unique_ptr<GraphRunner> r;
  };
  std::unique_ptr<Vision> vision;
  struct TextBucket {
    int batch = 0, seq = 0;
    nn::ClipTextModel m;
    std::unique_ptr<GraphRunner> r;
  };
  std::map<int, std::unique_ptr<TextBucket>> buckets;  // keyed by seq

  Impl(RunnerFactory f, const std::string& d, ClipOptions o)
      : factory(std::move(f)), dir(d), opt(o), cfg(nn::read_clip_config(d)), st(weights_path(d)) {
    if (!factory) throw std::invalid_argument("clip: no runner factory");
    if (opt.image_batch < 1 || opt.image_batch > 256) throw std::invalid_argument("clip: image_batch must be in [1, 256]");
    if (opt.text_rows < 2 || opt.short_seq < 2) throw std::invalid_argument("clip: text_rows and short_seq must be at least 2");
    std::error_code ec;
    weights_bytes = fs::file_size(dir + "/model.safetensors", ec);
    const int64_t H = cfg.text.hidden;
    auto need = [&](const std::string& name, std::vector<int64_t> shape) {
      const auto it = st.tensors().find(name);
      if (it == st.tensors().end()) throw std::runtime_error(dir + "/model.safetensors has no " + name + " (is this a CLIPModel checkpoint?)");
      if (it->second.shape != shape) throw std::runtime_error("clip: " + name + " does not match config.json");
    };
    need("text_model.embeddings.token_embedding.weight", {cfg.text.vocab, H});
    need("text_model.embeddings.position_embedding.weight", {cfg.text.max_pos, H});
    need("visual_projection.weight", {cfg.projection_dim, cfg.vision.hidden});
    need("text_projection.weight", {cfg.projection_dim, H});
    positions = st.load("text_model.embeddings.position_embedding.weight");
    if (st.has("logit_scale")) {
      const Tensor t = st.load("logit_scale");
      if (t.numel() == 1 && std::isfinite(t[0])) scale = std::exp(std::min(t[0], 4.6052f));  // transformers clamps the scale at 100
    }
    proc = io::read_image_processor_config(dir, io::ProcessorFamily::Clip, cfg.vision.image, &proc_from_file);
    if (io::is_clip_tokenizer_dir(dir)) {
      tok = std::make_unique<io::ClipTokenizer>(io::ClipTokenizer::from_dir(dir));
      if (tok->vocab_size() > cfg.text.vocab)
        throw std::runtime_error("clip: the tokenizer has more ids (" + std::to_string(tok->vocab_size()) + ") than the token table has rows (" + std::to_string(cfg.text.vocab) + ")");
    }
  }

  Vision& vision_tower() {
    if (vision) return *vision;
    auto v = std::make_unique<Vision>();
    v->m = nn::build_clip_vision(cfg, opt.image_batch);
    v->r = factory(v->m.g, {v->m.embeds});
    load_runner_params(st, "", v->m.g, v->m.params, *v->r);
    vision = std::move(v);
    return *vision;
  }

  TextBucket& text_bucket(int seq) {
    auto it = buckets.find(seq);
    if (it != buckets.end()) return *it->second;
    auto b = std::make_unique<TextBucket>();
    b->seq = seq;
    b->batch = std::max(1, opt.text_rows / seq);
    b->m = nn::build_clip_text(cfg, b->batch, seq);
    b->r = factory(b->m.g, {b->m.embeds});
    load_runner_params(st, "", b->m.g, b->m.params, *b->r);
    return *buckets.emplace(seq, std::move(b)).first->second;
  }

  std::vector<std::vector<float>> run_pixels(const std::vector<Tensor>& px) {
    std::vector<std::vector<float>> out;
    if (px.empty()) return out;
    const int64_t C = cfg.vision.channels, S = cfg.vision.image;
    for (const Tensor& t : px)
      if (t.shape() != std::vector<int64_t>{C, S, S})
        throw std::invalid_argument("clip: pixel_values must be [" + std::to_string(C) + ", " + std::to_string(S) + ", " + std::to_string(S) + "]");
    Vision& v = vision_tower();
    const size_t per = static_cast<size_t>(C * S * S), B = static_cast<size_t>(opt.image_batch);
    for (size_t at = 0; at < px.size(); at += B) {
      const size_t n = std::min(B, px.size() - at);
      Tensor in({static_cast<int64_t>(B), C, S, S}, 0.0f);
      for (size_t k = 0; k < n; ++k) std::memcpy(in.data() + k * per, px[at + k].data(), per * sizeof(float));
      v.r->set_input(v.m.pixels, in);
      v.r->set_input(v.m.lens, Tensor({static_cast<int64_t>(B)}, static_cast<float>(cfg.vision.tokens())));
      v.r->run();
      const Tensor e = v.r->read(v.m.embeds);
      const size_t P = static_cast<size_t>(cfg.projection_dim);
      for (size_t k = 0; k < n; ++k) {
        std::vector<float> row(e.data() + k * P, e.data() + (k + 1) * P);
        if (opt.normalize) normalise(row);
        out.push_back(std::move(row));
      }
    }
    return out;
  }

  // Runs the texts `idx` (all needing at most b.seq tokens) in batches of the bucket; results go to out[idx[i]].
  void run_text_batch(TextBucket& b, const std::vector<std::vector<int>>& ids, const std::vector<int>& eos, const std::vector<size_t>& idx,
                      std::vector<std::vector<float>>& out) {
    const int64_t H = cfg.text.hidden, S = b.seq, B = b.batch;
    std::vector<int> wanted;
    for (size_t i : idx) wanted.insert(wanted.end(), ids[i].begin(), ids[i].begin() + eos[i] + 1);
    std::sort(wanted.begin(), wanted.end());
    wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
    const Tensor rows = st.load_rows("text_model.embeddings.token_embedding.weight", wanted);  // one disk read for the whole batch
    std::unordered_map<int, size_t> row_of;
    for (size_t r = 0; r < wanted.size(); ++r) row_of[wanted[r]] = r;
    Tensor emb({B * S, H}, 0.0f), pick({B, B * S}, 0.0f);
    for (size_t k = 0; k < idx.size(); ++k) {
      const std::vector<int>& t = ids[idx[k]];
      for (int pos = 0; pos <= eos[idx[k]]; ++pos) {  // after the pooled token nothing can reach it (causal attention)
        float* dst = emb.data() + (k * static_cast<size_t>(S) + static_cast<size_t>(pos)) * static_cast<size_t>(H);
        const float* w = rows.data() + row_of.at(t[static_cast<size_t>(pos)]) * static_cast<size_t>(H);
        const float* p = positions.data() + static_cast<size_t>(pos) * static_cast<size_t>(H);
        for (int64_t h = 0; h < H; ++h) dst[h] = w[h] + p[h];
      }
      pick[k * static_cast<size_t>(B * S) + k * static_cast<size_t>(S) + static_cast<size_t>(eos[idx[k]])] = 1.0f;
    }
    b.r->set_input(b.m.emb, emb);
    b.r->set_input(b.m.pick, pick);
    b.r->run();
    const Tensor e = b.r->read(b.m.embeds);
    const size_t P = static_cast<size_t>(cfg.projection_dim);
    for (size_t k = 0; k < idx.size(); ++k) {
      std::vector<float> row(e.data() + k * P, e.data() + (k + 1) * P);
      if (opt.normalize) normalise(row);
      out[idx[k]] = std::move(row);
    }
  }
};

ClipEmbedder::ClipEmbedder(RunnerFactory factory, const std::string& model_dir, ClipOptions options)
    : p_(std::make_unique<Impl>(std::move(factory), model_dir, options)) {}
ClipEmbedder::~ClipEmbedder() = default;
int ClipEmbedder::dim() const { return p_->cfg.projection_dim; }
float ClipEmbedder::logit_scale() const { return p_->scale; }
const nn::ClipConfig& ClipEmbedder::config() const { return p_->cfg; }
const io::ImageProcessorConfig& ClipEmbedder::processor() const { return p_->proc; }
bool ClipEmbedder::processor_from_file() const { return p_->proc_from_file; }
bool ClipEmbedder::has_tokenizer() const { return p_->tok != nullptr; }

std::string ClipEmbedder::tag() const {
  const Impl& m = *p_;
  return "clip|" + fs::path(m.dir).filename().string() + "|v" + std::to_string(m.cfg.vision.hidden) + "x" + std::to_string(m.cfg.vision.layers) + "p" +
         std::to_string(m.cfg.vision.patch) + "|t" + std::to_string(m.cfg.text.hidden) + "x" + std::to_string(m.cfg.text.layers) + "|" +
         std::to_string(m.cfg.projection_dim) + "|" + std::to_string(m.weights_bytes);
}

std::vector<int> ClipEmbedder::tokenize(const std::string& text) const {
  if (!p_->tok) throw std::runtime_error(p_->dir + " has no tokenizer files (vocab.json + merges.txt, or tokenizer.json): text cannot be embedded");
  return p_->tok->encode_for_model(text, p_->cfg.text.max_pos);
}

std::vector<std::vector<float>> ClipEmbedder::embed_pixels(const std::vector<Tensor>& pixel_values) { return p_->run_pixels(pixel_values); }

std::vector<std::vector<float>> ClipEmbedder::embed_images(const std::vector<io::Image>& images) {
  Impl& m = *p_;
  std::vector<std::vector<float>> out;
  const size_t B = static_cast<size_t>(m.opt.image_batch);
  const int64_t S = m.cfg.vision.image;
  for (size_t at = 0; at < images.size(); at += B) {
    std::vector<Tensor> px;
    for (size_t i = at; i < std::min(images.size(), at + B); ++i) {
      px.push_back(io::process_image(images[i], m.proc));  // preprocessing is per chunk: decoded photos are big, tensors are not
      if (px.back().shape() != std::vector<int64_t>{m.cfg.vision.channels, S, S})
        throw std::runtime_error("clip: the image processor produces " + std::to_string(px.back().dim(2)) + "x" + std::to_string(px.back().dim(1)) +
                                 " pixels but the model takes " + std::to_string(S) + "x" + std::to_string(S) + " (check preprocessor_config.json)");
    }
    for (auto& v : m.run_pixels(px)) out.push_back(std::move(v));
  }
  return out;
}

std::vector<std::vector<float>> ClipEmbedder::embed_token_ids(const std::vector<std::vector<int>>& ids) {
  Impl& m = *p_;
  std::vector<std::vector<float>> out(ids.size());
  std::vector<int> eos(ids.size());
  const int max_pos = m.cfg.text.max_pos, vocab = m.cfg.text.vocab;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i].empty() || static_cast<int64_t>(ids[i].size()) > max_pos)
      throw std::invalid_argument("clip: a text needs 1.." + std::to_string(max_pos) + " tokens, got " + std::to_string(ids[i].size()));
    for (int id : ids[i]) if (id < 0 || id >= vocab) throw std::invalid_argument("clip: token id " + std::to_string(id) + " is outside the vocabulary");
    eos[i] = nn::clip_eos_index(ids[i], m.cfg.text.eos_token_id);
  }
  const int short_seq = std::min(m.opt.short_seq, max_pos);
  std::vector<size_t> shorts, longs;
  for (size_t i = 0; i < ids.size(); ++i) (eos[i] + 1 <= short_seq ? shorts : longs).push_back(i);
  for (const auto& [group, seq] : {std::pair<const std::vector<size_t>*, int>{&shorts, short_seq}, {&longs, max_pos}}) {
    if (group->empty()) continue;
    Impl::TextBucket& b = m.text_bucket(seq);
    for (size_t at = 0; at < group->size(); at += static_cast<size_t>(b.batch)) {
      const size_t end = std::min(group->size(), at + static_cast<size_t>(b.batch));
      m.run_text_batch(b, ids, eos, std::vector<size_t>(group->begin() + static_cast<std::ptrdiff_t>(at), group->begin() + static_cast<std::ptrdiff_t>(end)), out);
    }
  }
  return out;
}

std::vector<std::vector<float>> ClipEmbedder::embed(const std::vector<std::string>& texts, const std::string& prefix) {
  std::vector<std::vector<int>> ids;
  ids.reserve(texts.size());
  for (const std::string& t : texts) ids.push_back(tokenize(prefix + t));
  return embed_token_ids(ids);
}

}  // namespace aic::engine
