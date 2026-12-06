#include "engine/embed.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "engine/encoder_train.h"
#include "io/safetensors.h"
#include "io/unigram.h"
#include "nn/bert.h"
#include "nn/bert_train.h"
#include "runtime/executor.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {
// One compiled encoder for a fixed (batch, seq): texts are padded to seq and masked, so a short text costs the
// short graph, not the long one.
struct Bucket {
  int batch = 0, seq = 0;
  nn::BertModel model;
  std::unique_ptr<AdrenoExecutor> gpu;
};
}  // namespace

struct Embedder::Impl {
  Session& session;
  std::string dir;
  EmbedOptions opt;
  nn::BertConfig cfg;
  io::UnigramTokenizer tok;
  io::SafetensorsFile st;
  std::string prefix;  // "" | "bert." | "roberta." : how this checkpoint names its tensors
  Tensor positions, type_row;
  std::unique_ptr<nn::BertDelta> delta;  // opt.delta_dir
  std::string delta_id;                  // encoder_delta_id of it: part of the tag
  bool cls_pool = false;
  int max_len = 0;
  std::map<int, std::unique_ptr<Bucket>> buckets;  // keyed by seq

  Impl(Session& s, const std::string& d, EmbedOptions o)
      : session(s), dir(d), opt(o), cfg(nn::read_bert_config(d)), tok(io::UnigramTokenizer::from_dir(d)), st(d + "/model.safetensors") {
    if (opt.max_len < 0) throw std::runtime_error("embed: max_len must be at least 3 (<s>, one token, </s>)");
    const bool auto_len = opt.max_len == 0;
    if (!opt.delta_dir.empty()) {
      delta = std::make_unique<nn::BertDelta>(opt.delta_dir);
      const EncoderResultInfo info = read_encoder_result_info(opt.delta_dir);
      cls_pool = info.pool == nn::BertPool::Cls;
      delta_id = encoder_delta_id(*delta, info.pool);
      if (auto_len) opt.max_len = info.seq;  // the length the encoder was trained (and is predicted) at
    } else if (auto_len) {
      opt.max_len = kDefaultEmbedMaxLen;
    }
    if (opt.max_len < 3) throw std::runtime_error("embed: max_len must be at least 3 (<s>, one token, </s>)");
    if (auto_len) opt.rows = std::max(opt.rows, opt.max_len);  // a trained length above `rows` means batches of one, not an error
    if (opt.rows < opt.max_len) throw std::runtime_error("embed: rows must be at least max_len");
    for (const char* p : {"", "bert.", "roberta.", "xlm_roberta."})
      if (st.has(std::string(p) + "embeddings.word_embeddings.weight")) { prefix = p; break; }
    if (!st.has(prefix + "embeddings.word_embeddings.weight")) throw std::runtime_error(d + "/model.safetensors has no embeddings.word_embeddings.weight");
    const auto& wi = st.tensors().at(prefix + "embeddings.word_embeddings.weight");
    if (wi.shape.size() != 2 || wi.shape[1] != cfg.hidden) throw std::runtime_error("embed: word embedding table does not match hidden_size of config.json");
    if (wi.shape[0] < tok.vocab_size()) throw std::runtime_error("embed: the tokenizer has more ids (" + std::to_string(tok.vocab_size()) + ") than the embedding table has rows (" + std::to_string(wi.shape[0]) + ")");
    max_len = std::min(opt.max_len, cfg.max_pos - cfg.pos_offset);
    positions = st.load(prefix + "embeddings.position_embeddings.weight");
    if (delta) delta->apply("embeddings.position_embeddings.weight", positions);
    Tensor types = st.load(prefix + "embeddings.token_type_embeddings.weight");
    if (delta) delta->apply("embeddings.token_type_embeddings.weight", types);
    if (positions.shape().size() != 2 || positions.shape()[1] != cfg.hidden || types.shape().size() != 2 || types.shape()[1] != cfg.hidden)
      throw std::runtime_error("embed: position / token-type tables do not match hidden_size");
    type_row = Tensor({cfg.hidden});
    for (int i = 0; i < cfg.hidden; ++i) type_row[static_cast<size_t>(i)] = types[static_cast<size_t>(i)];  // token_type_ids are all 0
  }

  // LayerNorm tensors are called weight/bias in current checkpoints and gamma/beta in old ones.
  Tensor load_param(const std::string& name) const {
    Tensor t = load_checkpoint_param(name);
    if (delta) delta->apply(name, t);  // trained tensor, or the LoRA merged into a query / value weight
    return t;
  }
  Tensor load_checkpoint_param(const std::string& name) const {
    if (st.has(prefix + name)) return st.load(prefix + name);
    for (const auto& [from, to] : {std::pair<const char*, const char*>{".weight", ".gamma"}, {".bias", ".beta"}}) {
      const size_t at = name.rfind(from);
      if (at != std::string::npos && at + std::string(from).size() == name.size() && name.find("LayerNorm") != std::string::npos) {
        const std::string alt = prefix + name.substr(0, at) + to;
        if (st.has(alt)) return st.load(alt);
      }
    }
    throw std::runtime_error("checkpoint is missing " + name);
  }

  Bucket& bucket(int seq) {
    auto it = buckets.find(seq);
    if (it != buckets.end()) return *it->second;
    auto b = std::make_unique<Bucket>();
    b->seq = seq;
    b->batch = std::max(1, opt.rows / seq);
    nn::BertConfig c = cfg;
    c.batch = b->batch;
    c.seq = seq;
    b->model = nn::build_bert(c);
    Program prog = compile(b->model.g, b->model.pooled, {b->model.pooled}, AdrenoExecutor::program_alignment_floats(*session.dev), false);
    b->gpu = std::make_unique<AdrenoExecutor>(std::move(prog), *session.dev);
    b->gpu->set_pacing(session.pacing);
    for (const auto& [name, id] : b->model.params) {
      Tensor t = load_param(name);
      if (t.shape() != b->model.g.node(id).shape) throw std::runtime_error("shape mismatch for " + name);
      b->gpu->set_param(id, t);
    }
    return *buckets.emplace(seq, std::move(b)).first->second;
  }

  // Runs one padded batch: `idx` are indices into `ids` (all with length <= seq); results go to out[idx[i]].
  void run_batch(Bucket& b, const std::vector<std::vector<int>>& ids, const std::vector<size_t>& idx, std::vector<std::vector<float>>& out) {
    const int H = cfg.hidden, S = b.seq;
    std::vector<int> wanted;  // distinct token ids of this batch: one disk read for all of them
    for (size_t i : idx) wanted.insert(wanted.end(), ids[i].begin(), ids[i].end());
    std::sort(wanted.begin(), wanted.end());
    wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
    const Tensor rows = st.load_rows(prefix + "embeddings.word_embeddings.weight", wanted);
    std::unordered_map<int, size_t> row_of;
    for (size_t r = 0; r < wanted.size(); ++r) row_of[wanted[r]] = r;

    Tensor emb({static_cast<int64_t>(b.batch) * S, H}, 0.0f), lens({b.batch}, 0.0f), pool({b.batch, static_cast<int64_t>(b.batch) * S}, 0.0f);
    for (size_t k = 0; k < idx.size(); ++k) {
      const std::vector<int>& t = ids[idx[k]];
      lens[k] = static_cast<float>(t.size());
      for (size_t pos = 0; pos < t.size(); ++pos) {
        float* dst = emb.data() + (k * static_cast<size_t>(S) + pos) * static_cast<size_t>(H);
        const float* w = rows.data() + row_of.at(t[pos]) * static_cast<size_t>(H);
        const float* p = positions.data() + (pos + static_cast<size_t>(cfg.pos_offset)) * static_cast<size_t>(H);
        for (int h = 0; h < H; ++h) dst[h] = w[h] + p[h] + type_row[static_cast<size_t>(h)];
        if (!cls_pool) pool[k * static_cast<size_t>(b.batch) * static_cast<size_t>(S) + k * static_cast<size_t>(S) + pos] = 1.0f / static_cast<float>(t.size());
      }
    }
    if (cls_pool)
      for (size_t k = 0; k < idx.size(); ++k) pool[k * static_cast<size_t>(b.batch) * static_cast<size_t>(S) + k * static_cast<size_t>(S)] = 1.0f;
    b.gpu->set_input(b.model.emb, emb);
    b.gpu->set_input(b.model.lens, lens);
    b.gpu->set_input(b.model.pool, pool);
    b.gpu->run();
    const Tensor pooled = b.gpu->read(b.model.pooled);
    for (size_t k = 0; k < idx.size(); ++k) {
      std::vector<float> v(pooled.data() + k * static_cast<size_t>(H), pooled.data() + (k + 1) * static_cast<size_t>(H));
      if (opt.normalize) {
        double ss = 0;
        for (float x : v) ss += static_cast<double>(x) * x;
        if (ss > 0) for (float& x : v) x = static_cast<float>(x / std::sqrt(ss));
      }
      out[idx[k]] = std::move(v);
    }
  }
};

Embedder::Embedder(Session& session, const std::string& model_dir, EmbedOptions options) : p_(std::make_unique<Impl>(session, model_dir, options)) {}
Embedder::~Embedder() = default;
int Embedder::dim() const { return p_->cfg.hidden; }
int Embedder::max_len() const { return p_->max_len; }

std::string Embedder::tag() const {
  std::error_code ec;
  const auto size = fs::file_size(p_->dir + "/model.safetensors", ec);
  std::string t = "bert|" + fs::path(p_->dir).filename().string() + "|" + std::to_string(p_->cfg.hidden) + "x" + std::to_string(p_->cfg.layers) + "|len" +
                  std::to_string(p_->max_len) + "|" + std::to_string(ec ? 0 : size);
  // A memory built with another fine-tuned encoder is not compatible: its vectors live in another space. What identifies the encoder is
  // the content of its weights (and pooling), not the folder's name or size: retraining into the same folder with another seed keeps
  // both and changes every vector.
  if (p_->delta) t += "|delta:" + p_->delta_id;
  return t;
}

std::vector<std::vector<float>> Embedder::embed(const std::vector<std::string>& texts, const std::string& prefix) {
  Impl& m = *p_;
  std::vector<std::vector<int>> ids;
  ids.reserve(texts.size());
  for (const std::string& t : texts) ids.push_back(m.tok.encode_for_model(prefix + t, m.max_len));

  // two buckets: short texts run in a small graph (about max_len/4 tokens, at most 32), the rest in the full one
  const int short_seq = std::min(32, std::max(3, m.max_len / 4));
  std::vector<size_t> shorts, longs;
  for (size_t i = 0; i < ids.size(); ++i) (static_cast<int>(ids[i].size()) <= short_seq ? shorts : longs).push_back(i);
  auto by_length = [&](size_t a, size_t b) { return ids[a].size() < ids[b].size(); };
  std::stable_sort(shorts.begin(), shorts.end(), by_length);
  std::stable_sort(longs.begin(), longs.end(), by_length);

  std::vector<std::vector<float>> out(texts.size());
  for (const auto& [group, seq] : {std::pair<const std::vector<size_t>*, int>{&shorts, short_seq}, {&longs, m.max_len}}) {
    if (group->empty()) continue;
    Bucket& b = m.bucket(seq);
    for (size_t at = 0; at < group->size(); at += static_cast<size_t>(b.batch)) {
      const size_t end = std::min(group->size(), at + static_cast<size_t>(b.batch));
      m.run_batch(b, ids, std::vector<size_t>(group->begin() + static_cast<std::ptrdiff_t>(at), group->begin() + static_cast<std::ptrdiff_t>(end)), out);
    }
  }
  return out;
}

}  // namespace aic::engine
