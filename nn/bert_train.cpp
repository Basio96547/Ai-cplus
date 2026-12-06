#include "nn/bert_train.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "io/safetensors.h"
#include "nn/lora_io.h"

namespace aic::nn {

namespace fs = std::filesystem;

namespace {
bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
constexpr const char* kWordTable = "embeddings.word_embeddings.weight";

// FNV-1a over bytes with a final avalanche: a content fingerprint to tell weight files apart, not a cryptographic hash.
struct Fingerprint {
  uint64_t h = 1469598103934665603ull;
  void bytes(const void* p, size_t n) {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 1099511628211ull; }
  }
  template <class T> void value(const T& v) { bytes(&v, sizeof v); }
  void tensor(const std::string& name, const Tensor& t) {  // framed (length, name, rank, dims, payload) so two tensors cannot run into each other
    value(static_cast<uint64_t>(name.size()));
    bytes(name.data(), name.size());
    value(static_cast<uint64_t>(t.rank()));
    for (int64_t d : t.shape()) value(d);
    bytes(t.data(), t.numel() * sizeof(float));
  }
  std::string hex() const {
    uint64_t x = h;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(x));
    return b;
  }
};
}  // namespace

BertSubset parse_subset(const std::string& name) {
  if (name == "all") return BertSubset::All;
  if (name == "last") return BertSubset::LastN;
  if (name == "head") return BertSubset::HeadOnly;
  if (name == "norm") return BertSubset::NormBias;
  throw std::runtime_error("unknown trainable subset \"" + name + "\" (all | last | head | norm)");
}
const char* subset_name(BertSubset s) {
  switch (s) {
    case BertSubset::All: return "all";
    case BertSubset::LastN: return "last";
    case BertSubset::HeadOnly: return "head";
    case BertSubset::NormBias: return "norm";
  }
  return "?";
}

// ---- the graph ---------------------------------------------------------------------------------------------------------------
BertTrainModel build_bert_train(const BertConfig& c, const BertTrainSpec& sp) {
  if (c.batch < 1 || c.seq < 1) throw std::invalid_argument("bert: batch and seq must be >= 1");
  if (c.hidden < 1 || c.heads < 1 || c.layers < 1 || c.inter < 1 || c.hidden % c.heads) throw std::invalid_argument("bert: invalid dimensions (hidden must be a multiple of heads)");
  if (c.seq + c.pos_offset > c.max_pos) throw std::invalid_argument("bert: seq exceeds the model's position table");
  if (c.type_vocab < 1) throw std::invalid_argument("bert: type_vocab must be >= 1");
  if (sp.lora_rank < 0 || sp.lora_rank > c.hidden) throw std::invalid_argument("bert: lora_rank " + std::to_string(sp.lora_rank) + " must be in [0, hidden size " + std::to_string(c.hidden) + "]");
  if (sp.subset == BertSubset::LastN && sp.last_layers < 1) throw std::invalid_argument("bert: last_layers must be >= 1");
  const bool head_task = sp.task == BertTask::Cls || sp.task == BertTask::Token;
  if (head_task && sp.num_classes < 2) throw std::invalid_argument("bert: classification needs at least 2 classes");
  if (!(sp.label_smoothing >= 0.0f && sp.label_smoothing < 1.0f)) throw std::invalid_argument("bert: label_smoothing must be in [0, 1)");
  if (sp.task == BertTask::Embed && !(sp.temperature > 0.0f)) throw std::invalid_argument("bert: temperature must be positive");
  const int groups = sp.task == BertTask::Embed ? (sp.hard_negatives ? 3 : 2) : 1;
  if (c.batch % groups) throw std::invalid_argument("bert: the batch of a contrastive run must be a multiple of " + std::to_string(groups) + " (anchors, positives" + (groups == 3 ? ", hard negatives)" : ")"));

  BertTrainModel m;
  m.cfg = c;
  m.spec = sp;
  if (m.spec.lora_alpha <= 0) m.spec.lora_alpha = 2.0f * static_cast<float>(sp.lora_rank);
  m.pairs = c.batch / groups;
  const bool bw = sp.with_backward;
  const int L = c.layers, N = std::min(sp.last_layers, L);
  const bool last_covers_all = sp.subset == BertSubset::LastN && N >= L;
  m.first_lora_layer = sp.lora_first_layer >= 0 ? std::min(sp.lora_first_layer, L) : sp.subset == BertSubset::LastN ? L - N : 0;

  // Which base tensors train. `layer` is -1 for the embedding block.
  auto base_trainable = [&](const std::string& name, int layer) {
    if (!bw) return false;
    const bool norm = name.find("LayerNorm") != std::string::npos, bias = !norm && ends_with(name, ".bias");
    switch (sp.subset) {
      case BertSubset::All: return true;
      case BertSubset::LastN: return last_covers_all || (layer >= 0 && layer >= L - N);
      case BertSubset::HeadOnly: return false;
      case BertSubset::NormBias: return norm || bias;
    }
    return false;
  };

  Graph& g = m.g;
  const int64_t B = c.batch, S = c.seq, R = B * S, H = c.hidden;
  auto param = [&](const std::string& name, std::vector<int64_t> shape, bool trainable) {
    const int id = g.param(std::move(shape), name, trainable);
    m.params[name] = id;
    if (trainable) m.trainable.push_back(id);
    return id;
  };
  auto linear = [&](int x, const std::string& name, int64_t in, int64_t out, int layer, bool lora) {  // y = x W^T + b (+ LoRA)
    int y = g.add_bias(g.matmul(x, param(name + ".weight", {out, in}, base_trainable(name + ".weight", layer)), false, true), param(name + ".bias", {out}, base_trainable(name + ".bias", layer)));
    if (lora && sp.lora_rank > 0) {  // also in an inference build: a trained adapter is run unmerged, so predictions equal the training run's bit for bit
      const int a = param(name + ".lora_A", {in, sp.lora_rank}, bw), b = param(name + ".lora_B", {sp.lora_rank, out}, bw);
      m.lora_params.push_back(a);
      m.lora_params.push_back(b);
      y = g.add(y, g.scale(g.matmul(g.matmul(x, a), b), m.spec.lora_alpha / static_cast<float>(sp.lora_rank)));
    }
    return y;
  };
  auto layer_norm = [&](int x, const std::string& name, int layer) {
    return g.layer_norm(x, param(name + ".weight", {H}, base_trainable(name + ".weight", layer)), param(name + ".bias", {H}, base_trainable(name + ".bias", layer)), c.ln_eps);
  };

  m.word = g.input({R, H}, "word");
  m.lens = g.input({B}, "lens");
  m.pool = g.input({B, R}, "pool");
  // word + position + token type (all tokens type 0), summed in the graph so the position / type tables can train
  const int pos = param("embeddings.position_embeddings.weight", {c.max_pos, H}, base_trainable("embeddings.position_embeddings.weight", -1));
  const int typ = param("embeddings.token_type_embeddings.weight", {c.type_vocab, H}, base_trainable("embeddings.token_type_embeddings.weight", -1));
  int e = g.badd(g.reshape(m.word, {B, S, H}), g.slice(pos, 0, c.pos_offset, S));
  e = g.reshape(g.badd(e, g.slice(typ, 0, 0, 1)), {R, H});
  int x = layer_norm(e, "embeddings.LayerNorm", -1);
  for (int l = 0; l < L; ++l) {
    const std::string p = "encoder.layer." + std::to_string(l) + ".";
    const bool lora = l >= m.first_lora_layer;
    const int q = linear(x, p + "attention.self.query", H, H, l, lora);
    const int k = linear(x, p + "attention.self.key", H, H, l, false);
    const int v = linear(x, p + "attention.self.value", H, H, l, lora);
    const int ctx = g.attn_bidir(q, k, v, m.lens, c.seq, c.heads, c.head_dim());
    const int a = layer_norm(g.add(linear(ctx, p + "attention.output.dense", H, H, l, false), x), p + "attention.output.LayerNorm", l);
    const int mid = g.gelu(linear(a, p + "intermediate.dense", H, c.inter, l, false));
    x = layer_norm(g.add(linear(mid, p + "output.dense", c.inter, H, l, false), a), p + "output.LayerNorm", l);
  }
  m.hidden_out = x;
  m.pooled = g.matmul(m.pool, x);

  if (head_task) {
    const int C = sp.num_classes;
    m.head_w = param("classifier.weight", {C, H}, bw);
    m.head_b = param("classifier.bias", {C}, bw);
    const bool token = sp.task == BertTask::Token;
    m.logits = g.add_bias(g.matmul(token ? m.hidden_out : m.pooled, m.head_w, false, true), m.head_b);
    m.labels = g.input({token ? R : B}, "labels");
    m.loss = g.softmax_ce_ls(m.logits, m.labels, sp.label_smoothing);
  } else if (sp.task == BertTask::Embed) {
    const int a = g.slice(m.pooled, 0, 0, m.pairs), p = g.slice(m.pooled, 0, m.pairs, m.pairs);
    m.loss = sp.hard_negatives ? g.info_nce_bank(a, p, g.slice(m.pooled, 0, 2 * m.pairs, m.pairs), sp.temperature) : g.info_nce(a, p, sp.temperature, sp.symmetric);
  }
  if (bw && m.loss >= 0 && m.trainable.empty()) throw std::invalid_argument("bert: nothing is trainable with this subset / task / LoRA setting (a contrastive run has no head: the head-only subset needs a LoRA rank)");
  return m;
}

// ---- checkpoint ----------------------------------------------------------------------------------------------------------------
struct BertCheckpoint::Impl {
  std::string dir, prefix;
  io::SafetensorsFile st;
  explicit Impl(const std::string& d) : dir(d), st(d + "/model.safetensors") {
    for (const char* p : {"", "bert.", "roberta.", "xlm_roberta."})
      if (st.has(std::string(p) + kWordTable)) { prefix = p; break; }
    if (!st.has(prefix + kWordTable)) throw std::runtime_error(d + "/model.safetensors has no " + kWordTable);
  }
  // LayerNorm tensors are called weight / bias in current checkpoints and gamma / beta in old ones.
  std::string resolve(const std::string& name) const {
    if (st.has(prefix + name)) return prefix + name;
    for (const auto& [from, to] : {std::pair<const char*, const char*>{".weight", ".gamma"}, {".bias", ".beta"}}) {
      if (ends_with(name, from) && name.find("LayerNorm") != std::string::npos) {
        const std::string alt = prefix + name.substr(0, name.size() - std::strlen(from)) + to;
        if (st.has(alt)) return alt;
      }
    }
    return "";
  }
};

BertCheckpoint::BertCheckpoint(const std::string& model_dir) : p_(std::make_unique<Impl>(model_dir)) {}
BertCheckpoint::~BertCheckpoint() = default;
bool BertCheckpoint::has(const std::string& name) const { return !p_->resolve(name).empty(); }
Tensor BertCheckpoint::load(const std::string& name) const {
  const std::string key = p_->resolve(name);
  if (key.empty()) throw std::runtime_error("checkpoint " + p_->dir + " is missing " + name);
  return p_->st.load(key);
}
Tensor BertCheckpoint::load_rows(const std::string& name, const std::vector<int>& rows) const {
  const std::string key = p_->resolve(name);
  if (key.empty()) throw std::runtime_error("checkpoint " + p_->dir + " is missing " + name);
  return p_->st.load_rows(key, rows);
}
int64_t BertCheckpoint::word_rows() const { return p_->st.tensors().at(p_->prefix + kWordTable).shape.at(0); }
const std::string& BertCheckpoint::prefix() const { return p_->prefix; }
const std::string& BertCheckpoint::dir() const { return p_->dir; }

WordRows::WordRows(const BertCheckpoint& ck, const std::vector<int>& ids, int hidden) : hidden_(hidden) {
  std::vector<int> want = ids;
  std::sort(want.begin(), want.end());
  want.erase(std::unique(want.begin(), want.end()), want.end());
  if (want.empty()) return;
  const Tensor t = ck.load_rows(kWordTable, want);  // throws for an id outside the table
  if (t.shape().size() != 2 || t.dim(1) != hidden) throw std::runtime_error("the word embedding table does not match hidden_size of config.json");
  for (size_t r = 0; r < want.size(); ++r) rows_[want[r]].assign(t.data() + r * static_cast<size_t>(hidden), t.data() + (r + 1) * static_cast<size_t>(hidden));
}

void WordRows::fill(const std::vector<const std::vector<int>*>& seqs, int seq, Tensor& word) const {
  const size_t H = static_cast<size_t>(hidden_);
  const std::vector<int64_t> shape = {static_cast<int64_t>(seqs.size()) * seq, hidden_};
  if (word.shape() != shape) word = Tensor(shape, 0.0f);
  else std::fill(word.data(), word.data() + word.numel(), 0.0f);
  for (size_t b = 0; b < seqs.size(); ++b) {
    if (static_cast<int>(seqs[b]->size()) > seq) throw std::runtime_error("a sequence is longer than the graph's seq");
    for (size_t t = 0; t < seqs[b]->size(); ++t) {
      const auto it = rows_.find((*seqs[b])[t]);
      if (it == rows_.end()) throw std::runtime_error("token id " + std::to_string((*seqs[b])[t]) + " was not prepared in WordRows");
      std::memcpy(word.data() + (b * static_cast<size_t>(seq) + t) * H, it->second.data(), H * sizeof(float));
    }
  }
}

void fill_lens_pool(const std::vector<const std::vector<int>*>& seqs, int seq, BertPool pool, Tensor& lens, Tensor& pool_matrix) {
  const int64_t B = static_cast<int64_t>(seqs.size());
  if (lens.shape() != std::vector<int64_t>{B}) lens = Tensor({B}, 0.0f);
  else std::fill(lens.data(), lens.data() + lens.numel(), 0.0f);
  const std::vector<int64_t> pshape = {B, B * seq};
  if (pool_matrix.shape() != pshape) pool_matrix = Tensor(pshape, 0.0f);
  else std::fill(pool_matrix.data(), pool_matrix.data() + pool_matrix.numel(), 0.0f);
  for (int64_t b = 0; b < B; ++b) {
    const int64_t n = static_cast<int64_t>(seqs[static_cast<size_t>(b)]->size());
    lens[static_cast<size_t>(b)] = static_cast<float>(n);
    if (n == 0) continue;
    float* row = pool_matrix.data() + static_cast<size_t>(b) * static_cast<size_t>(B * seq) + static_cast<size_t>(b) * static_cast<size_t>(seq);
    if (pool == BertPool::Cls) row[0] = 1.0f;
    else for (int64_t t = 0; t < n; ++t) row[t] = 1.0f / static_cast<float>(n);
  }
}

// ---- initialisation and loading ----------------------------------------------------------------------------------------
void load_base_params(const BertCheckpoint& ck, const BertTrainModel& m, const BertDelta* delta, const std::function<void(int, const Tensor&)>& set) {
  std::set<int> skip(m.lora_params.begin(), m.lora_params.end());
  skip.insert(m.head_w);
  skip.insert(m.head_b);
  for (const auto& [name, id] : m.params) {
    if (skip.count(id)) continue;
    Tensor t = delta && delta->replaces(name) ? delta->changed(name) : ck.load(name);
    if (t.shape() != m.g.node(id).shape) throw std::runtime_error("shape mismatch for " + name + " (the checkpoint does not match config.json)");
    set(id, t);
  }
}

void init_adapters(const BertTrainModel& m, uint64_t seed, const std::function<void(int, const Tensor&)>& set) {
  uint64_t k = 0;
  for (int id : m.lora_params) {
    const Node& n = m.g.node(id);
    ++k;
    if (ends_with(n.name, ".lora_B")) set(id, Tensor(n.shape, 0.0f));
    else set(id, Tensor::randn(n.shape, (seed + k) * 7919 + 17, 1.0f / std::sqrt(3.0f * static_cast<float>(n.shape[0]))));
  }
}

void init_head(const BertTrainModel& m, uint64_t seed, const std::function<void(int, const Tensor&)>& set) {
  if (m.head_w < 0) return;
  set(m.head_w, Tensor::randn(m.g.node(m.head_w).shape, seed * 104729 + 3, 0.02f));
  set(m.head_b, Tensor(m.g.node(m.head_b).shape, 0.0f));
}

// ---- saving / loading a trained delta ------------------------------------------------------------------------------------
std::vector<std::string> save_encoder_delta(const std::string& dir, const std::string& base_model, const BertCheckpoint& ck, const BertTrainModel& m,
                                            const std::function<Tensor(int)>& get, const BertDelta* carry) {
  fs::create_directories(dir);
  std::set<int> not_base(m.lora_params.begin(), m.lora_params.end());
  not_base.insert(m.head_w);
  not_base.insert(m.head_b);
  std::vector<std::pair<std::string, Tensor>> changed;
  std::vector<std::string> names;
  for (int id : m.trainable) {
    if (not_base.count(id)) continue;
    const Node& n = m.g.node(id);
    Tensor now = get(id);
    const Tensor orig = ck.load(n.name);
    if (!now.same_shape(orig)) throw std::runtime_error("shape mismatch for " + n.name + " while saving");
    if (std::memcmp(now.data(), orig.data(), now.numel() * sizeof(float)) != 0) { changed.emplace_back(n.name, std::move(now)); names.push_back(n.name); }
  }
  // A run that continues an earlier one but trains fewer tensors must not lose the earlier changes of the frozen ones: they stay as
  // loaded (the executor's copy of a frozen tensor may be rounded, so the saved copy is the earlier delta's, not get()).
  if (carry) {
    std::set<int> trained(m.trainable.begin(), m.trainable.end());
    for (const auto& [name, id] : m.params) {
      if (trained.count(id) || not_base.count(id) || !carry->replaces(name)) continue;
      changed.emplace_back(name, carry->changed(name));
      names.push_back(name);
    }
  }
  std::error_code ec;
  if (changed.empty()) fs::remove(dir + "/encoder_delta.safetensors", ec);  // a stale file of an earlier run must not be loaded with this one
  else io::write_safetensors(dir + "/encoder_delta.safetensors", changed);
  if (!m.lora_params.empty()) {
    std::map<std::string, Tensor> vals;
    for (int id : m.lora_params) vals[m.g.node(id).name] = get(id);
    PeftInfo info;
    info.task_type = "FEATURE_EXTRACTION";
    info.base_model = base_model;
    info.rank = m.spec.lora_rank;
    info.alpha = m.spec.lora_alpha;
    info.target_modules = {"query", "value"};
    save_peft(dir, info, vals);
  } else {
    fs::remove(dir + "/adapter_model.safetensors", ec);
    fs::remove(dir + "/adapter_config.json", ec);
  }
  if (m.head_w >= 0) io::write_safetensors(dir + "/head.safetensors", {{"classifier.weight", get(m.head_w)}, {"classifier.bias", get(m.head_b)}});
  else fs::remove(dir + "/head.safetensors", ec);
  return names;
}

std::map<std::string, Tensor> load_head(const std::string& dir) {
  std::map<std::string, Tensor> out;
  const std::string p = dir + "/head.safetensors";
  if (!fs::exists(p)) return out;
  io::SafetensorsFile st(p);
  for (const char* k : {"classifier.weight", "classifier.bias"}) {
    if (!st.has(k)) throw std::runtime_error(p + " has no " + k);
    out[k] = st.load(k);
  }
  return out;
}

std::string BertDelta::fingerprint() const {
  Fingerprint f;
  f.value(static_cast<int32_t>(rank_));
  f.value(alpha_);
  f.value(static_cast<uint64_t>(changed_.size()));
  for (const auto& [name, t] : changed_) f.tensor(name, t);  // std::map: the same order on every machine
  f.value(static_cast<uint64_t>(lora_.size()));
  for (const auto& [name, t] : lora_) f.tensor(name, t);
  return f.hex();
}

bool BertDelta::exists(const std::string& dir) {
  return fs::exists(dir + "/encoder_delta.safetensors") || fs::exists(dir + "/adapter_model.safetensors");
}

BertDelta::BertDelta(const std::string& dir) {
  if (!fs::is_directory(dir)) throw std::runtime_error("encoder delta folder " + dir + " does not exist");
  const std::string dp = dir + "/encoder_delta.safetensors";
  if (fs::exists(dp)) {
    io::SafetensorsFile st(dp);
    for (const auto& [name, info] : st.tensors()) {
      if (name == kWordTable) throw std::runtime_error(dp + " contains the word embedding table, which a delta never holds");
      changed_[name] = st.load(name);
    }
  }
  if (fs::exists(dir + "/adapter_model.safetensors")) {
    const PeftInfo info = read_peft_config(dir);
    rank_ = info.rank;
    alpha_ = info.alpha;
    lora_ = load_peft_all(dir);
    for (const auto& [name, t] : lora_) {
      const bool a = ends_with(name, ".lora_A"), b = ends_with(name, ".lora_B");
      if (!(a || b) || t.rank() != 2 || (a ? t.dim(1) : t.dim(0)) != rank_) throw std::runtime_error(dir + ": adapter tensor " + name + " does not have rank " + std::to_string(rank_));
    }
  }
}

std::map<std::string, Tensor> BertDelta::adapters(const BertTrainModel& m) const {
  if (m.lora_params.empty()) return {};
  if (lora_.empty()) throw std::runtime_error("the delta folder holds no LoRA adapter");
  std::map<std::string, Tensor> out;
  for (int id : m.lora_params) {
    const Node& n = m.g.node(id);
    const auto it = lora_.find(n.name);
    if (it == lora_.end()) throw std::runtime_error("adapter is missing " + n.name);
    if (it->second.shape() != n.shape) throw std::runtime_error("adapter shape mismatch for " + n.name + " (a different LoRA rank than the model was built with)");
    out[n.name] = it->second;
  }
  return out;
}

void BertDelta::apply(const std::string& name, Tensor& w) const {
  const auto ch = changed_.find(name);
  if (ch != changed_.end()) {
    if (!ch->second.same_shape(w)) throw std::runtime_error("delta tensor " + name + " does not have the shape of the checkpoint's");
    w = ch->second;
  }
  if (!ends_with(name, ".weight") || lora_.empty()) return;
  const std::string base = name.substr(0, name.size() - 7);
  const auto a = lora_.find(base + ".lora_A"), b = lora_.find(base + ".lora_B");
  if (a == lora_.end() || b == lora_.end()) return;
  const int64_t in = a->second.dim(0), r = a->second.dim(1), out = b->second.dim(1);
  if (w.rank() != 2 || w.dim(0) != out || w.dim(1) != in || b->second.dim(0) != r) throw std::runtime_error("adapter of " + base + " does not fit the weight");
  const float s = alpha_ / static_cast<float>(rank_);
  for (int64_t o = 0; o < out; ++o)
    for (int64_t i = 0; i < in; ++i) {
      double acc = 0;
      for (int64_t k = 0; k < r; ++k) acc += static_cast<double>(a->second[static_cast<size_t>(i * r + k)]) * b->second[static_cast<size_t>(k * out + o)];
      w[static_cast<size_t>(o * in + i)] += static_cast<float>(s * acc);
    }
}

}  // namespace aic::nn
