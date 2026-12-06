#include "nn/esm.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("esm: " + what); }

// Integer field with a sane range: a corrupt config must not turn into a multi-gigabyte allocation.
int int_field(const io::Json& j, const char* key, int fallback, int lo, int hi) {
  const io::Json* v = j.get(key);
  if (!v || v->type == io::Json::Type::Null) {
    if (fallback < 0) fail(std::string("config.json is missing \"") + key + "\"");
    return fallback;
  }
  if (v->type != io::Json::Type::Num || !std::isfinite(v->n) || v->n != std::floor(v->n)) fail(std::string("config.json: \"") + key + "\" must be an integer");
  if (v->n < lo || v->n > hi) fail(std::string("config.json: \"") + key + "\" = " + std::to_string(static_cast<long long>(v->n)) + " is outside the supported range " + std::to_string(lo) + ".." + std::to_string(hi));
  return static_cast<int>(v->n);
}

bool bool_field(const io::Json& j, const char* key, bool fallback) {
  const io::Json* v = j.get(key);
  if (!v || v->type == io::Json::Type::Null) return fallback;
  if (v->type == io::Json::Type::Bool) return v->b;
  fail(std::string("config.json: \"") + key + "\" must be true or false");
}

double num_field(const io::Json& j, const char* key, double fallback) {
  const io::Json* v = j.get(key);
  if (!v || v->type == io::Json::Type::Null) return fallback;
  if (v->type != io::Json::Type::Num || !std::isfinite(v->n)) fail(std::string("config.json: \"") + key + "\" must be a number");
  return v->n;
}

std::string str_field(const io::Json& j, const char* key) {
  const io::Json* v = j.get(key);
  return v && v->type == io::Json::Type::Str ? v->s : "";
}

}  // namespace

int EsmConfig::max_tokens() const { return std::min(kMaxRowTokens, max_pos - pad_id - 1); }

EsmConfig parse_esm_config(const std::string& text) {
  const io::Json j = io::parse_json(text);
  if (j.type != io::Json::Type::Obj) fail("config.json is not a JSON object");
  const std::string type = str_field(j, "model_type");
  if (type != "esm") fail("config.json: model_type \"" + type + "\" is not an ESM encoder (esm)");
  if (bool_field(j, "is_folding_model", false)) fail("config.json: ESMFold (is_folding_model) is not supported, only the language-model encoder");
  if (bool_field(j, "is_decoder", false) || bool_field(j, "add_cross_attention", false)) fail("config.json: decoder / cross-attention ESM models are not supported");
  const io::Json* act = j.get("hidden_act");
  if (act && act->type == io::Json::Type::Str && act->s != "gelu")
    fail("config.json: hidden_act \"" + act->s + "\" is not supported (only the exact-erf gelu of ESM-2 / Nucleotide Transformer v1; v2 uses a SwiGLU feed-forward)");
  const io::Json* fnn = j.get("add_bias_fnn");
  if (fnn && fnn->type == io::Json::Type::Bool && !fnn->b) fail("config.json: add_bias_fnn = false (Nucleotide Transformer v2 feed-forward) is not supported");
  if (const io::Json* rs = j.get("rope_scaling"); rs && rs->type != io::Json::Type::Null) fail("config.json: rope_scaling is not supported for ESM");

  EsmConfig c;
  const std::string pe = j.get("position_embedding_type") && j.get("position_embedding_type")->type == io::Json::Type::Str ? j.get("position_embedding_type")->s : "absolute";
  if (pe != "rotary" && pe != "absolute") fail("config.json: position_embedding_type \"" + pe + "\" is not supported (rotary or absolute)");
  c.rotary = pe == "rotary";
  c.vocab = int_field(j, "vocab_size", -1, 1, 1 << 20);
  c.hidden = int_field(j, "hidden_size", -1, 1, 16384);
  c.layers = int_field(j, "num_hidden_layers", -1, 1, 256);
  c.heads = int_field(j, "num_attention_heads", -1, 1, 256);
  c.inter = int_field(j, "intermediate_size", -1, 1, 1 << 16);
  c.max_pos = int_field(j, "max_position_embeddings", 1026, 4, 1 << 20);
  c.pad_id = int_field(j, "pad_token_id", 1, 0, 1 << 20);
  c.mask_id = int_field(j, "mask_token_id", -1000, -1000, 1 << 20);
  if (c.mask_id == -1000) c.mask_id = -1;
  c.ln_eps = static_cast<float>(num_field(j, "layer_norm_eps", 1e-12));
  if (!(c.ln_eps > 0.0f && c.ln_eps < 1.0f)) fail("config.json: layer_norm_eps must be in (0, 1)");
  c.emb_ln_before = bool_field(j, "emb_layer_norm_before", false);
  c.token_dropout = bool_field(j, "token_dropout", false);
  c.mask_ratio_train = static_cast<float>(num_field(j, "mask_ratio_train", 0.15 * 0.8));
  if (!(c.mask_ratio_train >= 0.0f && c.mask_ratio_train < 1.0f)) fail("config.json: mask_ratio_train must be in [0, 1)");
  double theta = num_field(j, "rope_theta", 10000.0);
  if (const io::Json* rp = j.get("rope_parameters"); rp && rp->type == io::Json::Type::Obj) {  // transformers 5 layout
    const std::string rt = str_field(*rp, "rope_type");
    if (!rt.empty() && rt != "default") fail("config.json: rope_type \"" + rt + "\" is not supported for ESM");
    theta = num_field(*rp, "rope_theta", theta);
  }
  if (!(theta > 1.0 && theta < 1e12)) fail("config.json: rope_theta must be > 1");
  c.rope_theta = static_cast<float>(theta);

  if (c.hidden % c.heads) fail("config.json: hidden_size is not a multiple of num_attention_heads");
  if (c.rotary && c.head_dim() % 2) fail("config.json: rotary embeddings need an even head size, got " + std::to_string(c.head_dim()));
  if (c.pad_id >= c.vocab) fail("config.json: pad_token_id is outside the vocabulary");
  if (c.mask_id >= c.vocab) fail("config.json: mask_token_id is outside the vocabulary");
  if (c.token_dropout && c.mask_id < 0) fail("config.json: token_dropout needs mask_token_id");
  if (c.max_tokens() < 2) fail("config.json: max_position_embeddings is too small for <cls> and a residue");
  return c;
}

EsmConfig read_esm_config(const std::string& dir) { return parse_esm_config(io::read_file(dir + "/config.json")); }

EsmModel build_esm(const EsmConfig& c) {
  if (c.batch < 1 || c.seq < 1) throw std::invalid_argument("esm: batch and seq must be >= 1");
  if (c.hidden < 1 || c.heads < 1 || c.hidden % c.heads) throw std::invalid_argument("esm: hidden must be a multiple of heads");
  if (c.rotary && c.head_dim() % 2) throw std::invalid_argument("esm: rotary embeddings need an even head size");
  if (c.lm_rows < -1) throw std::invalid_argument("esm: lm_rows must be -1, 0 or positive");
  EsmModel m;
  Graph& g = m.g;
  const int64_t R = static_cast<int64_t>(c.batch) * c.seq, H = c.hidden, V = c.vocab;
  auto param = [&](const std::string& name, std::vector<int64_t> shape) {
    const int id = g.param(std::move(shape), name, false);
    m.params[name] = id;
    return id;
  };
  auto linear = [&](int x, const std::string& name, int64_t in, int64_t out) {  // y = x W^T + b (HF layout: W is [out, in])
    return g.add_bias(g.matmul(x, param(name + ".weight", {out, in}), false, true), param(name + ".bias", {out}));
  };
  auto layer_norm = [&](int x, const std::string& name) {
    return g.layer_norm(x, param(name + ".weight", {H}), param(name + ".bias", {H}), c.ln_eps);
  };

  m.emb = g.input({R, H}, "emb");
  m.lens = g.input({c.batch}, "lens");
  m.pool = g.input({c.batch, R}, "pool");
  int x = m.emb;
  if (c.emb_ln_before) x = layer_norm(x, "embeddings.layer_norm");
  const int D = c.head_dim();
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "encoder.layer." + std::to_string(l) + ".";
    const int h = layer_norm(x, p + "attention.LayerNorm");
    int q = linear(h, p + "attention.self.query", H, H);
    int k = linear(h, p + "attention.self.key", H, H);
    const int v = linear(h, p + "attention.self.value", H, H);
    if (c.rotary) {  // rotate-half layout, angle = position * theta^(-2i/D): the same convention as HF's EsmRotaryEmbedding
      q = g.rope(q, c.seq, c.heads, D, c.rope_theta);
      k = g.rope(k, c.seq, c.heads, D, c.rope_theta);
    }
    const int ctx = g.attn_bidir(q, k, v, m.lens, c.seq, c.heads, D);
    x = g.add(x, linear(ctx, p + "attention.output.dense", H, H));
    const int h2 = layer_norm(x, p + "LayerNorm");
    const int mid = g.gelu(linear(h2, p + "intermediate.dense", H, c.inter));
    x = g.add(x, linear(mid, p + "output.dense", c.inter, H));
  }
  x = layer_norm(x, "encoder.emb_layer_norm_after");
  m.hidden_out = x;
  m.pooled = g.matmul(m.pool, x);

  if (c.lm_rows != 0) {
    int f = x;
    if (c.lm_rows > 0) {
      m.sel = g.input({c.lm_rows}, "sel");
      f = g.gather_rows(x, m.sel);
    }
    int t = g.gelu(linear(f, "lm_head.dense", H, H));
    t = layer_norm(t, "lm_head.layer_norm");
    const int logits = g.matmul(t, param("lm_head.decoder.weight", {V, H}), false, true);  // tied to the word table
    m.logits = g.add_bias(logits, param("lm_head.bias", {V}));
  }
  return m;
}

// ---- checkpoint --------------------------------------------------------------------------------------------------

namespace {
std::string shape_text(const std::vector<int64_t>& s) {
  std::string t = "[";
  for (size_t i = 0; i < s.size(); ++i) t += (i ? "," : "") + std::to_string(s[i]);
  return t + "]";
}
bool ends_with(const std::string& s, const std::string& suffix) { return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0; }
}  // namespace

EsmWeights::EsmWeights(const std::string& path, const EsmConfig& cfg) : st_(path), cfg_(cfg) {
  for (const char* p : {"", "esm."})
    if (st_.has(std::string(p) + "embeddings.word_embeddings.weight")) { prefix_ = p; break; }
  if (!st_.has(prefix_ + "embeddings.word_embeddings.weight")) fail(path + " has no embeddings.word_embeddings.weight (is it an ESM checkpoint?)");
  const std::vector<int64_t> wshape{cfg.vocab, cfg.hidden};
  const auto& wi = st_.tensors().at(prefix_ + "embeddings.word_embeddings.weight");
  if (wi.shape != wshape) fail("word embedding table is " + shape_text(wi.shape) + " but config.json says vocab_size x hidden_size = " + shape_text(wshape));
  tables_.words = st_.load(prefix_ + "embeddings.word_embeddings.weight");
  if (!cfg.rotary) {
    const std::string pn = prefix_ + "embeddings.position_embeddings.weight";
    if (!st_.has(pn)) fail(path + " has no " + pn + " although position_embedding_type is absolute");
    tables_.positions = param("embeddings.position_embeddings.weight", {cfg.max_pos, cfg.hidden});
  }
  // The rotary frequencies are recomputed from rope_theta (transformers >= 5 does the same). Old checkpoints also store them, rounded
  // to fp16 (facebook/esm2_*: 0.316162 for 0.316228) or bf16: that is a rounding of the same table, accepted and reported through
  // rotary_stored_deviation(). A deviation beyond what 16-bit rounding explains is another rotary base: refused.
  if (cfg.rotary) {
    const int half = cfg.head_dim() / 2;
    constexpr double kRoundingTolerance = 2.5e-3;  // bf16 round-to-nearest is at most 2^-9 = 1.95e-3 relative, fp16 4.9e-4
    for (const auto& [name, info] : st_.tensors()) {
      if (!ends_with(name, "rotary_embeddings.inv_freq") && !ends_with(name, "rotary_emb.inv_freq")) continue;
      if (info.shape.size() != 1 || info.shape[0] != half) fail(name + " has shape " + shape_text(info.shape) + ", expected [" + std::to_string(half) + "]");
      const Tensor f = st_.load(name);
      for (int i = 0; i < half; ++i) {
        const double want = std::pow(static_cast<double>(cfg.rope_theta), -2.0 * i / cfg.head_dim());
        const double dev = std::fabs(f[static_cast<size_t>(i)] - want) / want;
        if (!(dev <= kRoundingTolerance))
          fail(name + " holds non-standard rotary frequencies (entry " + std::to_string(i) + " is " + std::to_string(f[static_cast<size_t>(i)]) + ", rope_theta " + std::to_string(cfg.rope_theta) +
               " gives " + std::to_string(want) + ", more than 16-bit rounding explains); refusing to compute other angles than the checkpoint was trained with");
        rotary_dev_ = std::max(rotary_dev_, dev);
      }
    }
  }
  has_lm_head_ = st_.has("lm_head.dense.weight") && st_.has("lm_head.layer_norm.weight") && st_.has("lm_head.bias");
  decoder_stored_ = st_.has("lm_head.decoder.weight");
}

// File name of the tensor behind a graph parameter; throws when it is missing or has another shape.
std::string EsmWeights::resolve(const std::string& name, const std::vector<int64_t>& shape) const {
  std::string file;
  if (name == "lm_head.decoder.weight" && !decoder_stored_) file = prefix_ + "embeddings.word_embeddings.weight";  // tied
  else if (name.rfind("lm_head.", 0) == 0) file = name;
  else file = prefix_ + name;
  if (!st_.has(file)) {  // pre-4.x LayerNorm names
    std::string alt;
    if (name.find("LayerNorm") != std::string::npos || name.find("layer_norm") != std::string::npos) {
      if (ends_with(file, ".weight")) alt = file.substr(0, file.size() - 7) + ".gamma";
      else if (ends_with(file, ".bias")) alt = file.substr(0, file.size() - 5) + ".beta";
    }
    if (!alt.empty() && st_.has(alt)) file = alt;
    else fail("checkpoint is missing tensor " + file);
  }
  const auto& info = st_.tensors().at(file);
  if (info.shape != shape) fail("tensor " + file + " has shape " + shape_text(info.shape) + ", expected " + shape_text(shape));
  return file;
}

void EsmWeights::check(const std::string& name, const std::vector<int64_t>& shape) const { resolve(name, shape); }

Tensor EsmWeights::param(const std::string& name, const std::vector<int64_t>& shape) const { return st_.load(resolve(name, shape)); }

// ---- host inputs ---------------------------------------------------------------------------------------------------

EsmInputs esm_fill_inputs(const EsmConfig& c, const EsmHostTables& t, const std::vector<char>& special, const std::vector<std::vector<int>>& ids,
                          EsmPool pooling, const std::vector<int>& lm_sel) {
  const int B = c.batch, S = c.seq, H = c.hidden;
  const size_t R = static_cast<size_t>(B) * static_cast<size_t>(S);
  if (ids.size() > static_cast<size_t>(B)) fail("batch of " + std::to_string(ids.size()) + " rows does not fit a graph built for " + std::to_string(B));
  if (t.words.shape() != std::vector<int64_t>{c.vocab, H}) fail("word table does not match the configuration");
  if (special.size() < static_cast<size_t>(c.vocab)) fail("the special-token table is shorter than the vocabulary");
  if (!c.rotary && t.positions.shape() != std::vector<int64_t>{c.max_pos, H}) fail("position table does not match the configuration");
  EsmInputs in;
  in.emb = Tensor({static_cast<int64_t>(R), H}, 0.0f);
  in.lens = Tensor({B}, 0.0f);
  in.pool = Tensor({B, static_cast<int64_t>(R)}, 0.0f);
  for (size_t b = 0; b < ids.size(); ++b) {
    const std::vector<int>& row = ids[b];
    const size_t n = row.size();
    if (n > static_cast<size_t>(S)) fail("a token row of " + std::to_string(n) + " tokens exceeds the graph's " + std::to_string(S));
    in.lens[b] = static_cast<float>(n);
    double scale = 1.0;
    if (c.token_dropout && n > 0) {  // HF EsmEmbeddings: zero <mask>, scale by (1 - train ratio) / (1 - observed ratio)
      size_t masks = 0;
      for (int id : row) masks += id == c.mask_id;
      if (masks == n) fail("every token of a row is <mask>");
      scale = (1.0 - c.mask_ratio_train) / (1.0 - static_cast<double>(masks) / static_cast<double>(n));
    }
    int next_pos = c.pad_id;  // fairseq make_positions: positions count the non-pad tokens, starting after the padding index
    size_t residues = 0;
    for (int id : row) residues += !special[static_cast<size_t>(std::clamp(id, 0, c.vocab - 1))];
    for (size_t p = 0; p < n; ++p) {
      const int id = row[p];
      if (id < 0 || id >= c.vocab) fail("token id " + std::to_string(id) + " is outside the vocabulary of " + std::to_string(c.vocab));
      float* dst = in.emb.data() + (b * static_cast<size_t>(S) + p) * static_cast<size_t>(H);
      const bool dropped = c.token_dropout && id == c.mask_id;
      const float* w = t.words.data() + static_cast<size_t>(id) * static_cast<size_t>(H);
      if (!dropped) for (int h = 0; h < H; ++h) dst[h] = static_cast<float>(w[h] * scale);
      if (id != c.pad_id) ++next_pos;
      if (!c.rotary) {
        const int pos = id == c.pad_id ? c.pad_id : next_pos;
        if (pos >= c.max_pos) fail("token row is longer than the model's " + std::to_string(c.max_pos) + " positions");
        const float* pe = t.positions.data() + static_cast<size_t>(pos) * static_cast<size_t>(H);
        for (int h = 0; h < H; ++h) dst[h] += pe[h];
      }
      float* pw = in.pool.data() + b * R + b * static_cast<size_t>(S) + p;
      switch (pooling) {
        case EsmPool::MeanResidues: if (!special[static_cast<size_t>(id)]) *pw = 1.0f / static_cast<float>(residues); break;
        case EsmPool::Cls: if (p == 0) *pw = 1.0f; break;
        case EsmPool::MeanAll: *pw = 1.0f / static_cast<float>(n); break;
      }
    }
  }
  if (c.lm_rows > 0) {
    in.sel = Tensor({c.lm_rows}, -1.0f);
    if (lm_sel.size() > static_cast<size_t>(c.lm_rows)) fail("more logits rows requested than the graph gathers");
    for (size_t i = 0; i < lm_sel.size(); ++i) {
      if (lm_sel[i] >= static_cast<int>(R)) fail("logits row index out of range");
      in.sel[i] = static_cast<float>(lm_sel[i]);
    }
  }
  return in;
}

}  // namespace aic::nn
