#include "nn/bert.h"

#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

BertConfig read_bert_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/config.json"));
  const io::Json* mt = j.get("model_type");
  const std::string type = mt ? mt->s : "";
  if (type != "bert" && type != "xlm-roberta" && type != "roberta")
    throw std::runtime_error("config.json: model_type \"" + type + "\" is not a BERT-family encoder (bert, xlm-roberta)");
  const io::Json* act = j.get("hidden_act");
  if (act && act->s != "gelu") throw std::runtime_error("config.json: hidden_act \"" + act->s + "\" is not supported (only exact gelu)");
  const io::Json* pe = j.get("position_embedding_type");
  if (pe && pe->s != "absolute") throw std::runtime_error("config.json: position_embedding_type \"" + pe->s + "\" is not supported (only absolute)");
  BertConfig c;
  c.vocab = static_cast<int>(j.num("vocab_size", 0));
  c.hidden = static_cast<int>(j.num("hidden_size", 0));
  c.layers = static_cast<int>(j.num("num_hidden_layers", 0));
  c.heads = static_cast<int>(j.num("num_attention_heads", 0));
  c.inter = static_cast<int>(j.num("intermediate_size", 0));
  c.max_pos = static_cast<int>(j.num("max_position_embeddings", 512));
  c.type_vocab = static_cast<int>(j.num("type_vocab_size", 2));
  c.ln_eps = static_cast<float>(j.num("layer_norm_eps", 1e-12));
  c.pos_offset = type == "bert" ? 0 : static_cast<int>(j.num("pad_token_id", 1)) + 1;  // RoBERTa: positions start at padding_idx + 1
  if (c.vocab < 1 || c.hidden < 1 || c.layers < 1 || c.heads < 1 || c.inter < 1) throw std::runtime_error("config.json: missing or invalid BERT dimensions");
  if (c.hidden % c.heads) throw std::runtime_error("config.json: hidden_size is not a multiple of num_attention_heads");
  if (c.max_pos <= c.pos_offset) throw std::runtime_error("config.json: max_position_embeddings too small");
  return c;
}

BertModel build_bert(const BertConfig& c) {
  if (c.batch < 1 || c.seq < 1) throw std::invalid_argument("bert: batch and seq must be >= 1");
  if (c.hidden % c.heads) throw std::invalid_argument("bert: hidden must be a multiple of heads");
  if (c.seq + c.pos_offset > c.max_pos) throw std::invalid_argument("bert: seq exceeds the model's position table");
  BertModel m;
  Graph& g = m.g;
  const int64_t R = static_cast<int64_t>(c.batch) * c.seq, H = c.hidden;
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
  int x = layer_norm(m.emb, "embeddings.LayerNorm");
  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "encoder.layer." + std::to_string(l) + ".";
    const int q = linear(x, p + "attention.self.query", H, H);
    const int k = linear(x, p + "attention.self.key", H, H);
    const int v = linear(x, p + "attention.self.value", H, H);
    const int ctx = g.attn_bidir(q, k, v, m.lens, c.seq, c.heads, c.head_dim());
    const int a = layer_norm(g.add(linear(ctx, p + "attention.output.dense", H, H), x), p + "attention.output.LayerNorm");
    const int mid = g.gelu(linear(a, p + "intermediate.dense", H, c.inter));
    x = layer_norm(g.add(linear(mid, p + "output.dense", c.inter, H), a), p + "output.LayerNorm");
  }
  m.hidden_out = x;
  m.pooled = g.matmul(m.pool, x);
  return m;
}

}  // namespace aic::nn
