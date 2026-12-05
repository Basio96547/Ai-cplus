#include "nn/llama.h"

#include <stdexcept>

namespace aic::nn {

namespace {
struct Builder {
  const LlamaConfig& c;
  LlamaModel& m;
  bool base_trainable() const { return c.lora_rank == 0 && !c.head_only; }

  int param(const std::string& name, std::vector<int64_t> shape, bool trainable) {
    int id = m.g.param(std::move(shape), name, trainable);
    m.params[name] = id;
    return id;
  }

  // y = x W^T (HF layout: W is [out, in]) + scale * (x A) B  when LoRA is on for this layer.
  int linear(int x, const std::string& name, int64_t in, int64_t out, bool lora, bool bias = false) {
    const int w = param(name + ".weight", {out, in}, base_trainable());
    int y = m.g.matmul(x, w, false, true);
    if (bias) y = m.g.add_bias(y, param(name + ".bias", {out}, base_trainable()));
    if (c.lora_rank > 0 && lora) {
      const int a = param(name + ".lora_A", {in, c.lora_rank}, true);
      const int b = param(name + ".lora_B", {c.lora_rank, out}, true);
      m.lora_params.push_back(a);
      m.lora_params.push_back(b);
      const int delta = m.g.scale(m.g.matmul(m.g.matmul(x, a), b), c.lora_alpha / static_cast<float>(c.lora_rank));
      y = m.g.add(y, delta);
    }
    return y;
  }

  int norm(int x, const std::string& name) {
    return m.g.rmsnorm(x, param(name + ".weight", {c.hidden}, base_trainable()), c.rms_eps);
  }

  // Qwen3 q_norm / k_norm: RMSNorm over head_dim of every head. Viewing [R, heads*D] as [R*heads, D] makes each row one head.
  int head_norm(int x, int64_t rows, int heads, int64_t D, const std::string& name) {
    const int w = param(name + ".weight", {D}, base_trainable());
    return m.g.reshape(m.g.rmsnorm(m.g.reshape(x, {rows * heads, D}), w, c.rms_eps), {rows, heads * D});
  }
};
}  // namespace

LlamaModel build_llama(const LlamaConfig& c) {
  if (c.num_classes > 0 && (c.decode_ctx > 0 || c.last_row_logits)) throw std::invalid_argument("llama: num_classes excludes decode_ctx / last_row_logits");
  if (c.decode_ctx > 1024) throw std::invalid_argument("llama: decode_ctx must be <= 1024");
  if (c.heads <= 0 || c.kv_heads <= 0 || c.heads % c.kv_heads || c.head_dim() <= 0 || c.head_dim() % 2 || (c.head_dim_override <= 0 && c.hidden % c.heads))
    throw std::invalid_argument("llama: bad head configuration");
  LlamaModel m;
  Builder b{c, m};
  Graph& g = m.g;
  const bool decode = c.decode_ctx > 0;
  const int R = decode ? 1 : c.batch * c.seq, D = c.head_dim(), qd = c.heads * D, kvd = c.kv_heads * D;  // qd != hidden with an explicit head_dim

  m.ids = g.input({R}, "ids");
  if (decode) m.pos = g.input({1}, "pos");
  else if (c.num_classes > 0) {
    m.labels = g.input({c.batch}, "labels");
    m.pool = g.input({c.batch, R}, "pool");
  } else {
    m.labels = g.input({c.last_row_logits ? c.batch : R}, "labels");
    if (c.last_row_logits) m.pos = g.input({c.batch}, "pos");
  }
  const int embed = b.param("model.embed_tokens.weight", {c.vocab, c.hidden}, false);
  int h = g.embedding(embed, m.ids);

  for (int l = 0; l < c.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    int n = b.norm(h, p + "input_layernorm");
    int q = b.linear(n, p + "self_attn.q_proj", c.hidden, qd, c.lora_attn, c.qkv_bias);
    int k = b.linear(n, p + "self_attn.k_proj", c.hidden, kvd, c.lora_attn, c.qkv_bias);
    int v = b.linear(n, p + "self_attn.v_proj", c.hidden, kvd, c.lora_attn, c.qkv_bias);
    if (c.qk_norm) {
      q = b.head_norm(q, R, c.heads, D, p + "self_attn.q_norm");
      k = b.head_norm(k, R, c.kv_heads, D, p + "self_attn.k_norm");
    }
    int a;
    if (decode) {
      q = g.rope_pos(q, m.pos, c.heads, D, c.rope_theta, c.rope);
      k = g.rope_pos(k, m.pos, c.kv_heads, D, c.rope_theta, c.rope);
      const int kc = g.input({c.decode_ctx, kvd}, "kcache." + std::to_string(l)), vc = g.input({c.decode_ctx, kvd}, "vcache." + std::to_string(l));
      m.kcache.push_back(kc); m.vcache.push_back(vc);
      const int dep = g.kv_write(kc, vc, k, v, m.pos);
      a = g.attn_decode(q, kc, vc, m.pos, dep, c.heads, c.kv_heads, D);
    } else {
      q = g.rope(q, c.seq, c.heads, D, c.rope_theta, false, c.rope);
      k = g.rope(k, c.seq, c.kv_heads, D, c.rope_theta, false, c.rope);
      a = g.attention(q, k, v, c.seq, c.heads, c.kv_heads, D);
    }
    h = g.add(h, b.linear(a, p + "self_attn.o_proj", qd, c.hidden, c.lora_attn, c.o_bias));

    int n2 = b.norm(h, p + "post_attention_layernorm");
    int gate = b.linear(n2, p + "mlp.gate_proj", c.hidden, c.inter, c.lora_mlp, c.mlp_bias);
    int up = b.linear(n2, p + "mlp.up_proj", c.hidden, c.inter, c.lora_mlp, c.mlp_bias);
    int mid = g.mul(g.silu(gate), up);
    h = g.add(h, b.linear(mid, p + "mlp.down_proj", c.inter, c.hidden, c.lora_mlp, c.mlp_bias));
  }
  h = b.norm(h, "model.norm");
  if (c.num_classes > 0) {
    m.score = b.param("score.weight", {c.num_classes, c.hidden}, true);
    m.pooled = g.matmul(m.pool, h);
    m.logits = g.matmul(m.pooled, m.score, false, true);  // pooled [batch, hidden] -> class scores
    m.loss = g.softmax_ce(m.logits, m.labels);
    return m;
  }
  if (c.last_row_logits && !decode) h = g.embedding(h, m.pos);  // gather the rows that are actually needed
  // output head: logits = h W^T with W the (tied) embedding table or the separate lm_head
  m.logits = g.matmul(h, c.tie_embeddings ? embed : b.param("lm_head.weight", {c.vocab, c.hidden}, b.base_trainable()), false, true);
  m.loss = decode ? m.logits : g.softmax_ce(m.logits, m.labels);
  return m;
}

}  // namespace aic::nn
