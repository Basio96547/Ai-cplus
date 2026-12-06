#include "nn/clip.h"

#include <cmath>
#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

namespace {

// A tower's settings live in config.json["text_config"]; the legacy "text_config_dict" overrides single keys of it (as in
// transformers). Either may be absent or null (the OpenAI checkpoints have "text_config_dict": null).
struct Layered {
  const io::Json* base = nullptr;
  const io::Json* over = nullptr;
  const io::Json* get(const char* key) const {
    for (const io::Json* o : {over, base}) {
      const io::Json* v = o ? o->get(key) : nullptr;
      if (v && v->type != io::Json::Type::Null) return v;
    }
    return nullptr;
  }
  int integer(const char* key, int dflt, int lo, int hi) const {
    const io::Json* v = get(key);
    if (!v) return dflt;
    if (v->type != io::Json::Type::Num || !(v->n >= lo && v->n <= hi) || v->n != std::floor(v->n))
      throw std::runtime_error(std::string("config.json: ") + key + " must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return static_cast<int>(v->n);
  }
  HiddenAct act(HiddenAct dflt) const {
    const io::Json* v = get("hidden_act");
    if (!v) return dflt;
    if (v->type != io::Json::Type::Str) throw std::runtime_error("config.json: hidden_act must be a string");
    return parse_hidden_act(v->s);
  }
  float eps(float dflt) const {
    const io::Json* v = get("layer_norm_eps");
    if (!v) return dflt;
    if (v->type != io::Json::Type::Num || !(v->n > 0 && v->n < 1)) throw std::runtime_error("config.json: layer_norm_eps must be a number in (0, 1)");
    return static_cast<float>(v->n);
  }
};

Layered layered(const io::Json& root, const char* base, const char* over) {
  Layered l;
  auto object = [&](const char* k) -> const io::Json* {
    const io::Json* v = root.get(k);
    if (!v || v->type == io::Json::Type::Null) return nullptr;
    if (v->type != io::Json::Type::Obj) throw std::runtime_error(std::string("config.json: ") + k + " must be an object");
    return v;
  };
  l.base = object(base);
  l.over = object(over);
  return l;
}

}  // namespace

ClipConfig parse_clip_config(const std::string& text) {
  const io::Json j = io::parse_json(text);
  if (j.type != io::Json::Type::Obj) throw std::runtime_error("config.json must be a JSON object");
  const io::Json* mt = j.get("model_type");
  const std::string type = mt && mt->type == io::Json::Type::Str ? mt->s : "";
  if (type != "clip")
    throw std::runtime_error("config.json: model_type \"" + type + "\" is not a CLIP model (clip); standalone clip_text_model / clip_vision_model checkpoints are not supported");
  ClipConfig c;
  const Layered t = layered(j, "text_config", "text_config_dict"), v = layered(j, "vision_config", "vision_config_dict");
  c.text.vocab = t.integer("vocab_size", c.text.vocab, 1, 1 << 22);
  c.text.hidden = t.integer("hidden_size", c.text.hidden, 1, 1 << 14);
  c.text.layers = t.integer("num_hidden_layers", c.text.layers, 1, 256);
  c.text.heads = t.integer("num_attention_heads", c.text.heads, 1, 256);
  c.text.inter = t.integer("intermediate_size", c.text.inter, 1, 1 << 17);
  c.text.max_pos = t.integer("max_position_embeddings", c.text.max_pos, 2, 4096);
  c.text.eos_token_id = t.integer("eos_token_id", c.text.eos_token_id, 0, 1 << 22);
  c.text.ln_eps = t.eps(c.text.ln_eps);
  c.text.act = t.act(c.text.act);
  c.vision.hidden = v.integer("hidden_size", c.vision.hidden, 1, 1 << 14);
  c.vision.layers = v.integer("num_hidden_layers", c.vision.layers, 1, 256);
  c.vision.heads = v.integer("num_attention_heads", c.vision.heads, 1, 256);
  c.vision.inter = v.integer("intermediate_size", c.vision.inter, 1, 1 << 17);
  c.vision.image = v.integer("image_size", c.vision.image, 1, 4096);
  c.vision.patch = v.integer("patch_size", c.vision.patch, 1, 4096);
  c.vision.channels = v.integer("num_channels", c.vision.channels, 1, 16);
  c.vision.ln_eps = v.eps(c.vision.ln_eps);
  c.vision.act = v.act(c.vision.act);
  Layered top;
  top.base = &j;
  c.projection_dim = top.integer("projection_dim", c.projection_dim, 1, 1 << 16);
  const io::Json* ls = j.get("logit_scale_init_value");
  if (ls && ls->type == io::Json::Type::Num) c.logit_scale_init = static_cast<float>(ls->n);
  if (c.text.hidden % c.text.heads) throw std::runtime_error("config.json: text hidden_size is not a multiple of num_attention_heads");
  if (c.vision.hidden % c.vision.heads) throw std::runtime_error("config.json: vision hidden_size is not a multiple of num_attention_heads");
  if (c.vision.patch > c.vision.image || c.vision.image % c.vision.patch)
    throw std::runtime_error("config.json: image_size " + std::to_string(c.vision.image) + " is not a multiple of patch_size " + std::to_string(c.vision.patch));
  return c;
}

ClipConfig read_clip_config(const std::string& dir) { return parse_clip_config(io::read_file(dir + "/config.json")); }

ClipVisionModel build_clip_vision(const ClipConfig& cfg, int batch) {
  const ClipVisionConfig& c = cfg.vision;
  if (batch < 1) throw std::invalid_argument("clip vision: batch must be at least 1");
  ClipVisionModel m;
  Graph& g = m.g;
  const int64_t B = batch, H = c.hidden, T = c.tokens(), N = static_cast<int64_t>(c.grid()) * c.grid();
  auto param = [&](const std::string& name, std::vector<int64_t> shape) {
    const int id = g.param(std::move(shape), name, false);
    m.params[name] = id;
    return id;
  };
  m.pixels = g.input({B, c.channels, c.image, c.image}, "pixel_values");
  m.lens = g.input({B}, "lens");
  const int w = param("vision_model.embeddings.patch_embedding.weight", {H, c.channels, c.patch, c.patch});
  int pe = g.conv2d_ex(m.pixels, w, -1, c.patch, c.patch, 0, 0, 1, 1, 1);  // [B, H, g, g], no bias
  pe = g.permute(g.reshape(pe, {B, H, N}), {0, 2, 1});                      // [B, N, H]
  const int cls = g.expand(g.reshape(param("vision_model.embeddings.class_embedding", {H}), {1, 1, H}), {B, 1, H});
  int x = g.badd(g.concat({cls, pe}, 1), param("vision_model.embeddings.position_embedding.weight", {T, H}));
  x = g.reshape(x, {B * T, H});
  x = g.layer_norm(x, param("vision_model.pre_layrnorm.weight", {H}), param("vision_model.pre_layrnorm.bias", {H}), c.ln_eps);  // sic: the checkpoints spell it so

  EncoderSpec s;
  s.names = EncoderSpec::Names::Clip;
  s.prefix = "vision_model.";
  s.layers = c.layers; s.hidden = c.hidden; s.heads = c.heads; s.inter = c.inter;
  s.batch = batch; s.seq = static_cast<int>(T);
  s.eps = c.ln_eps; s.act = c.act; s.lens = m.lens;
  m.hidden_out = build_preln_layers(g, m.params, x, s);
  const int cls_row = g.reshape(g.slice(g.reshape(m.hidden_out, {B, T, H}), 1, 0, 1), {B, H});
  m.pooled = g.layer_norm(cls_row, param("vision_model.post_layernorm.weight", {H}), param("vision_model.post_layernorm.bias", {H}), c.ln_eps);
  m.embeds = g.matmul(m.pooled, param("visual_projection.weight", {cfg.projection_dim, H}), false, true);
  return m;
}

ClipTextModel build_clip_text(const ClipConfig& cfg, int batch, int seq) {
  const ClipTextConfig& c = cfg.text;
  if (batch < 1 || seq < 1 || seq > c.max_pos) throw std::invalid_argument("clip text: batch must be >= 1 and seq in [1, max_position_embeddings]");
  ClipTextModel m;
  Graph& g = m.g;
  const int64_t B = batch, S = seq, H = c.hidden;
  auto param = [&](const std::string& name, std::vector<int64_t> shape) {
    const int id = g.param(std::move(shape), name, false);
    m.params[name] = id;
    return id;
  };
  m.emb = g.input({B * S, H}, "emb");
  m.pick = g.input({B, B * S}, "pick");
  EncoderSpec s;
  s.names = EncoderSpec::Names::Clip;
  s.prefix = "text_model.";
  s.layers = c.layers; s.hidden = c.hidden; s.heads = c.heads; s.inter = c.inter;
  s.batch = batch; s.seq = seq;
  s.eps = c.ln_eps; s.act = c.act; s.causal = true;
  const int x = build_preln_layers(g, m.params, m.emb, s);
  m.hidden_out = g.layer_norm(x, param("text_model.final_layer_norm.weight", {H}), param("text_model.final_layer_norm.bias", {H}), c.ln_eps);
  m.pooled = g.matmul(m.pick, m.hidden_out);
  m.embeds = g.matmul(m.pooled, param("text_projection.weight", {cfg.projection_dim, H}), false, true);
  return m;
}

int clip_eos_index(const std::vector<int>& ids, int eos_token_id) {
  if (ids.empty()) return 0;
  size_t at = 0;
  if (eos_token_id == 2) {
    for (size_t i = 1; i < ids.size(); ++i)
      if (ids[i] > ids[at]) at = i;  // first maximum, like torch.argmax
  } else {
    for (size_t i = 0; i < ids.size(); ++i)
      if (ids[i] == eos_token_id) { at = i; break; }
  }
  return static_cast<int>(at);
}

}  // namespace aic::nn
