#include "nn/vit.h"

#include <cstdlib>
#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

HiddenAct parse_hidden_act(const std::string& n) {
  if (n == "gelu") return HiddenAct::Gelu;
  if (n == "gelu_new" || n == "gelu_pytorch_tanh" || n == "gelu_fast") return HiddenAct::GeluTanh;
  if (n == "quick_gelu") return HiddenAct::QuickGelu;
  if (n == "relu") return HiddenAct::Relu;
  if (n == "silu" || n == "swish") return HiddenAct::Silu;
  if (n == "tanh") return HiddenAct::Tanh;
  throw std::runtime_error("config.json: hidden_act \"" + n + "\" is not supported (gelu, gelu_new, gelu_pytorch_tanh, gelu_fast, quick_gelu, relu, silu, tanh)");
}

int apply_hidden_act(Graph& g, HiddenAct a, int x) {
  switch (a) {
    case HiddenAct::Gelu: return g.gelu(x);
    case HiddenAct::GeluTanh: return g.gelu_tanh(x);
    case HiddenAct::QuickGelu: return g.quick_gelu(x);
    case HiddenAct::Relu: return g.relu(x);
    case HiddenAct::Silu: return g.silu(x);
    case HiddenAct::Tanh: return g.tanh(x);
  }
  throw std::logic_error("apply_hidden_act");
}

namespace {

// image_size / patch_size are an int in every checkpoint of the hub; a [h, w] pair is accepted when it is square.
int square_size(const io::Json& j, const char* key, int dflt) {
  const io::Json* v = j.get(key);
  if (!v || v->type == io::Json::Type::Null) return dflt;
  if (v->type == io::Json::Type::Num) return static_cast<int>(v->n);
  if (v->type == io::Json::Type::Arr && v->a.size() == 2 && v->a[0].type == io::Json::Type::Num && v->a[1].type == io::Json::Type::Num && v->a[0].n == v->a[1].n)
    return static_cast<int>(v->a[0].n);
  throw std::runtime_error(std::string("config.json: ") + key + " must be one number (square images and patches only)");
}

int int_field(const io::Json& j, const char* key, int dflt, int lo, int hi) {
  const double v = j.num(key, dflt);
  if (!(v >= lo && v <= hi) || v != static_cast<double>(static_cast<int64_t>(v)))
    throw std::runtime_error(std::string("config.json: ") + key + " = " + std::to_string(v) + " is outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return static_cast<int>(v);
}

}  // namespace

VitConfig read_vit_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/config.json"));
  if (j.type != io::Json::Type::Obj) throw std::runtime_error("config.json must be a JSON object");
  const io::Json* mt = j.get("model_type");
  const std::string type = mt && mt->type == io::Json::Type::Str ? mt->s : "";
  if (type != "vit" && type != "deit") throw std::runtime_error("config.json: model_type \"" + type + "\" is not a ViT (vit, deit)");
  VitConfig c;
  c.hidden = int_field(j, "hidden_size", 768, 1, 1 << 16);
  c.layers = int_field(j, "num_hidden_layers", 12, 1, 1024);
  c.heads = int_field(j, "num_attention_heads", 12, 1, 1024);
  c.inter = int_field(j, "intermediate_size", 3072, 1, 1 << 18);
  c.image = square_size(j, "image_size", 224);
  c.patch = square_size(j, "patch_size", 16);
  c.channels = int_field(j, "num_channels", 3, 1, 16);
  if (c.image < 1 || c.image > 4096 || c.patch < 1 || c.patch > c.image || c.image % c.patch)
    throw std::runtime_error("config.json: image_size " + std::to_string(c.image) + " is not a multiple of patch_size " + std::to_string(c.patch));
  if (c.hidden % c.heads) throw std::runtime_error("config.json: hidden_size is not a multiple of num_attention_heads");
  c.ln_eps = static_cast<float>(j.num("layer_norm_eps", 1e-12));
  const io::Json* act = j.get("hidden_act");
  if (act && act->type == io::Json::Type::Str) c.act = parse_hidden_act(act->s);
  const io::Json* qb = j.get("qkv_bias");
  c.qkv_bias = !(qb && qb->type == io::Json::Type::Bool && !qb->b);
  if (type == "deit") c.special_tokens = 2;
  const io::Json* id2 = j.get("id2label");
  if (id2 && id2->type == io::Json::Type::Obj) {
    const size_t n = id2->o.size();
    if (n > (1u << 20)) throw std::runtime_error("config.json: id2label is absurdly long");
    c.id2label.assign(n, std::string());
    for (const auto& [k, v] : id2->o) {
      char* end = nullptr;
      const long idx = std::strtol(k.c_str(), &end, 10);
      if (end == k.c_str() || *end || idx < 0 || static_cast<size_t>(idx) >= n || v.type != io::Json::Type::Str)
        throw std::runtime_error("config.json: id2label key \"" + k + "\" is not a label index in [0, " + std::to_string(n) + ")");
      c.id2label[static_cast<size_t>(idx)] = v.s;
    }
  }
  const io::Json* arch = j.get("architectures");
  std::string a0 = arch && arch->type == io::Json::Type::Arr && !arch->a.empty() && arch->a[0].type == io::Json::Type::Str ? arch->a[0].s : "";
  const bool classification = a0.find("ImageClassification") != std::string::npos;
  c.teacher_heads = a0.find("WithTeacher") != std::string::npos;
  c.pooler = !classification;  // ViTModel / DeiTModel; the loader drops it when the checkpoint has no pooler.dense
  c.pooler_size = int_field(j, "pooler_output_size", c.hidden, 1, 1 << 16);
  const io::Json* pact = j.get("pooler_act");
  if (c.pooler && pact && pact->type == io::Json::Type::Str && pact->s != "tanh")
    throw std::runtime_error("config.json: pooler_act \"" + pact->s + "\" is not supported (tanh)");
  if (classification) {
    c.num_labels = c.id2label.empty() ? int_field(j, "num_labels", 2, 1, 1 << 20) : static_cast<int>(c.id2label.size());
    if (c.id2label.empty()) for (int i = 0; i < c.num_labels; ++i) c.id2label.push_back("LABEL_" + std::to_string(i));
    for (size_t i = 0; i < c.id2label.size(); ++i) if (c.id2label[i].empty()) c.id2label[i] = "LABEL_" + std::to_string(i);
  }
  return c;
}

int build_preln_layers(Graph& g, std::map<std::string, int>& params, int x, const EncoderSpec& s) {
  if (s.layers < 1 || s.hidden < 1 || s.heads < 1 || s.hidden % s.heads || s.inter < 1 || s.batch < 1 || s.seq < 1)
    throw std::invalid_argument("build_preln_layers: invalid dimensions");
  const int64_t H = s.hidden;
  auto param = [&](const std::string& name, std::vector<int64_t> shape) {
    const int id = g.param(std::move(shape), s.prefix + name, false);
    params[s.prefix + name] = id;
    return id;
  };
  auto linear = [&](int in, const std::string& name, int64_t n_in, int64_t n_out, bool bias) {
    const int y = g.matmul(in, param(name + ".weight", {n_out, n_in}), false, true);  // HF layout: W is [out, in]
    return bias ? g.add_bias(y, param(name + ".bias", {n_out})) : y;
  };
  auto norm = [&](int in, const std::string& name) { return g.layer_norm(in, param(name + ".weight", {H}), param(name + ".bias", {H}), s.eps); };
  const bool vit = s.names == EncoderSpec::Names::Vit;
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = vit ? "encoder.layer." + std::to_string(l) + "." : "encoder.layers." + std::to_string(l) + ".";
    const std::string ln1 = p + (vit ? "layernorm_before" : "layer_norm1"), ln2 = p + (vit ? "layernorm_after" : "layer_norm2");
    const std::string qn = p + (vit ? "attention.attention.query" : "self_attn.q_proj"), kn = p + (vit ? "attention.attention.key" : "self_attn.k_proj"),
                      vn = p + (vit ? "attention.attention.value" : "self_attn.v_proj"), on = p + (vit ? "attention.output.dense" : "self_attn.out_proj");
    const std::string f1 = p + (vit ? "intermediate.dense" : "mlp.fc1"), f2 = p + (vit ? "output.dense" : "mlp.fc2");
    const int h = norm(x, ln1);
    const int q = linear(h, qn, H, H, s.qkv_bias), k = linear(h, kn, H, H, s.qkv_bias), v = linear(h, vn, H, H, s.qkv_bias);
    const int D = s.hidden / s.heads;
    const int ctx = s.causal ? g.attention(q, k, v, s.seq, s.heads, s.heads, D) : g.attn_bidir(q, k, v, s.lens, s.seq, s.heads, D);
    x = g.add(x, linear(ctx, on, H, H, true));
    const int h2 = norm(x, ln2);
    x = g.add(x, linear(apply_hidden_act(g, s.act, linear(h2, f1, H, s.inter, true)), f2, s.inter, H, true));
  }
  return x;
}

VitModel build_vit(const VitConfig& c) {
  if (c.batch < 1 || c.hidden % c.heads || c.image % c.patch || c.special_tokens < 1 || c.special_tokens > 2)
    throw std::invalid_argument("vit: invalid configuration");
  VitModel m;
  Graph& g = m.g;
  const int64_t B = c.batch, H = c.hidden, T = c.tokens(), N = static_cast<int64_t>(c.grid()) * c.grid();
  auto param = [&](const std::string& name, std::vector<int64_t> shape) {
    const int id = g.param(std::move(shape), name, false);
    m.params[name] = id;
    return id;
  };
  m.pixels = g.input({B, c.channels, c.image, c.image}, "pixel_values");
  m.lens = g.input({B}, "lens");
  const int w = param("embeddings.patch_embeddings.projection.weight", {H, c.channels, c.patch, c.patch});
  const int b = param("embeddings.patch_embeddings.projection.bias", {H});
  int pe = g.conv2d_ex(m.pixels, w, b, c.patch, c.patch, 0, 0, 1, 1, 1);        // [B, H, g, g]
  pe = g.permute(g.reshape(pe, {B, H, N}), {0, 2, 1});                          // [B, N, H]
  std::vector<int> parts;
  parts.push_back(g.expand(param("embeddings.cls_token", {1, 1, H}), {B, 1, H}));
  if (c.special_tokens == 2) parts.push_back(g.expand(param("embeddings.distillation_token", {1, 1, H}), {B, 1, H}));
  parts.push_back(pe);
  int x = g.badd(g.concat(parts, 1), param("embeddings.position_embeddings", {1, T, H}));  // [B, T, H]
  x = g.reshape(x, {B * T, H});

  EncoderSpec s;
  s.names = EncoderSpec::Names::Vit;
  s.layers = c.layers; s.hidden = c.hidden; s.heads = c.heads; s.inter = c.inter;
  s.batch = c.batch; s.seq = static_cast<int>(T);
  s.eps = c.ln_eps; s.act = c.act; s.qkv_bias = c.qkv_bias; s.lens = m.lens;
  x = build_preln_layers(g, m.params, x, s);
  m.hidden_out = g.layer_norm(x, param("layernorm.weight", {H}), param("layernorm.bias", {H}), c.ln_eps);

  const int seq3 = g.reshape(m.hidden_out, {B, T, H});
  auto row = [&](int index) { return g.reshape(g.slice(seq3, 1, index, 1), {B, H}); };
  m.cls = row(0);
  auto linear = [&](int in, const std::string& name, int64_t n_out) {
    return g.add_bias(g.matmul(in, param(name + ".weight", {n_out, H}), false, true), param(name + ".bias", {n_out}));
  };
  if (c.pooler) m.pooled = g.tanh(linear(m.cls, "pooler.dense", c.pooler_size > 0 ? c.pooler_size : H));
  if (c.num_labels > 0) {
    if (c.teacher_heads) {
      if (c.special_tokens != 2) throw std::invalid_argument("vit: teacher heads need the distillation token");
      m.logits = g.scale(g.add(linear(m.cls, "cls_classifier", c.num_labels), linear(row(1), "distillation_classifier", c.num_labels)), 0.5f);
    } else {
      m.logits = linear(m.cls, "classifier", c.num_labels);
    }
  }
  return m;
}

}  // namespace aic::nn
