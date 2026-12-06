#include "nn/whisper.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "io/json.h"

namespace aic::nn {

// ---- config -----------------------------------------------------------------------------------------------------------------

namespace {
int json_int(const io::Json& j, const char* key, int fallback, bool required = false) {
  const io::Json* v = j.get(key);
  if (!v || v->type == io::Json::Type::Null) {
    if (required) throw std::runtime_error(std::string("config.json: \"") + key + "\" is missing");
    return fallback;
  }
  if (v->type != io::Json::Type::Num || !std::isfinite(v->n) || v->n != std::floor(v->n) || std::fabs(v->n) > 2e9)
    throw std::runtime_error(std::string("config.json: \"") + key + "\" must be an integer");
  return static_cast<int>(v->n);
}
}  // namespace

void validate_whisper_config(const WhisperConfig& c) {
  auto range = [](const char* what, long v, long lo, long hi) {
    if (v < lo || v > hi) throw std::runtime_error(std::string("whisper config: ") + what + " = " + std::to_string(v) + " is outside [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  };
  range("vocab_size", c.vocab, 2, 4000000);
  range("num_mel_bins", c.n_mels, 1, 512);
  range("d_model", c.d_model, 2, 8192);
  range("encoder_layers", c.enc_layers, 1, 128);
  range("decoder_layers", c.dec_layers, 1, 128);
  range("encoder_attention_heads", c.enc_heads, 1, 128);
  range("decoder_attention_heads", c.dec_heads, 1, 128);
  range("encoder_ffn_dim", c.enc_ffn, 1, 65536);
  range("decoder_ffn_dim", c.dec_ffn, 1, 65536);
  range("max_source_positions", c.max_source, 1, 1536);  // the GPU attention keeps one score row (<= 1536 keys) in local memory
  range("max_target_positions", c.max_target, 1, 1024);  // the GPU decode attention keeps <= 1024 cached positions
  range("batch", c.batch, 1, 64);
  range("dec_len", c.dec_len, 1, c.max_target);
  range("decode_ctx", c.decode_ctx, 0, c.max_target);
  if (c.d_model % c.enc_heads || c.d_model % c.dec_heads) throw std::runtime_error("whisper config: d_model is not a multiple of the number of attention heads");
  if (c.enc_head_dim() > 128 || c.dec_head_dim() > 128) throw std::runtime_error("whisper config: head size above 128 is not supported");
  if (!(c.ln_eps > 0.0f) || !std::isfinite(c.ln_eps)) throw std::runtime_error("whisper config: layer norm epsilon must be positive");
}

WhisperConfig parse_whisper_config(const std::string& text) {
  const io::Json j = io::parse_json(text);
  if (j.type != io::Json::Type::Obj) throw std::runtime_error("config.json: not a JSON object");
  const io::Json* mt = j.get("model_type");
  if (!mt || mt->s != "whisper") throw std::runtime_error("config.json: model_type \"" + (mt ? mt->s : std::string()) + "\" is not whisper");
  if (const io::Json* act = j.get("activation_function"); act && act->type == io::Json::Type::Str && act->s != "gelu")
    throw std::runtime_error("config.json: activation_function \"" + act->s + "\" is not supported (Whisper uses exact gelu)");
  WhisperConfig c;
  c.vocab = json_int(j, "vocab_size", 51865);
  c.n_mels = json_int(j, "num_mel_bins", 80);
  c.d_model = json_int(j, "d_model", 0, true);
  c.enc_layers = json_int(j, "encoder_layers", 0, true);
  c.dec_layers = json_int(j, "decoder_layers", 0, true);
  c.enc_heads = json_int(j, "encoder_attention_heads", 0, true);
  c.dec_heads = json_int(j, "decoder_attention_heads", 0, true);
  const int default_ffn = static_cast<int>(std::min<int64_t>(4 * static_cast<int64_t>(c.d_model), 1 << 30));  // no int overflow for an absurd d_model: validate_whisper_config refuses it below
  c.enc_ffn = json_int(j, "encoder_ffn_dim", default_ffn);
  c.dec_ffn = json_int(j, "decoder_ffn_dim", default_ffn);
  c.max_source = json_int(j, "max_source_positions", 1500);
  c.max_target = json_int(j, "max_target_positions", 448);
  if (const io::Json* t = j.get("tie_word_embeddings"); t && t->type == io::Json::Type::Bool) c.tie_embeddings = t->b;
  c.dec_len = std::min(c.dec_len, std::max(1, c.max_target));
  validate_whisper_config(c);
  return c;
}

WhisperConfig read_whisper_config(const std::string& dir) { return parse_whisper_config(io::read_file(dir + "/config.json")); }

Tensor whisper_sinusoids(int length, int channels, double max_timescale) {
  if (length < 1 || channels < 2 || channels % 2) throw std::invalid_argument("whisper_sinusoids: need length >= 1 and an even number of channels >= 2");
  Tensor t({length, channels});
  const int half = channels / 2;
  const double inc = std::log(max_timescale) / std::max(1, half - 1);
  for (int i = 0; i < length; ++i)
    for (int j = 0; j < half; ++j) {
      const double a = static_cast<double>(i) * std::exp(-inc * j);
      t[static_cast<size_t>(i) * static_cast<size_t>(channels) + static_cast<size_t>(j)] = static_cast<float>(std::sin(a));
      t[static_cast<size_t>(i) * static_cast<size_t>(channels) + static_cast<size_t>(half + j)] = static_cast<float>(std::cos(a));
    }
  return t;
}

// ---- graph building -----------------------------------------------------------------------------------------------------------

namespace {
struct Builder {
  Graph& g;
  std::map<std::string, int>& params;
  const WhisperConfig& c;

  int param(const std::string& name, std::vector<int64_t> shape) {
    auto it = params.find(name);  // a parameter used twice (the tied embedding) is one node
    if (it != params.end()) return it->second;
    const int id = g.param(std::move(shape), name, false);
    params[name] = id;
    return id;
  }
  // y = x W^T (+ b): HF layout, W is [out, in]
  int linear(int x, const std::string& name, int64_t in, int64_t out, bool bias) {
    int y = g.matmul(x, param(name + ".weight", {out, in}), false, true);
    if (bias) y = g.add_bias(y, param(name + ".bias", {out}));
    return y;
  }
  int norm(int x, const std::string& name) {
    return g.layer_norm(x, param(name + ".weight", {c.d_model}), param(name + ".bias", {c.d_model}), c.ln_eps);
  }
  int mlp(int x, const std::string& p, int ffn) {
    return linear(g.gelu(linear(x, p + "fc1", c.d_model, ffn, true)), p + "fc2", ffn, c.d_model, true);
  }
};

std::string enc_prefix(int l) { return "model.encoder.layers." + std::to_string(l) + "."; }
std::string dec_prefix(int l) { return "model.decoder.layers." + std::to_string(l) + "."; }
}  // namespace

WhisperEncoder build_whisper_encoder(const WhisperConfig& c) {
  validate_whisper_config(c);
  WhisperEncoder m;
  Graph& g = m.g;
  Builder b{g, m.params, c};
  const int64_t N = c.batch, S = c.max_source, d = c.d_model, H = c.enc_heads, D = c.enc_head_dim();
  m.mel = g.input({N, c.n_mels, c.mel_frames()}, "mel");
  // two convolutions: (n_mels -> d, k3, s1, p1) + GELU, (d -> d, k3, s2, p1) + GELU: 2 * max_source frames become max_source
  int x = g.gelu(g.conv1d(m.mel, b.param("model.encoder.conv1.weight", {d, c.n_mels, 3}), b.param("model.encoder.conv1.bias", {d}), 1, 1));
  x = g.gelu(g.conv1d(x, b.param("model.encoder.conv2.weight", {d, d, 3}), b.param("model.encoder.conv2.bias", {d}), 2, 1));
  x = g.reshape(g.permute(x, {0, 2, 1}), {N * S, d});  // [N, d, S] -> [N * S, d]
  const int pos = b.param("model.encoder.embed_positions.weight", {S, d});
  x = N == 1 ? g.add(x, pos) : g.reshape(g.badd(g.reshape(x, {N, S, d}), pos), {N * S, d});
  for (int l = 0; l < c.enc_layers; ++l) {
    const std::string p = enc_prefix(l);
    const int n = b.norm(x, p + "self_attn_layer_norm");
    const int q = b.linear(n, p + "self_attn.q_proj", d, d, true), k = b.linear(n, p + "self_attn.k_proj", d, d, false), v = b.linear(n, p + "self_attn.v_proj", d, d, true);
    const int a = g.xattn(q, k, v, -1, static_cast<int>(N), static_cast<int>(S), static_cast<int>(S), static_cast<int>(H), static_cast<int>(D), false);
    x = g.add(x, b.linear(a, p + "self_attn.out_proj", d, d, true));
    x = g.add(x, b.mlp(b.norm(x, p + "final_layer_norm"), p, c.enc_ffn));
  }
  m.out = b.norm(x, "model.encoder.layer_norm");
  return m;
}

WhisperCrossKv build_whisper_cross_kv(const WhisperConfig& c) {
  validate_whisper_config(c);
  WhisperCrossKv m;
  Graph& g = m.g;
  Builder b{g, m.params, c};
  const int64_t d = c.d_model;
  m.enc = g.input({static_cast<int64_t>(c.batch) * c.max_source, d}, "enc");
  for (int l = 0; l < c.dec_layers; ++l) {
    const std::string p = dec_prefix(l) + "encoder_attn.";
    m.k.push_back(b.linear(m.enc, p + "k_proj", d, d, false));
    m.v.push_back(b.linear(m.enc, p + "v_proj", d, d, true));
  }
  return m;
}

WhisperDecoder build_whisper_decoder(const WhisperConfig& c, bool with_loss) {
  validate_whisper_config(c);
  WhisperDecoder m;
  Graph& g = m.g;
  Builder b{g, m.params, c};
  const int64_t N = c.batch, T = c.dec_len, S = c.max_source, d = c.d_model, H = c.dec_heads, D = c.dec_head_dim();
  m.ids = g.input({N * T}, "ids");
  m.enc = g.input({N * S, d}, "enc");
  const int table = b.param("model.decoder.embed_tokens.weight", {c.vocab, d});
  const int pos = g.slice(b.param("model.decoder.embed_positions.weight", {c.max_target, d}), 0, 0, T);  // positions 0..T-1
  int x = g.embedding(table, m.ids);
  x = N == 1 ? g.add(x, pos) : g.reshape(g.badd(g.reshape(x, {N, T, d}), pos), {N * T, d});
  for (int l = 0; l < c.dec_layers; ++l) {
    const std::string p = dec_prefix(l);
    int n = b.norm(x, p + "self_attn_layer_norm");
    const int q = b.linear(n, p + "self_attn.q_proj", d, d, true), k = b.linear(n, p + "self_attn.k_proj", d, d, false), v = b.linear(n, p + "self_attn.v_proj", d, d, true);
    x = g.add(x, b.linear(g.xattn(q, k, v, -1, static_cast<int>(N), static_cast<int>(T), static_cast<int>(T), static_cast<int>(H), static_cast<int>(D), true), p + "self_attn.out_proj", d, d, true));
    n = b.norm(x, p + "encoder_attn_layer_norm");
    const std::string e = p + "encoder_attn.";
    const int cq = b.linear(n, e + "q_proj", d, d, true), ck = b.linear(m.enc, e + "k_proj", d, d, false), cv = b.linear(m.enc, e + "v_proj", d, d, true);
    x = g.add(x, b.linear(g.xattn(cq, ck, cv, -1, static_cast<int>(N), static_cast<int>(T), static_cast<int>(S), static_cast<int>(H), static_cast<int>(D), false), e + "out_proj", d, d, true));
    x = g.add(x, b.mlp(b.norm(x, p + "final_layer_norm"), p, c.dec_ffn));
  }
  m.hidden = b.norm(x, "model.decoder.layer_norm");
  m.logits = g.matmul(m.hidden, c.tie_embeddings ? table : b.param("proj_out.weight", {c.vocab, d}), false, true);
  if (with_loss) {
    m.labels = g.input({N * T}, "labels");
    m.loss = g.softmax_ce(m.logits, m.labels);
  }
  return m;
}

WhisperDecodeStep build_whisper_decode_step(const WhisperConfig& c) {
  if (c.decode_ctx < 1) throw std::runtime_error("whisper: decode_ctx must be >= 1 for the decode graph");
  validate_whisper_config(c);
  WhisperDecodeStep m;
  Graph& g = m.g;
  Builder b{g, m.params, c};
  const int64_t S = c.max_source, d = c.d_model;
  const int H = c.dec_heads, D = c.dec_head_dim();
  m.ids = g.input({1}, "ids");
  m.pos = g.input({1}, "pos");
  const int table = b.param("model.decoder.embed_tokens.weight", {c.vocab, d});
  int x = g.add(g.embedding(table, m.ids), g.embedding(b.param("model.decoder.embed_positions.weight", {c.max_target, d}), m.pos));
  for (int l = 0; l < c.dec_layers; ++l) {
    const std::string p = dec_prefix(l), idx = std::to_string(l);
    int n = b.norm(x, p + "self_attn_layer_norm");
    const int q = b.linear(n, p + "self_attn.q_proj", d, d, true), k = b.linear(n, p + "self_attn.k_proj", d, d, false), v = b.linear(n, p + "self_attn.v_proj", d, d, true);
    const int kc = g.input({c.decode_ctx, d}, "kcache." + idx), vc = g.input({c.decode_ctx, d}, "vcache." + idx);
    m.kcache.push_back(kc); m.vcache.push_back(vc);
    const int dep = g.kv_write(kc, vc, k, v, m.pos);
    x = g.add(x, b.linear(g.attn_decode(q, kc, vc, m.pos, dep, H, H, D), p + "self_attn.out_proj", d, d, true));
    n = b.norm(x, p + "encoder_attn_layer_norm");
    const std::string e = p + "encoder_attn.";
    const int cq = b.linear(n, e + "q_proj", d, d, true);
    const int xk = g.input({S, d}, "xk." + idx), xv = g.input({S, d}, "xv." + idx);
    m.xk.push_back(xk); m.xv.push_back(xv);
    x = g.add(x, b.linear(g.xattn(cq, xk, xv, -1, 1, 1, static_cast<int>(S), H, D, false), e + "out_proj", d, d, true));
    x = g.add(x, b.mlp(b.norm(x, p + "final_layer_norm"), p, c.dec_ffn));
  }
  const int h = b.norm(x, "model.decoder.layer_norm");
  m.logits = g.matmul(h, c.tie_embeddings ? table : b.param("proj_out.weight", {c.vocab, d}), false, true);
  return m;
}

// ---- weights ------------------------------------------------------------------------------------------------------------------

void load_whisper_params(const io::SafetensorsFile& st, const WhisperConfig& c, const Graph& g, const std::map<std::string, int>& params,
                         const std::function<void(int, Tensor&&)>& set) {
  const std::string kModel = "model.";
  // name as stored: with the "model." prefix (WhisperForConditionalGeneration) or without (WhisperModel)
  auto stored = [&](const std::string& name) -> std::string {
    if (st.has(name)) return name;
    if (name.compare(0, kModel.size(), kModel) == 0 && st.has(name.substr(kModel.size()))) return name.substr(kModel.size());
    if (st.has(kModel + name)) return kModel + name;
    return "";
  };
  for (const auto& [name, node] : params) {
    const std::vector<int64_t>& want = g.node(node).shape;
    std::string src = stored(name);
    if (src.empty() && name == "proj_out.weight") src = stored("model.decoder.embed_tokens.weight");
    if (src.empty()) {
      if (name == "model.encoder.embed_positions.weight") {  // not stored by some exports: it is a fixed function
        Tensor t = whisper_sinusoids(static_cast<int>(want[0]), static_cast<int>(want[1]));
        set(node, std::move(t));
        continue;
      }
      throw std::runtime_error("checkpoint is missing the tensor " + name);
    }
    Tensor t = st.load(src);
    if (t.shape() != want) {
      std::string got = "[", exp = "[";
      for (size_t i = 0; i < t.shape().size(); ++i) got += (i ? "," : "") + std::to_string(t.shape()[i]);
      for (size_t i = 0; i < want.size(); ++i) exp += (i ? "," : "") + std::to_string(want[i]);
      throw std::runtime_error("tensor " + src + " has shape " + got + "] but config.json implies " + exp + "]");
    }
    set(node, std::move(t));
  }
  (void)c;
}

// ---- tokens, prompt, greedy decoding --------------------------------------------------------------------------------------------

namespace {
// openai/whisper tokenizer.LANGUAGES (transformers' LANGUAGES, 100 entries) and the aliases of TO_LANGUAGE_CODE
const std::pair<const char*, const char*> kLanguages[] = {
    {"en", "english"}, {"zh", "chinese"}, {"de", "german"}, {"es", "spanish"}, {"ru", "russian"}, {"ko", "korean"}, {"fr", "french"}, {"ja", "japanese"},
    {"pt", "portuguese"}, {"tr", "turkish"}, {"pl", "polish"}, {"ca", "catalan"}, {"nl", "dutch"}, {"ar", "arabic"}, {"sv", "swedish"}, {"it", "italian"},
    {"id", "indonesian"}, {"hi", "hindi"}, {"fi", "finnish"}, {"vi", "vietnamese"}, {"he", "hebrew"}, {"uk", "ukrainian"}, {"el", "greek"}, {"ms", "malay"},
    {"cs", "czech"}, {"ro", "romanian"}, {"da", "danish"}, {"hu", "hungarian"}, {"ta", "tamil"}, {"no", "norwegian"}, {"th", "thai"}, {"ur", "urdu"},
    {"hr", "croatian"}, {"bg", "bulgarian"}, {"lt", "lithuanian"}, {"la", "latin"}, {"mi", "maori"}, {"ml", "malayalam"}, {"cy", "welsh"}, {"sk", "slovak"},
    {"te", "telugu"}, {"fa", "persian"}, {"lv", "latvian"}, {"bn", "bengali"}, {"sr", "serbian"}, {"az", "azerbaijani"}, {"sl", "slovenian"}, {"kn", "kannada"},
    {"et", "estonian"}, {"mk", "macedonian"}, {"br", "breton"}, {"eu", "basque"}, {"is", "icelandic"}, {"hy", "armenian"}, {"ne", "nepali"}, {"mn", "mongolian"},
    {"bs", "bosnian"}, {"kk", "kazakh"}, {"sq", "albanian"}, {"sw", "swahili"}, {"gl", "galician"}, {"mr", "marathi"}, {"pa", "punjabi"}, {"si", "sinhala"},
    {"km", "khmer"}, {"sn", "shona"}, {"yo", "yoruba"}, {"so", "somali"}, {"af", "afrikaans"}, {"oc", "occitan"}, {"ka", "georgian"}, {"be", "belarusian"},
    {"tg", "tajik"}, {"sd", "sindhi"}, {"gu", "gujarati"}, {"am", "amharic"}, {"yi", "yiddish"}, {"lo", "lao"}, {"uz", "uzbek"}, {"fo", "faroese"},
    {"ht", "haitian creole"}, {"ps", "pashto"}, {"tk", "turkmen"}, {"nn", "nynorsk"}, {"mt", "maltese"}, {"sa", "sanskrit"}, {"lb", "luxembourgish"},
    {"my", "myanmar"}, {"bo", "tibetan"}, {"tl", "tagalog"}, {"mg", "malagasy"}, {"as", "assamese"}, {"tt", "tatar"}, {"haw", "hawaiian"}, {"ln", "lingala"},
    {"ha", "hausa"}, {"ba", "bashkir"}, {"jw", "javanese"}, {"su", "sundanese"}, {"yue", "cantonese"}};
const std::pair<const char*, const char*> kLanguageAliases[] = {
    {"burmese", "my"}, {"valencian", "ca"}, {"flemish", "nl"}, {"haitian", "ht"}, {"letzeburgesch", "lb"}, {"pushto", "ps"}, {"panjabi", "pa"},
    {"moldavian", "ro"}, {"moldovan", "ro"}, {"sinhalese", "si"}, {"castilian", "es"}, {"mandarin", "zh"}};

std::string lower_trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
  std::string r = s.substr(a, b - a);
  for (char& ch : r) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  return r;
}

// an integer id (a number, or the first entry of a list: eos_token_id may be one) of `key` in j, or -1 when absent
int json_id(const io::Json* j, const char* key, const char* file) {
  if (!j) return -1;
  const io::Json* v = j->get(key);
  if (v && v->type == io::Json::Type::Arr && !v->a.empty()) v = &v->a[0];
  if (!v || v->type == io::Json::Type::Null) return -1;
  if (v->type != io::Json::Type::Num || !std::isfinite(v->n) || v->n != std::floor(v->n) || v->n < 0 || v->n > 2e9)
    throw std::runtime_error(std::string(file) + ": \"" + key + "\" must be a non-negative integer");
  return static_cast<int>(v->n);
}
std::vector<int> json_id_list(const io::Json* j, const char* key, const char* file, int vocab) {
  std::vector<int> r;
  const io::Json* v = j ? j->get(key) : nullptr;
  if (!v || v->type == io::Json::Type::Null) return r;
  if (v->type != io::Json::Type::Arr) throw std::runtime_error(std::string(file) + ": \"" + key + "\" must be a list of token ids");
  for (const io::Json& e : v->a) {
    if (e.type != io::Json::Type::Num || !std::isfinite(e.n) || e.n != std::floor(e.n) || e.n < 0 || e.n >= vocab)
      throw std::runtime_error(std::string(file) + ": \"" + key + "\" has an entry that is not a token id of this vocabulary (0.." + std::to_string(vocab - 1) + ")");
    r.push_back(static_cast<int>(e.n));
  }
  return r;
}
}  // namespace

std::string whisper_language_code(const std::string& name) {
  const std::string k = lower_trim(name);
  if (k.empty()) return "";
  for (const auto& [code, full] : kLanguages) if (k == code || k == full) return code;
  for (const auto& [alias, code] : kLanguageAliases) if (k == alias) return code;
  return "";
}
std::vector<std::string> whisper_language_codes() {
  std::vector<std::string> r;
  for (const auto& [code, full] : kLanguages) { (void)full; r.push_back(code); }
  return r;
}
std::string whisper_language_list() {
  std::string r;
  for (const auto& [code, full] : kLanguages) r += (r.empty() ? "" : ", ") + std::string(code) + " (" + full + ")";
  return r;
}

WhisperTokens parse_whisper_tokens(const std::string& generation_config_json, const std::string& config_json, const WhisperConfig& c,
                                   const std::function<int(const std::string&)>& lookup) {
  io::Json gen, cfg;
  const bool has_gen = !generation_config_json.empty();
  if (has_gen) gen = io::parse_json(generation_config_json);
  if (!config_json.empty()) cfg = io::parse_json(config_json);
  if (has_gen && gen.type != io::Json::Type::Obj) throw std::runtime_error("generation_config.json: not a JSON object");
  const io::Json* G = has_gen ? &gen : nullptr;
  const io::Json* C = cfg.type == io::Json::Type::Obj ? &cfg : nullptr;
  auto id_of = [&](const char* key, const char* token) -> int {
    int id = json_id(G, key, "generation_config.json");
    if (id < 0) id = json_id(C, key, "config.json");
    if (id < 0 && lookup) id = lookup(token);
    if (id >= c.vocab) throw std::runtime_error(std::string("whisper: ") + key + " = " + std::to_string(id) + " is outside the vocabulary of " + std::to_string(c.vocab));
    return id;
  };
  WhisperTokens t;
  t.sot = id_of("decoder_start_token_id", "<|startoftranscript|>");
  t.eos = id_of("eos_token_id", "<|endoftext|>");
  t.notimestamps = id_of("no_timestamps_token_id", "<|notimestamps|>");
  if (t.sot < 0) throw std::runtime_error("whisper: the id of <|startoftranscript|> is not in generation_config.json (decoder_start_token_id), config.json or the tokenizer");
  if (t.eos < 0) throw std::runtime_error("whisper: the id of the end token (eos_token_id / <|endoftext|>) is not in generation_config.json, config.json or the tokenizer");
  if (t.notimestamps < 0) throw std::runtime_error("whisper: the id of <|notimestamps|> is not in generation_config.json (no_timestamps_token_id) or the tokenizer");
  // languages: lang_to_id maps "<|en|>" -> id
  if (const io::Json* l = G ? G->get("lang_to_id") : nullptr; l && l->type == io::Json::Type::Obj) {
    for (const auto& m : l->o) {
      std::string code = m.first;
      if (code.size() > 4 && code.compare(0, 2, "<|") == 0 && code.compare(code.size() - 2, 2, "|>") == 0) code = code.substr(2, code.size() - 4);
      if (m.second.type != io::Json::Type::Num || m.second.n < 0 || m.second.n >= c.vocab || m.second.n != std::floor(m.second.n))
        throw std::runtime_error("generation_config.json: lang_to_id[\"" + m.first + "\"] is not a token id of this vocabulary");
      t.lang_to_id[code] = static_cast<int>(m.second.n);
    }
  } else if (lookup) {
    for (const auto& [code, full] : kLanguages) {
      (void)full;
      const int id = lookup(std::string("<|") + code + "|>");
      if (id >= 0 && id < c.vocab) t.lang_to_id[code] = id;
    }
  }
  bool multilingual = !t.lang_to_id.empty();
  if (G) if (const io::Json* m = G->get("is_multilingual"); m && m->type == io::Json::Type::Bool) multilingual = m->b;
  t.multilingual = multilingual;
  if (const io::Json* tk = G ? G->get("task_to_id") : nullptr; tk && tk->type == io::Json::Type::Obj) {
    t.transcribe = json_id(tk, "transcribe", "generation_config.json task_to_id");
    t.translate = json_id(tk, "translate", "generation_config.json task_to_id");
  }
  if (t.transcribe < 0 && lookup) t.transcribe = lookup("<|transcribe|>");
  if (t.translate < 0 && lookup) t.translate = lookup("<|translate|>");
  if (t.multilingual) {
    if (t.lang_to_id.empty()) throw std::runtime_error("whisper: a multilingual checkpoint needs lang_to_id in generation_config.json (or <|xx|> tokens in the tokenizer)");
    if (t.transcribe < 0 || t.translate < 0) throw std::runtime_error("whisper: a multilingual checkpoint needs task_to_id in generation_config.json (or <|transcribe|> / <|translate|> in the tokenizer)");
    if (t.transcribe >= c.vocab || t.translate >= c.vocab) throw std::runtime_error("whisper: a task token is outside the vocabulary");
  }
  t.suppress = G && G->get("suppress_tokens") ? json_id_list(G, "suppress_tokens", "generation_config.json", c.vocab) : json_id_list(C, "suppress_tokens", "config.json", c.vocab);
  t.begin_suppress = G && G->get("begin_suppress_tokens") ? json_id_list(G, "begin_suppress_tokens", "generation_config.json", c.vocab) : json_id_list(C, "begin_suppress_tokens", "config.json", c.vocab);
  return t;
}

WhisperTokens read_whisper_tokens(const std::string& dir, const WhisperConfig& c, const std::function<int(const std::string&)>& lookup) {
  std::string gen;
  try { gen = io::read_file(dir + "/generation_config.json"); } catch (const std::exception&) { gen.clear(); }  // optional: config.json and the tokenizer can stand in
  return parse_whisper_tokens(gen, io::read_file(dir + "/config.json"), c, lookup);
}

std::vector<int> whisper_prefix(const WhisperTokens& t, const std::string& language, const std::string& task) {
  const std::string tk = lower_trim(task.empty() ? "transcribe" : task);
  if (tk != "transcribe" && tk != "translate") throw std::runtime_error("whisper: task \"" + task + "\" is not transcribe or translate");
  if (!t.multilingual) {
    if (!language.empty() && whisper_language_code(language) != "en") throw std::runtime_error("whisper: this checkpoint is English-only; language \"" + language + "\" is not available");
    if (tk != "transcribe") throw std::runtime_error("whisper: this checkpoint is English-only; it cannot translate");
    return {t.sot, t.notimestamps};
  }
  const std::string code = whisper_language_code(language);
  if (code.empty()) throw std::runtime_error("whisper: unknown language \"" + language + "\"; use one of: " + whisper_language_list());
  const auto it = t.lang_to_id.find(code);
  if (it == t.lang_to_id.end()) throw std::runtime_error("whisper: this checkpoint has no token for the language \"" + code + "\"");
  return {t.sot, it->second, tk == "translate" ? t.translate : t.transcribe, t.notimestamps};
}

WhisperRules make_whisper_rules(const WhisperTokens& t, int vocab) {
  if (vocab < 1) throw std::invalid_argument("whisper rules: empty vocabulary");
  WhisperRules r;
  r.vocab = vocab;
  r.eos = t.eos;
  r.suppress.assign(static_cast<size_t>(vocab), 0);
  r.begin_suppress.assign(static_cast<size_t>(vocab), 0);
  for (int id : t.suppress) {
    if (id < 0 || id >= vocab) throw std::runtime_error("whisper: a suppressed token id is outside the vocabulary");
    r.suppress[static_cast<size_t>(id)] = 1;
  }
  for (int id : t.begin_suppress) {
    if (id < 0 || id >= vocab) throw std::runtime_error("whisper: a begin-suppressed token id is outside the vocabulary");
    r.begin_suppress[static_cast<size_t>(id)] = 1;
  }
  return r;
}

int whisper_pick(const float* logits, const WhisperRules& r, bool first_step) {
  int best = -1;
  float bv = 0.0f;
  for (int i = 0; i < r.vocab; ++i) {
    const float v = logits[i];
    if (std::isnan(v)) throw std::runtime_error("whisper: the decoder produced NaN logits");
    if (r.suppress[static_cast<size_t>(i)] || (first_step && r.begin_suppress[static_cast<size_t>(i)])) continue;
    if (best < 0 || v > bv) { best = i; bv = v; }
  }
  if (best < 0) throw std::runtime_error("whisper: every token is suppressed");
  return best;
}

std::string whisper_detect_language(const float* logits, const WhisperTokens& t, int vocab) {
  std::string best;
  float bv = 0.0f;
  int bid = -1;
  for (const auto& [code, id] : t.lang_to_id) {
    if (id < 0 || id >= vocab) continue;
    const float v = logits[id];
    if (std::isnan(v)) throw std::runtime_error("whisper: the decoder produced NaN logits");
    if (bid < 0 || v > bv || (v == bv && id < bid)) { best = code; bv = v; bid = id; }
  }
  if (bid < 0) throw std::runtime_error("whisper: this checkpoint has no language tokens to detect the language with");
  return best;
}

WhisperDecodeResult whisper_greedy_decode(const WhisperRules& rules, const std::vector<int>& prefix, int max_new, int ctx,
                                          const std::function<const float*(int, int)>& step, const std::function<bool(int)>& on_token) {
  if (prefix.empty()) throw std::invalid_argument("whisper decode: empty prompt");
  if (ctx < static_cast<int>(prefix.size())) throw std::invalid_argument("whisper decode: the cache is shorter than the prompt");
  WhisperDecodeResult res;
  const int room = ctx - static_cast<int>(prefix.size()) + 1;  // the last generated token is never fed back, so it needs no cache slot
  const int limit = std::min(max_new, room);
  const float* lg = nullptr;
  for (size_t i = 0; i < prefix.size(); ++i) lg = step(prefix[i], static_cast<int>(i));
  int pos = static_cast<int>(prefix.size());
  for (int n = 0; n < limit; ++n) {
    const int tok = whisper_pick(lg, rules, n == 0);
    if (tok == rules.eos) { res.stopped_by_eos = true; return res; }
    res.tokens.push_back(tok);
    if (on_token && !on_token(tok)) { res.cancelled = true; return res; }
    if (n + 1 == limit) break;
    lg = step(tok, pos++);
  }
  res.hit_limit = true;
  return res;
}

}  // namespace aic::nn
