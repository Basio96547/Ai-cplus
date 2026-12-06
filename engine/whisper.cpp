#include "engine/whisper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <thread>

#include "io/audio.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "io/whisper_tokenizer.h"
#include "runtime/executor.h"

namespace fs = std::filesystem;

namespace aic::engine {

namespace {

// One compiled graph on the OpenCL device (session given) or on the CPU reference executor.
class Exec {
 public:
  Exec(Graph g, int main_node, std::vector<int> keep, Session* s) {
    if (s) {
      gpu_ = std::make_unique<AdrenoExecutor>(compile(std::move(g), main_node, std::move(keep), AdrenoExecutor::program_alignment_floats(*s->dev), false), *s->dev);
      gpu_->set_pacing(s->pacing);
    } else {
      cpu_ = std::make_unique<Executor>(compile(std::move(g), main_node, std::move(keep), 16, false));
    }
  }
  void param(int node, Tensor&& t) {
    if (gpu_) gpu_->set_param(node, t); else cpu_->param(node) = std::move(t);
  }
  void input(int node, const Tensor& t) {
    if (gpu_) gpu_->set_input(node, t); else cpu_->set_input(node, t);
  }
  void run() { if (gpu_) gpu_->run(); else cpu_->run(); }
  Tensor read(int node) {  // a kept value (blocks until the device has finished)
    if (gpu_) return gpu_->read(node);
    Tensor t(cpu_->program().graph.node(node).shape);
    std::copy(cpu_->value(node), cpu_->value(node) + t.numel(), t.data());
    return t;
  }

 private:
  std::unique_ptr<AdrenoExecutor> gpu_;
  std::unique_ptr<Executor> cpu_;
};

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// Length of the longest prefix of `s` that does not end inside a UTF-8 character.
size_t complete_utf8_prefix(const std::string& s) {
  size_t n = s.size(), back = 0;
  while (back < 3 && back < n && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0) == 0x80) ++back;
  if (back == n) return n;
  const unsigned char lead = static_cast<unsigned char>(s[n - 1 - back]);
  const size_t need = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
  return back < need ? n - 1 - back : n;
}

// Text deltas of one window: the bytes of all tokens so far are decoded together (a character split over two tokens appears
// once, complete), and a trailing unfinished character is held back until its bytes arrive.
class Streamer {
 public:
  Streamer(const io::WhisperTokenizer& tok, const EventSink& sink) : tok_(tok), sink_(sink) {}
  void push(int id) {
    gen_.push_back(id);
    if (!sink_) return;
    const std::string bytes = tok_.decode_bytes(gen_, true);
    emit(io::WhisperTokenizer::strip_timestamps(io::WhisperTokenizer::utf8_lossy(bytes.substr(0, complete_utf8_prefix(bytes)))));
  }
  void finish() {
    if (sink_) emit(tok_.decode(gen_, true));
  }

 private:
  void emit(const std::string& text) {
    if (text.size() <= sent_ || text.compare(0, sent_, text, 0, sent_) != 0) return;  // nothing new (or an earlier part changed: not re-sent)
    Event e;
    e.kind = Event::Kind::Token;
    e.text = text.substr(sent_);
    sent_ = text.size();
    sink_(e);
  }
  const io::WhisperTokenizer& tok_;
  const EventSink& sink_;
  std::vector<int> gen_;
  size_t sent_ = 0;
};

void log(const EventSink& sink, const std::string& line) {
  if (!sink) return;
  Event e;
  e.kind = Event::Kind::Log;
  e.text = line;
  sink(e);
}
void stage(const EventSink& sink, const std::string& name) {
  if (!sink) return;
  Event e;
  e.kind = Event::Kind::Stage;
  e.text = name;
  sink(e);
}

}  // namespace

WhisperResult transcribe(Session* session, const WhisperSpec& sp, const EventSink& sink, Control& ctl) {
  auto proceed = [&ctl] {  // honours pause; false when cancelled
    while (ctl.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return !ctl.cancelled();
  };
  if (sp.model_dir.empty()) throw std::runtime_error("whisper: the model folder is required");
  if (sp.wav.empty() && sp.pcm.empty()) throw std::runtime_error("whisper: an audio file (--wav) or samples are required");
  if (sp.max_new_tokens < 1) throw std::runtime_error("whisper: max_new_tokens must be >= 1");
  if (!(sp.max_audio_s > 0)) throw std::runtime_error("whisper: max_audio_s must be positive");
  WhisperResult res;
  const auto t_load = std::chrono::steady_clock::now();
  stage(sink, "load");

  // ---- checkpoint: config, tokenizer, special tokens ---------------------------------------------------------------------------------
  nn::WhisperConfig cfg = nn::read_whisper_config(sp.model_dir);
  const io::WhisperTokenizer tok = io::WhisperTokenizer::from_dir(sp.model_dir);
  if (tok.vocab_size() > cfg.vocab)
    throw std::runtime_error("whisper: the tokenizer has " + std::to_string(tok.vocab_size()) + " ids but the model's vocab_size is " + std::to_string(cfg.vocab));
  const nn::WhisperTokens tokens = nn::read_whisper_tokens(sp.model_dir, cfg, [&](const std::string& t) { return tok.token_id(t); });
  const nn::WhisperRules rules = nn::make_whisper_rules(tokens, cfg.vocab);
  if (cfg.n_mels != 80 && cfg.n_mels != 128) throw std::runtime_error("whisper: the log-mel front end supports 80 and 128 mel bins, this checkpoint wants " + std::to_string(cfg.n_mels));
  const int prefix_len = tokens.multilingual ? 4 : 2;
  const std::string task = sp.task.empty() ? "transcribe" : sp.task;
  std::string language = tokens.multilingual ? nn::whisper_language_code(sp.language) : "";
  if (tokens.multilingual && !sp.language.empty() && language.empty()) throw std::runtime_error("whisper: unknown language \"" + sp.language + "\"; use one of: " + nn::whisper_language_list());
  if (tokens.multilingual) (void)nn::whisper_prefix(tokens, language.empty() ? "en" : language, task);  // validates language and task before any work is done
  else (void)nn::whisper_prefix(tokens, sp.language, task);
  int max_new = sp.max_new_tokens;
  const int room = cfg.max_target - prefix_len + 1;
  if (room < 1) throw std::runtime_error("whisper: max_target_positions is too small for the prompt");
  if (max_new > room) { log(sink, "max_new_tokens " + std::to_string(max_new) + " is more than this checkpoint can hold; using " + std::to_string(room)); max_new = room; }
  const int ctx = std::min(cfg.max_target, prefix_len + max_new);

  // ---- audio -> 16 kHz mono -> log-mel of the whole recording (+ one window of silence) ---------------------------------------------
  std::vector<float> pcm;
  int rate = sp.pcm_rate;
  if (!sp.wav.empty()) {
    io::Wav w;
    try { w = io::read_wav(sp.wav); } catch (const std::exception& e) { throw std::runtime_error("whisper: cannot read " + sp.wav + ": " + e.what()); }
    if (w.truncated) log(sink, "warning: " + sp.wav + " ends before its header says; using what is there");
    rate = w.sample_rate;
    pcm = io::mixdown_mono(w);
  } else {
    pcm = sp.pcm;
  }
  if (rate < 1) throw std::runtime_error("whisper: the sample rate must be positive");
  if (pcm.empty()) throw std::runtime_error("whisper: the audio has no samples");
  if (static_cast<double>(pcm.size()) / rate > sp.max_audio_s)
    throw std::runtime_error("whisper: the audio is " + std::to_string(static_cast<long>(static_cast<double>(pcm.size()) / rate)) + " s long, above the limit of " + std::to_string(static_cast<long>(sp.max_audio_s)) + " s (split the file)");
  for (float& v : pcm) if (!std::isfinite(v)) v = 0.0f;
  if (rate != io::kWhisperSampleRate) pcm = io::resample(pcm, rate, io::kWhisperSampleRate);
  res.audio_s = static_cast<double>(pcm.size()) / io::kWhisperSampleRate;
  const int hop = 160, F = cfg.mel_frames();                    // mel frames per window (3000 = 30 s)
  const size_t window_samples = static_cast<size_t>(F) * hop;
  const int content_frames = static_cast<int>(pcm.size() / hop);
  const int n_windows = std::max(1, (content_frames + F - 1) / F);
  pcm.resize(pcm.size() + window_samples, 0.0f);                 // the log-mel is normalised over this signal, like openai/whisper
  const io::MelSpectrogram mel_front(cfg.n_mels == 128 ? io::MelConfig::whisper128() : io::MelConfig::whisper80());
  const io::AudioFeatures mel = mel_front.compute(pcm);
  pcm.clear();
  pcm.shrink_to_fit();
  if (mel.frames < n_windows * F) throw std::runtime_error("whisper: internal error: the log-mel is shorter than the windows");

  // ---- graphs and weights -----------------------------------------------------------------------------------------------------------
  cfg.batch = 1;
  cfg.decode_ctx = ctx;
  nn::WhisperEncoder enc_m = nn::build_whisper_encoder(cfg);
  nn::WhisperCrossKv kv_m = nn::build_whisper_cross_kv(cfg);
  nn::WhisperDecodeStep dec_m = nn::build_whisper_decode_step(cfg);
  const io::SafetensorsFile st(sp.model_dir + "/model.safetensors");
  Exec enc(enc_m.g, enc_m.out, {}, session);
  nn::load_whisper_params(st, cfg, enc_m.g, enc_m.params, [&](int n, Tensor&& t) { enc.param(n, std::move(t)); });
  std::vector<int> kv_keep(kv_m.v);
  kv_keep.insert(kv_keep.end(), kv_m.k.begin() + 1, kv_m.k.end());
  Exec kv(kv_m.g, kv_m.k[0], kv_keep, session);
  nn::load_whisper_params(st, cfg, kv_m.g, kv_m.params, [&](int n, Tensor&& t) { kv.param(n, std::move(t)); });
  Exec dec(dec_m.g, dec_m.logits, {}, session);
  nn::load_whisper_params(st, cfg, dec_m.g, dec_m.params, [&](int n, Tensor&& t) { dec.param(n, std::move(t)); });
  res.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
  log(sink, "model: " + std::to_string(cfg.d_model) + " wide, " + std::to_string(cfg.enc_layers) + " + " + std::to_string(cfg.dec_layers) + " layers, " + std::to_string(cfg.vocab) + " tokens, " + std::to_string(cfg.n_mels) +
                " mel bins, " + (tokens.multilingual ? "multilingual" : "English-only") + " (loaded in " + std::to_string(res.load_s).substr(0, 5) + " s)");
  log(sink, "audio: " + std::to_string(res.audio_s).substr(0, std::to_string(res.audio_s).find('.') + 2) + " s in " + std::to_string(n_windows) + " window" + (n_windows == 1 ? "" : "s") + " of " + std::to_string(F / 100) + " s");

  // ---- windows ----------------------------------------------------------------------------------------------------------------------
  stage(sink, "transcribe");
  double enc_total_ms = 0;
  std::string text;
  Tensor logits;
  for (int w = 0; w < n_windows; ++w) {
    if (!proceed()) { res.cancelled = true; break; }
    const auto t_enc = std::chrono::steady_clock::now();
    Tensor m({1, cfg.n_mels, F});
    for (int r = 0; r < cfg.n_mels; ++r)
      std::copy(mel.data.begin() + static_cast<std::ptrdiff_t>(r) * mel.frames + static_cast<std::ptrdiff_t>(w) * F,
                mel.data.begin() + static_cast<std::ptrdiff_t>(r) * mel.frames + static_cast<std::ptrdiff_t>(w) * F + F, m.data() + static_cast<size_t>(r) * static_cast<size_t>(F));
    enc.input(enc_m.mel, m);
    enc.run();
    kv.input(kv_m.enc, enc.read(enc_m.out));
    kv.run();
    for (int l = 0; l < cfg.dec_layers; ++l) {
      dec.input(dec_m.xk[static_cast<size_t>(l)], kv.read(kv_m.k[static_cast<size_t>(l)]));
      dec.input(dec_m.xv[static_cast<size_t>(l)], kv.read(kv_m.v[static_cast<size_t>(l)]));
    }
    const double enc_ms = ms_since(t_enc);
    enc_total_ms += enc_ms;

    const auto t_dec = std::chrono::steady_clock::now();
    int steps = 0;
    auto step = [&](int token, int pos) -> const float* {
      if (token < 0 || token >= cfg.vocab) throw std::runtime_error("whisper: internal error: token id " + std::to_string(token) + " is outside the vocabulary");
      if (pos < 0 || pos >= ctx) throw std::runtime_error("whisper: internal error: position " + std::to_string(pos) + " is outside the cache");
      dec.input(dec_m.ids, Tensor({1}, static_cast<float>(token)));
      dec.input(dec_m.pos, Tensor({1}, static_cast<float>(pos)));
      dec.run();
      logits = dec.read(dec_m.logits);
      ++steps;
      return logits.data();
    };
    if (w == 0 && tokens.multilingual && language.empty()) {  // one step with <|startoftranscript|> alone: the language token with the highest logit
      language = nn::whisper_detect_language(step(tokens.sot, 0), tokens, cfg.vocab);
      steps = 0;
      log(sink, "detected language: " + language);
    }
    const std::vector<int> prefix = nn::whisper_prefix(tokens, language, task);
    Streamer stream(tok, sink);
    nn::WhisperDecodeResult dr = nn::whisper_greedy_decode(rules, prefix, max_new, ctx, step, [&](int t) {
      stream.push(t);
      return proceed();
    });
    stream.finish();
    const double dec_ms = ms_since(t_dec);
    res.decode_ms += dec_ms;
    res.decode_steps += steps;
    res.tokens += static_cast<int>(dr.tokens.size());
    WhisperWindow win;
    win.start_s = static_cast<double>(w) * F / 100.0;
    win.end_s = std::min(res.audio_s, static_cast<double>(w + 1) * F / 100.0);
    win.tokens = dr.tokens;
    win.text = tok.decode(dr.tokens, true);
    win.stopped_by_eos = dr.stopped_by_eos;
    win.hit_limit = dr.hit_limit;
    text += win.text;
    res.windows.push_back(std::move(win));
    if (dr.cancelled) { res.cancelled = true; break; }
    if (sink) {
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = w + 1;
      e.steps = n_windows;
      e.compute_ms = enc_ms;
      e.ms_per_step = steps > 0 ? dec_ms / steps : kNaN;
      sink(e);
    }
  }
  size_t a = 0, b = text.size();
  while (a < b && (text[a] == ' ' || text[a] == '\n' || text[a] == '\t' || text[a] == '\r')) ++a;
  while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\n' || text[b - 1] == '\t' || text[b - 1] == '\r')) --b;
  res.text = text.substr(a, b - a);
  res.language = language;
  const int done = static_cast<int>(res.windows.size());
  res.encoder_ms = done > 0 ? enc_total_ms / done : 0;
  res.ms_per_step = res.decode_steps > 0 ? res.decode_ms / res.decode_steps : 0;
  res.peak_mb = peak_rss_mb();
  stage(sink, "done");
  if (sink) {
    Event e;
    e.kind = Event::Kind::Result;
    e.text = res.text;
    e.peak_mb = res.peak_mb;
    e.ms_per_step = res.ms_per_step;
    e.compute_ms = res.encoder_ms;
    sink(e);
  }
  return res;
}

// ---- a small random checkpoint -----------------------------------------------------------------------------------------------------

void make_tiny_whisper_model(const std::string& dir, int d_model, int layers, int heads, int n_mels, uint64_t seed) {
  fs::create_directories(dir);
  const std::vector<std::string> langs = nn::whisper_language_codes();
  const int n_lang = 99;  // the multilingual v1 / v2 token layout (v3 adds <|yue|>)
  const int eot = 256, sot = 257, first_lang = 258, translate = first_lang + n_lang, transcribe = translate + 1, notimestamps = transcribe + 4, first_stamp = notimestamps + 1;
  const int vocab = first_stamp + 1501;
  auto write = [&](const std::string& name, const std::string& body) {
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f << body;
    if (!f) throw std::runtime_error("cannot write " + dir + "/" + name);
  };
  const std::string ffn = std::to_string(4 * d_model);
  write("config.json", "{\"model_type\":\"whisper\",\"vocab_size\":" + std::to_string(vocab) + ",\"num_mel_bins\":" + std::to_string(n_mels) + ",\"d_model\":" + std::to_string(d_model) +
                           ",\"encoder_layers\":" + std::to_string(layers) + ",\"decoder_layers\":" + std::to_string(layers) + ",\"encoder_attention_heads\":" + std::to_string(heads) +
                           ",\"decoder_attention_heads\":" + std::to_string(heads) + ",\"encoder_ffn_dim\":" + ffn + ",\"decoder_ffn_dim\":" + ffn +
                           ",\"max_source_positions\":1500,\"max_target_positions\":448,\"activation_function\":\"gelu\",\"decoder_start_token_id\":" + std::to_string(sot) +
                           ",\"eos_token_id\":" + std::to_string(eot) + ",\"pad_token_id\":" + std::to_string(eot) + ",\"bos_token_id\":" + std::to_string(eot) + "}\n");
  // generation_config.json: the random model's text is meaningless, so everything above the 256 byte tokens (specials, timestamps) is suppressed
  std::string lang_to_id, suppress;
  for (int i = 0; i < n_lang; ++i) lang_to_id += (i ? "," : "") + std::string("\"<|") + langs[static_cast<size_t>(i)] + "|>\":" + std::to_string(first_lang + i);
  for (int i = sot; i < vocab; ++i) suppress += (i > sot ? "," : "") + std::to_string(i);
  write("generation_config.json", "{\"decoder_start_token_id\":" + std::to_string(sot) + ",\"eos_token_id\":" + std::to_string(eot) + ",\"pad_token_id\":" + std::to_string(eot) +
                                      ",\"no_timestamps_token_id\":" + std::to_string(notimestamps) + ",\"is_multilingual\":true,\"lang_to_id\":{" + lang_to_id + "},\"task_to_id\":{\"translate\":" +
                                      std::to_string(translate) + ",\"transcribe\":" + std::to_string(transcribe) + "},\"suppress_tokens\":[" + suppress + "],\"begin_suppress_tokens\":[" + std::to_string(eot) +
                                      "],\"max_length\":448}\n");
  // tokenizer: 256 byte tokens (no merges) and the Whisper added tokens
  write("vocab.json", io::WhisperTokenizer::byte_level_vocab_json());
  write("merges.txt", "#version: 0.2\n");
  std::string added = "{\"<|endoftext|>\": " + std::to_string(eot) + ", \"<|startoftranscript|>\": " + std::to_string(sot);
  for (int i = 0; i < n_lang; ++i) added += ", \"<|" + langs[static_cast<size_t>(i)] + "|>\": " + std::to_string(first_lang + i);
  added += ", \"<|translate|>\": " + std::to_string(translate) + ", \"<|transcribe|>\": " + std::to_string(transcribe) + ", \"<|startoflm|>\": " + std::to_string(transcribe + 1) +
           ", \"<|startofprev|>\": " + std::to_string(transcribe + 2) + ", \"<|nocaptions|>\": " + std::to_string(transcribe + 3) + ", \"<|notimestamps|>\": " + std::to_string(notimestamps);
  for (int i = 0; i <= 1500; ++i) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", i * 0.02);
    added += std::string(", \"<|") + b + "|>\": " + std::to_string(first_stamp + i);
  }
  write("added_tokens.json", added + "}\n");

  // weights: random, scaled by fan-in, with the hub names of every parameter of the encoder and decoder graphs
  nn::WhisperConfig c;
  c.vocab = vocab; c.n_mels = n_mels; c.d_model = d_model; c.enc_layers = layers; c.dec_layers = layers; c.enc_heads = heads; c.dec_heads = heads;
  c.enc_ffn = 4 * d_model; c.dec_ffn = 4 * d_model; c.max_source = 1500; c.max_target = 448; c.dec_len = 1;
  nn::validate_whisper_config(c);
  nn::WhisperEncoder e = nn::build_whisper_encoder(c);
  nn::WhisperDecoder dd = nn::build_whisper_decoder(c);
  std::map<std::string, std::vector<int64_t>> shapes;
  for (const auto& [name, node] : e.params) shapes[name] = e.g.node(node).shape;
  for (const auto& [name, node] : dd.params) shapes[name] = dd.g.node(node).shape;
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, shape] : shapes) {
    Tensor t(shape);
    const bool is_ln_weight = shape.size() == 1 && name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0;
    if (name == "model.encoder.embed_positions.weight") {
      t = nn::whisper_sinusoids(static_cast<int>(shape[0]), static_cast<int>(shape[1]));
    } else if (is_ln_weight) {
      for (size_t i = 0; i < t.numel(); ++i) t[i] = 1.0f;
    } else if (shape.size() == 1) {
      for (size_t i = 0; i < t.numel(); ++i) t[i] = 0.02f * nd(rng);
    } else {
      const double fan_in = static_cast<double>(t.numel()) / static_cast<double>(shape[0]);
      const float std_dev = static_cast<float>(name.find("embed_") != std::string::npos ? 0.3 : 1.0 / std::sqrt(fan_in));
      for (size_t i = 0; i < t.numel(); ++i) t[i] = std_dev * nd(rng);
    }
    out.emplace_back(name, std::move(t));
  }
  io::write_safetensors(dir + "/model.safetensors", out);
}

}  // namespace aic::engine
