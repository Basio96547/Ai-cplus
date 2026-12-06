#pragma once
// OpenAI Whisper (tiny / base / small / medium / large, multilingual and .en) as ordinary Graphs for inference, with the
// Hugging Face tensor names (WhisperForConditionalGeneration): model.encoder.conv1 / conv2, embed_positions (stored,
// sinusoidal), layers.N.self_attn.(q|k|v|out)_proj (k_proj has no bias), self_attn_layer_norm, fc1 / fc2,
// final_layer_norm, model.encoder.layer_norm; model.decoder.embed_tokens, embed_positions (learned), layers with
// encoder_attn.*, encoder_attn_layer_norm, model.decoder.layer_norm; the output head is tied to embed_tokens.
//
// Four graphs, because the work splits at what is reused:
//   encoder    mel [batch, n_mels, 2 * max_source]  ->  hidden [batch * max_source, d]      (once per 30 s window)
//   cross_kv   hidden -> per decoder layer K and V of the cross-attention                   (once per window)
//   decoder    teacher forcing: ids [batch * dec_len] + hidden -> logits (+ loss)           (scoring / training)
//   decode     one token with a KV cache: ids[1], pos[1] -> logits [1, vocab]               (generation)
// Cross-attention is the xattn op (core/xattn.h): the decode graph reads the precomputed cross K / V as Inputs, so a
// step costs Tq = 1 against max_source keys, and the encoder self-attention (1500 frames) is the same op without a mask.
//
// All weights are frozen (no backward is built: LayerNorm / GELU have none in this engine). Training the decoder is a
// documented follow-up; the teacher-forced graph carries a softmax_ce loss so scoring a transcript works today.
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/safetensors.h"

namespace aic::nn {

struct WhisperConfig {
  int vocab = 51865, n_mels = 80, d_model = 384;
  int enc_layers = 4, enc_heads = 6, enc_ffn = 1536;
  int dec_layers = 4, dec_heads = 6, dec_ffn = 1536;
  int max_source = 1500;  // encoder frames (the mel input has twice as many); fixed: Whisper always sees a 30 s window
  int max_target = 448;   // learned decoder positions
  float ln_eps = 1e-5f;
  bool tie_embeddings = true;
  std::string model_type = "whisper";
  int batch = 1;          // encoder / cross_kv / decoder graphs: windows per run
  int dec_len = 8;        // decoder graph (teacher forcing): tokens per sequence
  int decode_ctx = 0;     // decode graph: KV-cache positions (<= max_target)

  int enc_head_dim() const { return d_model / enc_heads; }
  int dec_head_dim() const { return d_model / dec_heads; }
  int mel_frames() const { return 2 * max_source; }
};

// config.json of a Whisper checkpoint. Throws a readable error for anything the graphs do not implement.
WhisperConfig read_whisper_config(const std::string& model_dir);
WhisperConfig parse_whisper_config(const std::string& config_json);
void validate_whisper_config(const WhisperConfig& c);  // throws std::runtime_error

struct WhisperEncoder {
  Graph g;
  int mel = -1, out = -1;                    // Input [batch, n_mels, mel_frames], hidden states [batch * max_source, d]
  std::map<std::string, int> params;
};
struct WhisperCrossKv {
  Graph g;
  int enc = -1;                              // Input [batch * max_source, d]
  std::vector<int> k, v;                     // per decoder layer [batch * max_source, d]
  std::map<std::string, int> params;
};
struct WhisperDecoder {
  Graph g;
  int ids = -1, labels = -1, enc = -1;       // ids [batch * dec_len], labels [batch * dec_len] (-1 = ignored), hidden [batch * max_source, d]
  int hidden = -1, logits = -1, loss = -1;   // [batch * dec_len, d], [batch * dec_len, vocab], scalar (only with with_loss)
  std::map<std::string, int> params;
};
struct WhisperDecodeStep {
  Graph g;
  int ids = -1, pos = -1, logits = -1;       // Inputs ids[1], pos[1] (position of this token); logits [1, vocab]
  std::vector<int> kcache, vcache;           // per layer Inputs [decode_ctx, d]: persist across runs
  std::vector<int> xk, xv;                   // per layer Inputs [max_source, d]: cross K / V of the current window
  std::map<std::string, int> params;
};

WhisperEncoder build_whisper_encoder(const WhisperConfig& c);
WhisperCrossKv build_whisper_cross_kv(const WhisperConfig& c);
WhisperDecoder build_whisper_decoder(const WhisperConfig& c, bool with_loss = false);
WhisperDecodeStep build_whisper_decode_step(const WhisperConfig& c);

// Fixed sinusoidal positions of the encoder, as in openai/whisper: [length, channels] = [sin | cos].
Tensor whisper_sinusoids(int length, int channels, double max_timescale = 10000.0);

// Hands every parameter of `params` (a graph's name -> node map) to set(node, tensor), read from a safetensors file with
// hub names. Accepts the names with or without the leading "model."; a missing encoder.embed_positions falls back to
// whisper_sinusoids; the output head is embed_tokens (tied) unless the config is untied and proj_out.weight exists.
// Throws std::runtime_error naming the tensor for a missing tensor or a shape that differs from the config.
void load_whisper_params(const io::SafetensorsFile& st, const WhisperConfig& c, const Graph& g, const std::map<std::string, int>& params,
                         const std::function<void(int node, Tensor&& value)>& set);

// ---- tokens, prompt and greedy decoding ---------------------------------------------------------------------------------------
// What the decoder needs to know about the vocabulary, from generation_config.json (lang_to_id, task_to_id,
// no_timestamps_token_id, decoder_start_token_id, eos_token_id, suppress_tokens, begin_suppress_tokens, is_multilingual),
// falling back to config.json for the ids and to `lookup` (token text -> id, -1 if unknown: the tokenizer) for the specials.
struct WhisperTokens {
  int sot = -1, eos = -1, notimestamps = -1, transcribe = -1, translate = -1;
  bool multilingual = true;
  std::map<std::string, int> lang_to_id;  // "en" -> id of <|en|>
  std::vector<int> suppress, begin_suppress;
};
WhisperTokens read_whisper_tokens(const std::string& model_dir, const WhisperConfig& c, const std::function<int(const std::string&)>& lookup = {});
WhisperTokens parse_whisper_tokens(const std::string& generation_config_json, const std::string& config_json, const WhisperConfig& c,
                                   const std::function<int(const std::string&)>& lookup = {});

// Language names and codes as in openai/whisper (99 languages + yue): "ar" and "arabic" (also the aliases "castilian", "mandarin" ...)
// both give "ar"; "" for an unknown one. whisper_language_list() is the "ar (arabic), ..." text of an error message.
std::string whisper_language_code(const std::string& name_or_code);
std::string whisper_language_list();
std::vector<std::string> whisper_language_codes();  // all 100 codes in token order ("en", "zh", "de", ... "yue")

// Decoder prompt: <|startoftranscript|> <|lang|> <|task|> <|notimestamps|>; an English-only checkpoint has no language or task
// token: <|startoftranscript|> <|notimestamps|>. `language` is a code or a name; throws for a language the checkpoint does not
// know, a task other than transcribe / translate, and for anything but English / transcribe on an English-only checkpoint.
std::vector<int> whisper_prefix(const WhisperTokens& t, const std::string& language, const std::string& task);

// Rules applied to the logits of every step. suppress_tokens are removed at every step, begin_suppress_tokens at the first
// generated one (the ids are validated against the vocabulary here).
struct WhisperRules {
  int vocab = 0, eos = -1;
  std::vector<char> suppress, begin_suppress;  // [vocab] masks
};
WhisperRules make_whisper_rules(const WhisperTokens& t, int vocab);
// argmax of the logits after the rules (the lowest id wins a tie, like torch.argmax); throws when nothing is left or a value is NaN.
int whisper_pick(const float* logits, const WhisperRules& r, bool first_step);
// Language detection: the language token with the highest logit after <|startoftranscript|> (code, e.g. "ar").
std::string whisper_detect_language(const float* logits, const WhisperTokens& t, int vocab);

struct WhisperDecodeResult {
  std::vector<int> tokens;       // generated tokens, without the prompt and without the end token
  bool stopped_by_eos = false, hit_limit = false, cancelled = false;
};
// Greedy decoding with a KV cache. `step(token, pos)` runs the decoder on one token at position `pos` and returns the logits
// [vocab] of the next token (valid until the next call). The prompt is fed first (positions 0 ..), then up to max_new tokens
// are picked, each fed back at the next position; `ctx` is the number of positions the cache holds (at most ctx - prompt + 1 tokens
// are generated: the last one is never fed back). on_token(token) returns false to stop (cancel). Nothing is allocated per step.
WhisperDecodeResult whisper_greedy_decode(const WhisperRules& rules, const std::vector<int>& prefix, int max_new, int ctx,
                                          const std::function<const float*(int token, int pos)>& step,
                                          const std::function<bool(int token)>& on_token = {});

}  // namespace aic::nn
