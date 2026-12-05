#pragma once
// Speech to text with Whisper (tiny / base / small / medium / large, multilingual and .en) on the phone's GPU (or, for tests and
// machines without OpenCL, on the CPU reference executor).
//
// Pipeline: WAV (any rate, channels) -> mono mixdown -> 16 kHz -> log-mel (80 or 128 bins by the checkpoint) of the whole recording
// padded with 30 s of silence -> consecutive 30 s windows -> encoder -> cross-attention K / V of the window -> greedy decoding
// with a KV cache, prompt <|startoftranscript|> <|lang|> <|task|> <|notimestamps|> ->  tokenizer decode with skip_special_tokens.
//
// What this is and is not (it is a plain, honest Whisper-greedy and nothing more):
//   * Long audio is cut into consecutive 30 s windows that are decoded independently: NO overlap, no timestamps, no use of the
//     previous window's text as a prompt, no temperature fallback, no compression-ratio / log-probability checks. A word that
//     crosses a window boundary can be cut in two; a window that makes the model repeat itself runs to max_new_tokens.
//   * <|nocaptions|> (no speech) is ignored: a silent window is decoded like any other (Whisper tends to answer it with nothing
//     or a short hallucination). The log-mel is normalised with the loudest frame of the WHOLE recording, as openai/whisper does.
//   * Greedy only (no beam search, no sampling). suppress_tokens at every step and begin_suppress_tokens at the first step are applied
//     as in transformers' generate(); timestamp tokens are not suppressed beyond what generation_config.json lists (with
//     <|notimestamps|> in the prompt the model does not produce them).
//   * The language is detected once, on the first window (argmax over the language tokens after <|startoftranscript|>, like
//     openai/whisper), unless given. English-only checkpoints take neither language nor task.
//   * The weights are only read (the GPU keeps frozen matrix weights in fp16): transcription, no fine-tuning.
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "nn/whisper.h"

namespace aic::engine {

struct WhisperSpec {
  std::string model_dir;     // config.json, model.safetensors, tokenizer.json (or vocab.json + merges.txt + added_tokens.json); generation_config.json is optional
  std::string wav;           // a WAV file, or
  std::vector<float> pcm;    // mono samples at pcm_rate (used when `wav` is empty)
  int pcm_rate = 16000;
  std::string language;      // code ("ar") or name ("arabic"); empty: detect on the first window (multilingual checkpoints)
  std::string task = "transcribe";  // or "translate" (to English)
  int max_new_tokens = 224;  // per window; openai/whisper's default is n_text_ctx / 2
  double max_audio_s = 3600; // longer recordings are refused (the log-mel of the whole recording is kept in memory)
};

struct WhisperWindow {
  double start_s = 0, end_s = 0;   // position in the recording (30 s windows, the last one ends with the audio)
  std::string text;
  std::vector<int> tokens;         // generated tokens (no prompt, no end token)
  bool stopped_by_eos = false, hit_limit = false;
};

struct WhisperResult {
  std::string text;                // all windows joined, leading and trailing whitespace removed
  std::string language;            // code used or detected ("" for an English-only checkpoint)
  std::vector<WhisperWindow> windows;
  double audio_s = 0;
  double load_s = 0;               // reading the checkpoint, building the graphs, uploading the weights
  double encoder_ms = 0;           // mean per window: mel upload, encoder, cross-attention K / V, transfer to the decoder
  double decode_ms = 0;            // all decoder steps, prompt included
  int decode_steps = 0, tokens = 0;
  double ms_per_step = 0;          // decode_ms / decode_steps
  double peak_mb = 0;              // peak resident memory of the process
  bool cancelled = false;
};

// Blocks until done, cancelled or failed (throws std::runtime_error with a readable message). `session` null: CPU reference
// executor (correct, but minutes per window for whisper-tiny on a phone). Events: Stage (load | transcribe | done), Log lines,
// Progress (step = windows done, steps = windows), Token (text deltas, cut only at UTF-8 character boundaries) and Result.
WhisperResult transcribe(Session* session, const WhisperSpec& spec, const EventSink& sink, Control& control);

// A small random Whisper checkpoint for smoke tests and demos (the text it "transcribes" is meaningless): config.json,
// generation_config.json, model.safetensors with hub names, a byte-level vocab.json + merges.txt + added_tokens.json in Whisper's
// layout (256 byte tokens, <|endoftext|>, <|startoftranscript|>, 99 languages, tasks, <|notimestamps|>, 1501 timestamps).
void make_tiny_whisper_model(const std::string& dir, int d_model = 64, int layers = 2, int heads = 4, int n_mels = 80, uint64_t seed = 1);

// The command line: `aic_lora transcribe ...` and `aic_lora make-tiny-whisper ...` (see engine/whisper_cli.cpp). Returns the exit code.
int whisper_cli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

}  // namespace aic::engine
