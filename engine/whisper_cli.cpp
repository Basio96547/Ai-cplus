// The command line of the Whisper speech recognition (dispatched from tools/aic_lora.cpp; kept here so that tools/aic_lora.cpp
// only gains one line and the C API is untouched).
//
//   aic_lora transcribe --model DIR (--wav FILE | --tone SECONDS) [--language ar] [--task transcribe|translate]
//                       [--max-new N] [--device gpu|cpu] [--gpu-share F] [--slice-ms MS] [--max-audio SECONDS]
//                       [--stream 1] [--json FILE]
//       DIR: a Hugging Face Whisper folder (config.json, model.safetensors, tokenizer.json or vocab.json + merges.txt [+ added_tokens.json],
//       generation_config.json). --tone makes a deterministic synthetic signal instead of reading a WAV (a smoke test, not speech).
//       Prints the transcript, then "encoder: X ms per window", "decode: Y ms per step", "peak memory: Z MB".
//       Exit codes: 0 done, 1 error, 2 no OpenCL device (use --device cpu for the slow reference executor).
//   aic_lora make-tiny-whisper --out DIR [--seed N] [--d-model N] [--layers N] [--heads N] [--mels 80|128]
//       a small random checkpoint (the text it transcribes is meaningless).
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/whisper.h"

namespace aic::engine {

namespace {

std::atomic<Control*> g_control{nullptr};
extern "C" void whisper_on_sigint(int) {
  if (Control* c = g_control.load()) c->cancel();
  std::signal(SIGINT, SIG_DFL);  // the second Ctrl-C ends the process at once
}

struct Opts {
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
};

Opts parse(const std::vector<std::string>& args, const std::set<std::string>& known) {
  Opts o;
  for (size_t i = 1; i < args.size(); ++i) {
    const std::string& k = args[i];
    if (k.rfind("--", 0) != 0 || k.size() < 3) throw std::runtime_error("unexpected argument: " + k);
    if (!known.count(k.substr(2))) throw std::runtime_error("unknown option " + k);
    if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + k);
    o.kv[k.substr(2)] = args[++i];
  }
  return o;
}

double parse_num(const std::string& name, const std::string& text, double lo, double hi) {
  char* end = nullptr;
  const double v = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(v)) throw std::runtime_error("--" + name + " wants a number, got \"" + text + "\"");
  if (v < lo || v > hi) throw std::runtime_error("--" + name + " must be between " + std::to_string(lo) + " and " + std::to_string(hi));
  return v;
}
int parse_int(const std::string& name, const std::string& text, long lo, long hi) {
  const double v = parse_num(name, text, static_cast<double>(lo), static_cast<double>(hi));
  if (v != std::floor(v)) throw std::runtime_error("--" + name + " wants a whole number, got \"" + text + "\"");
  return static_cast<int>(v);
}

std::string fmt(const char* f, double v) {
  char b[64];
  std::snprintf(b, sizeof b, f, v);
  return b;
}

std::string json_str(const std::string& s) {
  std::string r = "\"";
  for (unsigned char c : s) {
    if (c == '"') r += "\\\"";
    else if (c == '\\') r += "\\\\";
    else if (c == '\n') r += "\\n";
    else if (c == '\r') r += "\\r";
    else if (c == '\t') r += "\\t";
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); r += b; }
    else r += static_cast<char>(c);
  }
  return r + "\"";
}

// A deterministic synthetic signal: a few harmonics with a slow vibrato and syllable-like amplitude bursts. It is not speech; it only
// gives the front end and the network something with structure (and no randomness: the same call always makes the same samples).
std::vector<float> make_tone(double seconds) {
  const int rate = 16000;
  const size_t n = static_cast<size_t>(seconds * rate);
  std::vector<float> x(n);
  const double kPi = 3.14159265358979323846;
  double phase = 0;
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / rate;
    const double f0 = 140.0 + 40.0 * std::sin(2 * kPi * 0.7 * t);
    phase += 2 * kPi * f0 / rate;
    const double env = 0.5 + 0.5 * std::sin(2 * kPi * 3.0 * t);
    x[i] = static_cast<float>(0.3 * env * (std::sin(phase) + 0.5 * std::sin(2 * phase) + 0.25 * std::sin(3 * phase)) / 1.75);
  }
  return x;
}

int cmd_transcribe(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  const Opts o = parse(args, {"model", "wav", "tone", "language", "task", "max-new", "device", "gpu-share", "slice-ms", "max-audio", "stream", "json"});
  if (!o.has("model")) throw std::runtime_error("--model DIR is required");
  if (o.has("wav") == o.has("tone")) throw std::runtime_error("give exactly one of --wav FILE or --tone SECONDS");
  const std::string device = o.str("device", "gpu");
  if (device != "gpu" && device != "cpu") throw std::runtime_error("--device is gpu or cpu");
  const std::string task = o.str("task", "transcribe");
  if (task != "transcribe" && task != "translate") throw std::runtime_error("--task is transcribe or translate");
  WhisperSpec sp;
  sp.model_dir = o.str("model");
  sp.language = o.str("language");
  sp.task = task;
  if (o.has("max-new")) sp.max_new_tokens = parse_int("max-new", o.str("max-new"), 1, 448);
  if (o.has("max-audio")) sp.max_audio_s = parse_num("max-audio", o.str("max-audio"), 1, 86400);
  if (o.has("wav")) sp.wav = o.str("wav");
  else sp.pcm = make_tone(parse_num("tone", o.str("tone"), 0.1, 3600));
  const bool stream = o.has("stream") && o.str("stream") != "0";
  const double share = o.has("gpu-share") ? parse_num("gpu-share", o.str("gpu-share"), 0.05, 1.0) : 1.0;
  const double slice = o.has("slice-ms") ? parse_num("slice-ms", o.str("slice-ms"), 0.5, 1000) : 6.0;

  Session session;
  Session* sess = nullptr;
  if (device == "gpu") {
    try { session = open_session(share, slice); } catch (const std::exception& e) { err << "no OpenCL device: " << e.what() << "\n"; return 2; }
    sess = &session;
    out << "device: " << session.dev->name() << "\n";
  } else {
    out << "device: CPU reference executor (slow)\n";
  }
  Control control;
  g_control = &control;
  auto prev = std::signal(SIGINT, whisper_on_sigint);
  struct Restore { void (*prev)(int); ~Restore() { std::signal(SIGINT, prev); g_control = nullptr; } } restore{prev};
  bool streamed = false;
  auto sink = [&](const Event& e) {
    if (e.kind == Event::Kind::Log) out << e.text << "\n";
    else if (e.kind == Event::Kind::Token && stream) { out << e.text << std::flush; streamed = true; }
  };
  const WhisperResult r = transcribe(sess, sp, sink, control);
  if (streamed) out << "\n";
  if (r.cancelled) { err << "cancelled\n"; return 1; }
  out << "language: " << (r.language.empty() ? "(English-only checkpoint)" : r.language) << "\n";
  out << "transcript:\n" << r.text << "\n";
  out << "windows: " << r.windows.size() << "\n";
  out << "encoder: " << fmt("%.1f", r.encoder_ms) << " ms per window\n";
  out << "decode: " << fmt("%.2f", r.ms_per_step) << " ms per step (" << r.decode_steps << " steps, " << r.tokens << " tokens)\n";
  out << "peak memory: " << fmt("%.0f", r.peak_mb) << " MB\n";
  if (o.has("json")) {
    std::string j = "{\"text\":" + json_str(r.text) + ",\"language\":" + json_str(r.language) + ",\"audio_s\":" + fmt("%.3f", r.audio_s) + ",\"load_s\":" + fmt("%.3f", r.load_s) +
                    ",\"encoder_ms\":" + fmt("%.3f", r.encoder_ms) + ",\"ms_per_step\":" + fmt("%.3f", r.ms_per_step) + ",\"decode_steps\":" + std::to_string(r.decode_steps) +
                    ",\"tokens\":" + std::to_string(r.tokens) + ",\"peak_mb\":" + fmt("%.1f", r.peak_mb) + ",\"device\":" + json_str(device) + ",\"windows\":[";
    for (size_t i = 0; i < r.windows.size(); ++i) {
      const WhisperWindow& w = r.windows[i];
      j += std::string(i ? "," : "") + "{\"start_s\":" + fmt("%.2f", w.start_s) + ",\"end_s\":" + fmt("%.2f", w.end_s) + ",\"text\":" + json_str(w.text) + ",\"tokens\":[";
      for (size_t k = 0; k < w.tokens.size(); ++k) j += (k ? "," : "") + std::to_string(w.tokens[k]);
      j += std::string("],\"stopped_by_eos\":") + (w.stopped_by_eos ? "true" : "false") + ",\"hit_limit\":" + (w.hit_limit ? "true" : "false") + "}";
    }
    j += "]}\n";
    std::ofstream f(o.str("json"), std::ios::binary);
    f << j;
    if (!f) throw std::runtime_error("cannot write " + o.str("json"));
  }
  return 0;
}

int cmd_make_tiny(const std::vector<std::string>& args, std::ostream& out) {
  const Opts o = parse(args, {"out", "seed", "d-model", "layers", "heads", "mels"});
  if (!o.has("out")) throw std::runtime_error("usage: aic_lora make-tiny-whisper --out DIR [--seed N] [--d-model N] [--layers N] [--heads N] [--mels 80|128]");
  const int d = o.has("d-model") ? parse_int("d-model", o.str("d-model"), 8, 1280) : 64;
  const int layers = o.has("layers") ? parse_int("layers", o.str("layers"), 1, 32) : 2;
  const int heads = o.has("heads") ? parse_int("heads", o.str("heads"), 1, 32) : 4;
  const int mels = o.has("mels") ? parse_int("mels", o.str("mels"), 80, 128) : 80;
  if (mels != 80 && mels != 128) throw std::runtime_error("--mels is 80 or 128");
  if (d % heads != 0) throw std::runtime_error("--d-model must be a multiple of --heads");
  const uint64_t seed = o.has("seed") ? static_cast<uint64_t>(parse_num("seed", o.str("seed"), 0, 9007199254740992.0)) : 1;
  make_tiny_whisper_model(o.str("out"), d, layers, heads, mels, seed);
  out << "wrote a random Whisper checkpoint (d_model " << d << ", " << layers << " + " << layers << " layers, " << heads << " heads, " << mels << " mel bins) to " << o.str("out") << "\n";
  return 0;
}

}  // namespace

int whisper_cli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  try {
    if (args.empty()) throw std::runtime_error("usage: aic_lora transcribe|make-tiny-whisper ...");
    if (args[0] == "transcribe") return cmd_transcribe(args, out, err);
    if (args[0] == "make-tiny-whisper") return cmd_make_tiny(args, out);
    throw std::runtime_error("unknown command " + args[0]);
  } catch (const std::exception& e) {
    err << "error: " << e.what() << "\n";
    return 1;
  }
}

}  // namespace aic::engine
