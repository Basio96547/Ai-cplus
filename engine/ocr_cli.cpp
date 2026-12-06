#include "engine/ocr_cli.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include "engine/ocr.h"
#include "engine/runner.h"
#include "io/image_decode.h"
#include "io/synth_text.h"

namespace aic::engine {

namespace {

Control g_control;
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }  // a second Ctrl-C ends the process at once

struct Opts {
  const std::map<std::string, std::string>& kv;
  std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  bool has(const char* k) const { return kv.count(k) != 0; }
  double num(const char* k, double d) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || *end != '\0') throw std::runtime_error(std::string("--") + k + " expects a number, got '" + it->second + "'");
    return v;
  }
  int integer(const char* k, int d) const { return static_cast<int>(num(k, d)); }
};

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

// A session is opened only for the GPU path (the CPU path needs no OpenCL library at all).
int open_or_report(const std::string& device, Session& s) {
  if (device != "gpu") return 0;
  try { s = open_session(1.0, 6.0); } catch (const std::exception& e) { std::fprintf(stderr, "no OpenCL device: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", s.dev->name().c_str());
  return 0;
}

int cmd_train(const Opts& a) {
  OcrSpec sp;
  sp.device = a.str("device", "gpu");
  if (sp.device != "gpu" && sp.device != "cpu") throw std::runtime_error("--device must be gpu or cpu");
  sp.data_dir = a.str("data"); sp.charset_file = a.str("charset");
  sp.alphabet = a.str("alphabet", sp.alphabet);
  sp.min_len = a.integer("min-len", sp.min_len); sp.max_len = a.integer("max-len", sp.max_len);
  sp.noise = a.num("noise", sp.noise); sp.jitter = a.num("jitter", sp.jitter); sp.heldout = a.num("holdout", sp.heldout);
  sp.preset = a.str("preset", sp.preset);
  sp.img_h = a.integer("img-h", 0); sp.img_w = a.integer("img-w", 0); sp.hidden = a.integer("hidden", 0);
  sp.fused_rnn = a.num("fused-rnn", 0) != 0;
  sp.steps = a.integer("steps", sp.steps); sp.batch = a.integer("batch", sp.batch); sp.log_every = a.integer("log", 0);
  sp.eval_lines = a.integer("eval-lines", sp.eval_lines); sp.beam = a.integer("beam", sp.beam);
  sp.lr = a.num("lr", sp.lr); sp.weight_decay = a.num("weight-decay", sp.weight_decay); sp.clip = a.num("clip", sp.clip);
  sp.warmup = a.integer("warmup", 0);
  sp.seed = static_cast<uint64_t>(a.num("seed", 1));
  sp.out_dir = a.str("out", sp.out_dir);
  Session s;
  if (const int rc = open_or_report(sp.device, s)) return rc;
  std::signal(SIGINT, on_sigint);
  const OcrResult r = train_ocr(s, sp, console_sink(), g_control);
  std::printf("RESULT device=%s steps=%d params=%lld frames=%d loss_first=%.4f loss_last=%.4f cer=%.4f exact=%.4f beam_cer=%.4f ms_per_step=%.1f peak_mb=%.0f seconds=%.1f\n",
              r.device.c_str(), r.steps_done, static_cast<long long>(r.parameters), r.frames, r.loss_first, r.loss_last, r.cer, r.exact, r.beam_cer, r.ms_per_step, r.peak_mb, r.seconds);
  return r.cancelled ? 130 : 0;
}

int cmd_predict(const Opts& a) {
  if (!a.has("model")) throw std::runtime_error("--model DIR (a folder written by train-ocr) is required");
  if (!(a.has("image") || a.has("list") || a.has("synth"))) throw std::runtime_error("one of --image FILE, --list FILE or --synth TEXT is required");
  const std::string device = a.str("device", "gpu");
  if (device != "gpu" && device != "cpu") throw std::runtime_error("--device must be gpu or cpu");
  const OcrModel model = load_ocr_model(a.str("model"));
  std::vector<std::string> names;
  std::vector<io::Image> images;
  if (a.has("image")) names.push_back(a.str("image"));
  if (a.has("list")) {
    std::ifstream f(a.str("list"));
    if (!f) throw std::runtime_error("cannot open " + a.str("list"));
    std::string line;
    while (std::getline(f, line) && names.size() < 100000) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) names.push_back(line);
    }
  }
  for (const std::string& n : names) images.push_back(io::decode_image_file(n));
  if (a.has("synth")) {
    io::SynthRng rng(static_cast<uint64_t>(a.num("seed", 1)));
    io::SynthStyle st;
    st.height = model.cfg.img_h; st.width = model.cfg.img_w;
    names.push_back("synth:" + a.str("synth"));
    images.push_back(io::render_text_line(a.str("synth"), st, rng));
  }
  Session s;
  if (const int rc = open_or_report(device, s)) return rc;
  const std::vector<OcrPrediction> pred = predict_ocr(s, model, images, a.integer("beam", 8), device);
  for (size_t i = 0; i < pred.size(); ++i) std::printf("%s\t%s\n", names[i].c_str(), pred[i].text.c_str());
  std::printf("RESULT images=%zu\n", pred.size());
  return 0;
}

}  // namespace

int ocr_cli(const std::string& mode, const std::map<std::string, std::string>& args) {
  const Opts a{args};
  if (mode == "train-ocr") return cmd_train(a);
  if (mode == "predict-ocr") return cmd_predict(a);
  throw std::runtime_error("unknown OCR command " + mode);
}

}  // namespace aic::engine
