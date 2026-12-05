#include "engine/encoder_train_cli.h"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "engine/json_out.h"

namespace aic::engine {

namespace {

Control g_control;  // Ctrl-C stops the run at the next step and saves nothing; the second Ctrl-C ends the process
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }

struct Flags {
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { const auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  double num(const std::string& k, double d) const {
    const auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (it->second.empty() || *end != '\0' || !std::isfinite(v)) throw std::runtime_error("--" + k + " expects a number, got \"" + it->second + "\"");
    return v;
  }
  int integer(const std::string& k, int d) const {
    const double v = num(k, d);
    if (v != std::floor(v) || std::fabs(v) > 2e9) throw std::runtime_error("--" + k + " expects a whole number, got \"" + str(k) + "\"");
    return static_cast<int>(v);
  }
};

// Flags without a value; everything else is "--name value". The older commands of aic_lora cannot express these, hence this parser.
Flags parse_flags(int argc, char** argv) {
  static const std::set<std::string> kSwitches = {"cpu", "one-sided"};
  Flags f;
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || k.size() < 3) throw std::runtime_error("unexpected argument: " + k);
    const std::string name = k.substr(2);
    if (kSwitches.count(name)) { f.kv[name] = "1"; continue; }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
    f.kv[name] = argv[++i];
  }
  return f;
}

void check_known(const Flags& f, const std::set<std::string>& known, const std::string& command) {
  for (const auto& [k, v] : f.kv) if (!known.count(k)) throw std::runtime_error("unknown option --" + k + " for " + command + "\n" + encoder_usage());
}

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

std::vector<std::string> read_lines(const std::string& path) {
  const std::string raw = read_text_file(path);
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= raw.size()) {
    size_t end = raw.find('\n', pos);
    if (end == std::string::npos) end = raw.size();
    std::string l = raw.substr(pos, end - pos);
    if (pos == 0 && l.rfind("\xEF\xBB\xBF", 0) == 0) l.erase(0, 3);
    while (!l.empty() && l.back() == '\r') l.pop_back();
    if (!l.empty()) out.push_back(l);
    pos = end + 1;
  }
  return out;
}

struct Device {
  std::unique_ptr<Session> session;  // null with --cpu
};

Device open_device(const Flags& f) {
  Device d;
  if (f.has("cpu")) { std::printf("device: CPU executor (--cpu)\n"); return d; }
  const double share = f.num("gpu-share", 0.75), slice = f.num("slice-ms", 6.0);
  d.session = std::make_unique<Session>(open_session(share, slice));
  std::printf("device: %s\n", d.session->dev->name().c_str());
  if (share < 0.999) std::printf("graphics-friendly mode: GPU kept ~%.0f%% busy in ~%.0f ms bursts (--gpu-share 1 = full speed)\n", 100 * std::max(0.2, share), slice);
  return d;
}

int cmd_train(const Flags& f) {
  check_known(f, {"model", "task", "data", "out", "init", "subset", "last-layers", "lora-rank", "lora-alpha", "pool", "steps", "batch", "seq", "accum", "lr", "wd", "clip", "label-smoothing",
                  "temperature", "one-sided", "seed", "log", "eval-max", "cpu", "thermal", "power", "pause-above", "min-battery", "gpu-share", "slice-ms", "summary"}, "train-encoder");
  if (!f.has("model") || !f.has("task") || !f.has("data")) throw std::runtime_error("train-encoder needs --model DIR --task cls|ner|embed --data FILE\n" + std::string(encoder_usage()));
  EncoderTrainSpec t;
  t.model_dir = f.str("model");
  t.task = parse_encoder_task(f.str("task"));
  t.data_file = f.str("data");
  t.out_dir = f.str("out", "encoder_out");
  t.init_from = f.str("init");
  t.subset = nn::parse_subset(f.str("subset", "last"));
  t.last_layers = f.integer("last-layers", t.last_layers);
  t.lora_rank = f.integer("lora-rank", 0);
  t.lora_alpha = f.num("lora-alpha", 0);
  const std::string pool = f.str("pool", "mean");
  if (pool != "mean" && pool != "cls") throw std::runtime_error("--pool is mean or cls");
  t.pool = pool == "cls" ? nn::BertPool::Cls : nn::BertPool::Mean;
  t.steps = f.integer("steps", t.steps);
  t.batch = f.integer("batch", t.batch);
  t.seq = f.integer("seq", t.seq);
  t.accum = f.integer("accum", 1);
  t.lr = f.num("lr", 0);
  t.weight_decay = f.num("wd", t.weight_decay);
  t.clip = f.num("clip", t.clip);
  t.label_smoothing = f.num("label-smoothing", 0);
  t.temperature = f.num("temperature", t.temperature);
  t.symmetric = !f.has("one-sided");
  t.seed = static_cast<uint64_t>(f.num("seed", 1));
  t.log_every = f.integer("log", 0);
  t.eval_max = f.integer("eval-max", t.eval_max);
  t.cpu = f.has("cpu");
  t.thermal = f.str("thermal", "auto");
  if (t.thermal != "auto" && t.thermal != "off" && t.thermal != "log") throw std::runtime_error("--thermal is auto, off or log");
  t.plugged_only = f.str("power", "any") == "plugged";
  t.pause_above_c = f.num("pause-above", 0);
  t.min_battery_pct = f.integer("min-battery", 0);

  Device dev;
  try {
    dev = open_device(f);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "no OpenCL device: %s\n(--cpu runs on the CPU executor instead; it is slow but needs no GPU)\n", e.what());
    return 2;
  }
  std::signal(SIGINT, on_sigint);
  const EncoderTrainResult r = dev.session ? train_encoder(*dev.session, t, console_sink(), g_control) : train_encoder_on(make_cpu_exec_factory(), t, console_sink(), g_control);
  if (r.cancelled) return 130;
  // one machine-readable line (scripts/encoder_train_phone.sh greps it), then the same as JSON when asked
  std::printf("RESULT task=%s backend=%s steps=%d %s_before=%.4f %s_after=%.4f loss_before=%.4f loss_after=%.4f ms_per_step=%.1f peak_mb=%.0f held_out=%d train_examples=%zu eval_examples=%zu trainable_params=%zu\n",
              encoder_task_name(r.task), r.backend.c_str(), r.steps_done, r.metric_name == "entity F1" ? "f1" : r.metric_name == "retrieval@1" ? "retrieval" : "accuracy", r.metric_before,
              r.metric_name == "entity F1" ? "f1" : r.metric_name == "retrieval@1" ? "retrieval" : "accuracy", r.metric_after, r.loss_before, r.loss_after, r.ms_per_step, r.peak_mb, r.held_out ? 1 : 0, r.train_examples,
              r.eval_examples, r.trainable_params);
  if (f.has("summary")) {
    JsonOut j;
    j.str("task", encoder_task_name(r.task)).str("backend", r.backend).str("metric", r.metric_name).integer("steps", r.steps_done);
    j.num("loss_before", r.loss_before).num("loss_after", r.loss_after).num("metric_before", r.metric_before).num("metric_after", r.metric_after);
    j.num("token_accuracy_before", r.token_accuracy_before).num("token_accuracy_after", r.token_accuracy_after);
    j.num("positive_cosine_before", r.mean_positive_cosine_before).num("positive_cosine_after", r.mean_positive_cosine_after);
    j.num("negative_cosine_before", r.mean_negative_cosine_before).num("negative_cosine_after", r.mean_negative_cosine_after);
    j.num("seconds", r.seconds).num("ms_per_step", r.ms_per_step).num("peak_mb", r.peak_mb).boolean("held_out", r.held_out);
    j.integer("train_examples", static_cast<long long>(r.train_examples)).integer("eval_examples", static_cast<long long>(r.eval_examples)).integer("trainable_params", static_cast<long long>(r.trainable_params));
    j.raw("labels", JsonOut::array_of_strings(r.labels)).raw("changed_tensors", JsonOut::array_of_strings(r.changed_tensors)).str("out_dir", r.out_dir);
    std::ofstream o(f.str("summary"));
    o << j.done() << "\n";
    if (!o) throw std::runtime_error("cannot write " + f.str("summary"));
  }
  return 0;
}

double cosine(const std::vector<float>& x, const std::vector<float>& y) {
  double d = 0, nx = 0, ny = 0;
  for (size_t i = 0; i < x.size(); ++i) { d += static_cast<double>(x[i]) * y[i]; nx += static_cast<double>(x[i]) * x[i]; ny += static_cast<double>(y[i]) * y[i]; }
  return nx > 0 && ny > 0 ? d / std::sqrt(nx * ny) : 0;
}

int cmd_predict(const Flags& f) {
  check_known(f, {"model", "result", "text", "file", "batch", "top", "cpu", "out", "gpu-share", "slice-ms"}, "predict-encoder");
  if (!f.has("model") || !f.has("result")) throw std::runtime_error("predict-encoder needs --model DIR --result DIR and --text TEXT or --file FILE\n" + std::string(encoder_usage()));
  EncoderPredictSpec p;
  p.model_dir = f.str("model");
  p.result_dir = f.str("result");
  if (f.has("file")) p.texts = read_lines(f.str("file"));
  else if (f.has("text")) p.texts.push_back(f.str("text"));
  if (p.texts.empty()) throw std::runtime_error("give --text TEXT or --file FILE (one text per line)");
  p.batch = f.integer("batch", 0);
  p.cpu = f.has("cpu");
  const EncoderResultInfo info = read_encoder_result_info(p.result_dir);  // fails early with a clear message for a folder that is no result
  Device dev;
  try {
    dev = open_device(f);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "no OpenCL device: %s\n(--cpu runs on the CPU executor instead)\n", e.what());
    return 2;
  }
  const std::vector<EncoderPrediction> out = dev.session ? predict_encoder(*dev.session, p) : predict_encoder_on(make_cpu_exec_factory(), p);
  const size_t top = static_cast<size_t>(std::max(1, f.integer("top", 3)));
  for (size_t i = 0; i < out.size(); ++i) {
    const EncoderPrediction& e = out[i];
    std::printf("[%zu] %s\n", i, e.text.substr(0, 100).c_str());
    if (info.task == EncoderTask::Cls) {
      for (size_t k = 0; k < e.scores.size() && k < top; ++k) std::printf("     %-24s %.1f%%\n", e.scores[k].label.c_str(), 100 * e.scores[k].probability);
    } else if (info.task == EncoderTask::Ner) {
      std::printf("    ");
      for (size_t w = 0; w < e.words.size(); ++w) std::printf(" %s/%s", e.words[w].c_str(), e.tags[w].c_str());
      std::printf("\n");
    } else {
      std::printf("     [");
      for (size_t k = 0; k < 6 && k < e.embedding.size(); ++k) std::printf("%s%.4f", k ? ", " : "", static_cast<double>(e.embedding[k]));
      std::printf(", ...]\n");
    }
  }
  if (info.task == EncoderTask::Embed && out.size() >= 2 && out.size() <= 8) {
    std::printf("cosine similarity:\n");
    for (const auto& a : out) { for (const auto& b : out) std::printf(" %6.3f", cosine(a.embedding, b.embedding)); std::printf("\n"); }
  }
  if (f.has("out")) {
    JsonOut j;
    j.str("task", encoder_task_name(info.task)).integer("count", static_cast<long long>(out.size()));
    std::string items = "[";
    for (size_t i = 0; i < out.size(); ++i) {
      JsonOut e;
      e.str("text", out[i].text);
      if (info.task == EncoderTask::Cls) {
        std::string sc = "[";
        for (size_t k = 0; k < out[i].scores.size(); ++k) { JsonOut s; s.str("label", out[i].scores[k].label).num("probability", out[i].scores[k].probability); sc += (k ? "," : "") + s.done(); }
        e.raw("scores", sc + "]");
      } else if (info.task == EncoderTask::Ner) {
        e.raw("words", JsonOut::array_of_strings(out[i].words)).raw("tags", JsonOut::array_of_strings(out[i].tags));
      } else {
        std::string v = "[";
        for (size_t k = 0; k < out[i].embedding.size(); ++k) { char b[40]; std::snprintf(b, sizeof b, "%.9g", static_cast<double>(out[i].embedding[k])); v += std::string(k ? "," : "") + b; }
        e.raw("embedding", v + "]");
      }
      items += (i ? "," : "") + e.done();
    }
    j.raw("items", items + "]");
    std::ofstream o(f.str("out"));
    o << j.done() << "\n";
    if (!o) throw std::runtime_error("cannot write " + f.str("out"));
    std::printf("written to %s\n", f.str("out").c_str());
  }
  return 0;
}

}  // namespace

const char* encoder_usage() {
  return "  aic_lora train-encoder   --model DIR --task cls|ner|embed --data FILE [--out DIR] [--init DIR] [--subset all|last|head|norm] [--last-layers N] [--lora-rank R]\n"
         "                           [--pool mean|cls] [--steps N] [--batch B] [--seq S] [--accum N] [--lr X] [--clip G] [--seed N] [--cpu] [--summary FILE.json]   (BERT-family encoders)\n"
         "  aic_lora predict-encoder --model DIR --result DIR (--text TEXT | --file FILE) [--top K] [--batch N] [--cpu] [--out FILE.json]\n";
}

bool is_encoder_command(const std::string& command) { return command == "train-encoder" || command == "predict-encoder"; }

int run_encoder_command(int argc, char** argv) {
  try {
    if (argc < 2) throw std::runtime_error(encoder_usage());
    const std::string command = argv[1];
    const Flags f = parse_flags(argc, argv);
    if (command == "train-encoder") return cmd_train(f);
    if (command == "predict-encoder") return cmd_predict(f);
    throw std::runtime_error("unknown command " + command);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

}  // namespace aic::engine
