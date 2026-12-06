// aic:cpu-only
#include "engine/encoder_train.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "engine/encoder_batch.h"
#include "engine/encoder_data.h"
#include "engine/json_out.h"
#include "io/json.h"
#include "nn/bert.h"
#include "runtime/thermal.h"
#include "train/optimizer.h"

namespace aic::engine {

namespace fs = std::filesystem;

const char* encoder_task_name(EncoderTask t) {
  switch (t) {
    case EncoderTask::Cls: return "cls";
    case EncoderTask::Ner: return "ner";
    case EncoderTask::Embed: return "embed";
  }
  return "?";
}
EncoderTask parse_encoder_task(const std::string& n) {
  if (n == "cls") return EncoderTask::Cls;
  if (n == "ner") return EncoderTask::Ner;
  if (n == "embed") return EncoderTask::Embed;
  throw std::runtime_error("unknown task \"" + n + "\" (cls | ner | embed)");
}

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[640];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}
double elapsed_s(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void waiting(const char* why) const { Event e; e.kind = Event::Kind::Waiting; e.text = why; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

// Blocks while the run must not proceed (paused, no charger, phone too hot, battery low). False when cancelled.
class Gate {
 public:
  Gate(const EncoderTrainSpec& sp, Control& ctl, const Emit& em) : sp_(sp), ctl_(ctl), em_(em) {
    if (sp.pause_above_c > 0) for (const auto& s : discover_thermal_sensors()) if (s.cls == ThermalClass::Skin) skin_.push_back(s);
  }
  bool pass() {
    std::string told;
    for (;;) {
      if (ctl_.cancelled()) return false;
      const char* why = reason();
      if (!why) return true;
      if (told != why) { em_.waiting(why); em_.log(fmt("waiting: %s", why)); told = why; }
      std::this_thread::sleep_for(std::chrono::milliseconds(ctl_.paused() ? 200 : 2000));
    }
  }
 private:
  const char* reason() {
    if (ctl_.paused()) return "paused";
    const bool need_power = sp_.plugged_only || sp_.min_battery_pct > 0;
    const PowerState ps = need_power ? read_power_state() : PowerState{};
    if (sp_.plugged_only && ps.known && !ps.plugged) return "charger";
    if (sp_.min_battery_pct > 0 && ps.known && !ps.plugged && ps.capacity >= 0 && ps.capacity < sp_.min_battery_pct) return "battery";
    if (sp_.pause_above_c > 0 && !skin_.empty()) {
      double hot = 0;
      for (const auto& s : skin_) { double c; if (read_thermal_sensor(s, &c)) hot = std::max(hot, c); }
      if (hot >= sp_.pause_above_c) hot_ = true;
      else if (hot < sp_.pause_above_c - 2.0) hot_ = false;  // hysteresis: resume 2 degrees below the limit
      if (hot_) return "hot";
    }
    return nullptr;
  }
  const EncoderTrainSpec& sp_;
  Control& ctl_;
  const Emit& em_;
  std::vector<ThermalSensor> skin_;
  bool hot_ = false;
};

// ---- the CPU executor as an EncoderExec --------------------------------------------------------------------------------------------
// AdamW is written out here (the same update as train/optimizer.cpp) because the learning rate must change every step.
class CpuExec final : public EncoderExec {
 public:
  CpuExec(Graph g, int root, const std::vector<int>& keep, bool with_backward) : ex_(compile(std::move(g), root, keep, 16, with_backward)) {
    const auto& pgs = ex_.program().param_grads;
    m_.resize(pgs.size());
    v_.resize(pgs.size());
    acc_.resize(pgs.size());
    for (size_t i = 0; i < pgs.size(); ++i) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pgs[i].first).shape));
      m_[i].assign(n, 0.0f);
      v_[i].assign(n, 0.0f);
    }
  }
  std::string name() const override { return "cpu"; }
  void set_param(int node, const Tensor& t) override {
    if (t.shape() != ex_.program().graph.node(node).shape) throw std::runtime_error("set_param: shape mismatch for " + ex_.program().graph.node(node).name);
    ex_.param(node) = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::memcpy(t.data(), ex_.value(node), t.numel() * sizeof(float));
    return t;
  }
  float loss() override { return ex_.loss(); }
  void use_adamw(float lr, float wd) override { lr_ = lr; wd_ = wd; }
  void set_lr(float lr) override { lr_ = lr; }
  float train_step() override {
    ex_.run();
    ++t_;
    const auto& pgs = ex_.program().param_grads;
    for (size_t i = 0; i < pgs.size(); ++i) update(i, ex_.value(pgs[i].second), 1.0f);
    return ex_.loss();
  }
  void accumulate_grads(float w) override {
    const auto& pgs = ex_.program().param_grads;
    for (size_t i = 0; i < pgs.size(); ++i) {
      const float* g = ex_.value(pgs[i].second);
      std::vector<float>& a = acc_[i];
      if (a.empty()) a.assign(m_[i].size(), 0.0f);
      if (fresh_) std::fill(a.begin(), a.end(), 0.0f);
      for (size_t k = 0; k < a.size(); ++k) a[k] += w * g[k];
    }
    fresh_ = false;
  }
  double grad_norm() override {
    double s = 0;
    for (const auto& a : acc_) for (float x : a) s += static_cast<double>(x) * x;
    return std::sqrt(s);
  }
  void apply_update(float scale) override {
    ++t_;
    for (size_t i = 0; i < acc_.size(); ++i) update(i, acc_[i].data(), scale);
    fresh_ = true;
  }
  size_t arena_floats() const override { return ex_.program().plan.arena_floats; }
  size_t naive_floats() const override { return ex_.program().plan.naive_floats; }

 private:
  void update(size_t slot, const float* g, float gscale) {
    Tensor& w = ex_.param(ex_.program().param_grads[slot].first);
    float* mm = m_[slot].data();
    float* vv = v_[slot].data();
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(t_)), bc2 = 1.0f - std::pow(b2, static_cast<float>(t_));
    for (size_t i = 0; i < w.numel(); ++i) {
      const float gi = g[i] * gscale;
      mm[i] = b1 * mm[i] + (1.0f - b1) * gi;
      vv[i] = b2 * vv[i] + (1.0f - b2) * gi * gi;
      w[i] -= lr_ * (mm[i] / bc1 / (std::sqrt(vv[i] / bc2) + eps) + wd_ * w[i]);  // decoupled weight decay
    }
  }
  Executor ex_;
  std::vector<std::vector<float>> m_, v_, acc_;
  float lr_ = 1e-3f, wd_ = 0.01f;
  long t_ = 0;
  bool fresh_ = true;
};

const std::vector<int> kEmptySeq;
constexpr int kMaxTrainBatch = 4096;  // the same bound predict_encoder_on has; it also keeps batch * groups * seq far from overflowing

// The training graph builder (nn/) reports settings that make no sense as std::invalid_argument; at this layer every bad input is a
// std::runtime_error with a readable message, like the rest of the engine.
nn::BertTrainModel build_train_model(const nn::BertConfig& cfg, const nn::BertTrainSpec& bs) {
  try {
    return nn::build_bert_train(cfg, bs);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
}

double default_lr(const EncoderTrainSpec& sp) {
  if (sp.subset == nn::BertSubset::HeadOnly) return sp.lora_rank > 0 ? 5e-4 : 2e-3;
  if (sp.lora_rank > 0 || sp.subset == nn::BertSubset::NormBias) return 5e-4;
  return 1e-4;
}

// ---- examples ----------------------------------------------------------------------------------------------------------------------
struct ClsEx { std::vector<int> ids; int y = 0; std::string text; };
struct NerEx { EncodedNer enc; std::vector<std::string> words, tags; std::vector<int> tag_ids; };
struct PairEx { std::vector<int> a, p, n; PairKeys k; std::string atext, ptext; };

struct EvalOut {
  double loss = kNaN, metric = kNaN, token_acc = kNaN, pos_cos = kNaN, neg_cos = kNaN;
  std::vector<EncoderPrediction> preds;
};

std::string join_words(const std::vector<std::string>& w) {
  std::string s;
  for (size_t i = 0; i < w.size(); ++i) s += (i ? " " : "") + w[i];
  return s;
}

EncoderPrediction cls_prediction(const std::string& text, const float* logits, const std::vector<std::string>& labels) {
  EncoderPrediction p;
  p.text = text;
  const std::vector<double> pr = softmax_row(logits, labels.size());
  for (size_t c = 0; c < labels.size(); ++c) p.scores.push_back({labels[c], pr[c]});
  std::stable_sort(p.scores.begin(), p.scores.end(), [](const ClassScore& a, const ClassScore& b) { return a.probability > b.probability; });
  return p;
}
size_t argmax_row(const float* v, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i) if (v[i] > v[best]) best = i;
  return best;
}
EncoderPrediction ner_prediction(const std::vector<std::string>& words, const EncodedNer& enc, const float* logits, size_t seq_row0, size_t C, const std::vector<std::string>& labels) {
  EncoderPrediction p;
  p.words = words;
  p.text = join_words(words);
  for (size_t w = 0; w < words.size(); ++w)
    p.tags.push_back(enc.first_tok[w] < 0 ? "O" : labels[argmax_row(logits + (seq_row0 + static_cast<size_t>(enc.first_tok[w])) * C, C)]);
  return p;
}
EncoderPrediction embed_prediction(const std::string& text, const float* v, size_t H) {
  EncoderPrediction p;
  p.text = text;
  double ss = 0;
  for (size_t i = 0; i < H; ++i) ss += static_cast<double>(v[i]) * v[i];
  const double inv = ss > 0 ? 1.0 / std::sqrt(ss) : 0.0;
  for (size_t i = 0; i < H; ++i) p.embedding.push_back(static_cast<float>(v[i] * inv));
  return p;
}

// The model folder, tokenizer, graph and executor of one run, plus the batches fed to it.
struct Rig {
  nn::BertConfig cfg;  // batch = sequences per run, seq = padded length
  nn::BertTrainModel m;
  std::unique_ptr<EncoderExec> ex;
  std::unique_ptr<nn::WordRows> wr;
  Tensor word, lens, pool, labels;

  void feed(const std::vector<const std::vector<int>*>& seqs, const Tensor* label_tensor) {
    wr->fill(seqs, cfg.seq, word);
    nn::fill_lens_pool(seqs, cfg.seq, m.spec.pool, lens, pool);
    ex->set_input(m.word, word);
    ex->set_input(m.lens, lens);
    ex->set_input(m.pool, pool);
    if (m.labels >= 0 && label_tensor) ex->set_input(m.labels, *label_tensor);
  }
};

// ---- the result folder -------------------------------------------------------------------------------------------------------------
std::string tokenizer_name(const TextTokenizer& t) { return t.unigram() ? "unigram" : "wordpiece"; }

void write_info(const std::string& dir, const EncoderTrainSpec& sp, const nn::BertTrainModel& m, int seq, int batch, const std::vector<std::string>& labels,
                const TextTokenizer& tok, const std::vector<std::string>& changed, bool hard, const EncoderTrainResult& r) {
  JsonOut j;
  j.str("format", "aic-encoder-train/1").str("task", encoder_task_name(sp.task)).str("base_model", sp.model_dir).str("tokenizer", tokenizer_name(tok));
  j.str("pool", sp.pool == nn::BertPool::Cls ? "cls" : "mean").integer("seq", seq).integer("batch", batch);
  j.str("subset", nn::subset_name(sp.subset)).integer("last_layers", sp.last_layers).integer("lora_rank", m.spec.lora_rank).num("lora_alpha", m.spec.lora_alpha);
  j.integer("lora_first_layer", m.first_lora_layer);
  j.raw("labels", JsonOut::array_of_strings(labels)).num("temperature", sp.temperature).boolean("symmetric", sp.symmetric).boolean("hard_negatives", hard);
  j.integer("steps", r.steps_done).integer("seed", static_cast<long long>(sp.seed)).raw("changed_tensors", JsonOut::array_of_strings(changed));
  j.boolean("word_table_trained", false);

  std::ofstream f(dir + "/encoder_train.json");
  f << j.done() << "\n";
  if (!f) throw std::runtime_error("cannot write " + dir + "/encoder_train.json");
  // What the run measured, in a file of its own: encoder_train.json (and every weight file) is the same bytes for the same seed, the
  // timings and the peak memory in here are not. Nothing reads it back; it is for people and scripts. NaN is written as null.
  JsonOut mj;
  mj.str("backend", r.backend).str("metric_name", r.metric_name).num("loss_before", r.loss_before).num("loss_after", r.loss_after);
  mj.num("metric_before", r.metric_before).num("metric_after", r.metric_after).boolean("held_out", r.held_out);
  mj.integer("train_examples", static_cast<long long>(r.train_examples)).integer("eval_examples", static_cast<long long>(r.eval_examples));
  mj.num("seconds", r.seconds).num("ms_per_step", r.ms_per_step).num("peak_mb", r.peak_mb).integer("trainable_params", static_cast<long long>(r.trainable_params));
  std::ofstream mf(dir + "/encoder_metrics.json");
  mf << mj.done() << "\n";
  if (!mf) throw std::runtime_error("cannot write " + dir + "/encoder_metrics.json");
}

}  // namespace

ExecFactory make_cpu_exec_factory() {
  return [](Graph g, int root, const std::vector<int>& keep, bool bw) -> std::unique_ptr<EncoderExec> { return std::make_unique<CpuExec>(std::move(g), root, keep, bw); };
}

EncoderResultInfo read_encoder_result_info(const std::string& dir) {
  const std::string p = dir + "/encoder_train.json";
  if (!fs::exists(p)) throw std::runtime_error(dir + " has no encoder_train.json: not the output folder of train-encoder");
  const io::Json j = io::parse_json(io::read_file(p));
  const io::Json* fmtv = j.get("format");
  if (!fmtv || fmtv->s != "aic-encoder-train/1") throw std::runtime_error(p + ": unknown format");
  EncoderResultInfo r;
  const io::Json* t = j.get("task");
  if (!t) throw std::runtime_error(p + ": no task");
  r.task = parse_encoder_task(t->s);
  r.pool = j.get("pool") && j.get("pool")->s == "cls" ? nn::BertPool::Cls : nn::BertPool::Mean;
  if (const io::Json* s = j.get("subset")) r.subset = nn::parse_subset(s->s);
  r.last_layers = static_cast<int>(j.num("last_layers", 2));
  r.lora_first_layer = static_cast<int>(j.num("lora_first_layer", -1));
  r.seq = static_cast<int>(j.num("seq", 0));
  r.batch = static_cast<int>(j.num("batch", 0));
  r.lora_rank = static_cast<int>(j.num("lora_rank", 0));
  r.lora_alpha = static_cast<float>(j.num("lora_alpha", 0));
  if (const io::Json* l = j.get("labels")) for (const io::Json& e : l->a) r.labels.push_back(e.s);
  if (const io::Json* tk = j.get("tokenizer")) r.tokenizer = tk->s;
  if (r.seq < 3 || r.batch < 1) throw std::runtime_error(p + ": invalid seq / batch");
  if ((r.task == EncoderTask::Cls || r.task == EncoderTask::Ner) && r.labels.size() < 2) throw std::runtime_error(p + ": fewer than two labels");
  return r;
}

std::string encoder_delta_id(const nn::BertDelta& delta, nn::BertPool pool) { return delta.fingerprint() + (pool == nn::BertPool::Cls ? ":cls" : ":mean"); }

// =================================================================================================================================
//  training
// =================================================================================================================================
EncoderTrainResult train_encoder_on(const ExecFactory& factory, const EncoderTrainSpec& sp, const EventSink& sink, Control& ctl) {
  const Emit em{sink};
  EncoderTrainResult res;
  res.task = sp.task;
  res.out_dir = sp.out_dir;
  if (sp.model_dir.empty()) throw std::runtime_error("model directory is required");
  if (sp.data_file.empty()) throw std::runtime_error("a data file is required");
  if (sp.steps < 1 || sp.batch < 1 || sp.accum < 1 || sp.seq < 4 || sp.last_layers < 1 || sp.lora_rank < 0 || sp.eval_max < 1) throw std::runtime_error("steps, batch, accum, last_layers and eval_max must be >= 1, seq >= 4, lora_rank >= 0");
  if (sp.batch > kMaxTrainBatch) throw std::runtime_error(fmt("batch is %d: at most %d examples per step (use accum for a larger effective batch)", sp.batch, kMaxTrainBatch));
  if (!std::isfinite(sp.lr) || sp.lr < 0 || !std::isfinite(sp.clip) || sp.clip < 0 || !std::isfinite(sp.weight_decay) || sp.weight_decay < 0) throw std::runtime_error("lr, clip and weight_decay must be finite and >= 0");
  if (!(sp.label_smoothing >= 0 && sp.label_smoothing < 1) || !(sp.temperature > 0) || !std::isfinite(sp.temperature)) throw std::runtime_error("label_smoothing must be in [0, 1) and temperature positive");
  if (!std::isfinite(sp.pause_above_c) || sp.min_battery_pct < 0 || sp.min_battery_pct > 100) throw std::runtime_error("invalid pause_above_c / min_battery_pct");
  // A folder this run created and left empty (an error before saving, a cancel) is removed again; fs::remove refuses a non-empty one.
  struct OutGuard {
    std::string dir;
    bool created;
    ~OutGuard() { if (created) { std::error_code ec; fs::remove(dir, ec); } }
  } out_guard{sp.out_dir, !fs::exists(sp.out_dir)};
  {  // the output folder must be usable now, not after an hour of training
    std::error_code ec;
    fs::create_directories(sp.out_dir, ec);
    const std::string probe = sp.out_dir + "/.write_test";
    std::ofstream t(probe);
    if (ec || !t) throw std::runtime_error("cannot write to the output folder " + sp.out_dir);
    t.close();
    fs::remove(probe, ec);
  }

  em.stage("prepare");
  nn::BertConfig cfg = nn::read_bert_config(sp.model_dir);
  const nn::BertCheckpoint ck(sp.model_dir);
  const TextTokenizer tok = TextTokenizer::from_dir(sp.model_dir);
  if (tok.vocab_size() > ck.word_rows()) throw std::runtime_error("the tokenizer has more ids (" + std::to_string(tok.vocab_size()) + ") than the word table has rows (" + std::to_string(ck.word_rows()) + ")");
  const int seq = std::min(sp.seq, cfg.max_pos - cfg.pos_offset);
  if (seq < 4) throw std::runtime_error("the model's position table leaves fewer than 4 positions");
  Rng rng(sp.seed);

  // continuing an earlier run
  std::unique_ptr<nn::BertDelta> init;
  EncoderResultInfo prior;
  if (!sp.init_from.empty()) {
    prior = read_encoder_result_info(sp.init_from);
    init = std::make_unique<nn::BertDelta>(sp.init_from);
    if (prior.task != sp.task) throw std::runtime_error("init_from is a " + std::string(encoder_task_name(prior.task)) + " result, this run is " + encoder_task_name(sp.task));
    if (prior.lora_rank != sp.lora_rank) throw std::runtime_error(fmt("init_from used LoRA rank %d, this run %d: set the same rank", prior.lora_rank, sp.lora_rank));
    if (prior.pool != sp.pool) throw std::runtime_error("init_from used another pooling");
  }

  // ---- data ----
  const std::string raw = read_text_file(sp.data_file);
  ParseStats ps;
  std::vector<ClsEx> cls;
  std::vector<NerEx> ner;
  std::vector<PairEx> pairs;
  std::vector<PairKeys> pair_keys;  // of `pairs`, same order
  bool hard = false;
  std::vector<std::string> labels;
  size_t n_examples = 0;
  auto label_ids = [&](const std::set<std::string>& found) {
    if (init) {  // keep the earlier class order; a label the earlier run did not know cannot be added to its head
      for (const std::string& l : found) if (std::find(prior.labels.begin(), prior.labels.end(), l) == prior.labels.end()) throw std::runtime_error("label \"" + l + "\" is not one of the labels of init_from");
      labels = prior.labels;
    } else {
      labels.assign(found.begin(), found.end());
    }
    if (labels.size() < 2) throw std::runtime_error("the data needs at least two different labels");
    std::map<std::string, int> ids;
    for (size_t i = 0; i < labels.size(); ++i) ids[labels[i]] = static_cast<int>(i);
    return ids;
  };
  if (sp.task == EncoderTask::Cls) {
    const std::vector<ClsRow> rows = parse_cls_tsv(raw, &ps);
    std::set<std::string> found;
    for (const ClsRow& r : rows) found.insert(r.label);
    const auto ids = label_ids(found);
    for (const ClsRow& r : rows) cls.push_back({tok.encode_for_model(r.text, seq), ids.at(r.label), r.text});
    n_examples = cls.size();
  } else if (sp.task == EncoderTask::Ner) {
    const std::vector<NerSentence> sents = parse_ner_conll(raw, &ps);
    std::set<std::string> found;
    for (const NerSentence& s : sents) found.insert(s.tags.begin(), s.tags.end());
    const auto ids = label_ids(found);
    for (const NerSentence& s : sents) {
      NerEx e;
      e.words = s.words;
      e.tags = s.tags;
      for (const std::string& t : s.tags) e.tag_ids.push_back(ids.at(t));
      e.enc = encode_ner(tok, s.words, &e.tag_ids, seq);
      ner.push_back(std::move(e));
    }
    n_examples = ner.size();
  } else {
    std::vector<PairRow> rows = parse_pair_tsv(raw, &hard, &ps);
    // Texts are identified by the token ids the encoder sees: equal ids embed to the same vector (see engine/encoder_batch.h).
    std::map<std::vector<int>, int> keys;
    auto key = [&](const std::vector<int>& ids) { return keys.emplace(ids, static_cast<int>(keys.size())).first->second; };
    std::set<std::pair<int, int>> seen;  // an exact duplicate pair would be a false negative of itself
    size_t dup = 0, degenerate = 0;
    for (const PairRow& r : rows) {
      PairEx e;
      e.a = tok.encode_for_model(r.anchor, seq);
      e.p = tok.encode_for_model(r.positive, seq);
      if (hard) e.n = tok.encode_for_model(r.negative, seq);
      e.k.a = key(e.a);
      e.k.p = key(e.p);
      if (hard) e.k.n = key(e.n);
      if (!seen.emplace(e.k.a, e.k.p).second) { ++dup; continue; }
      if (pair_is_degenerate(e.k)) { ++degenerate; continue; }
      e.atext = r.anchor;
      e.ptext = r.positive;
      pairs.push_back(std::move(e));
    }
    if (dup) em.log(fmt("dropped %zu duplicate pairs", dup));
    if (degenerate) em.log(fmt("dropped %zu pairs whose hard negative is the same text as their anchor or positive", degenerate));
    n_examples = pairs.size();
    for (const PairEx& e : pairs) pair_keys.push_back(e.k);
  }
  if (ps.skipped) em.log(fmt("skipped %zu of %zu lines (no TAB / empty field / document marker)", ps.skipped, ps.lines));
  const size_t min_examples = sp.task == EncoderTask::Embed ? std::max<size_t>(8, static_cast<size_t>(sp.batch)) : 8;
  if (n_examples < min_examples) throw std::runtime_error(fmt("the data has %zu usable examples, at least %zu are needed", n_examples, min_examples));
  std::vector<size_t> order(n_examples);
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  rng.shuffle(order);
  const size_t hold = n_examples >= 20 ? n_examples / 10 : 0;
  std::vector<size_t> train(order.begin(), order.end() - static_cast<std::ptrdiff_t>(hold)), eval(order.end() - static_cast<std::ptrdiff_t>(hold), order.end());
  res.held_out = hold > 0;
  if (eval.empty()) eval.assign(train.begin(), train.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(train.size(), static_cast<size_t>(sp.eval_max))));
  if (eval.size() > static_cast<size_t>(sp.eval_max)) eval.resize(static_cast<size_t>(sp.eval_max));
  if (sp.task == EncoderTask::Embed) {
    std::set<int> da, dp;
    for (size_t i : train) { da.insert(pair_keys[i].a); dp.insert(pair_keys[i].p); }
    if (da.size() < static_cast<size_t>(sp.batch) || dp.size() < static_cast<size_t>(sp.batch))
      throw std::runtime_error(fmt("the training pairs have %zu distinct anchors and %zu distinct positives: a batch of %d needs that many of each (equal texts in one batch would be negatives of themselves)", da.size(), dp.size(), sp.batch));
    // Shared texts between pairs (chains, both directions of a pair) can make a batch of this size impossible although there are enough
    // distinct anchors and positives: try the first batches now, before the model is loaded, with copies of the generator.
    Rng probe_rng = rng;
    BatchSampler probe(train, static_cast<size_t>(sp.batch), &pair_keys, probe_rng);
    for (int i = 0; i < 8; ++i) probe.next(probe_rng);
  }
  res.labels = labels;
  res.train_examples = train.size();
  res.eval_examples = eval.size();
  res.metric_name = sp.task == EncoderTask::Cls ? "accuracy" : sp.task == EncoderTask::Ner ? "entity F1" : "retrieval@1";
  {
    std::string names;
    for (const auto& n : labels) names += " " + n;
    if (names.size() > 300) names = names.substr(0, 300) + " ...";
    em.log(fmt("%s examples: %zu (train %zu, %zu %s)%s%s%s", encoder_task_name(sp.task), n_examples, train.size(), eval.size(), hold ? "held out" : "re-used from the training set for evaluation", labels.empty() ? "" : ", classes:", names.c_str(), hard ? ", with hard negatives" : ""));
  }

  // ---- model ----
  em.stage("load");
  nn::BertTrainSpec bs;
  bs.task = sp.task == EncoderTask::Cls ? nn::BertTask::Cls : sp.task == EncoderTask::Ner ? nn::BertTask::Token : nn::BertTask::Embed;
  bs.subset = sp.subset;
  bs.last_layers = sp.last_layers;
  bs.lora_rank = sp.lora_rank;
  bs.lora_alpha = static_cast<float>(sp.lora_alpha);
  bs.pool = sp.pool;
  if (init && prior.lora_rank > 0) bs.lora_first_layer = prior.lora_first_layer;  // the adapters must cover the same layers as the ones loaded
  bs.num_classes = static_cast<int>(labels.size());
  bs.label_smoothing = static_cast<float>(sp.label_smoothing);
  bs.temperature = static_cast<float>(sp.temperature);
  bs.hard_negatives = hard;
  bs.symmetric = sp.symmetric;
  Rig rig;
  rig.cfg = cfg;
  const int groups = sp.task == EncoderTask::Embed ? (hard ? 3 : 2) : 1;
  rig.cfg.batch = sp.batch * groups;
  rig.cfg.seq = seq;
  rig.m = build_train_model(rig.cfg, bs);
  const nn::BertTrainModel& m = rig.m;
  auto t_load = std::chrono::steady_clock::now();
  {
    Graph g = m.g;  // the executor compiles its own copy
    std::vector<int> keep{m.pooled};
    if (m.logits >= 0) keep.push_back(m.logits);
    rig.ex = factory(std::move(g), m.loss, keep, true);
  }
  EncoderExec& ex = *rig.ex;
  const auto set = [&](int id, const Tensor& t) { ex.set_param(id, t); };
  nn::load_base_params(ck, m, init.get(), set);
  if (init && !m.lora_params.empty()) for (const auto& [name, t] : init->adapters(m)) ex.set_param(m.params.at(name), t);
  else nn::init_adapters(m, sp.seed, set);
  if (m.head_w >= 0) {
    const auto head = init ? nn::load_head(sp.init_from) : std::map<std::string, Tensor>{};
    if (!head.empty()) { ex.set_param(m.head_w, head.at("classifier.weight")); ex.set_param(m.head_b, head.at("classifier.bias")); }
    else nn::init_head(m, sp.seed, set);
  }
  {
    std::vector<int> all_ids;
    auto add = [&](const std::vector<int>& v) { all_ids.insert(all_ids.end(), v.begin(), v.end()); };
    for (const ClsEx& e : cls) add(e.ids);
    for (const NerEx& e : ner) add(e.enc.ids);
    for (const PairEx& e : pairs) { add(e.a); add(e.p); add(e.n); }
    rig.wr = std::make_unique<nn::WordRows>(ck, all_ids, cfg.hidden);
  }
  for (int id : m.trainable) { ++res.trainable_tensors; res.trainable_params += static_cast<size_t>(numel_of(m.g.node(id).shape)); }
  res.backend = ex.name();
  const double lr0 = sp.lr > 0 ? sp.lr : default_lr(sp);
  em.log(fmt("model loaded in %.1fs: %d layers x %d, %s tokenizer, backend %s", elapsed_s(t_load), cfg.layers, cfg.hidden, tokenizer_name(tok).c_str(), res.backend.c_str()));
  em.log(fmt("training %zu tensors (%.2fM parameters): subset %s%s%s, head %s; word table frozen on disk", res.trainable_tensors, static_cast<double>(res.trainable_params) / 1e6, nn::subset_name(sp.subset),
             sp.subset == nn::BertSubset::LastN ? fmt(" (last %d of %d layers)", std::min(sp.last_layers, cfg.layers), cfg.layers).c_str() : "",
             sp.lora_rank > 0 ? fmt(" + LoRA r=%d alpha=%g on query/value of layers %d..%d", sp.lora_rank, static_cast<double>(m.spec.lora_alpha), m.first_lora_layer, cfg.layers - 1).c_str() : "",
             m.head_w >= 0 ? "yes" : "none (embedding task)"));
  em.log(fmt("batch %d x seq %d%s  lr %g  steps %d  planner: activation arena %.1f MB (%.0f%% of the %.1f MB the buffers add up to)", sp.batch, seq, groups > 1 ? fmt(" (%d sequences per step: %s)", rig.cfg.batch, hard ? "anchors + positives + hard negatives" : "anchors + positives").c_str() : "",
             lr0, sp.steps, static_cast<double>(ex.arena_floats()) * 4 / 1048576.0, 100.0 * static_cast<double>(ex.arena_floats()) / std::max<double>(1.0, static_cast<double>(ex.naive_floats())), static_cast<double>(ex.naive_floats()) * 4 / 1048576.0));
  // Measured on e5-small, batch 16 x seq 128: full fine-tuning of 32 sequences (contrastive) peaks at ~1.5 GB, a phone has no spare RAM for that.
  if (static_cast<double>(ex.arena_floats()) * 4 / 1048576.0 > 1024.0)
    em.log("warning: this configuration needs over 1 GB for activations alone; if the system kills the process, lower --batch / --seq or train fewer layers (--subset last, --lora-rank)");

  // ---- batches ----
  const size_t B = static_cast<size_t>(sp.batch), R = static_cast<size_t>(rig.cfg.batch) * static_cast<size_t>(seq);
  BatchSampler sampler(train, B, sp.task == EncoderTask::Embed ? &pair_keys : nullptr, rng);
  auto next_indices = [&] { return sampler.next(rng); };
  // Feeds the examples `idx` (at most B; the rest of the batch is padding: empty sequences, label -1).
  auto feed = [&](const std::vector<size_t>& idx) {
    std::vector<const std::vector<int>*> seqs(static_cast<size_t>(rig.cfg.batch), &kEmptySeq);
    Tensor lab;
    if (sp.task == EncoderTask::Cls) {
      lab = Tensor({static_cast<int64_t>(B)}, -1.0f);
      for (size_t k = 0; k < idx.size(); ++k) { seqs[k] = &cls[idx[k]].ids; lab[k] = static_cast<float>(cls[idx[k]].y); }
    } else if (sp.task == EncoderTask::Ner) {
      lab = Tensor({static_cast<int64_t>(R)}, -1.0f);
      for (size_t k = 0; k < idx.size(); ++k) {
        const EncodedNer& e = ner[idx[k]].enc;
        seqs[k] = &e.ids;
        for (size_t t = 0; t < e.labels.size(); ++t) lab[k * static_cast<size_t>(seq) + t] = static_cast<float>(e.labels[t]);
      }
    } else {
      for (size_t k = 0; k < idx.size(); ++k) {
        seqs[k] = &pairs[idx[k]].a;
        seqs[B + k] = &pairs[idx[k]].p;
        if (hard) seqs[2 * B + k] = &pairs[idx[k]].n;
      }
    }
    rig.feed(seqs, lab.numel() ? &lab : nullptr);
  };

  // ---- evaluation (on the training executor: its forward pass; the gradients it also computes are not used) ----
  // Held-out examples run in chunks of at most B. Contrastive pairs that share a text go into different chunks, like in training.
  std::vector<std::vector<size_t>> eval_chunks;
  if (sp.task == EncoderTask::Embed) {
    eval_chunks = split_into_batches(eval, B, pair_keys);
  } else {
    for (size_t at = 0; at < eval.size(); at += B) eval_chunks.emplace_back(eval.begin() + static_cast<std::ptrdiff_t>(at), eval.begin() + static_cast<std::ptrdiff_t>(std::min(eval.size(), at + B)));
  }
  auto evaluate = [&](size_t keep_preds) {
    EvalOut out;
    double loss_sum = 0, weight = 0;
    size_t correct = 0, counted = 0, tok_correct = 0, tok_total = 0;
    std::vector<std::vector<std::string>> gold_tags, pred_tags;
    std::vector<std::vector<float>> av, pv;
    std::vector<size_t> pair_of;  // embed: the pair behind av[i] / pv[i]
    double cos_sum = 0, neg_sum = 0;
    size_t neg_n = 0;
    const size_t H = static_cast<size_t>(cfg.hidden), C = labels.size();
    for (const std::vector<size_t>& idx : eval_chunks) {
      feed(idx);
      ex.run();
      if (sp.task == EncoderTask::Cls) {
        const Tensor lg = ex.read(m.logits);
        loss_sum += static_cast<double>(ex.loss()) * static_cast<double>(idx.size());
        weight += static_cast<double>(idx.size());
        for (size_t k = 0; k < idx.size(); ++k) {
          correct += argmax_row(lg.data() + k * C, C) == static_cast<size_t>(cls[idx[k]].y);
          if (out.preds.size() < keep_preds) out.preds.push_back(cls_prediction(cls[idx[k]].text, lg.data() + k * C, labels));
        }
        counted += idx.size();
      } else if (sp.task == EncoderTask::Ner) {
        const Tensor lg = ex.read(m.logits);
        size_t labelled = 0;
        for (size_t k = 0; k < idx.size(); ++k) {
          const NerEx& e = ner[idx[k]];
          EncoderPrediction p = ner_prediction(e.words, e.enc, lg.data(), k * static_cast<size_t>(seq), C, labels);
          for (size_t w = 0; w < e.words.size(); ++w)
            if (e.enc.first_tok[w] >= 0) { ++tok_total; tok_correct += p.tags[w] == e.tags[w]; ++labelled; }
          gold_tags.push_back(e.tags);
          pred_tags.push_back(p.tags);
          if (out.preds.size() < keep_preds) out.preds.push_back(std::move(p));
        }
        loss_sum += static_cast<double>(ex.loss()) * static_cast<double>(labelled);
        weight += static_cast<double>(labelled);
      } else {
        const Tensor pooled = ex.read(m.pooled);
        std::vector<std::vector<float>> ca, cp, cn;
        for (size_t k = 0; k < idx.size(); ++k) {
          ca.emplace_back(pooled.data() + k * H, pooled.data() + (k + 1) * H);
          cp.emplace_back(pooled.data() + (B + k) * H, pooled.data() + (B + k + 1) * H);
          if (hard) cn.emplace_back(pooled.data() + (2 * B + k) * H, pooled.data() + (2 * B + k + 1) * H);
        }
        loss_sum += info_nce_host(ca, cp, cn, sp.temperature, sp.symmetric) * static_cast<double>(idx.size());
        weight += static_cast<double>(idx.size());
        for (size_t k = 0; k < idx.size(); ++k) {
          av.push_back(ca[k]);
          pv.push_back(cp[k]);
          pair_of.push_back(idx[k]);
          if (out.preds.size() < keep_preds) out.preds.push_back(embed_prediction(pairs[idx[k]].atext, ca[k].data(), H));
        }
      }
    }
    out.loss = weight > 0 ? loss_sum / weight : kNaN;
    if (sp.task == EncoderTask::Cls) out.metric = counted ? static_cast<double>(correct) / static_cast<double>(counted) : kNaN;
    if (sp.task == EncoderTask::Ner) {
      out.metric = span_f1(gold_tags, pred_tags).f1;
      out.token_acc = tok_total ? static_cast<double>(tok_correct) / static_cast<double>(tok_total) : kNaN;
    }
    if (sp.task == EncoderTask::Embed && !av.empty()) {
      auto unitv = [](const std::vector<float>& v) { double ss = 0; for (float x : v) ss += static_cast<double>(x) * x; std::vector<double> o(v.size()); const double inv = ss > 0 ? 1 / std::sqrt(ss) : 0; for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] * inv; return o; };
      std::vector<std::vector<double>> ua, up;
      for (const auto& v : av) ua.push_back(unitv(v));
      for (const auto& v : pv) up.push_back(unitv(v));
      // Anchor i against every positive. A candidate whose text is the anchor itself (a chain (A,B),(B,C): B is the query of the second pair
      // and the answer of the first) or a copy of the right answer (the same positive under two anchors) is no wrong candidate: it is
      // left out, like training never puts such a pair in the same batch. Without this, retrieval@1 and the "other pairs" cosine would
      // count a cosine of exactly 1 as a mistake.
      size_t top1 = 0;
      for (size_t i = 0; i < ua.size(); ++i) {
        const PairKeys& ki = pair_keys[pair_of[i]];
        size_t best = i;
        double best_s = -2;
        for (size_t j = 0; j < up.size(); ++j) {
          double s = 0;
          for (size_t d = 0; d < H; ++d) s += ua[i][d] * up[j][d];
          if (j == i) cos_sum += s;
          else {
            const PairKeys& kj = pair_keys[pair_of[j]];
            if (kj.p == ki.a || kj.p == ki.p) continue;
            neg_sum += s;
            ++neg_n;
          }
          if (s > best_s) { best_s = s; best = j; }
        }
        top1 += best == i;
      }
      out.metric = static_cast<double>(top1) / static_cast<double>(ua.size());
      out.pos_cos = cos_sum / static_cast<double>(ua.size());
      out.neg_cos = neg_n ? neg_sum / static_cast<double>(neg_n) : kNaN;
    }
    return out;
  };

  em.stage("baseline");
  {
    const EvalOut b = evaluate(0);
    res.loss_before = b.loss;
    res.metric_before = b.metric;
    res.token_accuracy_before = b.token_acc;
    res.mean_positive_cosine_before = b.pos_cos;
    res.mean_negative_cosine_before = b.neg_cos;
    em.log(fmt("%s before training: loss %.4f  %s %.4f%s", res.held_out ? "held-out" : "training-set", b.loss, res.metric_name.c_str(), b.metric,
               sp.task == EncoderTask::Embed ? fmt("  cosine of positives %.4f, of other pairs %.4f", b.pos_cos, b.neg_cos).c_str() : sp.task == EncoderTask::Ner ? fmt("  token accuracy %.4f", b.token_acc).c_str() : ""));
  }

  // ---- training loop ----
  const int steps = sp.steps, accum = sp.accum;
  const int warm = std::max(1, steps / 10);
  const int log_every = sp.log_every > 0 ? sp.log_every : std::max(1, steps / 20);
  const float base_lr = static_cast<float>(lr0);
  ex.use_adamw(base_lr, static_cast<float>(sp.weight_decay));
  ThermalConfig tc;
  tc.enabled = sp.thermal != "off";
  tc.observe_only = sp.thermal == "log";
  ThermalGovernor gov = ThermalGovernor::for_system(tc);
  Gate gate(sp, ctl, em);
  em.stage("train");
  const auto t0 = std::chrono::steady_clock::now();
  auto tlog = t0;
  double acc_loss = 0, acc_gnorm = 0;
  int cnt = 0, gcnt = 0, clipped = 0;
  size_t acc_tokens = 0;
  for (int step = 0; step < steps; ++step) {
    if (!gate.pass()) { res.cancelled = true; break; }
    const float f = step < warm ? static_cast<float>(step + 1) / static_cast<float>(warm)
                                : 0.1f + 0.45f * (1.0f + std::cos(3.14159265f * static_cast<float>(step - warm) / static_cast<float>(std::max(1, steps - warm))));
    ex.set_lr(base_lr * f);
    const auto st0 = std::chrono::steady_clock::now();
    float loss = 0;
    auto micro = [&] {
      const std::vector<size_t> idx = next_indices();
      feed(idx);
      size_t real = 0;
      for (size_t i : idx) real += sp.task == EncoderTask::Cls ? cls[i].ids.size() : sp.task == EncoderTask::Ner ? ner[i].enc.ids.size() : pairs[i].a.size() + pairs[i].p.size() + pairs[i].n.size();
      acc_tokens += real;
    };
    if (accum == 1 && sp.clip <= 0) {
      micro();
      loss = ex.train_step();
    } else {
      for (int mb = 0; mb < accum; ++mb) {
        micro();
        ex.run();
        ex.accumulate_grads(1.0f / static_cast<float>(accum));
        loss += ex.loss() / static_cast<float>(accum);
      }
      float scale = 1.0f;
      if (sp.clip > 0) {
        const double gn = ex.grad_norm();
        if (!std::isfinite(gn)) throw std::runtime_error("gradient norm became non-finite at step " + std::to_string(step) + ": lower the learning rate");
        acc_gnorm += gn;
        ++gcnt;
        if (gn > sp.clip) { scale = static_cast<float>(sp.clip / gn); ++clipped; }
      }
      ex.apply_update(scale);
    }
    if (!std::isfinite(loss)) throw std::runtime_error("loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    res.step_losses.push_back(loss);
    if (tc.enabled) {
      const double sleep_ms = gov.after_step(1000 * elapsed_s(st0), elapsed_s(t0));
      if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
    }
    acc_loss += loss;
    ++cnt;
    res.steps_done = step + 1;
    if ((step + 1) % log_every == 0 || step + 1 == steps) {
      const double dt = elapsed_s(tlog);
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1;
      e.steps = steps;
      e.loss = acc_loss / cnt;
      e.lr = base_lr * f;
      e.ms_per_step = 1000 * dt / cnt;
      e.tokens_per_s = static_cast<double>(acc_tokens) / dt;
      if (gcnt) e.grad_norm = acc_gnorm / gcnt;
      e.peak_mb = current_peak_mb();
      std::string line = fmt("step %4d/%d  loss %.4f  lr %.2e  %.0f ms/step  %.0f tok/s", e.step, e.steps, e.loss, e.lr, e.ms_per_step, e.tokens_per_s);
      if (gcnt) line += fmt("  gnorm %.2f (clipped %d/%d)", e.grad_norm, clipped, gcnt);
      if (e.peak_mb > 0) line += fmt("  mem %.0f MB", e.peak_mb);
      em.log(line);
      em.progress(e);
      acc_loss = 0; acc_gnorm = 0; cnt = 0; gcnt = 0; clipped = 0; acc_tokens = 0;
      tlog = std::chrono::steady_clock::now();
    }
  }
  res.seconds = elapsed_s(t0);
  res.ms_per_step = res.steps_done ? 1000 * res.seconds / res.steps_done : 0;
  if (res.cancelled) { em.log("cancelled: nothing saved"); em.stage("done"); return res; }

  em.stage("evaluate");
  {
    const EvalOut a = evaluate(static_cast<size_t>(std::max(0, sp.keep_predictions)));
    res.loss_after = a.loss;
    res.metric_after = a.metric;
    res.token_accuracy_after = a.token_acc;
    res.mean_positive_cosine_after = a.pos_cos;
    res.mean_negative_cosine_after = a.neg_cos;
    res.predictions = a.preds;
    em.log(fmt("%s after training: loss %.4f (before %.4f)  %s %.4f (before %.4f)%s  %.1f s, %.0f ms/step", res.held_out ? "held-out" : "training-set", a.loss, res.loss_before, res.metric_name.c_str(), a.metric, res.metric_before,
               sp.task == EncoderTask::Embed ? fmt("  cosine of positives %.4f (before %.4f), of other pairs %.4f (before %.4f)", a.pos_cos, res.mean_positive_cosine_before, a.neg_cos, res.mean_negative_cosine_before).c_str() : sp.task == EncoderTask::Ner ? fmt("  token accuracy %.4f (before %.4f)", a.token_acc, res.token_accuracy_before).c_str() : "",
               res.seconds, res.ms_per_step));
  }
  res.peak_mb = current_peak_mb();

  em.stage("save");
  res.changed_tensors = nn::save_encoder_delta(sp.out_dir, sp.model_dir, ck, m, [&](int id) { return ex.get_param(id); }, init.get());
  write_info(sp.out_dir, sp, m, seq, sp.batch, labels, tok, res.changed_tensors, hard, res);
  em.log(fmt("saved to %s/: %zu changed encoder tensors%s%s (the word table and every unchanged tensor stay in the base model)", sp.out_dir.c_str(), res.changed_tensors.size(),
             m.lora_params.empty() ? "" : " + LoRA adapter (PEFT)", m.head_w >= 0 ? " + head" : ""));
  Event done;
  done.kind = Event::Kind::Result;
  done.loss = res.loss_after;
  done.text = sp.out_dir;
  done.peak_mb = res.peak_mb;
  em.progress(done);
  em.stage("done");
  return res;
}

// =================================================================================================================================
//  prediction
// =================================================================================================================================
std::vector<EncoderPrediction> predict_encoder_on(const ExecFactory& factory, const EncoderPredictSpec& sp) {
  if (sp.model_dir.empty() || sp.result_dir.empty()) throw std::runtime_error("model directory and result directory are required");
  const EncoderResultInfo info = read_encoder_result_info(sp.result_dir);
  const nn::BertConfig base = nn::read_bert_config(sp.model_dir);
  const nn::BertCheckpoint ck(sp.model_dir);
  const TextTokenizer tok = TextTokenizer::from_dir(sp.model_dir);
  if (tok.vocab_size() > ck.word_rows()) throw std::runtime_error("the tokenizer has more ids than the word table has rows");
  const nn::BertDelta delta(sp.result_dir);
  if (delta.lora_rank() != info.lora_rank) throw std::runtime_error(fmt("%s: encoder_train.json says LoRA rank %d, the adapter has rank %d", sp.result_dir.c_str(), info.lora_rank, delta.lora_rank()));
  const int seq = std::min(info.seq, base.max_pos - base.pos_offset);
  if (seq < 4) throw std::runtime_error("the model's position table leaves fewer than 4 positions");
  const int batch = sp.batch > 0 ? sp.batch : info.batch;
  if (batch > 4096) throw std::runtime_error("batch is unreasonably large");
  std::vector<EncoderPrediction> out;
  if (sp.texts.empty()) return out;

  nn::BertTrainSpec bs;
  bs.task = info.task == EncoderTask::Cls ? nn::BertTask::Cls : info.task == EncoderTask::Ner ? nn::BertTask::Token : nn::BertTask::Features;
  bs.subset = info.subset;
  bs.last_layers = info.last_layers;
  bs.lora_rank = info.lora_rank;
  bs.lora_first_layer = info.lora_first_layer;
  bs.lora_alpha = info.lora_alpha;
  bs.pool = info.pool;
  bs.num_classes = static_cast<int>(info.labels.size());
  bs.with_backward = false;
  nn::BertConfig cfg = base;
  cfg.batch = batch;
  cfg.seq = seq;
  const nn::BertTrainModel m = build_train_model(cfg, bs);
  const int root = info.task == EncoderTask::Embed ? m.pooled : m.logits;
  std::unique_ptr<EncoderExec> ex;
  {
    Graph g = m.g;
    ex = factory(std::move(g), root, {m.pooled}, false);
  }
  const auto set = [&](int id, const Tensor& t) { ex->set_param(id, t); };
  nn::load_base_params(ck, m, &delta, set);
  if (!m.lora_params.empty()) for (const auto& [name, t] : delta.adapters(m)) ex->set_param(m.params.at(name), t);
  if (m.head_w >= 0) {
    const auto head = nn::load_head(sp.result_dir);
    if (head.empty()) throw std::runtime_error(sp.result_dir + " has no head.safetensors");
    ex->set_param(m.head_w, head.at("classifier.weight"));
    ex->set_param(m.head_b, head.at("classifier.bias"));
  }

  // encode everything first (a bad input fails before any compute), then run in batches
  std::vector<std::vector<int>> ids(sp.texts.size());
  std::vector<EncodedNer> ner(info.task == EncoderTask::Ner ? sp.texts.size() : 0);
  std::vector<std::vector<std::string>> words(ner.size());
  for (size_t i = 0; i < sp.texts.size(); ++i) {
    if (info.task == EncoderTask::Ner) {
      words[i] = split_words(sp.texts[i]);
      ner[i] = encode_ner(tok, words[i], nullptr, seq);
      ids[i] = ner[i].ids;
    } else {
      ids[i] = tok.encode_for_model(sp.texts[i], seq);
    }
  }
  std::vector<int> all;
  for (const auto& v : ids) all.insert(all.end(), v.begin(), v.end());
  const nn::WordRows wr(ck, all, cfg.hidden);
  const size_t B = static_cast<size_t>(batch), H = static_cast<size_t>(cfg.hidden), C = info.labels.size();
  Tensor word, lens, pool;
  for (size_t at = 0; at < ids.size(); at += B) {
    const size_t n = std::min(B, ids.size() - at);
    std::vector<const std::vector<int>*> seqs(B, &kEmptySeq);
    for (size_t k = 0; k < n; ++k) seqs[k] = &ids[at + k];
    wr.fill(seqs, seq, word);
    nn::fill_lens_pool(seqs, seq, info.pool, lens, pool);
    ex->set_input(m.word, word);
    ex->set_input(m.lens, lens);
    ex->set_input(m.pool, pool);
    ex->run();
    if (info.task == EncoderTask::Embed) {
      const Tensor pooled = ex->read(m.pooled);
      for (size_t k = 0; k < n; ++k) out.push_back(embed_prediction(sp.texts[at + k], pooled.data() + k * H, H));
    } else {
      const Tensor lg = ex->read(m.logits);
      for (size_t k = 0; k < n; ++k) {
        if (info.task == EncoderTask::Cls) out.push_back(cls_prediction(sp.texts[at + k], lg.data() + k * C, info.labels));
        else out.push_back(ner_prediction(words[at + k], ner[at + k], lg.data(), k * static_cast<size_t>(seq), C, info.labels));
      }
    }
  }
  return out;
}

}  // namespace aic::engine
