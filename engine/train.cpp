#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <thread>

#include "engine/engine.h"
#include "engine/json_out.h"
#include "io/safetensors.h"
#include "nn/lora_io.h"
#include "runtime/thermal.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void waiting(const char* why) const { Event e; e.kind = Event::Kind::Waiting; e.text = why; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

// Blocks while the run must not proceed (paused, no charger, phone too hot, battery low). Returns false if cancelled.
class Gate {
 public:
  Gate(const TrainSpec& sp, Control& ctl, const Emit& em) : sp_(sp), ctl_(ctl), em_(em) {
    for (const auto& s : discover_thermal_sensors()) if (s.cls == ThermalClass::Skin) skin_.push_back(s);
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
  const TrainSpec& sp_;
  Control& ctl_;
  const Emit& em_;
  std::vector<ThermalSensor> skin_;
  bool hot_ = false;
};


// ---- head-only training -----------------------------------------------------------------------
// The base model is frozen and there is no adapter, so every example's pooled features are constant: compute them
// once (one forward pass per example), then fit the small head on the host. Hundreds of fitting iterations cost
// milliseconds instead of a full forward+backward pass of the whole model each.
struct HeadFit {
  Tensor w;                    // [classes, hidden], per-dimension scaling folded in: logits = pooled @ w^T
  double train_loss = 0, val_loss = 0, val_acc = 0;
};

double head_eval(const std::vector<float>& x, const std::vector<int>& y, const std::vector<size_t>& rows, const std::vector<float>& w, int C, int H, double* acc) {
  double loss = 0; size_t ok = 0;
  std::vector<double> lg(static_cast<size_t>(C));
  for (size_t r : rows) {
    double mx = -1e300;
    for (int c = 0; c < C; ++c) { double s = 0; for (int d = 0; d < H; ++d) s += static_cast<double>(x[r * static_cast<size_t>(H) + static_cast<size_t>(d)]) * w[static_cast<size_t>(c * H + d)]; lg[static_cast<size_t>(c)] = s; mx = std::max(mx, s); }
    double z = 0; for (int c = 0; c < C; ++c) z += std::exp(lg[static_cast<size_t>(c)] - mx);
    loss += std::log(z) + mx - lg[static_cast<size_t>(y[r])];
    size_t best = 0; for (int c = 1; c < C; ++c) if (lg[static_cast<size_t>(c)] > lg[best]) best = static_cast<size_t>(c);
    ok += best == static_cast<size_t>(y[r]);
  }
  if (acc) *acc = rows.empty() ? kNaN : static_cast<double>(ok) / static_cast<double>(rows.size());
  return rows.empty() ? kNaN : loss / static_cast<double>(rows.size());
}

// Softmax regression, full-batch Adam, features divided per dimension by their RMS over the training rows (LLM hidden
// states have a few huge dimensions that would otherwise dominate).
HeadFit fit_head(const std::vector<float>& feats, const std::vector<int>& y, const std::vector<size_t>& tr, const std::vector<size_t>& va, int C, int H,
                 int steps, double lr, double l2, int log_every, const Emit& em, const std::function<bool()>& proceed) {
  std::vector<double> scale(static_cast<size_t>(H), 0.0);
  for (size_t r : tr) for (int d = 0; d < H; ++d) { const double v = feats[r * static_cast<size_t>(H) + static_cast<size_t>(d)]; scale[static_cast<size_t>(d)] += v * v; }
  for (auto& s : scale) s = std::sqrt(s / static_cast<double>(std::max<size_t>(tr.size(), 1))) + 1e-6;
  std::vector<float> x(feats.size());
  for (size_t r = 0; r < y.size(); ++r) for (int d = 0; d < H; ++d) x[r * static_cast<size_t>(H) + static_cast<size_t>(d)] = static_cast<float>(feats[r * static_cast<size_t>(H) + static_cast<size_t>(d)] / scale[static_cast<size_t>(d)]);
  const size_t P = static_cast<size_t>(C) * static_cast<size_t>(H);
  std::vector<float> w(P, 0.0f);
  std::vector<double> m(P, 0.0), v(P, 0.0), g(P), p(static_cast<size_t>(C));
  const double b1 = 0.9, b2 = 0.999;
  HeadFit fit;
  double run = 0; int cnt = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int step = 1; step <= steps; ++step) {
    if (step % 10 == 1 && !proceed()) { fit.w = Tensor({C, H}, 0.0f); return fit; }
    std::fill(g.begin(), g.end(), 0.0);
    double loss = 0;
    for (size_t r : tr) {
      const float* xr = &x[r * static_cast<size_t>(H)];
      double mx = -1e300;
      for (int c = 0; c < C; ++c) { double s = 0; for (int d = 0; d < H; ++d) s += static_cast<double>(xr[d]) * w[static_cast<size_t>(c * H + d)]; p[static_cast<size_t>(c)] = s; mx = std::max(mx, s); }
      double z = 0; for (int c = 0; c < C; ++c) z += std::exp(p[static_cast<size_t>(c)] - mx);
      loss += std::log(z) + mx - p[static_cast<size_t>(y[r])];
      for (int c = 0; c < C; ++c) {
        const double dl = std::exp(p[static_cast<size_t>(c)] - mx) / z - (c == y[r] ? 1.0 : 0.0);
        for (int d = 0; d < H; ++d) g[static_cast<size_t>(c * H + d)] += dl * xr[d];
      }
    }
    const double inv = 1.0 / static_cast<double>(std::max<size_t>(tr.size(), 1));
    loss *= inv;
    const double c1 = 1.0 - std::pow(b1, step), c2 = 1.0 - std::pow(b2, step);
    for (size_t i = 0; i < P; ++i) {
      const double gi = g[i] * inv + l2 * w[i];
      m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi;
      w[i] -= static_cast<float>(lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + 1e-8));
    }
    run += loss; ++cnt;
    if (step % log_every == 0 || step == steps) {
      double acc = 0;
      const double vl = head_eval(x, y, va.empty() ? tr : va, w, C, H, &acc);
      Event e; e.kind = Event::Kind::Progress; e.step = step; e.steps = steps; e.loss = run / cnt; e.lr = lr;
      e.ms_per_step = 1000 * seconds_since(t0) / step;
      em.log(fmt("head step %4d/%d  train loss %.4f  %s loss %.4f  accuracy %.1f%%", step, steps, run / cnt, va.empty() ? "training-set" : "held-out", vl, 100 * acc));
      em.progress(e);
      run = 0; cnt = 0;
    }
  }
  fit.train_loss = head_eval(x, y, tr, w, C, H, nullptr);
  fit.val_loss = head_eval(x, y, va.empty() ? tr : va, w, C, H, &fit.val_acc);
  fit.w = Tensor({C, H});
  for (int c = 0; c < C; ++c) for (int d = 0; d < H; ++d) fit.w[static_cast<size_t>(c * H + d)] = static_cast<float>(w[static_cast<size_t>(c * H + d)] / scale[static_cast<size_t>(d)]);  // fold the scaling in
  return fit;
}

void write_classifier(const TrainSpec& sp, const nn::LlamaConfig& cfg, const ClsData& cd, bool mean_pool, const Tensor& head) {
  fs::create_directories(sp.out_dir);
  io::write_safetensors(sp.out_dir + "/classifier.safetensors", {{"score.weight", head}});
  std::ofstream cj(sp.out_dir + "/classifier.json");
  cj << "{\n  \"head_only\": " << (sp.freeze_base ? "true" : "false") << ",\n  \"seq\": " << cfg.seq << ",\n  \"pool\": \"" << (mean_pool ? "mean" : "last")
     << "\",\n  \"labels\": " << JsonOut::array_of_strings(cd.names) << "\n}\n";
}

}  // namespace

TrainResult train(Session& session, const TrainSpec& sp, const EventSink& sink, Control& ctl) {
  const Emit em{sink};
  TrainResult res;
  res.out_dir = sp.out_dir;
  if (sp.model_dir.empty()) throw std::runtime_error("model directory is required");
  const bool cls = !sp.data_file.empty(), sft = !sp.sft_file.empty();
  if (cls + sft + !sp.text_file.empty() != 1) throw std::runtime_error("give exactly one of: a text file, a labelled data file, an instruction (SFT) file");
  if (sp.freeze_base && !cls) throw std::runtime_error("freeze_base (head-only training) works for classification only");
  const bool listed = cls || sft;  // example-list data (shuffled, held-out split) instead of a token stream
  res.classification = cls; res.sft = sft; res.head_only = sp.freeze_base;
  // Fail fast on settings that would otherwise train the wrong thing or crash late.
  if (sp.steps < 1 || sp.batch < 1 || sp.seq < 2 || sp.accum < 1 || sp.eval_batches < 0) throw std::runtime_error("steps, batch, accum must be >= 1 and seq >= 2");
  if (!sp.freeze_base && sp.rank < 1) throw std::runtime_error("rank must be >= 1 (a rank of 0 would train every weight of the base model)");
  if (!std::isfinite(sp.lr) || sp.lr <= 0 || !std::isfinite(sp.clip) || sp.clip < 0) throw std::runtime_error("lr must be positive and clip >= 0");
  if (!std::isfinite(sp.pause_above_c) || sp.min_battery_pct < 0 || sp.min_battery_pct > 100) throw std::runtime_error("invalid pause_above_c / min_battery_pct");
  // The output folder must be usable now, not after an hour of training.
  const bool out_existed = fs::exists(sp.out_dir);
  {
    std::error_code ec;
    fs::create_directories(sp.out_dir, ec);
    const std::string probe = sp.out_dir + "/.write_test";
    std::ofstream t(probe);
    if (ec || !t) throw std::runtime_error("cannot write to the output folder " + sp.out_dir);
    t.close();
    fs::remove(probe, ec);
  }
  auto drop_empty_out = [&] { if (!out_existed) { std::error_code ec; fs::remove(sp.out_dir, ec); } };  // only if empty; no-op otherwise

  em.stage("prepare");
  nn::LlamaConfig cfg = read_config(sp.model_dir);
  cfg.batch = sp.batch;
  cfg.seq = sp.seq;
  cfg.lora_rank = sp.rank;
  cfg.lora_alpha = static_cast<float>(sp.alpha > 0 ? sp.alpha : 2.0 * cfg.lora_rank);
  if (sp.freeze_base) { cfg.lora_rank = 0; cfg.head_only = true; }
  else if (!sp.adapter_dir.empty()) read_adapter_config(sp.adapter_dir, cfg);
  mix_seed(sp.seed);
  io::Tokenizer tok = io::Tokenizer::from_dir(sp.model_dir);
  const bool mean_pool = sp.mean_pool;
  ClsData cd; SftData sd; std::vector<size_t> order; size_t cls_hold = 0, cls_train = 0;
  std::vector<int> toks; size_t hold = 0, train_hi = 0, need = 0;
  if (sft) {
    sd = load_sft_data(tok, sp.sft_file, cfg.seq);
    if (sd.dropped) em.log(fmt("skipped %zu examples whose prompt does not fit in seq %d", sd.dropped, cfg.seq));
    for (const auto& ex : sd.ids) for (int t : ex) if (t >= cfg.vocab) throw std::runtime_error("tokenizer produced an id outside the model vocabulary");
    if (sd.ids.size() < 4) throw std::runtime_error("the instruction file needs at least 4 usable examples (lines: prompt<TAB>response)");
    order.resize(sd.ids.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[next_rand() % (i + 1)]);
    cls_hold = order.size() >= 20 ? order.size() / 10 : 0;
    cls_train = order.size() - cls_hold;
    em.log(fmt("instruction examples: %zu (train %zu, held-out %zu)  batch %d x seq %d  LoRA r=%d alpha=%g  loss on responses only", order.size(), cls_train, cls_hold, cfg.batch, cfg.seq, cfg.lora_rank, cfg.lora_alpha));
  } else if (cls) {
    cd = load_cls_data(tok, sp.data_file, cfg.seq);
    for (const auto& ex : cd.x) for (int t : ex) if (t >= cfg.vocab) throw std::runtime_error("tokenizer produced an id outside the model vocabulary");
    if (cd.names.size() < 2) throw std::runtime_error("the data needs at least two different labels (lines: label<TAB>text)");
    if (cd.x.size() < 8) throw std::runtime_error("the data needs at least 8 examples");
    cfg.num_classes = static_cast<int>(cd.names.size());
    res.labels = cd.names;
    order.resize(cd.x.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[next_rand() % (i + 1)]);
    cls_hold = order.size() >= 20 ? order.size() / 10 : 0;
    cls_train = order.size() - cls_hold;
    std::string names;
    for (const auto& n : cd.names) names += " " + n;
    em.log(fmt("examples: %zu (train %zu, held-out %zu), %d classes:%s", order.size(), cls_train, cls_hold, cfg.num_classes, names.c_str()));
    if (sp.freeze_base) em.log(fmt("batch %d x seq %d  head-only: the base model stays frozen, only the classification head trains  pooling: %s", cfg.batch, cfg.seq, mean_pool ? "mean" : "last token"));
    else em.log(fmt("batch %d x seq %d  LoRA r=%d alpha=%g  pooling: %s", cfg.batch, cfg.seq, cfg.lora_rank, cfg.lora_alpha, mean_pool ? "mean" : "last token"));
  } else {
    toks = tokenize_file(tok, sp.text_file);
    need = static_cast<size_t>(cfg.seq) + 2;
    if (toks.size() < need) throw std::runtime_error("text is too short: " + std::to_string(toks.size()) + " tokens, need at least " + std::to_string(need));
    for (int t : toks) if (t >= cfg.vocab) throw std::runtime_error("tokenizer produced an id outside the model vocabulary");
    hold = toks.size() / 10 > need ? toks.size() / 10 : 0;  // last 10% held out when there is enough text
    train_hi = toks.size() - hold;
    em.log(fmt("tokens: %zu (train %zu, held-out %zu)  batch %d x seq %d  LoRA r=%d alpha=%g", toks.size(), train_hi, hold, cfg.batch, cfg.seq, cfg.lora_rank, cfg.lora_alpha));
  }
  res.held_out = listed ? cls_hold > 0 : hold > 0;

  em.stage("load");
  if (sp.plugged_only || sp.min_battery_pct > 0) {
    const PowerState ps = read_power_state();
    if (!ps.known) em.log("warning: the battery / charger state is not readable here, so the charger and battery limits cannot be enforced");
  }
  if (sp.pause_above_c > 0) {
    bool any = false;
    for (const auto& s : discover_thermal_sensors()) any = any || s.cls == ThermalClass::Skin;
    if (!any) em.log("warning: no surface temperature sensor is readable here, so the heat limit cannot be enforced");
  }
  auto t0 = std::chrono::steady_clock::now();
  Runner r = make_runner(session, sp.model_dir, cfg, !sp.freeze_base);
  if (!sp.freeze_base) { if (!sp.adapter_dir.empty()) apply_adapter(r, sp.adapter_dir); else init_lora(r); }
  if (cls) {  // the classification head starts small and random (or comes from a previous run)
    const std::string hp = sp.adapter_dir + "/classifier.safetensors";
    if (!sp.adapter_dir.empty() && fs::exists(hp)) r.gpu->set_param(r.model.score, io::SafetensorsFile(hp).load("score.weight"));
    else r.gpu->set_param(r.model.score, Tensor::randn(r.model.g.node(r.model.score).shape, 12345 + rng_state() % 1000, 0.02f));
  }
  em.log(fmt("model loaded in %.1fs (%zu trainable LoRA tensors)", seconds_since(t0), r.model.lora_params.size()));

  const int steps = sp.steps;
  const float base_lr = static_cast<float>(sp.lr);
  const int warm = std::max(1, steps / 10);
  const int log_every = sp.log_every > 0 ? sp.log_every : std::max(1, steps / 20);
  if (!sp.freeze_base) r.gpu->use_adamw({base_lr, 0.9f, 0.999f, 1e-8f, 0.0f});
  const size_t eval_lo = hold ? train_hi : 0, eval_hi = toks.size();
  const int eos = tok.eos_id();

  ThermalConfig tc;
  tc.enabled = sp.thermal != "off";
  tc.observe_only = sp.thermal == "log";
  if (!std::isnan(sp.temp_soft)) tc.soft_gpu = sp.temp_soft;
  if (!std::isnan(sp.temp_hard)) tc.hard_gpu = sp.temp_hard;
  if (!std::isnan(sp.cpu_soft)) tc.soft_cpu = sp.cpu_soft;
  if (!std::isnan(sp.cpu_hard)) tc.hard_cpu = sp.cpu_hard;
  if (!std::isnan(sp.min_duty)) tc.min_duty = sp.min_duty;
  ThermalGovernor gov = ThermalGovernor::for_system(tc);
  if (!tc.enabled) em.log("thermal governor: off");
  else if (tc.observe_only) em.log(fmt("thermal governor: log only (%d sensors), no pacing", gov.sensor_count()));
  else if (gov.sensor_count() > 0) em.log(fmt("thermal governor: on, %d sensors readable (GPU %.0f..%.0fC, CPU %.0f..%.0fC, min duty %.0f%%)", gov.sensor_count(), tc.soft_gpu, tc.hard_gpu, tc.soft_cpu, tc.hard_cpu, 100 * tc.min_duty));
  else em.log("thermal governor: on, no readable sensors -> pacing from step-time feedback only");

  if (sp.freeze_base) {
    // ---- head-only path: features once, fit on the host ----
    const int B = cfg.batch, S = cfg.seq, H = cfg.hidden, C = cfg.num_classes;
    const size_t N = order.size();
    Gate gate(sp, ctl, em);
    std::vector<float> feats(N * static_cast<size_t>(H));
    std::vector<int> ys(N);
    for (size_t k = 0; k < N; ++k) ys[k] = cd.y[order[k]];
    Tensor ids({B * S}), labels({B}), pool;
    const size_t batches = (N + static_cast<size_t>(B) - 1) / static_cast<size_t>(B);
    em.stage("features");
    t0 = std::chrono::steady_clock::now();
    auto tl = t0;
    const size_t every = std::max<size_t>(1, batches / 10);
    for (size_t bi = 0; bi < batches; ++bi) {
      if (!gate.pass()) { res.cancelled = true; break; }
      const auto st = std::chrono::steady_clock::now();
      fill_cls_batch(cd, order, bi * static_cast<size_t>(B), B, S, mean_pool, eos, ids, labels, pool);
      r.gpu->set_input(r.model.ids, ids); r.gpu->set_input(r.model.labels, labels); r.gpu->set_input(r.model.pool, pool);
      r.gpu->run();
      const Tensor pf = r.gpu->read(r.model.pooled);
      const size_t take = std::min<size_t>(static_cast<size_t>(B), N - bi * static_cast<size_t>(B));
      for (size_t b = 0; b < take; ++b) for (int d = 0; d < H; ++d) feats[(bi * static_cast<size_t>(B) + b) * static_cast<size_t>(H) + static_cast<size_t>(d)] = pf[b * static_cast<size_t>(H) + static_cast<size_t>(d)];
      if (tc.enabled) {
        const double sleep_ms = gov.after_step(1000 * seconds_since(st), seconds_since(t0));
        if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
      }
      if ((bi + 1) % every == 0 || bi + 1 == batches) {
        Event e; e.kind = Event::Kind::Progress; e.step = static_cast<int>(bi + 1); e.steps = static_cast<int>(batches);
        e.ms_per_step = 1000 * seconds_since(tl) / static_cast<double>(every); e.peak_mb = peak_rss_mb();
        if (tc.enabled) { e.gpu_c = gov.hottest(ThermalClass::Gpu); e.cpu_c = gov.hottest(ThermalClass::Cpu); e.skin_c = gov.hottest(ThermalClass::Skin); }
        em.log(fmt("features: %zu/%zu examples  %.0f ms/batch of %d%s", std::min(N, (bi + 1) * static_cast<size_t>(B)), N, e.ms_per_step, B, e.peak_mb > 0 ? fmt("  mem %.0f MB", e.peak_mb).c_str() : ""));
        em.progress(e);
        tl = std::chrono::steady_clock::now();
      }
    }
    if (res.cancelled) { drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
    std::vector<size_t> tr, va;
    for (size_t k = 0; k < N; ++k) (k < cls_train ? tr : va).push_back(k);
    res.loss_before = std::log(static_cast<double>(C)); res.accuracy_before = 1.0 / C;  // an untrained head is chance
    em.stage("fit");
    em.log(fmt("fitting the head on %zu cached feature vectors (%d x %d): %d steps, lr %g, l2 %g", tr.size(), C, H, sp.steps, sp.head_lr, sp.head_l2));
    const HeadFit fit = fit_head(feats, ys, tr, va, C, H, sp.steps, sp.head_lr, sp.head_l2, sp.log_every > 0 ? sp.log_every : std::max(1, sp.steps / 10), em,
                                 [&] { return gate.pass(); });
    if (ctl.cancelled()) { res.cancelled = true; drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
    res.steps_done = sp.steps; res.seconds = seconds_since(t0);
    res.loss_after = fit.val_loss; res.accuracy_after = fit.val_acc;
    em.log(fmt("%s loss after training: %.4f  accuracy %.1f%%  (chance %.4f)  total %.1fs", cls_hold ? "held-out" : "training-set", fit.val_loss, 100 * fit.val_acc, res.loss_before, res.seconds));
    em.stage("save");
    write_classifier(sp, cfg, cd, mean_pool, fit.w);
    em.log(fmt("classification head saved to %s/ (no adapter: the base model is untouched)", sp.out_dir.c_str()));
    Event done; done.kind = Event::Kind::Result; done.loss = res.loss_after; done.text = sp.out_dir;
    em.progress(done);
    em.stage("done");
    return res;
  }

  em.stage("baseline");
  if (sft) {
    res.loss_before = sft_eval(r, sd, order, cls_hold ? cls_train : 0, order.size(), eos);
    em.log(fmt("%s loss before training: %.4f", cls_hold ? "held-out" : "training-set", res.loss_before));
  } else if (cls) {
    const auto e = cls_eval(r, cd, order, cls_hold ? cls_train : 0, order.size(), mean_pool, eos);
    res.loss_before = e.first; res.accuracy_before = e.second;
    em.log(fmt("%s loss before training: %.4f  accuracy %.1f%%", cls_hold ? "held-out" : "training-set", e.first, 100 * e.second));
  } else {
    res.loss_before = eval_loss(r, toks, eval_lo, eval_hi, sp.eval_batches);
    em.log(fmt("%s loss before training: %.4f", hold ? "held-out" : "text", res.loss_before));
  }

  const int B = cfg.batch, S = cfg.seq;
  const int accum = std::max(1, sp.accum);  // micro-batches per optimizer step
  const double clip = sp.clip;
  if (accum > 1 || clip > 0) em.log(fmt("effective batch %d x %d = %d sequences per step%s", B, accum, B * accum, clip > 0 ? ", gradient clipping on" : ""));
  Tensor ids({B * S}), labels({cls ? B : B * S}), pool;
  size_t sft_pos = 0;
  size_t cursor = 0, cls_pos = 0;
  std::vector<size_t> train_idx(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(cls_train));
  double acc = 0, acc_compute = 0, acc_duty = 0, acc_gnorm = 0; int cnt = 0, gcnt = 0, clipped = 0;
  double cpu_mark = cpu_seconds();
  Gate gate(sp, ctl, em);
  em.stage("train");
  t0 = std::chrono::steady_clock::now();
  auto tlog = t0;
  for (int step = 0; step < steps; ++step) {
    if (!gate.pass()) { res.cancelled = true; break; }
    const float f = step < warm ? static_cast<float>(step + 1) / static_cast<float>(warm)
                                : 0.1f + 0.45f * (1.0f + std::cos(3.14159265f * static_cast<float>(step - warm) / static_cast<float>(std::max(1, steps - warm))));
    r.gpu->set_lr(base_lr * f);
    const auto step_t0 = std::chrono::steady_clock::now();
    float loss = 0;
    auto feed = [&] {
      if (sft) fill_sft_batch(sd, train_idx, sft_pos, B, S, eos, ids, labels), sft_pos += static_cast<size_t>(B);
      else if (cls) { fill_cls_batch(cd, train_idx, cls_pos, B, S, mean_pool, eos, ids, labels, pool); cls_pos += static_cast<size_t>(B); r.gpu->set_input(r.model.pool, pool); }
      else fill_batch(toks, 0, train_hi, B, S, true, cursor, ids, labels);
      r.gpu->set_input(r.model.ids, ids);
      r.gpu->set_input(r.model.labels, labels);
    };
    if (accum == 1 && clip <= 0) {
      feed();
      loss = r.gpu->train_step();
    } else {  // accumulate `accum` micro-batches into one optimizer step, optionally clipping the global gradient norm
      for (int mb = 0; mb < accum; ++mb) {
        feed();
        r.gpu->run();
        r.gpu->accumulate_grads(1.0f / static_cast<float>(accum));
        loss += r.gpu->loss() / static_cast<float>(accum);
      }
      float scale = 1.0f;
      if (clip > 0) {
        const double gn = r.gpu->grad_norm();
        if (!std::isfinite(gn)) throw std::runtime_error("gradient norm became non-finite at step " + std::to_string(step) + ": lower the learning rate");
        acc_gnorm += gn; ++gcnt;
        if (gn > clip) { scale = static_cast<float>(clip / gn); ++clipped; }
      }
      r.gpu->apply_update(scale);
    }
    const double step_ms = 1000 * seconds_since(step_t0);
    if (tc.enabled) {
      const double sleep_ms = gov.after_step(step_ms, seconds_since(t0));
      if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
      acc_duty += gov.duty();
    }
    acc_compute += step_ms;
    if (!std::isfinite(loss)) throw std::runtime_error("loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    acc += loss; ++cnt;
    res.steps_done = step + 1;
    if ((step + 1) % log_every == 0 || step + 1 == steps) {
      const double dt = seconds_since(tlog);
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1; e.steps = steps;
      e.loss = acc / cnt; e.lr = base_lr * f; e.ms_per_step = 1000 * dt / cnt; e.compute_ms = acc_compute / cnt;
      e.tokens_per_s = cnt * B * S * accum / dt;
      if (gcnt) e.grad_norm = acc_gnorm / gcnt;
      if (tc.enabled) {
        e.duty = acc_duty / cnt;
        e.gpu_c = gov.hottest(ThermalClass::Gpu); e.cpu_c = gov.hottest(ThermalClass::Cpu); e.skin_c = gov.hottest(ThermalClass::Skin);
      }
      const PowerState ps = read_power_state();
      if (ps.known) { e.battery_pct = ps.capacity; e.battery_status = ps.status; e.battery_ma = ps.current_ma; }
      const double cpu_now = cpu_seconds();
      e.host_cpu = (cpu_now - cpu_mark) / dt;
      cpu_mark = cpu_now;
      std::string line = fmt("step %4d/%d  loss %.4f  lr %.2e  %.0f ms/step (compute %.0f)  %.0f tok/s", e.step, e.steps, e.loss, e.lr, e.ms_per_step, e.compute_ms, e.tokens_per_s);
      if (gcnt) line += fmt("  gnorm %.2f (clipped %d/%d)", e.grad_norm, clipped, gcnt);
      if (tc.enabled) {
        line += fmt("  duty %.0f%%", 100 * e.duty);
        const double t[3] = {e.gpu_c, e.cpu_c, e.skin_c};
        const char* nm[3] = {"gpu", "cpu", "skin"};
        for (int k = 0; k < 3; ++k) if (!std::isnan(t[k])) line += fmt(" %s %.0fC", nm[k], t[k]);
      }
      if (ps.known) {
        line += fmt("  batt %d%% %s", ps.capacity, ps.status.c_str());
        if (!std::isnan(ps.current_ma)) line += fmt(" %+.0fmA", ps.current_ma);
      }
      e.peak_mb = peak_rss_mb();
      line += fmt("  host cpu %.0f%%", 100 * e.host_cpu);
      if (e.peak_mb > 0) line += fmt("  mem %.0f MB", e.peak_mb);
      em.log(line);
      em.progress(e);
      acc = 0; acc_compute = 0; acc_duty = 0; acc_gnorm = 0; cnt = 0; gcnt = 0; clipped = 0; tlog = std::chrono::steady_clock::now();
    }
  }
  res.seconds = seconds_since(t0);
  if (res.cancelled) { drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }

  em.stage("evaluate");
  if (sft) {
    res.loss_after = sft_eval(r, sd, order, cls_hold ? cls_train : 0, order.size(), eos);
    em.log(fmt("%s loss after training: %.4f  (before %.4f)  total %.1fs", cls_hold ? "held-out" : "training-set", res.loss_after, res.loss_before, res.seconds));
  } else if (cls) {
    const auto e = cls_eval(r, cd, order, cls_hold ? cls_train : 0, order.size(), mean_pool, eos);
    res.loss_after = e.first; res.accuracy_after = e.second;
    em.log(fmt("%s loss after training: %.4f  accuracy %.1f%%  (loss before %.4f)  total %.1fs", cls_hold ? "held-out" : "training-set", e.first, 100 * e.second, res.loss_before, res.seconds));
  } else {
    res.loss_after = eval_loss(r, toks, eval_lo, eval_hi, sp.eval_batches);
    em.log(fmt("%s loss after training: %.4f  (before %.4f)  total %.1fs", hold ? "held-out" : "text", res.loss_after, res.loss_before, res.seconds));
  }

  em.stage("save");
  std::map<std::string, Tensor> vals;
  for (int id : r.model.lora_params) vals[r.model.g.node(id).name] = r.gpu->get_param(id);
  if (sp.freeze_base) fs::create_directories(sp.out_dir);
  else nn::save_lora(sp.out_dir, cfg, sp.model_dir, vals);
  if (cls) write_classifier(sp, cfg, cd, mean_pool, r.gpu->get_param(r.model.score));  // the head and what the class ids mean, next to the PEFT adapter
  em.log(sp.freeze_base ? fmt("classification head saved to %s/ (no adapter: the base model is untouched)", sp.out_dir.c_str())
                        : fmt("adapter saved to %s/ (PEFT format)", sp.out_dir.c_str()));
  Event done;
  done.kind = Event::Kind::Result;
  done.loss = res.loss_after;
  done.text = sp.out_dir;
  em.progress(done);
  em.stage("done");
  return res;
}

}  // namespace aic::engine
