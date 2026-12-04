#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <thread>

#include "engine/engine.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "runtime/thermal.h"

namespace aic::engine {

namespace {

// Length of the longest prefix of `s` that does not end in the middle of a UTF-8 character.
size_t complete_utf8_prefix(const std::string& s) {
  size_t n = s.size(), back = 0;
  while (back < 3 && back < n && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0) == 0x80) ++back;
  if (back == n) return n;
  const unsigned char lead = static_cast<unsigned char>(s[n - 1 - back]);
  const size_t need = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
  return back < need ? n - 1 - back : n;
}

// Streams the continuation as text deltas; holds back bytes of an unfinished character.
class Streamer {
 public:
  Streamer(const io::Tokenizer& tok, const EventSink& sink) : tok_(tok), sink_(sink) {}
  void push(int id) {
    gen_.push_back(id);
    if (!sink_) return;
    const std::string all = tok_.decode(gen_);
    const size_t ok = complete_utf8_prefix(all);
    if (ok > sent_) {
      Event e; e.kind = Event::Kind::Token; e.text = all.substr(sent_, ok - sent_);
      sent_ = ok;
      sink_(e);
    }
  }
  void finish() {  // whatever is left, even an unfinished character (nothing more will complete it)
    if (!sink_) return;
    const std::string all = tok_.decode(gen_);
    if (all.size() > sent_) { Event e; e.kind = Event::Kind::Token; e.text = all.substr(sent_); sent_ = all.size(); sink_(e); }
  }
 private:
  const io::Tokenizer& tok_;
  const EventSink& sink_;
  std::vector<int> gen_;
  size_t sent_ = 0;
};

}  // namespace

GenResult generate(Session& session, const GenSpec& sp, const EventSink& sink, Control& ctl) {
  if (sp.max_new < 1) throw std::runtime_error("max_new must be >= 1");
  if (!std::isfinite(sp.temperature) || sp.temperature < 0) throw std::runtime_error("temperature must be >= 0");
  // Honours pause between tokens; returns false when cancelled.
  auto proceed = [&ctl] {
    while (ctl.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    return !ctl.cancelled();
  };
  nn::LlamaConfig cfg = read_config(sp.model_dir);
  cfg.batch = 1;
  if (!sp.adapter_dir.empty()) read_adapter_config(sp.adapter_dir, cfg);
  io::Tokenizer tok = io::Tokenizer::from_dir(sp.model_dir);
  std::vector<int> ids = tok.encode(sp.prompt);
  if (ids.empty()) ids.push_back(tok.eos_id());
  const int want_new = sp.max_new;
  const bool cached = sp.kv_cache;
  const int need = static_cast<int>(ids.size()) + want_new;
  const int ctx = sp.context > 0 ? sp.context : std::min(1024, std::max(32, (need + 15) / 16 * 16));
  if (static_cast<int>(ids.size()) >= ctx) throw std::runtime_error("prompt is longer than the context size");
  if (cached) cfg.decode_ctx = ctx;
  else { cfg.seq = ctx; cfg.last_row_logits = true; }
  Runner r = make_runner(session, sp.model_dir, cfg, false);
  if (!sp.adapter_dir.empty()) apply_adapter(r, sp.adapter_dir);
  mix_seed(sp.seed);
  const int max_new = std::min(want_new, ctx - static_cast<int>(ids.size()));
  const float temp = static_cast<float>(sp.temperature);
  GenResult res;
  res.prompt_tokens = static_cast<int>(ids.size());
  Streamer stream(tok, sink);
  auto t0 = std::chrono::steady_clock::now();
  int made = 0;
  if (cached) {
    size_t fed = 0;
    while (made < max_new) {
      if (!proceed()) { res.cancelled = true; break; }
      while (fed < ids.size()) {
        r.gpu->set_input(r.model.ids, Tensor({1}, static_cast<float>(ids[fed])));
        r.gpu->set_input(r.model.pos, Tensor({1}, static_cast<float>(fed)));
        r.gpu->run();
        ++fed;
      }
      if (made == 0) res.prefill_s = seconds_since(t0);
      const size_t best = sample_token(r.gpu->read_rows(r.model.logits, 0, 1), temp);
      ids.push_back(static_cast<int>(best));
      stream.push(static_cast<int>(best));
      ++made;
      if (static_cast<int>(best) == tok.eos_id()) break;
    }
  } else {
    r.gpu->set_input(r.model.labels, Tensor({1}, 0.0f));
    for (; made < max_new; ++made) {
      if (!proceed()) { res.cancelled = true; break; }
      Tensor in({cfg.seq}, 0.0f), pos({1});
      for (size_t i = 0; i < ids.size(); ++i) in[i] = static_cast<float>(ids[i]);
      pos[0] = static_cast<float>(ids.size() - 1);
      r.gpu->set_input(r.model.ids, in);
      r.gpu->set_input(r.model.pos, pos);
      r.gpu->run();
      const size_t best = sample_token(r.gpu->read_rows(r.model.logits, 0, 1), temp);
      ids.push_back(static_cast<int>(best));
      stream.push(static_cast<int>(best));
      if (static_cast<int>(best) == tok.eos_id()) { ++made; break; }
    }
  }
  stream.finish();
  res.text = tok.decode(ids);
  res.new_tokens = made;
  res.seconds = seconds_since(t0);
  if (cached) res.tokens_per_s = made > 1 ? (made - 1) / std::max(1e-9, res.seconds - res.prefill_s) : 0;
  else res.tokens_per_s = made / std::max(1e-9, res.seconds);
  return res;
}

std::vector<Classification> classify(Session& session, const std::string& model_dir, const std::string& ad, const std::vector<std::string>& texts) {
  if (ad.empty()) throw std::runtime_error("an adapter directory (a classification run's output) is required");
  const io::Json cj = io::parse_json(io::read_file(ad + "/classifier.json"));
  const io::Json* labels = cj.get("labels");
  const io::Json* pj = cj.get("pool");
  if (!labels || labels->a.empty()) throw std::runtime_error(ad + "/classifier.json has no labels");
  nn::LlamaConfig cfg = read_config(model_dir);
  cfg.batch = 1;
  cfg.seq = static_cast<int>(cj.num("seq", 128));
  cfg.num_classes = static_cast<int>(labels->a.size());
  const io::Json* ho = cj.get("head_only");
  const bool head_only = ho && ho->type == io::Json::Type::Bool && ho->b;
  if (head_only) { cfg.lora_rank = 0; cfg.head_only = true; } else read_adapter_config(ad, cfg);
  const bool mean_pool = pj && pj->s == "mean";
  io::Tokenizer tok = io::Tokenizer::from_dir(model_dir);
  Runner r = make_runner(session, model_dir, cfg, false);
  if (!head_only) apply_adapter(r, ad);
  r.gpu->set_param(r.model.score, io::SafetensorsFile(ad + "/classifier.safetensors").load("score.weight"));
  const int C = cfg.num_classes;
  std::vector<Classification> out;
  for (const std::string& text : texts) {
    ClsData d; d.names.resize(static_cast<size_t>(C));
    std::vector<int> t = tok.encode(text);
    if (t.empty()) t.push_back(tok.eos_id());
    if (static_cast<int>(t.size()) > cfg.seq) t.resize(static_cast<size_t>(cfg.seq));
    d.x.push_back(t); d.y.push_back(0);
    Tensor ids({cfg.seq}), lab({1}), pool;
    fill_cls_batch(d, {0}, 0, 1, cfg.seq, mean_pool, tok.eos_id(), ids, lab, pool);
    r.gpu->set_input(r.model.ids, ids); r.gpu->set_input(r.model.labels, lab); r.gpu->set_input(r.model.pool, pool);
    r.gpu->run();
    const Tensor lg = r.gpu->read(r.model.logits);
    double mx = lg[0], z = 0;
    for (int k = 1; k < C; ++k) mx = std::max<double>(mx, lg[static_cast<size_t>(k)]);
    for (int k = 0; k < C; ++k) z += std::exp(lg[static_cast<size_t>(k)] - mx);
    Classification c; c.text = text;
    for (int k = 0; k < C; ++k) c.scores.push_back({labels->a[static_cast<size_t>(k)].s, std::exp(lg[static_cast<size_t>(k)] - mx) / z});
    std::stable_sort(c.scores.begin(), c.scores.end(), [](const ClassScore& a, const ClassScore& b) { return a.probability > b.probability; });
    out.push_back(std::move(c));
  }
  return out;
}

DeviceStatus device_status() {
  DeviceStatus s;
  const PowerState p = read_power_state();
  if (p.known) { s.battery_known = true; s.plugged = p.plugged; s.battery_pct = p.capacity; s.battery_status = p.status; s.battery_ma = p.current_ma; }
  double hot[3] = {kNaN, kNaN, kNaN};
  for (const auto& sn : discover_thermal_sensors()) {
    double c = 0;
    if (!read_thermal_sensor(sn, &c)) continue;
    double& h = hot[static_cast<int>(sn.cls)];
    h = std::isnan(h) ? c : std::max(h, c);
  }
  s.gpu_c = hot[static_cast<int>(ThermalClass::Gpu)];
  s.cpu_c = hot[static_cast<int>(ThermalClass::Cpu)];
  s.skin_c = hot[static_cast<int>(ThermalClass::Skin)];
  return s;
}

}  // namespace aic::engine
