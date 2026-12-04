#include "engine/capi.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "engine/engine.h"
#include "engine/json_out.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;

struct aic_session { Session s; std::mutex busy; };
struct aic_job {
  aic_session* owner = nullptr;
  Control ctl;
  std::thread worker;
  std::string result;
  int status = -1;
  bool joined = false;
};

namespace {

void put(const std::string& s, char* out, int len) {
  if (!out || len <= 0) return;
  const size_t n = std::min(s.size(), static_cast<size_t>(len - 1));
  std::memcpy(out, s.data(), n);
  out[n] = 0;
}

double num(const io::Json& j, const char* k, double d) { return j.num(k, d); }
std::string str(const io::Json& j, const char* k, const std::string& d = "") { const io::Json* v = j.get(k); return v && v->type == io::Json::Type::Str ? v->s : d; }
bool flag(const io::Json& j, const char* k, bool d) { const io::Json* v = j.get(k); return v && v->type == io::Json::Type::Bool ? v->b : d; }
double opt(const io::Json& j, const char* k) { const io::Json* v = j.get(k); return v && v->type == io::Json::Type::Num ? v->n : kNaN; }

std::string event_json(const Event& e) {
  JsonOut o;
  switch (e.kind) {
    case Event::Kind::Log: o.str("event", "log").str("text", e.text); break;
    case Event::Kind::Stage: o.str("event", "stage").str("name", e.text); break;
    case Event::Kind::Waiting: o.str("event", "waiting").str("why", e.text); break;
    case Event::Kind::Token: o.str("event", "token").str("text", e.text); break;
    case Event::Kind::Result: o.str("event", "result").num("loss", e.loss).str("out", e.text); break;
    case Event::Kind::Progress:
      o.str("event", "progress").integer("step", e.step).integer("steps", e.steps).num("loss", e.loss).num("lr", e.lr)
       .num("ms_per_step", e.ms_per_step).num("tokens_per_s", e.tokens_per_s).num("grad_norm", e.grad_norm).num("duty", e.duty)
       .num("host_cpu", e.host_cpu).num("peak_mb", e.peak_mb).num("gpu_c", e.gpu_c).num("cpu_c", e.cpu_c).num("skin_c", e.skin_c)
       .integer("battery_pct", e.battery_pct).str("battery_status", e.battery_status).num("battery_ma", e.battery_ma);
      break;
  }
  return o.done();
}

TrainSpec train_spec(const io::Json& j) {
  TrainSpec t;
  t.model_dir = str(j, "model"); t.out_dir = str(j, "out", "adapter_out"); t.adapter_dir = str(j, "adapter");
  t.text_file = str(j, "text"); t.data_file = str(j, "data"); t.sft_file = str(j, "sft"); t.freeze_base = flag(j, "freeze_base", false);
  t.steps = static_cast<int>(num(j, "steps", 100)); t.rank = static_cast<int>(num(j, "rank", 8));
  t.batch = static_cast<int>(num(j, "batch", 2)); t.seq = static_cast<int>(num(j, "seq", 128));
  t.accum = static_cast<int>(num(j, "accum", 1)); t.eval_batches = static_cast<int>(num(j, "eval_batches", 4));
  t.log_every = static_cast<int>(num(j, "log_every", 0));
  t.alpha = num(j, "alpha", 0); t.lr = num(j, "lr", 5e-4); t.clip = num(j, "clip", 0);
  t.seed = static_cast<uint64_t>(num(j, "seed", 1));
  t.mean_pool = str(j, "pool") == "mean";
  t.thermal = str(j, "thermal", "auto");
  t.temp_soft = opt(j, "temp_soft"); t.temp_hard = opt(j, "temp_hard"); t.cpu_soft = opt(j, "cpu_soft"); t.cpu_hard = opt(j, "cpu_hard"); t.min_duty = opt(j, "min_duty");
  t.plugged_only = flag(j, "plugged_only", false);
  t.pause_above_c = num(j, "pause_above_c", 0);
  t.min_battery_pct = static_cast<int>(num(j, "min_battery_pct", 0));
  return t;
}

GenSpec gen_spec(const io::Json& j) {
  GenSpec g;
  g.model_dir = str(j, "model"); g.adapter_dir = str(j, "adapter"); g.prompt = str(j, "prompt");
  g.max_new = static_cast<int>(num(j, "max_new", 40)); g.context = static_cast<int>(num(j, "context", 0));
  g.temperature = num(j, "temperature", 0); g.seed = static_cast<uint64_t>(num(j, "seed", 1)); g.kv_cache = flag(j, "kv_cache", true);
  return g;
}

template <typename Fn>
aic_job* start(aic_session* s, const char* spec_json, aic_event_cb cb, void* user, Fn work) {
  if (!s || !spec_json) return nullptr;
  auto job = std::make_unique<aic_job>();
  job->owner = s;
  io::Json spec;
  try { spec = io::parse_json(spec_json); } catch (const std::exception& e) { job->result = JsonOut().str("error", e.what()).done(); job->status = -1; job->joined = true; return job.release(); }
  aic_job* jp = job.get();
  job->worker = std::thread([jp, s, spec, cb, user, work] {
    std::lock_guard<std::mutex> lock(s->busy);  // one job at a time per session
    EventSink sink = [cb, user](const Event& e) { if (cb) cb(event_json(e).c_str(), user); };
    try { jp->status = work(*s, spec, sink, jp->ctl, jp->result); }
    catch (const std::exception& e) { jp->result = JsonOut().str("error", e.what()).done(); jp->status = -1; }
  });
  return job.release();
}

}  // namespace

extern "C" {

const char* aic_version(void) { return "aic-engine 1"; }

aic_session* aic_open(double gpu_share, double slice_ms, char* err, int err_len) {
  try {
    auto* s = new aic_session{open_session(gpu_share, slice_ms), {}};
    return s;
  } catch (const std::exception& e) { put(e.what(), err, err_len); return nullptr; }
}

void aic_close(aic_session* s) { delete s; }

aic_job* aic_train_start(aic_session* s, const char* spec_json, aic_event_cb cb, void* user) {
  return start(s, spec_json, cb, user, [](aic_session& ss, const io::Json& j, const EventSink& sink, Control& ctl, std::string& out) {
    const TrainResult r = train(ss.s, train_spec(j), sink, ctl);
    out = JsonOut().boolean("cancelled", r.cancelled).boolean("classification", r.classification).boolean("sft", r.sft).boolean("head_only", r.head_only).num("loss_before", r.loss_before).num("loss_after", r.loss_after)
              .num("accuracy_before", r.accuracy_before).num("accuracy_after", r.accuracy_after).boolean("held_out", r.held_out)
              .num("seconds", r.seconds).integer("steps_done", r.steps_done).str("out", r.out_dir)
              .raw("labels", JsonOut::array_of_strings(r.labels)).done();
    return r.cancelled ? 1 : 0;
  });
}

aic_job* aic_generate_start(aic_session* s, const char* spec_json, aic_event_cb cb, void* user) {
  return start(s, spec_json, cb, user, [](aic_session& ss, const io::Json& j, const EventSink& sink, Control& ctl, std::string& out) {
    const GenResult r = generate(ss.s, gen_spec(j), sink, ctl);
    out = JsonOut().str("text", r.text).integer("new_tokens", r.new_tokens).integer("prompt_tokens", r.prompt_tokens)
              .num("prefill_s", r.prefill_s).num("seconds", r.seconds).num("tokens_per_s", r.tokens_per_s).boolean("cancelled", r.cancelled).done();
    return r.cancelled ? 1 : 0;
  });
}

void aic_job_pause(aic_job* j) { if (j) j->ctl.pause(); }
void aic_job_resume(aic_job* j) { if (j) j->ctl.resume(); }
void aic_job_cancel(aic_job* j) { if (j) j->ctl.cancel(); }

int aic_job_wait(aic_job* j, char* result_json, int len) {
  if (!j) return -1;
  if (j->worker.joinable()) j->worker.join();
  put(j->result, result_json, len);
  return j->status;
}

void aic_job_free(aic_job* j) {
  if (!j) return;
  j->ctl.cancel();
  if (j->worker.joinable()) j->worker.join();
  delete j;
}

int aic_classify(aic_session* s, const char* spec_json, char* out_json, int len) {
  try {
    if (!s || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    std::vector<std::string> texts;
    if (const io::Json* t = j.get("texts")) for (const io::Json& x : t->a) texts.push_back(x.s);
    std::lock_guard<std::mutex> lock(s->busy);
    const auto res = classify(s->s, str(j, "model"), str(j, "adapter"), texts);
    std::string arr = "[";
    for (size_t i = 0; i < res.size(); ++i) {
      std::string sc = "[";
      for (size_t k = 0; k < res[i].scores.size(); ++k) sc += (k ? "," : "") + JsonOut().str("label", res[i].scores[k].label).num("p", res[i].scores[k].probability).done();
      sc += "]";
      arr += (i ? "," : "") + JsonOut().str("text", res[i].text).raw("scores", sc).done();
    }
    put(JsonOut().raw("results", arr + "]").done(), out_json, len);
    return 0;
  } catch (const std::exception& e) { put(JsonOut().str("error", e.what()).done(), out_json, len); return -1; }
}

int aic_device_status(char* out_json, int len) {
  const DeviceStatus d = device_status();
  const std::string batt = JsonOut().boolean("known", d.battery_known).integer("pct", d.battery_pct).str("status", d.battery_status).boolean("plugged", d.plugged).num("ma", d.battery_ma).done();
  const std::string temps = JsonOut().num("gpu", d.gpu_c).num("cpu", d.cpu_c).num("skin", d.skin_c).done();
  put(JsonOut().raw("battery", batt).raw("temps", temps).done(), out_json, len);
  return 0;
}

}  // extern "C"
