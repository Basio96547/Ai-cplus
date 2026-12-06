#include "engine/capi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "engine/embed.h"
#include "engine/engine.h"
#include "engine/json_out.h"
#include "engine/semantic_memory.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;

// Session state is shared with its jobs: closing the handle cancels running jobs, and the state (device, mutex)
// stays alive until the last worker thread has finished.
struct SessionState {
  Session s;
  std::mutex busy;       // one GPU job at a time
  std::mutex jobs_mu;
  std::vector<Control*> live;
};
struct aic_session { std::shared_ptr<SessionState> st; };
struct aic_job {
  std::shared_ptr<SessionState> st;
  Control ctl;
  std::thread worker;
  std::mutex join_mu;    // wait / free from different threads
  std::string result;
  int status = -1;
};

// An embedder keeps the session state alive (device, busy mutex); `st` is declared first so it is destroyed last.
// Every use of `e` happens while the session's `busy` mutex is held, which is what serialises the GPU.
struct EmbedderState {
  std::shared_ptr<SessionState> st;
  std::unique_ptr<Embedder> e;
};
struct aic_embedder { std::shared_ptr<EmbedderState> es; };
// A memory keeps its embedder alive, so closing the embedder handle (or the session) first is safe.
struct aic_memory {
  std::shared_ptr<EmbedderState> es;
  std::unique_ptr<SemanticMemory> m;  // destroyed before `es`
  std::mutex mu;
};

namespace {

// Copies `s` into the caller's buffer. If it does not fit, writes a small valid JSON error instead (never a cut-off
// document) and returns false.
bool put(const std::string& s, char* out, int len) {
  if (!out || len <= 0) return false;
  const bool fits = s.size() < static_cast<size_t>(len);
  const std::string text = fits ? s : JsonOut().str("error", "output buffer too small").integer("needed", static_cast<long long>(s.size() + 1)).done();
  const size_t n = std::min(text.size(), static_cast<size_t>(len - 1));
  std::memcpy(out, text.data(), n);
  out[n] = 0;
  return fits;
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
  t.text_file = str(j, "text"); t.data_file = str(j, "data"); t.sft_file = str(j, "sft"); t.freeze_base = flag(j, "freeze_base", false); t.head_lr = num(j, "head_lr", 0.05); t.head_l2 = num(j, "head_l2", 1e-3);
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
  job->st = s->st;
  io::Json spec;
  try { spec = io::parse_json(spec_json); } catch (const std::exception& e) { job->result = JsonOut().str("error", e.what()).done(); job->status = -1; return job.release(); }
  aic_job* jp = job.get();
  { std::lock_guard<std::mutex> l(jp->st->jobs_mu); jp->st->live.push_back(&jp->ctl); }
  job->worker = std::thread([jp, spec, cb, user, work] {
    SessionState& st = *jp->st;
    // Wait for the GPU, but stay cancellable while queued behind another job.
    std::unique_lock<std::mutex> lock(st.busy, std::defer_lock);
    while (!lock.try_lock()) {
      if (jp->ctl.cancelled()) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!lock.owns_lock()) { jp->result = JsonOut().boolean("cancelled", true).done(); jp->status = 1; }
    else {
      EventSink sink = [cb, user](const Event& e) { if (cb) cb(event_json(e).c_str(), user); };
      try { jp->status = work(st, spec, sink, jp->ctl, jp->result); }
      catch (const std::exception& e) { jp->result = JsonOut().str("error", e.what()).done(); jp->status = -1; }
    }
    std::lock_guard<std::mutex> l(st.jobs_mu);
    st.live.erase(std::remove(st.live.begin(), st.live.end(), &jp->ctl), st.live.end());
  });
  return job.release();
}

std::string vec_json(const std::vector<float>& v) {
  std::string o = "[";
  char b[40];
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += ',';
    if (std::isfinite(v[i])) { std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v[i])); o += b; } else o += "null";
  }
  return o + "]";
}

std::vector<std::string> string_array(const io::Json& j, const char* key) {
  std::vector<std::string> out;
  const io::Json* t = j.get(key);
  if (!t) return out;
  if (t->type != io::Json::Type::Arr) throw std::runtime_error(std::string("\"") + key + "\" must be an array of strings");
  for (const io::Json& x : t->a) {
    if (x.type != io::Json::Type::Str) throw std::runtime_error(std::string("\"") + key + "\" must contain only strings");
    out.push_back(x.s);
  }
  return out;
}

int int_in(const io::Json& j, const char* key, int dflt, int lo, int hi) {
  const double v = j.num(key, dflt);
  if (!(v >= lo && v <= hi)) throw std::runtime_error(std::string("\"") + key + "\" must be between " + std::to_string(lo) + " and " + std::to_string(hi));
  return static_cast<int>(v);
}

// Runs `fn` (returns the result JSON); exceptions become {"error"} and -1, an oversized result -3.
template <typename Fn>
int respond(char* out, int len, Fn fn) {
  try { return put(fn(), out, len) ? 0 : -3; }
  catch (const std::exception& e) { put(JsonOut().str("error", e.what()).done(), out, len); return -1; }
}

template <typename Mutex>
std::unique_lock<Mutex> try_hold(Mutex& m, const char* what) {
  std::unique_lock<Mutex> l(m, std::try_to_lock);
  if (!l.owns_lock()) throw std::runtime_error(std::string("busy: ") + what);
  return l;
}

}  // namespace

extern "C" {

const char* aic_version(void) { return "aic-engine 1"; }

aic_session* aic_open(double gpu_share, double slice_ms, char* err, int err_len) {
  try {
    auto st = std::make_shared<SessionState>();
    st->s = open_session(gpu_share, slice_ms);
    return new aic_session{std::move(st)};
  } catch (const std::exception& e) { put(e.what(), err, err_len); return nullptr; }
}

void aic_close(aic_session* s) {
  if (!s) return;
  { std::lock_guard<std::mutex> l(s->st->jobs_mu); for (Control* c : s->st->live) c->cancel(); }  // running jobs stop; their threads keep the state alive
  delete s;
}

aic_job* aic_train_start(aic_session* s, const char* spec_json, aic_event_cb cb, void* user) {
  return start(s, spec_json, cb, user, [](SessionState& ss, const io::Json& j, const EventSink& sink, Control& ctl, std::string& out) {
    const TrainResult r = train(ss.s, train_spec(j), sink, ctl);
    out = JsonOut().boolean("cancelled", r.cancelled).boolean("classification", r.classification).boolean("sft", r.sft).boolean("head_only", r.head_only).num("loss_before", r.loss_before).num("loss_after", r.loss_after)
              .num("accuracy_before", r.accuracy_before).num("accuracy_after", r.accuracy_after).boolean("held_out", r.held_out)
              .num("seconds", r.seconds).integer("steps_done", r.steps_done).str("out", r.out_dir)
              .raw("labels", JsonOut::array_of_strings(r.labels)).done();
    return r.cancelled ? 1 : 0;
  });
}

aic_job* aic_generate_start(aic_session* s, const char* spec_json, aic_event_cb cb, void* user) {
  return start(s, spec_json, cb, user, [](SessionState& ss, const io::Json& j, const EventSink& sink, Control& ctl, std::string& out) {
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
  {
    std::lock_guard<std::mutex> l(j->join_mu);
    if (j->worker.joinable()) {
      if (j->worker.get_id() == std::this_thread::get_id()) { put(JsonOut().str("error", "aic_job_wait called from the job's own event callback").done(), result_json, len); return -1; }
      j->worker.join();
    }
  }
  return put(j->result, result_json, len) ? j->status : -3;  // -3: buffer too small (a valid {"error","needed"} was written)
}

void aic_job_free(aic_job* j) {
  if (!j) return;
  j->ctl.cancel();
  {
    std::lock_guard<std::mutex> l(j->join_mu);
    if (j->worker.joinable() && j->worker.get_id() != std::this_thread::get_id()) j->worker.join();
  }
  delete j;
}

int aic_classify(aic_session* s, const char* spec_json, char* out_json, int len) {
  try {
    if (!s || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    std::vector<std::string> texts;
    if (const io::Json* t = j.get("texts")) for (const io::Json& x : t->a) texts.push_back(x.s);
    std::unique_lock<std::mutex> lock(s->st->busy, std::try_to_lock);
    if (!lock.owns_lock()) throw std::runtime_error("busy: a job is running on this session");
    const auto res = classify(s->st->s, str(j, "model"), str(j, "adapter"), texts);
    std::string arr = "[";
    for (size_t i = 0; i < res.size(); ++i) {
      std::string sc = "[";
      for (size_t k = 0; k < res[i].scores.size(); ++k) sc += (k ? "," : "") + JsonOut().str("label", res[i].scores[k].label).num("p", res[i].scores[k].probability).done();
      sc += "]";
      arr += (i ? "," : "") + JsonOut().str("text", res[i].text).raw("scores", sc).done();
    }
    return put(JsonOut().raw("results", arr + "]").done(), out_json, len) ? 0 : -3;
  } catch (const std::exception& e) { put(JsonOut().str("error", e.what()).done(), out_json, len); return -1; }
}

aic_embedder* aic_embedder_open(aic_session* s, const char* spec_json, char* err, int err_len) {
  try {
    if (!s || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    const std::string model = str(j, "model");
    if (model.empty()) throw std::runtime_error("\"model\" is required");
    EmbedOptions o;
    o.max_len = int_in(j, "max_len", kDefaultEmbedMaxLen, 3, 8192);
    o.rows = int_in(j, "rows", o.rows, 3, 1 << 16);
    o.normalize = flag(j, "normalize", true);
    auto es = std::make_shared<EmbedderState>();
    es->st = s->st;
    es->e = std::make_unique<Embedder>(s->st->s, model, o);
    return new aic_embedder{std::move(es)};
  } catch (const std::exception& e) { put(e.what(), err, err_len); return nullptr; }
}

void aic_embedder_close(aic_embedder* e) { delete e; }

int aic_embedder_embed(aic_embedder* e, const char* spec_json, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!e || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    const std::vector<std::string> texts = string_array(j, "texts");
    auto gpu = try_hold(e->es->st->busy, "a job or another embedding call is running on this session");
    const auto vecs = e->es->e->embed(texts, str(j, "prefix"));
    std::string arr = "[";
    for (size_t i = 0; i < vecs.size(); ++i) arr += (i ? "," : "") + vec_json(vecs[i]);
    return JsonOut().integer("dim", e->es->e->dim()).str("tag", e->es->e->tag()).raw("vectors", arr + "]").done();
  });
}

aic_memory* aic_memory_open(aic_embedder* e, const char* spec_json, char* err, int err_len) {
  try {
    if (!e || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    MemoryOptions o;
    o.path = str(j, "path");
    o.query_prefix = str(j, "query_prefix");
    o.passage_prefix = str(j, "passage_prefix");
    o.autosave = flag(j, "autosave", true);
    o.batch = static_cast<size_t>(int_in(j, "batch", 16, 1, 4096));
    const bool reindex = flag(j, "reindex", false);
    auto m = std::make_unique<aic_memory>();
    m->es = e->es;
    // opening only touches the GPU when a stored memory has to be embedded again
    std::unique_lock<std::mutex> gpu(m->es->st->busy, std::defer_lock);
    if (reindex) gpu = try_hold(m->es->st->busy, "a job or another embedding call is running on this session");
    m->m = std::make_unique<SemanticMemory>(*m->es->e, std::move(o), reindex);
    return m.release();
  } catch (const std::exception& ex) { put(ex.what(), err, err_len); return nullptr; }
}

void aic_memory_close(aic_memory* m) { delete m; }

int aic_memory_add(aic_memory* m, const char* spec_json, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    std::vector<SemanticMemory::Item> items;
    const io::Json* arr = j.get("items");
    if (!arr || arr->type != io::Json::Type::Arr) throw std::runtime_error("\"items\" must be an array of {\"id\",\"text\"}");
    for (const io::Json& x : arr->a) {
      const io::Json* id = x.get("id");
      const io::Json* text = x.get("text");
      if (x.type != io::Json::Type::Obj || !id || id->type != io::Json::Type::Str || !text || text->type != io::Json::Type::Str)
        throw std::runtime_error("every item needs a string \"id\" and a string \"text\"");
      items.push_back({id->s, text->s});
    }
    auto own = try_hold(m->mu, "this memory is in use by another call");
    auto gpu = try_hold(m->es->st->busy, "a job or another embedding call is running on this session");
    m->m->add(items);
    return JsonOut().integer("added", static_cast<long long>(items.size())).integer("count", static_cast<long long>(m->m->size())).done();
  });
}

int aic_memory_search(aic_memory* m, const char* spec_json, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    const std::string query = str(j, "query");
    const int k = int_in(j, "k", 5, 1, 100000);
    const float min_score = static_cast<float>(j.num("min_score", -2.0));
    auto own = try_hold(m->mu, "this memory is in use by another call");
    auto gpu = try_hold(m->es->st->busy, "a job or another embedding call is running on this session");
    const auto hits = m->m->search(query, static_cast<size_t>(k), min_score);
    std::string arr = "[";
    for (size_t i = 0; i < hits.size(); ++i) arr += (i ? "," : "") + JsonOut().str("id", hits[i].id).str("text", hits[i].text).num("score", hits[i].score).done();
    return JsonOut().raw("hits", arr + "]").done();
  });
}

int aic_memory_remove(aic_memory* m, const char* spec_json, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m || !spec_json) throw std::runtime_error("bad arguments");
    const io::Json j = io::parse_json(spec_json);
    const io::Json* id = j.get("id");
    if (!id || id->type != io::Json::Type::Str) throw std::runtime_error("\"id\" (string) is required");
    auto own = try_hold(m->mu, "this memory is in use by another call");
    const bool removed = m->m->remove(id->s);
    return JsonOut().boolean("removed", removed).integer("count", static_cast<long long>(m->m->size())).done();
  });
}

int aic_memory_info(aic_memory* m, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m) throw std::runtime_error("bad arguments");
    auto own = try_hold(m->mu, "this memory is in use by another call");
    return JsonOut().integer("count", static_cast<long long>(m->m->size())).integer("dim", m->es->e->dim()).str("tag", m->m->tag()).done();
  });
}

int aic_memory_clear(aic_memory* m, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m) throw std::runtime_error("bad arguments");
    auto own = try_hold(m->mu, "this memory is in use by another call");
    m->m->clear();
    return JsonOut().integer("count", static_cast<long long>(m->m->size())).done();
  });
}

int aic_memory_save(aic_memory* m, char* out_json, int len) {
  return respond(out_json, len, [&] {
    if (!m) throw std::runtime_error("bad arguments");
    auto own = try_hold(m->mu, "this memory is in use by another call");
    m->m->save();
    return JsonOut().integer("count", static_cast<long long>(m->m->size())).done();
  });
}

int aic_device_status(char* out_json, int len) {
  const DeviceStatus d = device_status();
  const std::string batt = JsonOut().boolean("known", d.battery_known).integer("pct", d.battery_pct).str("status", d.battery_status).boolean("plugged", d.plugged).num("ma", d.battery_ma).done();
  const std::string temps = JsonOut().num("gpu", d.gpu_c).num("cpu", d.cpu_c).num("skin", d.skin_c).done();
  return put(JsonOut().raw("battery", batt).raw("temps", temps).done(), out_json, len) ? 0 : -3;
}

}  // extern "C"
