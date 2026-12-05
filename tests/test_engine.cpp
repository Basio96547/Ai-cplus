// aic:gpu
// Engine tests: events, pause / cancel, gating, classification, streaming, and the C API (JSON in / out).
// Needs an OpenCL device (any runtime, incl. PoCL); exits 2 without one.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>

#include "engine/capi.h"
#include "engine/engine.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static std::string g_dir;

static void write_files() {
  g_dir = (fs::temp_directory_path() / "aic_engine_test").string();
  fs::remove_all(g_dir);
  fs::create_directories(g_dir);
  make_tiny_model(g_dir + "/model", 32, 2, 4, 2, 64);
  std::ofstream t(g_dir + "/text.txt");
  for (int i = 0; i < 80; ++i) t << "the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.\n";
  std::ofstream c(g_dir + "/cls.tsv");
  for (int i = 0; i < 40; ++i) { c << "ham\thello friend how are you today\n"; c << "spam\tbuy cheap pills now win money\n"; }
}

static TrainSpec lm_spec(int steps) {
  TrainSpec s;
  s.model_dir = g_dir + "/model"; s.text_file = g_dir + "/text.txt"; s.out_dir = g_dir + "/ad_lm";
  s.steps = steps; s.seq = 32; s.batch = 2; s.thermal = "off";
  return s;
}

static void test_train_events(Session& ses) {
  std::cout << "train events\n";
  int progress = 0, logs = 0; std::vector<std::string> stages; double last_loss = -1;
  EventSink sink = [&](const Event& e) {
    if (e.kind == Event::Kind::Progress) { ++progress; last_loss = e.loss; }
    if (e.kind == Event::Kind::Log) ++logs;
    if (e.kind == Event::Kind::Stage) stages.push_back(e.text);
  };
  Control ctl;
  TrainSpec sp = lm_spec(20); sp.log_every = 5;
  const TrainResult r = train(ses, sp, sink, ctl);
  check(progress == 4, "progress every log_every steps");
  check(logs > 4, "log lines emitted");
  check(stages.size() >= 5 && stages.front() == "prepare" && stages.back() == "done", "stages in order");
  check(!r.cancelled && r.steps_done == 20, "completed all steps");
  check(r.loss_after < r.loss_before, "loss went down");
  check(last_loss > 0, "progress carries loss");
  check(fs::exists(g_dir + "/ad_lm/adapter_model.safetensors"), "adapter saved");
}

static void test_cancel(Session& ses) {
  std::cout << "cancel\n";
  Control ctl;
  fs::remove_all(g_dir + "/ad_cancel");
  TrainSpec sp = lm_spec(5000); sp.out_dir = g_dir + "/ad_cancel"; sp.log_every = 1;
  std::atomic<int> seen{0};
  EventSink sink = [&](const Event& e) { if (e.kind == Event::Kind::Progress && ++seen == 3) ctl.cancel(); };
  const TrainResult r = train(ses, sp, sink, ctl);
  check(r.cancelled && r.steps_done < 5000, "cancelled early");
  check(!fs::exists(g_dir + "/ad_cancel"), "nothing saved after cancel");
}

static void test_pause(Session& ses) {
  std::cout << "pause / resume\n";
  Control ctl;
  TrainSpec sp = lm_spec(30); sp.out_dir = g_dir + "/ad_pause"; sp.log_every = 1;
  std::atomic<int> steps{0}; std::atomic<bool> waiting{false};
  EventSink sink = [&](const Event& e) {
    if (e.kind == Event::Kind::Progress) { steps = e.step; if (e.step == 5) ctl.pause(); }
    if (e.kind == Event::Kind::Waiting && e.text == "paused") waiting = true;
  };
  std::thread worker([&] { train(ses, sp, sink, ctl); });
  for (int i = 0; i < 400 && !waiting; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  check(waiting, "reports waiting while paused");
  const int at_pause = steps;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  check(steps == at_pause && at_pause < 30, "no progress while paused");
  ctl.resume();
  worker.join();
  check(steps == 30, "finishes after resume");
}

static void test_gating(Session& ses) {
  std::cout << "gating\n";
  Control ctl;
  TrainSpec sp = lm_spec(5); sp.out_dir = g_dir + "/ad_gate"; sp.min_battery_pct = 100;  // practically always unmet, but only enforced when the battery is readable
  std::atomic<bool> waiting{false};
  EventSink sink = [&](const Event& e) { if (e.kind == Event::Kind::Waiting) { waiting = true; ctl.cancel(); } };
  const TrainResult r = train(ses, sp, sink, ctl);
  if (waiting) check(r.cancelled, "battery gate waits (and cancel ends the wait)");
  else check(!r.cancelled, "battery unreadable here: gate stays open");
}

static void test_classify(Session& ses) {
  std::cout << "classification\n";
  Control ctl;
  TrainSpec sp; sp.model_dir = g_dir + "/model"; sp.data_file = g_dir + "/cls.tsv"; sp.out_dir = g_dir + "/ad_cls";
  sp.steps = 60; sp.seq = 32; sp.batch = 4; sp.lr = 3e-3; sp.thermal = "off";
  const TrainResult r = train(ses, sp, nullptr, ctl);
  check(r.classification && r.labels.size() == 2, "two labels discovered");
  check(r.accuracy_after > 0.9, "learns the toy task");
  const auto res = classify(ses, sp.model_dir, sp.out_dir, {"buy cheap pills now win money", "hello friend how are you today"});
  check(res.size() == 2 && res[0].scores[0].label == "spam" && res[1].scores[0].label == "ham", "predicts both classes");
  double sum = 0; for (const auto& s : res[0].scores) sum += s.probability;
  check(std::abs(sum - 1.0) < 1e-6, "probabilities sum to 1");
}

static void test_head_only(Session& ses) {
  std::cout << "head-only (freeze base)\n";
  Control ctl;
  TrainSpec sp; sp.model_dir = g_dir + "/model"; sp.data_file = g_dir + "/cls.tsv"; sp.out_dir = g_dir + "/ad_head";
  sp.steps = 100; sp.seq = 32; sp.batch = 4; sp.thermal = "off"; sp.freeze_base = true;
  std::vector<std::string> stages; EventSink sk = [&](const Event& e) { if (e.kind == Event::Kind::Stage) stages.push_back(e.text); };
  const TrainResult r = train(ses, sp, sk, ctl);
  check(r.head_only && r.accuracy_after > 0.9, "head alone learns the toy task");
  check(std::find(stages.begin(), stages.end(), "features") != stages.end() && std::find(stages.begin(), stages.end(), "fit") != stages.end(), "features are extracted once, then the head is fit");
  check(!fs::exists(g_dir + "/ad_head/adapter_model.safetensors") && fs::exists(g_dir + "/ad_head/classifier.safetensors"), "only the small head is saved");
  check(fs::file_size(g_dir + "/ad_head/classifier.safetensors") < 4096, "head file is tiny");
  const auto res = classify(ses, sp.model_dir, sp.out_dir, {"buy cheap pills now win money", "hello friend how are you today"});
  check(res[0].scores[0].label == "spam" && res[1].scores[0].label == "ham", "predict works without an adapter");
  { // the saved (scaling-folded) head gives the same answers through the GPU predict path as the host fit reported
    std::vector<std::string> texts; std::vector<std::string> want;
    std::ifstream f(g_dir + "/cls.tsv"); std::string line;
    while (std::getline(f, line)) { const size_t t = line.find('\t'); want.push_back(line.substr(0, t)); texts.push_back(line.substr(t + 1)); }
    const auto all = classify(ses, sp.model_dir, sp.out_dir, texts);
    size_t ok = 0; for (size_t i = 0; i < all.size(); ++i) ok += all[i].scores[0].label == want[i];
    check(static_cast<double>(ok) / static_cast<double>(all.size()) > 0.95, "GPU predict with the folded head agrees with the host fit");
  }
  TrainSpec bad = sp; bad.data_file.clear(); bad.text_file = g_dir + "/text.txt";
  bool threw = false; try { train(ses, bad, nullptr, ctl); } catch (const std::exception&) { threw = true; }
  check(threw, "freeze_base rejects non-classification data");
}

static void test_sft(Session& ses) {
  std::cout << "instruction tuning (response-only loss)\n";
  { std::ofstream f(g_dir + "/sft.tsv"); for (int i = 0; i < 60; ++i) f << "what is two plus two?\tfour\n" << "say hello\thello there\n"; }
  Control ctl;
  TrainSpec sp; sp.model_dir = g_dir + "/model"; sp.sft_file = g_dir + "/sft.tsv"; sp.out_dir = g_dir + "/ad_sft";
  sp.steps = 250; sp.seq = 48; sp.batch = 4; sp.lr = 1e-2; sp.rank = 16; sp.thermal = "off";
  const TrainResult r = train(ses, sp, nullptr, ctl);
  check(r.sft && r.loss_after < 0.7 * r.loss_before, "response loss drops sharply");
  GenSpec g; g.model_dir = sp.model_dir; g.adapter_dir = sp.out_dir; g.prompt = "say hello"; g.max_new = 14;
  const GenResult a = generate(ses, g, nullptr, ctl);
  check(a.text.find("hello there") != std::string::npos, "model answers the prompt it was taught");
}

static void test_qwen_style(Session& ses) {
  std::cout << "Qwen2-style model (q/k/v bias)\n";
  make_tiny_model(g_dir + "/qwen", 32, 2, 4, 2, 64, true);
  Control ctl;
  TrainSpec sp = lm_spec(15); sp.model_dir = g_dir + "/qwen"; sp.out_dir = g_dir + "/ad_qwen";
  const TrainResult r = train(ses, sp, nullptr, ctl);
  check(r.loss_after < r.loss_before, "trains with biases");
  GenSpec g; g.model_dir = sp.model_dir; g.adapter_dir = sp.out_dir; g.prompt = "the quick"; g.max_new = 10;
  const GenResult a = generate(ses, g, nullptr, ctl);
  g.kv_cache = false;
  const GenResult b = generate(ses, g, nullptr, ctl);
  check(a.text == b.text, "KV cache and full decoding agree with biases");
  std::ofstream(g_dir + "/qwen/config.json") << "{\"model_type\":\"gemma3_text\",\"vocab_size\":257,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"intermediate_size\":64}";
  bool threw = false; try { read_config(g_dir + "/qwen"); } catch (const std::exception&) { threw = true; }
  check(threw, "unsupported architectures are refused with a clear error");
}

static void test_generate(Session& ses) {
  std::cout << "generation\n";
  Control ctl;
  GenSpec g; g.model_dir = g_dir + "/model"; g.prompt = "the quick"; g.max_new = 12;
  std::string streamed;
  const GenResult a = generate(ses, g, [&](const Event& e) { if (e.kind == Event::Kind::Token) streamed += e.text; }, ctl);
  check(a.new_tokens == 12 && a.text.size() > g.prompt.size(), "generates tokens");
  check(a.text == g.prompt + streamed, "streamed deltas rebuild the text");
  g.kv_cache = false;
  const GenResult b = generate(ses, g, nullptr, ctl);
  check(a.text == b.text, "KV cache and full-sequence decoding agree");
  Control stop; stop.cancel();
  const GenResult c = generate(ses, g, nullptr, stop);
  check(c.cancelled && c.new_tokens == 0, "cancel stops generation");
}

static std::mutex g_mu;
static std::vector<std::string> g_events;
static void on_event(const char* json, void*) { std::lock_guard<std::mutex> l(g_mu); g_events.push_back(json); }

static void test_hardening(Session& ses) {
  std::cout << "hardening\n";
  Control ctl;
  { Control c; c.cancel(); c.resume(); c.pause(); check(c.cancelled() && !c.paused(), "cancel is sticky (pause / resume cannot undo it)"); }
  auto fails = [&](const std::function<void(TrainSpec&)>& tweak, const char* what) {
    TrainSpec sp = lm_spec(5); sp.out_dir = g_dir + "/ad_bad"; tweak(sp);
    bool threw = false; try { train(ses, sp, nullptr, ctl); } catch (const std::exception&) { threw = true; }
    check(threw, what);
  };
  fails([](TrainSpec& s) { s.rank = 0; }, "rank 0 (would train the whole base) is refused");
  fails([](TrainSpec& s) { s.steps = 0; }, "steps 0 is refused");
  fails([](TrainSpec& s) { s.lr = -1; }, "negative learning rate is refused");
  fails([](TrainSpec& s) { s.out_dir = "/proc/aic_no_such/dir"; }, "unwritable output folder fails at the start");
  // SFT: UTF-8 BOM, a TSV line starting with a brace, a prompt that exactly fills the window
  { std::ofstream f(g_dir + "/sft2.tsv"); f << "\xEF\xBB\xBF{x} is a set\tyes\n";
    for (int i = 0; i < 12; ++i) f << "say hello\thello there\n" << "what is two plus two?\tfour\n"; }  // closed at the brace
  TrainSpec sp; sp.model_dir = g_dir + "/model"; sp.sft_file = g_dir + "/sft2.tsv"; sp.out_dir = g_dir + "/ad_sft2"; sp.steps = 3; sp.seq = 48; sp.thermal = "off";
  bool ok = true; try { train(ses, sp, nullptr, ctl); } catch (const std::exception&) { ok = false; }
  check(ok, "SFT accepts a BOM and brace-leading TSV lines");
  { // label names with quotes survive the round trip
    std::ofstream c(g_dir + "/cls_q.tsv");
    for (int i = 0; i < 20; ++i) { c << "say \"hi\"\thello friend how are you today\n"; c << "back\\slash\tbuy cheap pills now win money\n"; }
    c.close();
    TrainSpec cs; cs.model_dir = g_dir + "/model"; cs.data_file = g_dir + "/cls_q.tsv"; cs.out_dir = g_dir + "/ad_clsq"; cs.steps = 3; cs.seq = 32; cs.thermal = "off"; cs.freeze_base = true;
    train(ses, cs, nullptr, ctl);
    const auto res = classify(ses, cs.model_dir, cs.out_dir, {"hello"});
    check(res.size() == 1 && (res[0].scores[0].label == "say \"hi\"" || res[0].scores[0].label == "back\\slash"), "label names with quotes / backslashes round-trip");
  }
}

static void test_capi() {
  std::cout << "C API\n";
  char err[256] = {};
  aic_session* s = aic_open(0.75, 6.0, err, sizeof err);
  check(s != nullptr, "open session");
  if (!s) return;
  const std::string spec = "{\"model\":\"" + g_dir + "/model\",\"text\":\"" + g_dir + "/text.txt\",\"out\":\"" + g_dir + "/ad_capi\",\"steps\":10,\"seq\":32,\"log_every\":5,\"thermal\":\"off\"}";
  aic_job* j = aic_train_start(s, spec.c_str(), on_event, nullptr);
  char res[4096];
  const int rc = aic_job_wait(j, res, sizeof res);
  check(rc == 0, "train job finished");
  const io::Json r = io::parse_json(res);
  check(r.num("steps_done", 0) == 10 && r.get("labels") != nullptr, "result JSON");
  bool saw_progress = false, all_json = true;
  { std::lock_guard<std::mutex> l(g_mu); for (const auto& e : g_events) { try { const io::Json v = io::parse_json(e); if (v.get("event") && v.get("event")->s == "progress") saw_progress = true; } catch (...) { all_json = false; } } }
  check(saw_progress && all_json, "events are valid JSON");
  aic_job_free(j);

  aic_job* bad = aic_train_start(s, "{\"model\":\"/nonexistent\",\"text\":\"x\"}", nullptr, nullptr);
  check(aic_job_wait(bad, res, sizeof res) == -1 && io::parse_json(res).get("error"), "failure reports {error}");
  aic_job_free(bad);
  aic_job* broken = aic_train_start(s, "{not json", nullptr, nullptr);
  check(aic_job_wait(broken, res, sizeof res) == -1, "malformed spec fails cleanly");
  aic_job_free(broken);

  const std::string gs = "{\"model\":\"" + g_dir + "/model\",\"adapter\":\"" + g_dir + "/ad_capi\",\"prompt\":\"the \\u00e9\",\"max_new\":8}";
  aic_job* g = aic_generate_start(s, gs.c_str(), nullptr, nullptr);
  check(aic_job_wait(g, res, sizeof res) == 0 && io::parse_json(res).num("new_tokens", 0) == 8, "generate job");
  aic_job_free(g);

  // cancel from another thread, then free
  const std::string long_spec = "{\"model\":\"" + g_dir + "/model\",\"text\":\"" + g_dir + "/text.txt\",\"out\":\"" + g_dir + "/ad_capi2\",\"steps\":100000,\"seq\":32,\"thermal\":\"off\"}";
  aic_job* lj = aic_train_start(s, long_spec.c_str(), nullptr, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  aic_job_cancel(lj);
  check(aic_job_wait(lj, res, sizeof res) == 1, "cancel returns 1");
  aic_job_free(lj);

  const std::string cs = "{\"model\":\"" + g_dir + "/model\",\"adapter\":\"" + g_dir + "/ad_cls\",\"texts\":[\"buy cheap pills now win money\"]}";
  check(aic_classify(s, cs.c_str(), res, sizeof res) == 0, "classify call");
  const io::Json cj = io::parse_json(res);
  check(cj.get("results") && cj.get("results")->a.size() == 1 && cj.get("results")->a[0].get("scores")->a.size() == 2, "classify JSON shape");
  char small[16];
  aic_device_status(small, sizeof small);
  check(small[15] == 0 || std::string(small).size() < 16, "output buffers are NUL-terminated and bounded");
  aic_device_status(res, sizeof res);
  check(io::parse_json(res).get("battery") != nullptr, "device status JSON");
  // a paused job holds the GPU: other calls fail fast with "busy" instead of hanging
  aic_job* pj = aic_train_start(s, long_spec.c_str(), nullptr, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  aic_job_pause(pj);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  check(aic_classify(s, cs.c_str(), res, sizeof res) == -1 && std::string(res).find("busy") != std::string::npos, "classify during a running job returns busy");
  aic_job_cancel(pj);  // cancel works even while paused
  check(aic_job_wait(pj, res, sizeof res) == 1, "cancel ends a paused job");
  aic_job_free(pj);
  // buffer too small: a valid error document and -3, never a cut-off result
  aic_job* sj = aic_train_start(s, spec.c_str(), nullptr, nullptr);
  char tiny[96];
  const int trc = aic_job_wait(sj, tiny, sizeof tiny);
  check(trc == -3 && io::parse_json(tiny).get("needed") != nullptr, "small buffer reports -3 with a valid error document");
  aic_job_free(sj);
  // closing a session cancels its running job; the job handle stays valid
  aic_job* cj2 = aic_train_start(s, long_spec.c_str(), nullptr, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  aic_close(s);
  check(aic_job_wait(cj2, res, sizeof res) == 1, "aic_close cancels a running job safely");
  aic_job_free(cj2);
}

int main() {
  write_files();
  Session ses;
  try { ses = open_session(1.0, 6.0); } catch (const std::exception& e) { std::cout << "no OpenCL device: " << e.what() << "\n"; return 2; }
  test_train_events(ses);
  test_cancel(ses);
  test_pause(ses);
  test_gating(ses);
  test_classify(ses);
  test_head_only(ses);
  test_sft(ses);
  test_qwen_style(ses);
  test_hardening(ses);
  test_generate(ses);
  ses = Session{};
  test_capi();
  std::cout << (g_fail ? "FAILED: " : "all ok: ") << g_fail << " failures\n";
  return g_fail ? 1 : 0;
}
