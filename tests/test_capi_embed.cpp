// aic:gpu
// The C API of sentence embeddings and semantic memory (engine/capi.h): JSON in / out, handle lifetimes, busy / buffer rules,
// persistence and thread safety. The fixture is the tiny XLM-R-layout encoder of tests/data/embed_tiny with the tokenizer of
// tests/data/unigram_tiny; reference vectors come from the float64 numpy encoder fed with Hugging Face's token ids.
// Needs an OpenCL device (any runtime, incl. PoCL); exits 2 without one.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include "engine/capi.h"
#include "engine/runner.h"
#include "io/json.h"

using namespace aic;
namespace fs = std::filesystem;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static fs::path find_data(const char* name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  return {};
}

static std::string quote(const std::string& s) {
  std::string o = "\"";
  for (char c : s) { if (c == '"' || c == '\\') o += '\\'; o += c; }
  return o + "\"";
}

static std::vector<float> floats(const io::Json& a) {
  std::vector<float> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<float>(x.n));
  return v;
}

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; }
  return d / std::sqrt(na * nb);
}

static bool has_error(const char* out, const char* word) {
  try { const io::Json j = io::parse_json(out); const io::Json* e = j.get("error"); return e && e->s.find(word) != std::string::npos; }
  catch (...) { return false; }
}

int main() {
  const fs::path embed = find_data("embed_tiny"), tokenizer = find_data("unigram_tiny");
  check(!embed.empty() && !tokenizer.empty(), "fixtures tests/data/embed_tiny and unigram_tiny found");
  if (embed.empty() || tokenizer.empty()) return 1;

  const std::string root = (fs::temp_directory_path() / "aic_test_capi_embed").string();
  fs::remove_all(root);
  const std::string model = root + "/model";
  fs::create_directories(model);
  fs::copy_file(embed / "config.json", model + "/config.json");
  fs::copy_file(embed / "model.safetensors", model + "/model.safetensors");
  fs::copy_file(tokenizer / "tokenizer.json", model + "/tokenizer.json");
  engine::make_tiny_model(root + "/llm", 32, 2, 4, 2, 64);  // a training job that can hold the session
  { std::ofstream t(root + "/text.txt"); for (int i = 0; i < 80; ++i) t << "the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.\n"; }

  const io::Json ref = io::parse_json(io::read_file((embed / "expected.json").string()));
  struct Case { std::string text; std::vector<float> l2; };
  std::vector<Case> cases;
  for (const io::Json& c : ref.get("cases")->a)
    if (c.get("prefix")->s.empty()) cases.push_back({c.get("text")->s, floats(*c.get("pooled_l2"))});
  check(cases.size() >= 12, "reference cases loaded");

  char err[512] = {};
  aic_session* s = aic_open(1.0, 6.0, err, sizeof err);
  if (!s) { std::cout << "No OpenCL device: " << err << "\n"; return 2; }

  std::cout << "[open / errors]\n";
  const std::string espec = "{\"model\":" + quote(model) + ",\"max_len\":" + std::to_string(static_cast<int>(ref.num("max_len", 32))) + "}";
  aic_embedder* e = aic_embedder_open(s, espec.c_str(), err, sizeof err);
  check(e != nullptr, "open embedder");
  if (!e) { std::cout << "  " << err << "\n"; return 1; }
  check(aic_embedder_open(s, "{\"model\":\"/nonexistent/dir\"}", err, sizeof err) == nullptr && err[0], "missing model folder: NULL and a message");
  check(aic_embedder_open(s, "{}", err, sizeof err) == nullptr && std::string(err).find("model") != std::string::npos, "\"model\" is required");
  check(aic_embedder_open(s, "{not json", err, sizeof err) == nullptr && err[0], "malformed spec");
  check(aic_embedder_open(s, ("{\"model\":" + quote(model) + ",\"max_len\":1}").c_str(), err, sizeof err) == nullptr, "max_len below 3 is refused");
  check(aic_embedder_open(nullptr, espec.c_str(), err, sizeof err) == nullptr && aic_embedder_open(s, nullptr, err, sizeof err) == nullptr, "null arguments");
  aic_embedder_close(nullptr);  // allowed, like free(NULL)
  aic_memory_close(nullptr);

  std::cout << "[embedding]\n";
  std::vector<std::string> plain;
  for (const Case& c : cases) plain.push_back(c.text);
  std::string texts_json = "[";
  for (size_t i = 0; i < plain.size(); ++i) texts_json += (i ? "," : "") + quote(plain[i]);
  texts_json += "]";
  static char big[1 << 20];
  int rc = aic_embedder_embed(e, ("{\"texts\":" + texts_json + "}").c_str(), big, sizeof big);
  check(rc == 0, "embed call");
  io::Json out = io::parse_json(big);
  check(out.num("dim", 0) == 32 && out.get("tag") && !out.get("tag")->s.empty() && out.get("vectors")->a.size() == plain.size(), "result shape: dim, tag, one vector per text");
  double worst_cos = 1, worst_abs = 0;
  for (size_t i = 0; i < plain.size(); ++i) {
    const std::vector<float> v = floats(out.get("vectors")->a[i]);
    worst_cos = std::min(worst_cos, cosine(v, cases[i].l2));
    for (size_t k = 0; k < v.size(); ++k) worst_abs = std::max(worst_abs, std::fabs(static_cast<double>(v[k]) - cases[i].l2[k]));
  }
  std::cout << "      worst cosine to reference " << worst_cos << ", worst abs error " << worst_abs << "\n";
  check(worst_cos > 0.9999 && worst_abs < 2e-3, "vectors received through JSON match the reference");
  check(aic_embedder_embed(e, "{\"texts\":[]}", big, sizeof big) == 0 && io::parse_json(big).get("vectors")->a.empty(), "no texts: empty vector list");
  check(aic_embedder_embed(e, "{\"texts\":[\"caf\\u00e9 \\\"quoted\\\" \\\\ \\n tab\\t\"]}", big, sizeof big) == 0, "escapes and non-ASCII text round-trip through JSON");
  check(aic_embedder_embed(e, "{\"texts\":[1,2]}", big, sizeof big) == -1 && has_error(big, "strings"), "non-string texts are an error, not a crash");
  check(aic_embedder_embed(e, "{\"texts\":\"hello\"}", big, sizeof big) == -1 && has_error(big, "array"), "texts must be an array");
  check(aic_embedder_embed(e, "[1,", big, sizeof big) == -1, "malformed JSON");
  check(aic_embedder_embed(nullptr, "{}", big, sizeof big) == -1 && aic_embedder_embed(e, nullptr, big, sizeof big) == -1, "null arguments");
  char tiny[64];
  rc = aic_embedder_embed(e, ("{\"texts\":" + texts_json + "}").c_str(), tiny, sizeof tiny);
  check(rc == -3 && io::parse_json(tiny).get("needed") != nullptr, "small buffer: -3 and a valid error document");
  check(aic_embedder_embed(e, "{\"texts\":[\"hello\"]}", nullptr, 0) == -3, "null output buffer does not crash");

  std::cout << "[semantic memory]\n";
  const std::string mpath = root + "/memory.bin";
  const std::string mspec = "{\"path\":" + quote(mpath) + "}";
  aic_memory* m = aic_memory_open(e, mspec.c_str(), err, sizeof err);
  check(m != nullptr, "open memory");
  if (!m) return 1;
  std::string items = "{\"items\":[";
  for (size_t i = 0; i < plain.size(); ++i) items += std::string(i ? "," : "") + "{\"id\":\"id" + std::to_string(i) + "\",\"text\":" + quote(plain[i]) + "}";
  items += "]}";
  check(aic_memory_add(m, items.c_str(), big, sizeof big) == 0 && io::parse_json(big).num("count", 0) == static_cast<double>(plain.size()), "add items");
  check(fs::exists(mpath), "autosave wrote the file");
  int hits = 0;
  for (size_t i = 0; i < plain.size(); ++i) {
    rc = aic_memory_search(m, ("{\"query\":" + quote(plain[i]) + ",\"k\":1}").c_str(), big, sizeof big);
    const io::Json r = io::parse_json(big);
    hits += rc == 0 && r.get("hits")->a.size() == 1 && r.get("hits")->a[0].get("id")->s == "id" + std::to_string(i);
  }
  check(hits >= static_cast<int>(plain.size()) - 2, "a text finds itself first (duplicates in the fixture excepted)");
  rc = aic_memory_search(m, ("{\"query\":" + quote(plain[0]) + ",\"k\":3}").c_str(), big, sizeof big);
  io::Json r = io::parse_json(big);
  const auto& h = r.get("hits")->a;
  check(rc == 0 && h.size() == 3 && h[0].num("score", 0) >= h[1].num("score", 0) && h[1].num("score", 0) >= h[2].num("score", 0) && h[0].get("text")->s == plain[0], "k hits, best first, with text");
  rc = aic_memory_search(m, ("{\"query\":" + quote(plain[0]) + ",\"k\":50,\"min_score\":0.99999}").c_str(), big, sizeof big);
  check(rc == 0 && io::parse_json(big).get("hits")->a.size() >= 1 && io::parse_json(big).get("hits")->a.size() < plain.size(), "min_score filters weak hits");
  check(aic_memory_search(m, "{\"query\":\"x\",\"k\":0}", big, sizeof big) == -1 && has_error(big, "\"k\""), "k = 0 is refused");
  check(aic_memory_add(m, "{\"items\":[{\"id\":\"x\"}]}", big, sizeof big) == -1 && has_error(big, "text"), "an item without text is refused");
  check(aic_memory_add(m, "{}", big, sizeof big) == -1, "items are required");
  check(aic_memory_info(m, big, sizeof big) == 0 && io::parse_json(big).num("count", 0) == static_cast<double>(plain.size()) && io::parse_json(big).num("dim", 0) == 32, "info: count, dim");
  check(aic_memory_remove(m, "{\"id\":\"id0\"}", big, sizeof big) == 0 && io::parse_json(big).get("removed")->b && io::parse_json(big).num("count", 0) == static_cast<double>(plain.size() - 1), "remove an item");
  check(aic_memory_remove(m, "{\"id\":\"id0\"}", big, sizeof big) == 0 && !io::parse_json(big).get("removed")->b, "removing an unknown id reports false");
  check(aic_memory_add(m, ("{\"items\":[{\"id\":\"id1\",\"text\":" + quote(plain[5]) + "}]}").c_str(), big, sizeof big) == 0 && io::parse_json(big).num("count", 0) == static_cast<double>(plain.size() - 1), "an existing id is replaced, not duplicated");
  const size_t before_close = plain.size() - 1;

  std::cout << "[lifetimes]\n";
  aic_embedder_close(e);  // the memory keeps the embedder alive
  e = nullptr;
  check(aic_memory_search(m, ("{\"query\":" + quote(plain[3]) + ",\"k\":1}").c_str(), big, sizeof big) == 0, "memory works after its embedder handle was closed");
  aic_close(s);           // ... and the session
  s = nullptr;
  check(aic_memory_search(m, ("{\"query\":" + quote(plain[3]) + ",\"k\":1}").c_str(), big, sizeof big) == 0, "memory works after the session handle was closed");
  check(aic_memory_save(m, big, sizeof big) == 0, "save");
  aic_memory_close(m);

  std::cout << "[persistence]\n";
  s = aic_open(1.0, 6.0, err, sizeof err);
  e = aic_embedder_open(s, espec.c_str(), err, sizeof err);
  m = aic_memory_open(e, mspec.c_str(), err, sizeof err);
  check(m != nullptr, "memory reopens from its file");
  check(m && aic_memory_info(m, big, sizeof big) == 0 && io::parse_json(big).num("count", 0) == static_cast<double>(before_close), "all items are back");
  aic_memory_close(m);
  m = aic_memory_open(e, ("{\"path\":" + quote(mpath) + ",\"passage_prefix\":\"passage: \"}").c_str(), err, sizeof err);
  check(m == nullptr && std::string(err).find("different embedding") != std::string::npos, "a memory built with another prefix is refused with a reason");
  m = aic_memory_open(e, ("{\"path\":" + quote(mpath) + ",\"passage_prefix\":\"passage: \",\"reindex\":true}").c_str(), err, sizeof err);
  check(m != nullptr, "... unless reindex is requested");
  check(m && aic_memory_info(m, big, sizeof big) == 0 && io::parse_json(big).num("count", 0) == static_cast<double>(before_close), "reindexed memory keeps its items");
  check(m && aic_memory_clear(m, big, sizeof big) == 0 && io::parse_json(big).num("count", 1) == 0, "clear");
  aic_memory_close(m);
  m = aic_memory_open(e, ("{\"path\":" + quote(root + "/mem2.bin") + ",\"autosave\":false}").c_str(), err, sizeof err);
  check(m && aic_memory_add(m, "{\"items\":[{\"id\":\"a\",\"text\":\"hello\"}]}", big, sizeof big) == 0 && !fs::exists(root + "/mem2.bin"), "autosave=false writes nothing until save");
  check(m && aic_memory_save(m, big, sizeof big) == 0 && fs::exists(root + "/mem2.bin"), "explicit save writes the file");
  aic_memory* mem_only = aic_memory_open(e, "{}", err, sizeof err);
  check(mem_only && aic_memory_add(mem_only, "{\"items\":[{\"id\":\"a\",\"text\":\"hello\"}]}", big, sizeof big) == 0 && aic_memory_save(mem_only, big, sizeof big) == 0, "a memory without a path lives in RAM (save is a no-op)");
  check(mem_only && aic_memory_search(mem_only, "{\"query\":\"hello\"}", big, sizeof big) == 0 && io::parse_json(big).get("hits")->a.size() == 1, "two memories share one embedder");
  aic_memory_close(mem_only);
  aic_memory_close(m);

  std::cout << "[busy]\n";
  // a paused training job holds the GPU: embedding calls fail fast with "busy" instead of hanging
  const std::string long_spec = "{\"model\":" + quote(root + "/llm") + ",\"text\":" + quote(root + "/text.txt") + ",\"out\":" + quote(root + "/ad") + ",\"steps\":100000,\"seq\":32,\"thermal\":\"off\"}";
  aic_job* j = aic_train_start(s, long_spec.c_str(), nullptr, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  aic_job_pause(j);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  check(aic_embedder_embed(e, "{\"texts\":[\"hello\"]}", big, sizeof big) == -1 && has_error(big, "busy"), "embedding during a running job returns busy");
  aic_memory* bm = aic_memory_open(e, "{}", err, sizeof err);
  check(bm != nullptr, "opening a memory needs no GPU");
  check(bm && aic_memory_add(bm, "{\"items\":[{\"id\":\"a\",\"text\":\"hello\"}]}", big, sizeof big) == -1 && has_error(big, "busy"), "adding during a running job returns busy");
  check(bm && aic_memory_search(bm, "{\"query\":\"hello\"}", big, sizeof big) == -1 && has_error(big, "busy"), "searching during a running job returns busy");
  check(bm && aic_memory_info(bm, big, sizeof big) == 0 && io::parse_json(big).num("count", 1) == 0, "memory bookkeeping (info) works while the GPU is busy and nothing was stored");
  aic_job_cancel(j);
  check(aic_job_wait(j, big, sizeof big) == 1, "job cancelled");
  aic_job_free(j);
  check(aic_embedder_embed(e, "{\"texts\":[\"hello\"]}", big, sizeof big) == 0, "embedding works again once the job is gone");
  aic_memory_close(bm);

  std::cout << "[threads]\n";
  // several threads call the same handles at once: every call either succeeds with a valid result or says busy; nothing crashes or corrupts
  aic_memory* tm = aic_memory_open(e, "{}", err, sizeof err);
  std::atomic<int> ok{0}, busy{0}, bad{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < 4; ++t)
    pool.emplace_back([&, t] {
      std::vector<char> buf(1 << 16);
      for (int i = 0; i < 12; ++i) {
        int code;
        if (i % 3 == 0) code = aic_embedder_embed(e, "{\"texts\":[\"hello world\",\"another text\"]}", buf.data(), static_cast<int>(buf.size()));
        else if (i % 3 == 1) code = aic_memory_add(tm, ("{\"items\":[{\"id\":\"t" + std::to_string(t) + "_" + std::to_string(i) + "\",\"text\":\"some text " + std::to_string(i) + "\"}]}").c_str(), buf.data(), static_cast<int>(buf.size()));
        else code = aic_memory_search(tm, "{\"query\":\"some text\",\"k\":2}", buf.data(), static_cast<int>(buf.size()));
        if (code == 0) { try { io::parse_json(buf.data()); ++ok; } catch (...) { ++bad; } }
        else if (has_error(buf.data(), "busy")) ++busy;
        else ++bad;
      }
    });
  for (auto& th : pool) th.join();
  std::cout << "      " << ok << " ok, " << busy << " busy\n";
  check(bad == 0 && ok > 0 && ok + busy == 48, "concurrent calls: valid result or busy, never anything else");
  check(aic_memory_info(tm, big, sizeof big) == 0 && io::parse_json(big).num("count", 0) <= 16 && io::parse_json(big).num("count", 0) >= 1, "memory stays consistent after concurrent adds");
  aic_memory_close(tm);
  aic_embedder_close(e);
  aic_close(s);

  fs::remove_all(root);
  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nall passed") << "\n";
  return g_fail ? 1 : 0;
}
