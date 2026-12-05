// CPU-only tests for engine/semantic_memory with a fake embedder (hashed character trigrams): ranking, prefixes,
// batching, persistence, model-change detection, re-indexing, atomic adds, and a failing embedder.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "engine/semantic_memory.h"

using namespace aic::engine;
static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

// Texts that share character trigrams get similar vectors: enough to test ranking without a model.
struct FakeEmbedder : TextEmbedder {
  std::string name = "fake-v1";
  int d = 64;
  mutable int calls = 0, texts_seen = 0;
  std::vector<std::string> prefixes_seen;
  bool fail = false, wrong_count = false;
  int dim() const override { return d; }
  std::string tag() const override { return name + "|" + std::to_string(d); }
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string& prefix) override {
    ++calls;
    texts_seen += static_cast<int>(texts.size());
    prefixes_seen.push_back(prefix);
    if (fail) throw std::runtime_error("embedder failed");
    std::vector<std::vector<float>> out;
    for (const std::string& t : texts) {
      std::vector<float> v(static_cast<size_t>(d), 0.0f);
      const std::string s = t;  // the prefix is deliberately NOT mixed into the vector: only recorded
      for (size_t i = 0; i + 2 < s.size() + 2; ++i) {
        const std::string g = s.substr(i, 3);
        size_t h = 1469598103934665603ull;
        for (unsigned char c : g) h = (h ^ c) * 1099511628211ull;
        v[h % static_cast<size_t>(d)] += 1.0f;
      }
      out.push_back(v);
    }
    if (wrong_count && !out.empty()) out.pop_back();
    return out;
  }
};

static std::string tmp(const std::string& n) {
  auto p = std::filesystem::temp_directory_path() / "aic_test_semantic";
  std::filesystem::create_directories(p);
  return (p / n).string();
}

int main() {
  std::cout << "[semantic memory]\n";
  FakeEmbedder e;
  MemoryOptions o;
  o.query_prefix = "query: ";
  o.passage_prefix = "passage: ";
  SemanticMemory m(e, o);
  m.add({{"1", "الاقتصاد العالمي ينمو بسرعة هذا العام"}, {"2", "فاز الفريق بكأس الدوري بعد مباراة مثيرة"}, {"3", "the central bank raised interest rates again"}, {"4", "new phone chip speeds up machine learning"}});
  check(m.size() == 4 && m.contains("3"), "four items stored");
  auto hits = m.search("الفريق فاز بالكأس في المباراة", 2);
  check(hits.size() == 2 && hits[0].id == "2", "an Arabic question finds the Arabic sports sentence first");
  hits = m.search("bank interest rates", 1);
  check(hits.size() == 1 && hits[0].id == "3" && hits[0].text == "the central bank raised interest rates again", "an English question finds the English sentence, with its text");
  check(e.prefixes_seen.front() == "passage: " && e.prefixes_seen.back() == "query: ", "texts are embedded with the passage prefix, questions with the query prefix");
  check(m.search("anything", 0).empty() && SemanticMemory(e, MemoryOptions()).search("x", 3).empty(), "k = 0 and an empty memory return nothing (the empty one does not even call the embedder)");

  // batching
  FakeEmbedder e2;
  MemoryOptions ob;
  ob.batch = 3;
  SemanticMemory mb(e2, ob);
  std::vector<SemanticMemory::Item> many;
  for (int i = 0; i < 10; ++i) many.push_back({"id" + std::to_string(i), "text number " + std::to_string(i)});
  mb.add(many);
  check(mb.size() == 10 && e2.calls == 4 && e2.texts_seen == 10, "10 texts with batch 3 -> 4 embedder calls, each text embedded once");

  // replacement + removal
  m.add({{"3", "حرارة الهاتف ترتفع أثناء التدريب"}});
  check(m.size() == 4 && m.search("حرارة الهاتف", 1)[0].id == "3", "adding an existing id replaces its text and vector");
  check(m.remove("3") && !m.remove("3") && m.size() == 3, "remove");

  // failing embedder leaves the memory unchanged
  e.fail = true;
  check(throws([&] { m.add({{"x", "new"}}); }) && m.size() == 3 && !m.contains("x"), "an embedder failure changes nothing");
  e.fail = false;
  e.wrong_count = true;
  check(throws([&] { m.add({{"x", "a"}, {"y", "b"}}); }) && m.size() == 3, "a wrong number of vectors is rejected");
  e.wrong_count = false;
  check(throws([&] { m.add({{"x", "fine text"}, {"y", ""}, {"x2", "other text"}}); }) && m.size() == 3 && !m.contains("x") && !m.contains("x2"),
        "a text the embedder maps to a zero vector is rejected and the whole batch is not applied");

  // persistence
  const std::string path = tmp("mem.bin");
  std::remove(path.c_str());
  MemoryOptions op;
  op.path = path;
  op.passage_prefix = "passage: ";
  {
    FakeEmbedder ea;
    SemanticMemory p(ea, op);
    p.add({{"a", "hello world"}, {"b", "مرحبا بالعالم"}});
    check(std::filesystem::exists(path), "autosave wrote the file");
  }
  {
    FakeEmbedder eb;
    SemanticMemory p(eb, op);
    check(p.size() == 2 && eb.calls == 0 && p.search("hello world", 1)[0].id == "a", "reopening restores the memory without embedding anything");
    p.remove("a");
  }
  {
    FakeEmbedder ec;
    SemanticMemory p(ec, op);
    check(p.size() == 1 && p.contains("b"), "a removal was saved");
  }
  MemoryOptions off = op;
  off.autosave = false;
  {
    FakeEmbedder ed;
    SemanticMemory p(ed, off);
    p.add({{"zzz", "not saved"}});
  }
  {
    FakeEmbedder ee;
    SemanticMemory p(ee, op);
    check(!p.contains("zzz"), "autosave off: nothing written until save() is called");
  }

  // a different model / dimension / passage prefix is detected
  {
    FakeEmbedder other;
    other.name = "fake-v2";
    check(throws([&] { SemanticMemory p(other, op); }), "a memory made by another model is refused");
    FakeEmbedder wide;
    wide.d = 96;
    check(throws([&] { SemanticMemory p(wide, op); }), "a different dimension is refused");
    MemoryOptions p2 = op;
    p2.passage_prefix = "";
    FakeEmbedder same;
    check(throws([&] { SemanticMemory p(same, p2); }), "a different passage prefix is refused");
    SemanticMemory p(other, op, true);
    check(p.size() == 1 && p.contains("b") && p.tag().find("fake-v2") != std::string::npos && other.texts_seen == 1, "re-indexing on mismatch embeds the stored texts with the new model");
  }
  {
    FakeEmbedder other;
    other.name = "fake-v2";
    SemanticMemory p(other, op);
    check(p.size() == 1 && other.calls == 0, "after re-indexing the file belongs to the new model");
    other.calls = 0;
    p.reindex();
    check(p.size() == 1 && other.calls == 1, "reindex() embeds every stored text again");
    p.clear();
    check(p.size() == 0 && SemanticMemory(other, op).size() == 0, "clear is saved");
  }
  // damaged file
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << "garbage";
  }
  FakeEmbedder ef;
  check(throws([&] { SemanticMemory p(ef, op); }) && throws([&] { SemanticMemory p(ef, op, true); }), "a damaged file is refused, even with re-indexing (never silently replaced)");

  std::cout << (g_fail ? "\nSOME SEMANTIC MEMORY TESTS FAILED\n" : "\nALL SEMANTIC MEMORY TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
