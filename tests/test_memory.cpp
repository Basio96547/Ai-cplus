// CPU-only tests for the semantic memory store (engine/memory.*): insertion, replacement, cosine search,
// removal, persistence and rejection of damaged files.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "engine/memory.h"

using aic::engine::MemoryIndex;
static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
static std::string tmp(const std::string& name) {
  auto p = std::filesystem::temp_directory_path() / "aic_test_memory";
  std::filesystem::create_directories(p);
  return (p / name).string();
}
static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void spit(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

int main() {
  std::cout << "[memory]\n";
  MemoryIndex m(3);
  m.add("a", "الرياضة", {1, 0, 0});
  m.add("b", "الاقتصاد", {0, 1, 0});
  m.add("c", "mixed", {1, 1, 0});
  check(m.size() == 3 && m.contains("b") && !m.contains("z"), "add / contains");

  auto hits = m.search({1, 0.1f, 0}, 2);
  check(hits.size() == 2 && hits[0].id == "a" && hits[1].id == "c", "nearest first");
  check(hits[0].text == "الرياضة" && hits[0].score > hits[1].score, "text and scores returned, descending");
  check(std::fabs(m.search({5, 0, 0}, 1)[0].score - 1.0f) < 1e-6f, "cosine ignores the query length");
  check(m.search({0, 0, 1}, 10).size() == 3, "k larger than the index returns everything");
  check(m.search({1, 0, 0}, 0).empty(), "k = 0 returns nothing");
  check(m.search({1, 0, 0}, 10, 0.5f).size() == 2, "min_score filters weak hits");
  check(MemoryIndex(3).search({1, 0, 0}, 5).empty(), "empty index");

  m.add("b", "الاقتصاد (جديد)", {1, 0.01f, 0});
  hits = m.search({1, 0, 0}, 3);
  check(m.size() == 3 && hits[0].score > 0.999f && (hits[0].id == "a" || hits[0].id == "b"), "same id replaces text and vector");
  check(hits[0].id == "a" && hits[1].id == "b", "equal-ish scores keep a stable order (insertion order wins ties)");

  MemoryIndex t(2);
  t.add("x", "1", {1, 0});
  t.add("y", "2", {1, 0});
  t.add("z", "3", {1, 0});
  hits = t.search({1, 0}, 3);
  check(hits[0].id == "x" && hits[1].id == "y" && hits[2].id == "z", "exact ties keep insertion order");

  check(t.remove("y") && !t.remove("y") && t.size() == 2, "remove");
  hits = t.search({1, 0}, 5);
  check(hits.size() == 2 && hits[0].id == "x" && hits[1].id == "z" && t.contains("z"), "rows after a removal stay addressable");
  t.add("y", "again", {0, 1});
  check(t.search({0, 1}, 1)[0].id == "y", "an id can be re-added after removal");
  t.clear();
  check(t.size() == 0 && !t.contains("x"), "clear");

  check(throws([&] { m.add("w", "t", {1, 2}); }), "wrong dimension rejected");
  check(throws([&] { m.add("w", "t", {0, 0, 0}); }), "all-zero vector rejected");
  check(throws([&] { m.add("w", "t", {1, NAN, 0}); }), "NaN rejected");
  check(throws([&] { m.add("w", "t", {1, INFINITY, 0}); }), "infinity rejected");
  check(throws([&] { m.search({1, 0}, 1); }), "query of the wrong dimension rejected");
  check(!m.contains("w") && m.size() == 3, "a rejected add changes nothing");
  check(throws([] { MemoryIndex bad(0); }) && throws([] { MemoryIndex bad(65537); }), "dimension bounds");

  // persistence
  const std::string path = tmp("m.bin");
  MemoryIndex p(4);
  p.set_tag("multilingual-e5-small|384|prefix");
  p.add("id/1", "نص عربي مع emoji 😀 و\nسطر جديد", {0.1f, -2.0f, 3.5f, 0.25f});
  p.add("", "empty id is allowed", {1, 1, 1, 1});
  p.add("long", std::string(100000, 'x'), {0, 0, 0, 7});
  p.save(path);
  check(!std::filesystem::exists(path + ".tmp"), "no temporary file left behind");
  MemoryIndex q = MemoryIndex::load(path);
  check(q.dim() == 4 && q.size() == 3 && q.contains("") && q.contains("id/1"), "load: size, ids");
  check(q.tag() == "multilingual-e5-small|384|prefix" && MemoryIndex(2).tag().empty(), "the model tag round-trips (empty by default)");
  auto h1 = p.search({0.1f, -2.0f, 3.5f, 0.25f}, 3), h2 = q.search({0.1f, -2.0f, 3.5f, 0.25f}, 3);
  bool same = h1.size() == h2.size();
  for (size_t i = 0; same && i < h1.size(); ++i) same = h1[i].id == h2[i].id && h1[i].text == h2[i].text && h1[i].score == h2[i].score;
  check(same, "save -> load gives identical search results (text, UTF-8, scores)");
  q.add("more", "t", {1, 0, 0, 0});
  q.save(path);
  check(MemoryIndex::load(path).size() == 4, "saving over an existing file replaces it");
  MemoryIndex(2).save(path);
  check(MemoryIndex::load(path).size() == 0, "an empty index round-trips");

  // damaged files must throw, never crash or allocate wildly
  p.save(path);
  const std::string good = slurp(path);
  check(throws([&] { MemoryIndex::load(tmp("does_not_exist.bin")); }), "missing file");
  spit(path, "");
  check(throws([&] { MemoryIndex::load(path); }), "empty file");
  spit(path, "NOTAMEMORYFILE...............");
  check(throws([&] { MemoryIndex::load(path); }), "wrong magic");
  bool all_truncations_throw = true;
  for (size_t cut : {size_t(5), size_t(8), size_t(11), size_t(19), size_t(30), size_t(60), good.size() / 2, good.size() - 1}) {
    spit(path, good.substr(0, cut));
    all_truncations_throw = all_truncations_throw && throws([&] { MemoryIndex::load(path); });
  }
  check(all_truncations_throw, "every truncation point is rejected");
  std::string huge = good;
  const size_t count_at = 8 + 4 + 4 + std::string("multilingual-e5-small|384|prefix").size();
  for (int i = 0; i < 8; ++i) huge[count_at + static_cast<size_t>(i)] = static_cast<char>(0xFF);  // count = 2^64-1
  spit(path, huge);
  check(throws([&] { MemoryIndex::load(path); }), "absurd item count rejected without allocating");
  std::string baddim = good;
  baddim[8] = baddim[9] = baddim[10] = baddim[11] = 0;  // dim = 0
  spit(path, baddim);
  check(throws([&] { MemoryIndex::load(path); }), "dimension 0 rejected");
  std::string biglen = good;
  for (int i = 0; i < 4; ++i) biglen[count_at + 8 + static_cast<size_t>(i)] = static_cast<char>(0xFF);  // first id length = 4 GB
  std::string bigtag = good;
  for (int i = 0; i < 4; ++i) bigtag[12 + static_cast<size_t>(i)] = static_cast<char>(0xFF);  // tag length = 4 GB
  spit(path, bigtag);
  check(throws([&] { MemoryIndex::load(path); }), "absurd tag length rejected");
  spit(path, biglen);
  check(throws([&] { MemoryIndex::load(path); }), "absurd string length rejected");
  spit(path, good + "x");
  check(throws([&] { MemoryIndex::load(path); }), "trailing bytes rejected");
  std::string nan = good;
  const uint32_t qnan = 0x7FC00000u;  // first item's first value -> NaN
  const size_t first_val = count_at + 8 + 4 + std::string("id/1").size() + 4 + std::string("نص عربي مع emoji 😀 و\nسطر جديد").size();
  for (int i = 0; i < 4; ++i) nan[first_val + static_cast<size_t>(i)] = static_cast<char>((qnan >> (8 * i)) & 0xFF);
  spit(path, nan);
  check(throws([&] { MemoryIndex::load(path); }), "a stored NaN is rejected");
  spit(path, good);
  check(MemoryIndex::load(path).size() == 3, "the untouched copy still loads");

  // scale: 20000 items add, search and save in reasonable time
  MemoryIndex big(64);
  std::vector<float> v(64);
  for (int i = 0; i < 20000; ++i) {
    for (int j = 0; j < 64; ++j) v[static_cast<size_t>(j)] = std::sin(static_cast<float>(i * 31 + j * 7)) + 0.001f * static_cast<float>(j);
    big.add("k" + std::to_string(i), "t", v);
  }
  auto bh = big.search(v, 3);
  check(big.size() == 20000 && bh[0].id == "k19999" && bh[0].score > 0.9999f, "20000 items: the exact vector is its own nearest neighbour");

  std::cout << (g_fail ? "\nSOME MEMORY TESTS FAILED\n" : "\nALL MEMORY TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
