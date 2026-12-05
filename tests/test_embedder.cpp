// aic:gpu
// End-to-end test of the sentence embedder: text -> Unigram tokenizer -> embedding rows read from the checkpoint ->
// BERT graph on the OpenCL executor -> pooled vector. Reference vectors come from the float64 numpy encoder fed with the ids of
// Hugging Face's Rust tokenizers (tests/data/embed_tiny, scripts/make_embed_fixture.py). Needs an OpenCL device; exits 2 without one.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "engine/embed.h"
#include "engine/semantic_memory.h"
#include "io/json.h"
#include "io/safetensors.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

static fs::path find_data(const char* name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  return {};
}

struct Case {
  std::string text, prefix;
  std::vector<float> pooled, pooled_l2;
};

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; }
  return d / std::sqrt(na * nb);
}
static double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

// A model folder: the fixture's config + weights, the XLM-R-layout tokenizer.json of tests/data/unigram_tiny.
static std::string make_model(const std::string& root, const std::string& name, const fs::path& embed, const fs::path& tokenizer) {
  const std::string d = root + "/" + name;
  fs::create_directories(d);
  fs::copy_file(embed / "config.json", d + "/config.json", fs::copy_options::overwrite_existing);
  fs::copy_file(embed / "model.safetensors", d + "/model.safetensors", fs::copy_options::overwrite_existing);
  fs::copy_file(tokenizer / "tokenizer.json", d + "/tokenizer.json", fs::copy_options::overwrite_existing);
  return d;
}

// Rewrites the checkpoint's tensor names: optional prefix, and old-style gamma/beta names for LayerNorm.
static void rename_tensors(const std::string& path, const std::string& prefix, bool legacy_ln) {
  const io::SafetensorsFile st(path);
  std::vector<std::pair<std::string, Tensor>> out;
  for (const auto& [name, info] : st.tensors()) {
    std::string n = name;
    if (legacy_ln && n.find("LayerNorm") != std::string::npos) {
      if (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) n = n.substr(0, n.size() - 7) + ".gamma";
      else if (n.size() > 5 && n.compare(n.size() - 5, 5, ".bias") == 0) n = n.substr(0, n.size() - 5) + ".beta";
    }
    out.emplace_back(prefix + n, st.load(name));
  }
  io::write_safetensors(path, out);
}

int main() {
  const fs::path embed = find_data("embed_tiny"), tokenizer = find_data("unigram_tiny");
  check(!embed.empty() && !tokenizer.empty(), "fixtures tests/data/embed_tiny and unigram_tiny found");
  if (embed.empty() || tokenizer.empty()) return 1;
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(open_session());
  } catch (const std::exception& e) {
    std::cout << "No OpenCL device: " << e.what() << "\n";
    return 2;
  }

  const io::Json j = io::parse_json(io::read_file((embed / "expected.json").string()));
  const int max_len = static_cast<int>(j.num("max_len", 0));
  std::vector<Case> cases;
  for (const io::Json& c : j.get("cases")->a) {
    Case k;
    k.text = c.get("text")->s;
    k.prefix = c.get("prefix")->s;
    for (const io::Json& v : c.get("pooled")->a) k.pooled.push_back(static_cast<float>(v.n));
    for (const io::Json& v : c.get("pooled_l2")->a) k.pooled_l2.push_back(static_cast<float>(v.n));
    cases.push_back(std::move(k));
  }
  check(cases.size() >= 25 && max_len == 32, "expected.json holds the cases");

  const std::string root = (fs::temp_directory_path() / "aic_test_embedder").string();
  fs::remove_all(root);
  const std::string dir = make_model(root, "plain", embed, tokenizer);
  EmbedOptions opt;
  opt.max_len = max_len;
  Embedder emb(*session, dir, opt);
  check(emb.dim() == 32 && emb.max_len() == 32, "dimension and effective max_len");
  std::cout << "[text -> vector against the reference]\n";
  // the unprefixed texts as one call, the prefixed ones as a second call
  std::vector<std::string> plain, prefixed;
  std::vector<const Case*> plain_cases, prefixed_cases;
  for (const Case& c : cases) (c.prefix.empty() ? plain : prefixed).push_back(c.text), (c.prefix.empty() ? plain_cases : prefixed_cases).push_back(&c);
  const auto v_plain = emb.embed(plain, "");
  const auto v_pref = emb.embed(prefixed, "query: ");
  check(v_plain.size() == plain.size() && v_pref.size() == prefixed.size(), "one vector per text");
  double worst_cos = 1, worst_abs = 0;
  bool unit = true;
  for (size_t i = 0; i < v_plain.size(); ++i) {
    worst_cos = std::min(worst_cos, cosine(v_plain[i], plain_cases[i]->pooled_l2));
    worst_abs = std::max(worst_abs, max_abs(v_plain[i], plain_cases[i]->pooled_l2));
    unit = unit && std::fabs(cosine(v_plain[i], v_plain[i]) - 1.0) < 1e-9;
  }
  for (size_t i = 0; i < v_pref.size(); ++i) {
    worst_cos = std::min(worst_cos, cosine(v_pref[i], prefixed_cases[i]->pooled_l2));
    worst_abs = std::max(worst_abs, max_abs(v_pref[i], prefixed_cases[i]->pooled_l2));
  }
  std::cout << "      worst cosine to reference " << worst_cos << ", worst abs error " << worst_abs << "\n";
  check(worst_cos > 0.9999, "every vector points the way the reference does (cosine > 0.9999)");
  check(worst_abs < 2e-3, "and matches component-wise (frozen weights may be stored in half precision on the GPU)");
  check(unit, "vectors are unit length");
  check(max_abs(v_pref[0], v_plain[0]) > 1e-3, "the query: prefix really changes the vector");

  std::cout << "[batching]\n";
  // the same text alone, and in the middle of a batch of different lengths, gives the same vector
  const auto alone = emb.embed({plain[7]}, "");
  const auto again = emb.embed(plain, "");
  check(max_abs(alone[0], v_plain[7]) < 1e-5 && max_abs(again[7], v_plain[7]) < 1e-5, "result does not depend on the other texts in the call");
  check(emb.embed({}, "").empty(), "no texts: no vectors");
  const std::string huge(20000, 'x');
  const auto cut = emb.embed({huge}, "");
  check(cut.size() == 1 && cut[0].size() == 32, "a very long text is cut to max_len, not rejected");
  EmbedOptions raw = opt;
  raw.normalize = false;
  Embedder emb_raw(*session, dir, raw);
  const auto r = emb_raw.embed({plain[3]}, "");
  double n2 = 0;
  for (float x : r[0]) n2 += static_cast<double>(x) * x;
  check(std::fabs(n2 - 1.0) > 1e-3 && cosine(r[0], v_plain[3]) > 0.9999, "normalize=false keeps the raw mean vector (same direction)");

  std::cout << "[checkpoint naming]\n";
  const std::string d_pref = make_model(root, "prefixed", embed, tokenizer);
  rename_tensors(d_pref + "/model.safetensors", "bert.", false);
  Embedder e_pref(*session, d_pref, opt);
  check(cosine(e_pref.embed({plain[5]}, "")[0], v_plain[5]) > 0.99999, "bert.-prefixed tensor names");
  const std::string d_legacy = make_model(root, "legacy", embed, tokenizer);
  rename_tensors(d_legacy + "/model.safetensors", "", true);
  Embedder e_legacy(*session, d_legacy, opt);
  check(cosine(e_legacy.embed({plain[5]}, "")[0], v_plain[5]) > 0.99999, "old LayerNorm gamma/beta tensor names");
  check(emb.tag() != e_pref.tag(), "tag identifies the checkpoint (size and folder)");

  std::cout << "[errors]\n";
  check(throws([&] { Embedder(*session, root + "/nonexistent", opt); }), "missing folder");
  const std::string d_small = make_model(root, "smallvocab", embed, tokenizer);
  {
    // a checkpoint whose embedding table has fewer rows than the tokenizer has ids
    const io::SafetensorsFile st(d_small + "/model.safetensors");
    std::vector<std::pair<std::string, Tensor>> out;
    for (const auto& [name, info] : st.tensors()) {
      Tensor t = st.load(name);
      if (name.find("word_embeddings") != std::string::npos) {
        const std::vector<int> rows = {0, 1, 2, 3, 4, 5, 6, 7};
        t = st.load_rows(name, rows);
      }
      out.emplace_back(name, std::move(t));
    }
    io::write_safetensors(d_small + "/model.safetensors", out);
  }
  check(throws([&] { Embedder(*session, d_small, opt); }), "tokenizer with more ids than embedding rows is refused");
  EmbedOptions bad = opt;
  bad.max_len = 2;
  check(throws([&] { Embedder(*session, dir, bad); }), "max_len below 3 is refused");

  std::cout << "[semantic memory on top of the embedder]\n";
  MemoryOptions mo;
  mo.path = root + "/memory.bin";
  mo.query_prefix = "";
  mo.passage_prefix = "";
  {
    SemanticMemory mem(emb, mo);
    std::vector<SemanticMemory::Item> items;
    for (size_t i = 0; i < plain.size(); ++i) items.push_back({"id" + std::to_string(i), plain[i]});
    mem.add(items);
    check(mem.size() == items.size(), "all texts stored");
    int hits = 0;
    for (size_t i = 0; i < plain.size(); ++i) {
      const auto res = mem.search(plain[i], 1);
      hits += (!res.empty() && res[0].id == "id" + std::to_string(i));
    }
    check(hits >= static_cast<int>(plain.size()) - 2, "a text finds itself first (duplicates in the fixture excepted)");
  }
  {
    SemanticMemory reopened(emb, mo);  // reload from disk, same embedder tag
    check(reopened.size() == plain.size(), "memory reloads from disk");
    check(throws([&] { SemanticMemory other(e_pref, mo); }), "a memory built by another checkpoint is refused");
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nall passed") << "\n";
  return g_fail ? 1 : 0;
}
