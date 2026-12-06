// io/esm_tokenizer against transformers' EsmTokenizer (tests/data/esm_tokenizer, scripts/make_esm_tokenizer_fixture.py):
// ESM-2 alphabet, a Nucleotide-Transformer style 6-mer vocabulary and a vocabulary of overlapping tokens that exercises the
// corners of the Trie. Every case compares ids, surface tokens, truncated ids and the no-special-token variant exactly.
// Also: refusal of bad vocabularies, the DNA k-mer behaviour spelled out, and a fuzz / timing pass over hostile input.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>

#include "io/esm_tokenizer.h"
#include "io/json.h"

using namespace aic;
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

static std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}

static void run_cases(const fs::path& dir, const char* file, const std::string& label) {
  const io::Json j = io::parse_json(io::read_file((dir / file).string()));
  const io::EsmTokenizer tok = io::EsmTokenizer::from_file((dir / j.get("vocab")->s).string());
  size_t n = 0, bad = 0, residues = 0;
  for (const io::Json& c : j.get("cases")->a) {
    const std::string& text = c.get("text")->s;
    const std::vector<int> ids = ints(*c.get("ids"));
    const int cut = static_cast<int>(c.get("cut")->n);
    const io::Json* jc = c.get("ids_cut");
    const std::vector<int> ids_cut = jc ? ints(*jc) : ids;
    bool ok = tok.encode(text) == ids && tok.encode(text, cut) == ids_cut;
    ok = ok && tok.encode(text, 0, false) == std::vector<int>(ids.begin() + 1, ids.end() - 1);
    if (const io::Json* t = c.get("tokens")) {
      std::vector<std::string> want;
      for (const io::Json& x : t->a) want.push_back(x.s);
      ok = ok && tok.tokenize(text) == want;
    }
    ++n;
    residues += ids.size();
    if (!ok && ++bad <= 3) std::cout << "      mismatch on case " << n - 1 << " (" << text.size() << " bytes, first bytes \"" << text.substr(0, 40) << "\")\n";
  }
  std::cout << "      " << n << " cases, " << residues << " ids\n";
  check(n >= 800 && bad == 0, label + ": ids, tokens, truncation and no-special variants equal transformers on every case (" + std::to_string(bad) + " differ)");
}

int main() {
  const fs::path dir = find_data("esm_tokenizer");
  check(!dir.empty(), "fixture tests/data/esm_tokenizer found");
  if (dir.empty()) return 1;

  std::cout << "[against transformers.EsmTokenizer]\n";
  run_cases(dir, "cases_esm2.json", "ESM-2 vocabulary");
  run_cases(dir, "cases_nt.json", "Nucleotide Transformer style 6-mer vocabulary");
  run_cases(dir, "cases_quirk.json", "overlapping-token vocabulary (Trie corners)");

  {
    const io::Json j = io::parse_json(io::read_file((dir / "cases_random_vocabs.json").string()));
    size_t n = 0, bad = 0;
    for (const io::Json& g : j.get("groups")->a) {
      std::vector<std::string> toks;
      for (const io::Json& t : g.get("tokens")->a) toks.push_back(t.s);
      const io::EsmTokenizer tk = io::EsmTokenizer::from_tokens(toks);
      for (const io::Json& c : g.get("cases")->a) { ++n; bad += tk.encode(c.get("text")->s) != ints(*c.get("ids")); }
    }
    std::cout << "      " << j.get("groups")->a.size() << " random vocabularies, " << n << " strings\n";
    check(n >= 3000 && bad == 0, "random overlapping vocabularies: ids equal transformers on every string (" + std::to_string(bad) + " differ)");
  }

  std::cout << "[ESM-2 alphabet]\n";
  const io::EsmTokenizer esm = io::EsmTokenizer::from_file((dir / "vocab_esm2.txt").string());
  check(esm.vocab_size() == 33 && esm.cls_id() == 0 && esm.pad_id() == 1 && esm.eos_id() == 2 && esm.unk_id() == 3 && esm.mask_id() == 32, "33 tokens, <cls>=0 <pad>=1 <eos>=2 <unk>=3 <mask>=32");
  check(esm.encode("MKTV") == std::vector<int>({0, 20, 15, 11, 7, 2}), "MKTV -> <cls> M K T V <eos>");
  check(esm.encode("MK<mask>TV") == std::vector<int>({0, 20, 15, 32, 11, 7, 2}), "<mask> inside the text is the mask token");
  check(esm.encode("MK <mask> TV") == esm.encode("MK<mask>TV") && esm.encode("MK\tT\nV") == esm.encode("MKTV"), "whitespace is dropped");
  check(esm.encode("mktv") == std::vector<int>({0, 3, 2}), "lower case is not folded: the word becomes one <unk>");
  check(esm.encode("") == std::vector<int>({0, 2}) && esm.encode("   ") == std::vector<int>({0, 2}), "empty text: <cls> <eos>");
  check(esm.encode("MKTVRQERLK", 5) == std::vector<int>({0, 20, 15, 11, 2}), "truncation keeps <cls>/<eos> and cuts residues");
  check(esm.encode("MKTVRQERLK", 1) == std::vector<int>({0, 2}), "max_length below 2 leaves only the specials (like HF)");
  const std::vector<char> st = esm.structural_ids();
  check(st[0] && st[1] && st[2] && !st[3] && !st[4] && !st[32], "pooling skips <cls>, <pad>, <eos> only");
  check(esm.token(4) == "L" && throws([&] { esm.token(33); }) && throws([&] { esm.token(-1); }), "token(id) is range checked");

  std::cout << "[DNA k-mers]\n";
  const io::EsmTokenizer nt = io::EsmTokenizer::from_file((dir / "vocab_nt.txt").string());
  check(nt.vocab_size() == 4107, "6 specials + 5 nucleotides + 4096 6-mers");
  const std::vector<std::string> want = {"ACGTAC", "G", "T", "A", "C"};
  check(nt.tokenize("ACGTACGTAC") == want, "ACGTACGTAC -> 6-mer ACGTAC then single nucleotide leftovers");
  check(nt.tokenize("ACGTACGTACGT") == std::vector<std::string>({"ACGTAC", "GTACGT"}), "non-overlapping 6-mers");
  check(nt.tokenize("ACGTNACGTA") == std::vector<std::string>({"A", "C", "G", "T", "N", "A", "C", "G", "T", "A"}), "an N breaks the 6-mer run");
  check(nt.encode("ACGTACGT", 0, false).size() == 3, "8 nucleotides = 1 six-mer + 2 singles");

  std::cout << "[vocabulary errors]\n";
  check(throws([&] { io::EsmTokenizer::from_text(""); }), "empty vocabulary");
  check(throws([&] { io::EsmTokenizer::from_text("<cls>\n<pad>\n<eos>\n<unk>\nA\n"); }), "missing <mask>");
  check(throws([&] { io::EsmTokenizer::from_text("<cls>\n<pad>\n<eos>\n<unk>\n<mask>\n" + std::string(100, 'A') + "\n"); }), "a 100-character token is refused (bounded matching cost)");
  check(throws([&] { io::EsmTokenizer::from_file((dir / "nonexistent.txt").string()); }), "missing file");
  check(io::EsmTokenizer::from_text("<cls>\r\n<pad>\r\n<eos>\r\n<unk>\r\n<mask>\r\nA\r\n").vocab_size() == 6, "CRLF line ends");
  {
    const io::EsmTokenizer dup = io::EsmTokenizer::from_text("<cls>\n<pad>\n<eos>\n<unk>\n<mask>\nA\nA\n");
    check(dup.encode("A", 0, false) == std::vector<int>({6}), "a duplicated token keeps its last id (Python dict semantics)");
  }

  std::cout << "[hostile input: no crash, no hang]\n";
  std::mt19937_64 rng(42);
  size_t calls = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < 4000; ++it) {
    std::string s(rng() % 400, '\0');
    for (char& ch : s) ch = static_cast<char>(rng() & 0xFF);  // raw bytes: invalid UTF-8 included
    for (const io::EsmTokenizer* tk : {&esm, &nt}) { (void)tk->encode(s); (void)tk->encode(s, 16); ++calls; }
  }
  for (int it = 0; it < 500; ++it) {
    std::string v(rng() % 300, '\0');
    for (char& ch : v) ch = "<>cls\npadeosukmA \r\t\xff\xc3"[rng() % 22];
    try { (void)io::EsmTokenizer::from_text(v); } catch (const std::exception&) {}
  }
  const std::string lt(1000000, '<');
  (void)esm.encode(lt);
  std::string partial;
  for (int i = 0; i < 100000; ++i) partial += "<mas";
  (void)esm.encode(partial);
  const std::string dna(2000000, 'A');
  check(nt.encode(dna).size() == 2 + (2000000 / 6) + (2000000 % 6), "2 million nucleotides tokenise to the expected number of tokens");
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "      " << calls * 2 << " random-byte encodes + megabyte-sized adversarial texts in " << secs << " s\n";
  check(secs < 30.0, "hostile input finishes quickly");

  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nall passed") << "\n";
  return g_fail ? 1 : 0;
}
