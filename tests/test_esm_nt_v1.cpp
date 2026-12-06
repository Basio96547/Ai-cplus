// The real Nucleotide Transformer v1 layout and the end-token policy, against transformers (scripts/make_esm_nt_fixture.py):
//   * tests/data/esm/nt_v1: vocab.txt of 4107 lines over a 4105-row embedding table (<eos> and <bos> have no row), "eos_token": null in
//     tokenizer_config.json, absolute positions, token dropout. AutoTokenizer + EsmModel are the reference: ids, hidden states, mean over
//     residues and <cls> vector, at the 1000-token limit (<cls> + 999 residues; no <eos> takes a slot) and beyond it.
//   * tests/data/esm_tokenizer/eos_policy.json: what EsmTokenizer.from_pretrained appends for every combination of eos_token in
//     tokenizer_config.json / special_tokens_map.json.
//   * tests/data/esm/rotary_smallpos: a rotary model whose config says max_position_embeddings 130; EsmModel runs 202 tokens on it.
// Also the refusals around it (a vocabulary that does not belong to the table, a text that spells out <bos>) and the random NT v1 writer.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>

#include "engine/esm_engine.h"
#include "esm_fixture.h"
#include "io/esm_tokenizer.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
template <class F> static std::string message_of(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}

static std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}
static std::vector<float> floats(const io::Json& a) {
  std::vector<float> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<float>(x.n));
  return v;
}
static double diff(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < got.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(got[i]) - want[i]));
  return m;
}
static double diff(const Tensor& got, const std::vector<float>& want) { return diff(std::vector<float>(got.data(), got.data() + got.numel()), want); }

static void write_text(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
}
static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---- 1. the tokenizer of the real layout ------------------------------------------------------------------------------------------------

static void tokenizer_tests(const std::string& dir) {
  std::cout << "[tokenizer on the real Nucleotide Transformer v1 vocab.txt]\n";
  const io::EsmTokenizer tok = io::EsmTokenizer::from_dir(dir);
  check(fs::file_size(dir + "/vocab.txt") == 28718 && tok.vocab_size() == 4107, "vocab.txt is the real 28718 bytes / 4107 tokens");
  check(tok.unk_id() == 0 && tok.pad_id() == 1 && tok.mask_id() == 2 && tok.cls_id() == 3, "<unk>=0 <pad>=1 <mask>=2 <cls>=3, not the ESM-2 order");
  check(tok.token(4) == "AAAAAA" && tok.token(4099) == "GGGGGG" && tok.token(4100) == "A" && tok.token(4104) == "N" && tok.token(4105) == "<eos>" && tok.token(4106) == "<bos>", "4096 6-mers in A,T,C,G order, then A T C G N <eos> <bos>");
  check(!tok.has_eos() && tok.eos_id() == -1 && tok.num_specials() == 1, "\"eos_token\": null in tokenizer_config.json: no end token is appended");
  check(tok.encode("ACGTACGTACGTN") == std::vector<int>({3, 726, 3377, 4104}), "ACGTACGTACGTN -> <cls> ACGTAC GTACGT N, no <eos> (what AutoTokenizer gives)");
  check(tok.encode("") == std::vector<int>({3}) && tok.encode("ACGTAC", 1) == std::vector<int>({3}), "an empty text is just <cls>; max_length 1 leaves only <cls>");
  const std::vector<char> st = tok.structural_ids();
  check(st[3] && st[1] && st[4105] && !st[0] && !st[2] && !st[4104], "pooling skips <cls>, <pad> and a literal <eos>, nothing else");

  const io::Json j = io::parse_json(io::read_file(dir + "/tokenizer_cases.json"));
  size_t n = 0, bad = 0;
  for (const io::Json& c : j.get("cases")->a) {
    const std::string& text = c.get("text")->s;
    const int cut = static_cast<int>(c.get("cut")->n);
    ++n;
    const bool ok = tok.encode(text) == ints(*c.get("ids")) && tok.encode(text, cut) == ints(*c.get("ids_cut"));
    if (!ok && ++bad <= 3) std::cout << "      mismatch on case " << n - 1 << " (\"" << text.substr(0, 40) << "\", cut " << cut << ")\n";
  }
  check(n == 300 && bad == 0, "300 random DNA strings (N, spaces, lower case, <mask>, literal <eos> / <bos>): ids and truncated ids equal AutoTokenizer (" + std::to_string(bad) + " differ)");
}

// ---- 2. the engine on the real layout ---------------------------------------------------------------------------------------------------

static void engine_tests(const std::string& dir) {
  std::cout << "[engine on the real Nucleotide Transformer v1 layout vs transformers]\n";
  EsmEngine eng(dir, esm_cpu_backend());  // loads at all: the vocabulary has two lines more than the table has rows
  const nn::EsmConfig& c = eng.config();
  check(c.vocab == 4105 && eng.tokenizer().vocab_size() == 4107 && !c.rotary && c.token_dropout && c.mask_id == 2 && eng.max_tokens() == 1000, "4105-row table under a 4107-token vocabulary, absolute positions, token dropout, 1000 tokens per row");
  const io::Json j = io::parse_json(io::read_file(dir + "/expected.json"));
  const size_t H = static_cast<size_t>(j.num("hidden", 0));
  double e_mean = 0, e_cls = 0, e_res = 0;
  bool ids_ok = true, shapes = true;
  std::vector<std::string> texts;
  std::vector<const io::Json*> cases;
  for (const io::Json& cs : j.get("cases")->a) { texts.push_back(cs.get("text")->s); cases.push_back(&cs); }
  const auto mean = eng.embed(texts, nn::EsmPool::MeanResidues, true);
  const auto cls = eng.embed(texts, nn::EsmPool::Cls, false);
  for (size_t i = 0; i < texts.size(); ++i) {
    const std::vector<int> ids = ints(*cases[i]->get("ids"));  // <cls> + residues, as AutoTokenizer builds it
    ids_ok = ids_ok && eng.encode_residues(texts[i]) == std::vector<int>(ids.begin() + 1, ids.end());
    const size_t nres = ids.size() - 1;
    const std::vector<float> hidden = floats(*cases[i]->get("hidden"));
    shapes = shapes && mean[i].tokens == static_cast<int>(nres) && !mean[i].truncated && mean[i].residues.numel() == nres * H && hidden.size() == (nres + 1) * H;
    e_mean = std::max(e_mean, diff(mean[i].pooled, floats(*cases[i]->get("mean"))));
    e_cls = std::max(e_cls, diff(cls[i].pooled, floats(*cases[i]->get("cls"))));
    if (shapes) e_res = std::max(e_res, diff(mean[i].residues, std::vector<float>(hidden.begin() + static_cast<std::ptrdiff_t>(H), hidden.end())));
  }
  check(ids_ok && shapes, "the engine's token ids are AutoTokenizer's minus <cls>; token counts and per-residue shapes agree");
  check(e_mean < 2e-4, "mean over residues equals EsmModel on AutoTokenizer's row (max error " + std::to_string(e_mean) + ")");
  check(e_cls < 2e-4, "<cls> vector equals EsmModel (max error " + std::to_string(e_cls) + ")");
  check(e_res < 2e-4, "per-residue hidden states equal EsmModel (max error " + std::to_string(e_res) + ")");

  // the row limit: tokenizer max_length 1000 = <cls> + 999 residues; no <eos> costs a slot
  EsmOptions opt;
  bool long_ok = true;
  std::string why;
  for (const io::Json& b : j.get("long")->a) {
    const std::string& text = b.get("text")->s;
    const int hf_len = static_cast<int>(b.num("ids_len", 0)), full = static_cast<int>(b.num("full_len", 0));
    const auto r = eng.embed({text}, nn::EsmPool::MeanResidues, false);
    const auto rc = eng.embed({text}, nn::EsmPool::Cls, false);
    const bool cut = full > 1000;
    const bool this_ok = hf_len == std::min(full, 1000) && r[0].tokens == hf_len - 1 && r[0].truncated == cut && r[0].original_tokens == full - 1 &&
                         diff(r[0].pooled, floats(*b.get("mean"))) < 2e-4 && diff(rc[0].pooled, floats(*b.get("cls"))) < 2e-4;
    if (!this_ok) why += " [" + std::to_string(text.size()) + " nt: engine " + std::to_string(r[0].tokens) + " residues, HF row " + std::to_string(hf_len) + " tokens]";
    long_ok = long_ok && this_ok;
  }
  check(long_ok, "at and beyond 1000 tokens (999 residues fit, more are cut to 999) the engine equals EsmModel on AutoTokenizer(truncation=True, max_length=1000)" + why);
  (void)opt;

  // a batch of several rows equals each row alone (no <eos> / padding leakage)
  double worst = 0;
  const auto together = eng.embed(texts);
  for (size_t i = 0; i < texts.size(); ++i) worst = std::max(worst, diff(together[i].pooled, eng.embed({texts[i]})[0].pooled));
  check(worst < 2e-5, "a row embedded alone equals the same row in a mixed batch (" + std::to_string(worst) + ")");
  const auto lower = eng.embed({"acgtacgtacgtn"});
  check(diff(lower[0].pooled, mean[0].pooled) == 0.0, "lower-case DNA is folded to the vocabulary's upper case");

  // tokens the table has no row for
  check(throws([&] { eng.embed({"ACGTAC<bos>ACGT"}); }) && throws([&] { eng.embed({"<eos>"}); }) && throws([&] { eng.encode_residues("ACGT<eos>"); }), "a text that spells out <eos> or <bos> (no embedding row) is refused, not read outside the table");
  const std::string m = message_of([&] { eng.embed({"ACGT<bos>"}); });
  check(m.find("<bos>") != std::string::npos && m.find("4106") != std::string::npos && m.find("4105") != std::string::npos, "the refusal names the token, its id and the table size: " + m);
  check(eng.embed({"ACGTAC<mask>ACGTAC"})[0].tokens == 3, "<mask> (id 2, inside the table) is an ordinary token");
  check(throws([&] { eng.score_variants("ACGTACGT", {"A1C"}); }), "variant scoring stays refused for the 6-mer vocabulary");

  // the tag records the end-token policy
  check(eng.tag().find("|noeos|") != std::string::npos && eng.tag().find("nt_v1") == std::string::npos, "the tag says noeos and carries no folder name: " + eng.tag());
}

static void refusal_tests(const std::string& dir) {
  std::cout << "[vocabularies that do not belong to the table]\n";
  const std::string d = scratch_dir("nt_refuse");
  auto fresh = [&](bool with_tokenizer_files) {
    fs::remove_all(d);
    fs::create_directories(d);
    for (const char* f : {"config.json", "model.safetensors", "vocab.txt"}) fs::copy_file(dir + "/" + f, d + "/" + f);
    if (with_tokenizer_files) for (const char* f : {"tokenizer_config.json", "special_tokens_map.json"}) fs::copy_file(dir + "/" + f, d + "/" + f);
  };
  fresh(true);
  check(!throws([&] { EsmEngine(d, esm_cpu_backend()); }), "the intact folder loads");

  fresh(false);  // an NT v1 folder without its tokenizer files: transformers' default would append <eos> = id 4105, which the table has no row for
  const std::string m = message_of([&] { EsmEngine(d, esm_cpu_backend()); });
  check(!m.empty() && m.find("end token") != std::string::npos && m.find("4105") != std::string::npos, "without tokenizer_config.json the default <eos> (id 4105) has no row: refused naming the end token: " + m);

  fresh(true);
  { std::ofstream v(d + "/vocab.txt", std::ios::app); v << "\nextra"; }
  check(throws([&] { EsmEngine(d, esm_cpu_backend()); }), "a surplus token that is not a <control> token means another model's vocab.txt: refused");
  fresh(true);
  { std::ofstream v(d + "/vocab.txt", std::ios::app); v << "\n<extra>"; }
  check(!throws([&] { EsmEngine(d, esm_cpu_backend()); }), "a surplus <control> token (like <eos>, <bos>) is tolerated");

  fresh(true);  // <mask> moved behind the table
  {
    std::string v = slurp(d + "/vocab.txt");
    const size_t p = v.find("<mask>");
    v.replace(p, 6, "<xxxx>");
    v += "\n<mask>";
    write_text(d + "/vocab.txt", v);
  }
  check(throws([&] { EsmEngine(d, esm_cpu_backend()); }), "a required special token beyond the table is refused");
  fs::remove_all(d);
}

// ---- 3. end-token policy matrix vs transformers --------------------------------------------------------------------------------------------------

static void policy_tests(const fs::path& data) {
  std::cout << "[end-token policy: tokenizer_config.json / special_tokens_map.json vs EsmTokenizer.from_pretrained]\n";
  const io::Json j = io::parse_json(io::read_file((data / "esm_tokenizer" / "eos_policy.json").string()));
  std::string vocab;
  for (const io::Json& t : j.get("vocab")->a) vocab += (vocab.empty() ? "" : "\n") + t.s;
  const std::string d = scratch_dir("policy");
  auto dump = [](const io::Json* v) -> std::string {
    // re-serialise the JSON value that the fixture holds (null / string / object with string members)
    std::function<std::string(const io::Json&)> go = [&](const io::Json& x) -> std::string {
      switch (x.type) {
        case io::Json::Type::Null: return "null";
        case io::Json::Type::Str: return "\"" + x.s + "\"";
        case io::Json::Type::Num: return std::to_string(x.n);
        case io::Json::Type::Bool: return x.b ? "true" : "false";
        case io::Json::Type::Obj: { std::string s = "{"; for (size_t i = 0; i < x.o.size(); ++i) s += (i ? "," : "") + std::string("\"") + x.o[i].first + "\":" + go(x.o[i].second); return s + "}"; }
        default: return "[]";
      }
    };
    return go(*v);
  };
  size_t n = 0, bad = 0;
  for (const io::Json& c : j.get("combos")->a) {
    fs::remove_all(d);
    fs::create_directories(d);
    write_text(d + "/vocab.txt", vocab);
    const io::Json* tc = c.get("tokenizer_config");
    const io::Json* sm = c.get("special_tokens_map");
    if (tc && tc->type != io::Json::Type::Null) write_text(d + "/tokenizer_config.json", dump(tc));
    if (sm && sm->type != io::Json::Type::Null) write_text(d + "/special_tokens_map.json", dump(sm));
    const io::EsmTokenizer tok = io::EsmTokenizer::from_dir(d);
    const bool hf_eos = c.get("eos_token")->type == io::Json::Type::Str;
    const bool ok = tok.has_eos() == hf_eos && tok.encode("LAG") == ints(*c.get("ids_LAG")) && tok.encode("") == ints(*c.get("ids_empty")) &&
                    tok.encode("LAGVS", 3) == ints(*c.get("ids_LAG_cut3")) && (!hf_eos || tok.token(tok.eos_id()) == c.get("eos_token")->s);
    ++n;
    if (!ok) { ++bad; std::cout << "      mismatch: " << c.get("name")->s << "\n"; }
  }
  check(n >= 14 && bad == 0, std::to_string(n) + " combinations (absent / null / <eos> / other token / AddedToken, map over config): ids, truncation and the end token equal transformers (" + std::to_string(bad) + " differ)");

  // refusals
  auto policy = [&](const std::string& tc, const std::string& sm) { return io::parse_esm_eos_policy(tc, sm); };
  check(policy("", "").add && policy("", "").token == "<eos>", "no file: the default <eos>");
  check(!policy("{\"eos_token\": null}", "").add && policy("{\"eos_token\": null}", "{\"eos_token\": \"<eos>\"}").add, "null switches it off, the map wins over the config");
  check(throws([&] { policy("{not json", ""); }) && throws([&] { policy("", "[1]"); }) && throws([&] { policy("{\"eos_token\": 7}", ""); }) && throws([&] { policy("{\"eos_token\": \"\"}", ""); }) && throws([&] { policy("{\"eos_token\": {\"x\": 1}}", ""); }),
        "malformed JSON, a non-object, a number, an empty string and an object without content are refused");
  fs::remove_all(d);
  fs::create_directories(d);
  write_text(d + "/vocab.txt", vocab);
  write_text(d + "/tokenizer_config.json", "{\"eos_token\": \"<nowhere>\"}");
  check(throws([&] { io::EsmTokenizer::from_dir(d); }), "an end token that is not in vocab.txt is refused (transformers would invent an id outside the model)");
  fs::remove_all(d);
}

// ---- 3b. hostile tokenizer_config.json / special_tokens_map.json -----------------------------------------------------------------------------------------

static void policy_fuzz() {
  std::cout << "[hostile tokenizer_config.json / special_tokens_map.json]\n";
  const std::vector<std::string> seeds = {
      "{\"eos_token\": null, \"model_max_length\": 1000, \"tokenizer_class\": \"EsmTokenizer\"}",
      "{\"cls_token\": \"<cls>\", \"eos_token\": \"<eos>\", \"mask_token\": \"<mask>\", \"pad_token\": \"<pad>\", \"unk_token\": \"<unk>\"}",
      "{\"eos_token\": {\"content\": \"<eos>\", \"lstrip\": false, \"__type\": \"AddedToken\"}}",
      "{\"eos_token\": \"\\u003ceos\\u003e\"}"};
  uint64_t state = 0x9E3779B97F4A7C15ull;
  auto rnd = [&] { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; };
  const std::string junk = "{}[]\":,\\ \n\t0123456789e.-+nulltrue\xff\x00<>";
  size_t ok = 0, refused = 0;
  const std::string vocab = "<cls>\n<pad>\n<eos>\n<unk>\nA\nC\n<mask>";
  for (int it = 0; it < 4000; ++it) {
    std::string tc = seeds[rnd() % seeds.size()], sm = seeds[rnd() % seeds.size()];
    for (std::string* t : {&tc, &sm}) {
      const int edits = static_cast<int>(rnd() % 4);
      for (int e = 0; e < edits && !t->empty(); ++e) {
        const size_t at = rnd() % t->size();
        switch (rnd() % 4) {
          case 0: (*t)[at] = junk[rnd() % junk.size()]; break;
          case 1: t->erase(at, 1 + rnd() % 3); break;
          case 2: t->insert(at, 1, junk[rnd() % junk.size()]); break;
          default: t->resize(at); break;
        }
      }
    }
    if (rnd() % 50 == 0) tc = std::string(2000, '[') + std::string(2000, ']');
    if (rnd() % 50 == 0) sm = "{\"eos_token\": \"" + std::string(200000, 'x') + "\"}";
    try {
      const io::EsmEosPolicy p = io::parse_esm_eos_policy(tc, sm);
      try { (void)io::EsmTokenizer::from_text(vocab, p); ++ok; } catch (const std::exception&) { ++refused; }
    } catch (const std::exception&) { ++refused; }
  }
  check(ok > 100 && refused > 100, "4000 mutated configs: each parses or is refused with an exception, none crashes or hangs (" + std::to_string(ok) + " accepted, " + std::to_string(refused) + " refused)");
  const std::string d = scratch_dir("policy_big");
  write_text(d + "/vocab.txt", vocab);
  write_text(d + "/tokenizer_config.json", std::string(17u << 20, ' '));
  check(throws([&] { io::EsmTokenizer::from_dir(d); }), "a 17 MB tokenizer_config.json is refused instead of read");
  fs::remove_all(d);
}

// ---- 4. a rotary model is not limited by max_position_embeddings -----------------------------------------------------------------------------------------

static void rotary_limit_tests(const fs::path& data) {
  std::cout << "[rotary row limit: max_position_embeddings 130 vs transformers]\n";
  const std::string dir = (data / "esm" / "rotary_smallpos").string();
  const io::Json j = io::parse_json(io::read_file(dir + "/expected.json"));
  EsmEngine def(dir, esm_cpu_backend());
  check(def.config().max_pos == 130 && def.max_tokens() == 128, "the default row limit follows the config: 130 - padding offset - 1 = 128");
  EsmOptions wide;
  wide.max_tokens = 300;
  EsmEngine eng(dir, esm_cpu_backend(), wide);
  check(eng.max_tokens() == 300, "an explicit --max-tokens above the config's training length is honoured for a rotary model (not clamped to 128)");
  double worst = 0;
  bool trunc_ok = true;
  for (const io::Json& c : j.get("cases")->a) {
    const auto r = eng.embed({c.get("text")->s}, nn::EsmPool::MeanResidues, false);
    const auto rc = eng.embed({c.get("text")->s}, nn::EsmPool::Cls, false);
    worst = std::max(worst, std::max(diff(r[0].pooled, floats(*c.get("mean"))), diff(rc[0].pooled, floats(*c.get("cls")))));
    trunc_ok = trunc_ok && !r[0].truncated && r[0].tokens == static_cast<int>(c.num("tokens", 0)) - 2;
  }
  check(trunc_ok && worst < 2e-4, "60 to 200 residues (up to 202 tokens) run whole and equal EsmModel, which has no position table to run out of (max error " + std::to_string(worst) + ")");
  const std::string longest = j.get("cases")->a.back().get("text")->s;
  const auto cut = def.embed({longest});
  check(cut[0].truncated && cut[0].tokens == 126, "without --max-tokens the 200 residues are still cut to the default 126 (the recipe), and say so");
  EsmOptions huge;
  huge.max_tokens = 2000;
  check(throws([&] { EsmEngine(dir, esm_cpu_backend(), huge); }), "beyond the 1024 positions one attention kernel handles the request is refused, not silently clamped");
  EsmOptions edge;
  edge.max_tokens = nn::EsmConfig::kMaxRowTokens;
  check(!throws([&] { EsmEngine(dir, esm_cpu_backend(), edge); }), "exactly 1024 is accepted");
  // an absolute-position model keeps its table as the limit
  EsmOptions abs_over;
  abs_over.max_tokens = 1001;
  check(throws([&] { EsmEngine((data / "esm" / "nt_v1").string(), esm_cpu_backend(), abs_over); }), "an absolute-position model still refuses more rows than its position table has");
}

// ---- 5. the random NT v1 writer ------------------------------------------------------------------------------------------------------------------------

static void writer_tests() {
  std::cout << "[random model with the real NT v1 layout]\n";
  EsmRandomSpec sp;
  sp.nt_v1 = true;
  sp.rotary = false;
  sp.max_pos = 1002;
  sp.hidden = 16; sp.heads = 2; sp.inter = 32; sp.layers = 1;
  sp.ln_eps = 1e-12f;
  const std::string d = scratch_dir("nt_writer");
  write_random_esm_model(d, sp);
  check(fs::file_size(d + "/vocab.txt") == 28718 && slurp(d + "/vocab.txt") == [] { std::string s; for (const std::string& t : nt_v1_vocabulary()) s += (s.empty() ? "" : "\n") + t; return s; }(), "vocab.txt is the real file byte for byte (28718 bytes, no final newline)");
  const nn::EsmConfig c = nn::read_esm_config(d);
  check(c.vocab == 4105 && c.mask_id == 2 && c.pad_id == 1 && !c.rotary, "config: 4105 rows, <mask> 2, <pad> 1");
  EsmEngine eng(d, esm_cpu_backend());
  check(!eng.tokenizer().has_eos() && eng.tokenizer().vocab_size() == 4107, "tokenizer_config.json written: no end token, 4107-token vocabulary");
  const auto r = eng.embed({"ACGTACGTACGTN", "ACGTAC"});
  bool fin = r.size() == 2 && r[0].tokens == 3 && r[1].tokens == 1;
  for (const auto& e : r) for (float v : e.pooled) fin = fin && std::isfinite(v);
  check(fin, "the engine embeds with it");
  fs::remove_all(d);
}

int main() {
  const fs::path data = find_data("esm");
  const fs::path tokdata = find_data("esm_tokenizer");
  if (data.empty() || tokdata.empty()) { std::cout << "  FAIL fixtures tests/data/esm and tests/data/esm_tokenizer not found\n"; return 1; }
  const std::string nt = (data / "nt_v1").string();
  tokenizer_tests(nt);
  engine_tests(nt);
  refusal_tests(nt);
  policy_tests(data.parent_path());
  policy_fuzz();
  rotary_limit_tests(data.parent_path());
  writer_tests();
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
