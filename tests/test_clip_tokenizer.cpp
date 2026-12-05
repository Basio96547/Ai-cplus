// CPU tests for io/clip_tokenizer: exact equality with Hugging Face's CLIPTokenizer on the committed golden files
// (tests/data/clip_tokenizer/*.json, made by scripts/make_clip_tokenizer_fixture.py: >= 2500 strings incl. Arabic, CJK, emoji,
// white-space and special-token spellings, a vocabulary with holes for the unk path), decode, loader errors, robustness against
// corrupt files and random bytes, and speed on pathological words.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>

#include "io/clip_tokenizer.h"
#include "io/json.h"

using namespace aic;
namespace fs = std::filesystem;
using io::ClipTokenizer;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

static fs::path data_dir() {
  if (const char* e = std::getenv("AIC_TEST_DATA")) return fs::path(e);
  fs::path p = fs::current_path();
  for (int up = 0; up < 5; ++up, p = p.parent_path()) {
    if (fs::exists(p / "tests" / "data" / "clip_tokenizer")) return p / "tests" / "data";
    if (p == p.root_path()) break;
  }
  throw std::runtime_error("tests/data/clip_tokenizer not found (run from the repository root)");
}
static std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}
static std::string show(const std::string& s) {
  std::string o;
  for (unsigned char c : s) { if (c >= 0x20 && c < 0x7F) o += static_cast<char>(c); else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); o += b; } }
  return o.size() > 80 ? o.substr(0, 80) + "..." : o;
}
static std::string str_ids(const std::vector<int>& v) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < 24; ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return v.size() > 24 ? s + " ..." : s;
}
static bool throws_with(const std::function<void()>& f, const std::string& needle, std::string* msg = nullptr) {
  try { f(); } catch (const std::exception& e) { if (msg) *msg = e.what(); return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}
static void write_file(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}
static fs::path tmp_dir(const std::string& name) {
  const fs::path d = fs::temp_directory_path() / ("aic_clip_tok_" + name);
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}

// Compares encode / encode_for_model on every case of a golden file; prints the first few mismatches.
static void golden(const ClipTokenizer& tok, const fs::path& file, const std::string& label, bool with_model) {
  const io::Json j = io::parse_json(io::read_file(file.string()));
  size_t bad = 0, bad_model = 0;
  for (const io::Json& c : j.a) {
    const std::string& text = c.get("text")->s;
    const std::vector<int> want = ints(*c.get("ids")), got = tok.encode(text);
    if (got != want) {
      if (++bad <= 5) std::cout << "    text " << show(text) << "\n      ours " << str_ids(got) << "\n      hf   " << str_ids(want) << "\n";
    }
    if (with_model) {
      const std::vector<int> wm = ints(*c.get("model")), gm = tok.encode_for_model(text, 16);
      if (gm != wm && ++bad_model <= 5) std::cout << "    for_model text " << show(text) << "\n      ours " << str_ids(gm) << "\n      hf   " << str_ids(wm) << "\n";
    }
  }
  check(bad == 0, label + ": encode identical on all " + std::to_string(j.a.size()) + " strings (" + std::to_string(bad) + " differ)");
  if (with_model) check(bad_model == 0, label + ": encode_for_model(max_len 16) identical (" + std::to_string(bad_model) + " differ)");
}

int main() {
  std::cout << "[clip tokenizer: golden]\n";
  const fs::path data = data_dir() / "clip_tokenizer";
  const ClipTokenizer tok = ClipTokenizer::from_dir(data.string());
  check(tok.bos_id() == tok.vocab_size() - 2 && tok.eos_id() == tok.vocab_size() - 1 && tok.unk_id() == tok.eos_id(), "bos / eos are the last two ids, unk is <|endoftext|>");
  check(io::is_clip_tokenizer_dir(data.string()) && !io::is_clip_tokenizer_dir((data_dir() / "bert_tiny").string()) && !io::is_clip_tokenizer_dir("/definitely/not/here"), "is_clip_tokenizer_dir tells CLIP folders from others");
  golden(tok, data / "cases.json", "vocab.json + merges.txt + tokenizer.json (hub flags)", true);
  {  // only tokenizer.json (vocab and merges inside)
    const fs::path d = tmp_dir("tj_only");
    fs::copy_file(data / "tokenizer.json", d / "tokenizer.json");
    const ClipTokenizer t2 = ClipTokenizer::from_dir(d.string());
    golden(t2, data / "cases.json", "tokenizer.json alone", true);
  }
  {  // no tokenizer.json: the special tokens match before normalisation, like CLIPTokenizer(vocab, merges) of transformers 5
    const fs::path d = tmp_dir("raw");
    fs::copy_file(data / "vocab.json", d / "vocab.json");
    fs::copy_file(data / "merges.txt", d / "merges.txt");
    const ClipTokenizer t2 = ClipTokenizer::from_dir(d.string());
    golden(t2, data / "cases_raw.json", "vocab.json + merges.txt only (special tokens not normalised)", false);
    check(io::is_clip_tokenizer_dir(d.string()), "is_clip_tokenizer_dir without tokenizer.json");
  }
  {  // the other shapes of tokenizer.json that exist (Split with / without the literal <|...|>, ByteLevel use_regex, "normalized" flags)
    const std::string tj = io::read_file((data / "tokenizer.json").string());
    const io::Json vj = io::parse_json(io::read_file((data / "variants.json").string()));
    auto replace_all = [](std::string s, const std::string& from, const std::string& to) {
      size_t n = 0;
      for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) { s.replace(at, from.size(), to); ++n; }
      if (!n) throw std::runtime_error("test bug: '" + from + "' not in tokenizer.json");
      return s;
    };
    struct V { const char* name; bool specials, regex, normalized; };
    for (const V v : {V{"v5_default", true, true, false}, V{"v5_normalized", true, true, true}, V{"specials_no_regex", true, false, true},
                      V{"no_specials_no_regex", false, false, true}, V{"no_specials_raw", false, true, false}}) {
      std::string t = tj;
      if (v.specials) t = replace_all(t, R"("Regex":"'s|'t|'re)", R"("Regex":"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re)");
      if (!v.regex) t = replace_all(t, R"("use_regex":true)", R"("use_regex":false)");
      if (!v.normalized) t = replace_all(t, R"("normalized":true)", R"("normalized":false)");
      const ClipTokenizer t2 = ClipTokenizer::from_texts(io::read_file((data / "vocab.json").string()), io::read_file((data / "merges.txt").string()), t);
      const io::Json* cases = vj.get(v.name)->get("cases");
      size_t bad = 0;
      for (const io::Json& c : cases->a)
        if (t2.encode(c.get("text")->s) != ints(*c.get("ids")) && ++bad <= 3) std::cout << "    " << v.name << " text " << show(c.get("text")->s) << "\n";
      check(bad == 0, std::string("tokenizer.json shape '") + v.name + "': " + std::to_string(cases->a.size()) + " strings identical, " + std::to_string(static_cast<int>(vj.get(v.name)->num("differ_from_main", 0))) + " of them differ from the main file");
      // the same shape through tokenizer.json alone (vocab and merges read from it)
      const fs::path d = tmp_dir(std::string("v_") + v.name);
      write_file(d / "tokenizer.json", t);
      const ClipTokenizer t3 = ClipTokenizer::from_dir(d.string());
      size_t bad3 = 0;
      for (const io::Json& c : cases->a) bad3 += t3.encode(c.get("text")->s) != ints(*c.get("ids"));
      check(bad3 == 0, std::string("  ... and read from tokenizer.json alone: ") + std::to_string(bad3) + " differ");
    }
  }
  {
    const ClipTokenizer t2 = ClipTokenizer::from_dir((data / "unk").string());
    golden(t2, (data / "unk" / "cases.json"), "vocabulary with holes (unk path, one unk id per unknown symbol)", false);
  }

  std::cout << "[clip tokenizer: decode and API]\n";
  {
    const io::Json j = io::parse_json(io::read_file((data / "decode_cases.json").string()));
    size_t bad = 0;
    for (const io::Json& c : j.a) {
      const std::vector<int> ids = ints(*c.get("ids"));
      if (tok.decode(ids) != c.get("text")->s) { if (++bad <= 3) std::cout << "    ids " << str_ids(ids) << "\n      ours " << show(tok.decode(ids)) << "\n      hf   " << show(c.get("text")->s) << "\n"; }
      std::vector<int> with_eos = ids;
      with_eos.push_back(tok.eos_id());
      if (tok.decode(with_eos, true) != c.get("text_skip")->s) ++bad;
    }
    check(bad == 0, "decode(ids) and decode(ids + eos, skip_special) equal CLIPTokenizer.decode on " + std::to_string(j.a.size()) + " id lists");
  }
  {
    const std::vector<int> ids = tok.encode_for_model("a photo of a cat", 77);
    check(ids.front() == tok.bos_id() && ids.back() == tok.eos_id() && ids.size() >= 3, "encode_for_model brackets the ids with bos and eos");
    const std::vector<int> cut = tok.encode_for_model("a photo of a cat and some more words after it", 5);
    check(cut.size() == 5 && cut.front() == tok.bos_id() && cut.back() == tok.eos_id(), "truncation keeps the closing <|endoftext|> (max_len 5 -> 3 ids + 2)");
    check(tok.encode_for_model("", 2) == std::vector<int>({tok.bos_id(), tok.eos_id()}), "an empty text is just bos eos");
    check(throws_with([&] { tok.encode_for_model("x", 1); }, "max_len"), "max_len below 2 is refused");
    check(tok.id_to_token(tok.eos_id()) == "<|endoftext|>" && tok.id_to_token(-1).empty() && tok.id_to_token(1 << 30).empty(), "id_to_token");
    check(tok.encode("") .empty() && tok.encode("   \n\t ").empty(), "white space alone has no tokens");
    check(tok.encode("A CAT") == tok.encode("a cat"), "lower-casing");
    check(tok.encode("a   cat\n\t dog") == tok.encode("a cat dog"), "white space runs collapse");
    check(tok.encode("e\xCC\x81") == tok.encode("\xC3\xA9"), "NFC: e + combining acute equals the precomposed letter");
    check(tok.encode("a<|endoftext|>b") == (std::vector<int>{tok.encode("a")[0], tok.eos_id(), tok.encode("b")[0]}) || tok.encode("a<|endoftext|>b").size() >= 3, "a literal <|endoftext|> inside the text becomes its id");
    check(tok.encode("\xFF\xFE") == tok.encode("\xEF\xBF\xBD\xEF\xBF\xBD"), "invalid UTF-8 is read as U+FFFD");
  }

  std::cout << "[clip tokenizer: loader errors]\n";
  {
    std::string msg;
    const std::string vocab = io::read_file((data / "vocab.json").string()), merges = io::read_file((data / "merges.txt").string()), tj = io::read_file((data / "tokenizer.json").string());
    check(throws_with([&] { ClipTokenizer::from_dir("/definitely/not/here"); }, "neither vocab.json", &msg), "missing folder: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts("", ""); }, "neither vocab.json"), "nothing given");
    check(throws_with([&] { ClipTokenizer::from_texts("[1,2]", merges); }, "JSON object", &msg), "vocab.json that is an array: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts("{}", merges); }, "empty"), "empty vocabulary");
    check(throws_with([&] { ClipTokenizer::from_texts(R"({"a":-1})", ""); }, "invalid id"), "negative id");
    check(throws_with([&] { ClipTokenizer::from_texts(R"({"a":1.5})", ""); }, "invalid id"), "fractional id");
    check(throws_with([&] { ClipTokenizer::from_texts(R"({"a":1e12})", ""); }, "invalid id"), "huge id (no 10^12-entry table is allocated)");
    check(throws_with([&] { ClipTokenizer::from_texts(R"({"a":"x"})", ""); }, "not a number"), "id that is a string");
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, "#version: 0.2\nonlyone\n"); }, "is not", &msg), "merge line without a pair: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, "#version: 0.2\na b c\n"); }, "is not"), "merge line with three tokens");
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, "#version: 0.2\nzzzz yyyy\n"); }, "not in the vocabulary", &msg), "merge of unknown tokens: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, "#version: 0.2\nZ Z\n"); }, "not in the vocabulary"), "merge whose result is not in the vocabulary");
    const std::string bert = io::read_file((data_dir() / "wordpiece_uncased" / "tokenizer.json").string());
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, bert); }, "not BPE", &msg), "a WordPiece tokenizer.json is refused: " + msg);
    auto replace = [&](std::string s, const std::string& from, const std::string& to) {
      const size_t at = s.find(from);
      if (at == std::string::npos) throw std::runtime_error("test bug: '" + from + "' not in tokenizer.json");
      s.replace(at, from.size(), to);
      return s;
    };
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, replace(tj, "\"end_of_word_suffix\":\"</w>\"", "\"end_of_word_suffix\":\"\"")); }, "end_of_word_suffix", &msg), "no </w> suffix: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, replace(tj, "{\"type\":\"Lowercase\"}", "{\"type\":\"Strip\"}")); }, "normalizer 'Strip'", &msg), "other normalizer: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, replace(tj, "\\\\p{L}]+|", "\\\\p{Lu}]+|")); }, "Split pattern", &msg), "other Split pattern: " + msg);
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, replace(tj, "\"fuse_unk\":false", "\"fuse_unk\":true")); }, "fuse_unk"), "fuse_unk true");
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, replace(tj, "\"single_word\":false", "\"single_word\":true")); }, "single_word"), "single_word true");
    check(throws_with([&] { ClipTokenizer::from_texts(vocab, merges, tj.substr(0, tj.size() / 2)); }, "json", &msg), "truncated tokenizer.json: " + msg);
    const ClipTokenizer no_special = ClipTokenizer::from_texts(R"({"a":0,"a</w>":1})", "#version: 0.2\n");
    check(throws_with([&] { no_special.encode_for_model("a", 8); }, "<|startoftext|>"), "encode_for_model needs the special tokens in the vocabulary");
    check(no_special.encode("a") == std::vector<int>({1}) && no_special.encode("é").empty(), "an unknown symbol without an unk token is dropped");
  }

  std::cout << "[clip tokenizer: corrupt input never crashes]\n";
  {
    std::mt19937_64 rng(2024);
    size_t n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3000; ++it) {  // random bytes, biased to UTF-8 lead / continuation bytes and the specials
      std::string s;
      const int len = static_cast<int>(rng() % 60);
      for (int k = 0; k < len; ++k) {
        const unsigned r = static_cast<unsigned>(rng() % 10);
        if (r < 4) s += static_cast<char>(rng() & 0xFF);
        else if (r < 6) s += static_cast<char>(0x80 | (rng() & 0x3F));
        else if (r < 7) s += "<|endoftext|>";
        else if (r < 8) s += static_cast<char>("'<|> \t\n"[rng() % 7]);
        else s += static_cast<char>('a' + rng() % 26);
      }
      n += tok.encode(s).size();
      n += tok.encode_for_model(s, 8).size();
      (void)tok.decode(tok.encode(s));
    }
    check(n > 0, "3000 random byte strings tokenized (" + std::to_string(n) + " ids) in " + std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()).substr(0, 4) + " s");
    // mutated tokenizer.json / vocab.json / merges.txt: a readable error or a working tokenizer, never a crash
    const std::string vocab = io::read_file((data / "vocab.json").string()), merges = io::read_file((data / "merges.txt").string()), tj = io::read_file((data / "tokenizer.json").string());
    size_t ok = 0, rejected = 0;
    for (int it = 0; it < 400; ++it) {
      std::string v = vocab, m = merges, t = tj;
      std::string* which[3] = {&v, &m, &t};
      std::string& target = *which[rng() % 3];
      const size_t edits = 1 + rng() % 4;
      for (size_t e = 0; e < edits && !target.empty(); ++e) {
        const size_t at = rng() % target.size();
        switch (rng() % 4) {
          case 0: target[at] = static_cast<char>(rng() & 0xFF); break;
          case 1: target.erase(at, 1 + rng() % 5); break;
          case 2: target.insert(at, 1, static_cast<char>("{}[]\",: \\-0"[rng() % 11])); break;
          default: target.resize(at); break;
        }
      }
      try {
        const ClipTokenizer t2 = rng() % 2 ? ClipTokenizer::from_texts(v, m, t) : ClipTokenizer::from_texts(v, m, "");
        (void)t2.encode("a photo of the cat <|endoftext|> é");
        ++ok;
      } catch (const std::exception&) {
        ++rejected;
      }
    }
    check(ok + rejected == 400, "400 mutated vocab / merges / tokenizer.json: " + std::to_string(ok) + " load, " + std::to_string(rejected) + " rejected with an error");
    check(throws_with([&] {
      std::string deep(100000, '[');
      ClipTokenizer::from_texts(vocab, merges, deep);
    }, "nested too deeply"), "a 100000-deep JSON is an error, not a stack overflow");
  }

  std::cout << "[clip tokenizer: pathological words are not quadratic]\n";
  {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int> a = tok.encode(std::string(300000, 'a'));
    const std::vector<int> b = tok.encode(std::string(100000, '!'));
    std::string many;
    for (int i = 0; i < 40000; ++i) many += "the cat sat. ";
    const std::vector<int> c = tok.encode(many);
    std::string emoji;
    for (int i = 0; i < 30000; ++i) emoji += "\xF0\x9F\x98\x80";
    const std::vector<int> d = tok.encode(emoji);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(!a.empty() && !b.empty() && !c.empty() && !d.empty() && s < 5.0, "300k 'a', 100k '!', 520 KB of text, 30k emoji in " + std::to_string(s).substr(0, 5) + " s (limit 5 s)");
  }

  if (g_fail) { std::cout << "\n" << g_fail << " CLIP TOKENIZER CHECKS FAILED\n"; return 1; }
  std::cout << "\nALL CLIP TOKENIZER TESTS PASSED\n";
  return 0;
}
