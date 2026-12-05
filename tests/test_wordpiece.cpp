// CPU tests for the BERT WordPiece tokenizer (io/wordpiece): exact equality with Hugging Face on the committed golden files
// (tests/data/wordpiece_*/golden.json, made by scripts/make_wordpiece_fixture.py), the Unicode helpers, the vocab.txt
// fallback, loader errors, robustness against corrupt input and load speed with a 120k vocabulary.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>

#include "io/json.h"
#include "io/wordpiece.h"

using namespace aic;
namespace fs = std::filesystem;
namespace wp = aic::io::wp;
using io::WordPieceTokenizer;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

// ---- helpers -----------------------------------------------------------------------------------------------
static std::string data_dir() {
  if (const char* e = std::getenv("AIC_TEST_DATA")) return e;
  fs::path p = fs::current_path();
  for (int up = 0; up < 5; ++up, p = p.parent_path()) {
    if (fs::exists(p / "tests" / "data" / "wordpiece_uncased")) return (p / "tests" / "data").string();
    if (p == p.root_path()) break;
  }
  throw std::runtime_error("tests/data/wordpiece_* not found (run from the repository root)");
}
static std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}
static std::string from_hex(const std::string& h) {
  std::string out;
  for (size_t i = 0; i + 1 < h.size(); i += 2) out += static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16));
  return out;
}
static std::string show(const std::string& s) {  // printable form of a test string for failure messages
  std::string o;
  for (unsigned char c : s) { if (c >= 0x20 && c < 0x7F) o += static_cast<char>(c); else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); o += b; } }
  return o.size() > 80 ? o.substr(0, 80) + "..." : o;
}
static std::string str_ids(const std::vector<int>& v) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < 24; ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return v.size() > 24 ? s + " ..." : s;
}
// runs f; true when it throws std::runtime_error whose message contains `needle`
static bool throws_with(const std::function<void()>& f, const std::string& needle, std::string* msg = nullptr) {
  try { f(); } catch (const std::runtime_error& e) { if (msg) *msg = e.what(); return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}

// a real, tiny tokenizer.json; every part can be replaced to test the loader
struct Mini {
  std::string added = R"([{"id":0,"content":"[PAD]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
                      R"({"id":1,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
                      R"({"id":2,"content":"[CLS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
                      R"({"id":3,"content":"[SEP]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
                      R"({"id":4,"content":"[MASK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}])";
  std::string normalizer = R"({"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":true,"strip_accents":null,"lowercase":true})";
  std::string pre = R"({"type":"BertPreTokenizer"})";
  std::string post = R"({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"[CLS]","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"[SEP]","type_id":0}}],)"
                     R"("pair":[{"SpecialToken":{"id":"[CLS]","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"[SEP]","type_id":0}},{"Sequence":{"id":"B","type_id":1}},{"SpecialToken":{"id":"[SEP]","type_id":1}}],)"
                     R"("special_tokens":{"[CLS]":{"id":"[CLS]","ids":[2],"tokens":["[CLS]"]},"[SEP]":{"id":"[SEP]","ids":[3],"tokens":["[SEP]"]}}})";
  std::string decoder = R"({"type":"WordPiece","prefix":"##","cleanup":true})";
  std::string model_type = "WordPiece";
  std::string vocab = R"({"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,"hello":5,"world":6,"##s":7,"a":8,"b":9,"!":10,".":11,"un":12,"##able":13,"able":14,",":15})";
  std::string extra_model = "";
  std::string text() const {
    return R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":)" + added + R"(,"normalizer":)" + normalizer + R"(,"pre_tokenizer":)" + pre +
           R"(,"post_processor":)" + post + R"(,"decoder":)" + decoder + R"(,"model":{"type":")" + model_type +
           R"(","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100)" + extra_model + R"(,"vocab":)" + vocab + "}}";
  }
};

// ---- Unicode helpers -----------------------------------------------------------------------------------------
static void test_helpers() {
  std::cout << "[unicode helpers]\n";
  using S = std::u32string;
  // UTF-8 decoding: one U+FFFD per maximal bad subpart (Python errors="replace" / WHATWG)
  check(wp::utf8_to_u32("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80") == S{U'a', 0xE9, 0x20AC, 0x1F600}, "valid UTF-8 of 1..4 bytes");
  check(wp::utf8_to_u32("\x80") == S{0xFFFD}, "lone continuation byte");
  check(wp::utf8_to_u32("\xE2\x82") == S{0xFFFD}, "truncated 3-byte sequence is one U+FFFD");
  check(wp::utf8_to_u32("\xF0\x9F\x98") == S{0xFFFD}, "truncated 4-byte sequence is one U+FFFD");
  check(wp::utf8_to_u32("\xC0\xAF") == S{0xFFFD, 0xFFFD}, "overlong C0 AF: two U+FFFD");
  check(wp::utf8_to_u32("\xED\xA0\x80") == S{0xFFFD, 0xFFFD, 0xFFFD}, "UTF-8 surrogate: three U+FFFD");
  check(wp::utf8_to_u32("\xF4\x90\x80\x80") == S{0xFFFD, 0xFFFD, 0xFFFD, 0xFFFD}, "above U+10FFFF: four U+FFFD");
  check(wp::utf8_to_u32("\xE2\x82x") == S{0xFFFD, U'x'}, "bad byte after a lead byte is not swallowed");
  check(wp::utf8_to_u32("\xFF\xFE") == S{0xFFFD, 0xFFFD}, "0xFF 0xFE");
  check(wp::valid_utf8("caf\xC3\xA9") && !wp::valid_utf8("\xC3") && !wp::valid_utf8("\xED\xA0\x80") && !wp::valid_utf8("\xC0\x80"), "valid_utf8");
  check(wp::u32_to_utf8(S{0x24, 0xA2, 0x20AC, 0x10348}) == "\x24\xC2\xA2\xE2\x82\xAC\xF0\x90\x8D\x88", "u32_to_utf8");

  // character classes (Rust tables)
  size_t ws = 0;
  for (char32_t c = 0; c < 0x110000; ++c) ws += wp::is_whitespace(c);
  check(ws == 25, "25 White_Space characters");
  check(wp::is_whitespace(0x85) && wp::is_whitespace(0xA0) && wp::is_whitespace(0x3000) && wp::is_whitespace(0x2028) && !wp::is_whitespace(0x200B) && !wp::is_whitespace(0x180E), "whitespace members");
  check(wp::is_bert_punct('$') && wp::is_bert_punct('~') && wp::is_bert_punct('`') && wp::is_bert_punct('^') && !wp::is_bert_punct('a') && !wp::is_bert_punct('0') && !wp::is_bert_punct(' '), "ASCII punctuation includes symbols");
  check(wp::is_bert_punct(0xA1) && wp::is_bert_punct(0x60C) && wp::is_bert_punct(0x61F) && wp::is_bert_punct(0x3001) && wp::is_bert_punct(0x2014), "Unicode P*: inverted !, Arabic comma, ?, ideographic comma, em dash");
  check(!wp::is_bert_punct(0x20AC) && !wp::is_bert_punct(0xD7) && !wp::is_bert_punct(0x1F600), "currency / multiplication / emoji are not punctuation");
  check(!wp::is_bert_punct(0x61D), "U+061D is not punctuation in the Rust tables (Unicode 14, newer than they are)");
  check(wp::is_removed_control(0) && wp::is_removed_control(0xFFFD) && wp::is_removed_control(0x1) && wp::is_removed_control(0x7F) && wp::is_removed_control(0x9F) &&
            wp::is_removed_control(0x200B) && wp::is_removed_control(0xFEFF) && wp::is_removed_control(0xE000) && wp::is_removed_control(0xB) && wp::is_removed_control(0x85),
        "clean_text removes controls, format, private use, U+0000, U+FFFD, VT, NEL");
  check(!wp::is_removed_control('\t') && !wp::is_removed_control('\n') && !wp::is_removed_control('\r') && !wp::is_removed_control(' ') && !wp::is_removed_control('a') && !wp::is_removed_control(0x378),
        "tab / newline / CR, letters and unassigned code points stay");
  check(wp::is_cjk(0x4E00) && wp::is_cjk(0x9FFF) && wp::is_cjk(0x3400) && wp::is_cjk(0xF900) && wp::is_cjk(0x20000) && wp::is_cjk(0x2B81F) && wp::is_cjk(0x2B920) && wp::is_cjk(0x2F800), "CJK range edges");
  check(!wp::is_cjk(0x4DFF) && !wp::is_cjk(0xA000) && !wp::is_cjk(0x2B820) && !wp::is_cjk(0x2B91F) && !wp::is_cjk(0x3042) && !wp::is_cjk(0xAC00) && !wp::is_cjk(0x2CEB0), "outside the CJK ranges (kana, Hangul, the gap U+2B820..U+2B91F)");
  check(wp::is_strip_mark(0x301) && wp::is_strip_mark(0x64B) && wp::is_strip_mark(0x5B0) && !wp::is_strip_mark('e') && !wp::is_strip_mark(0x640), "marks stripped after NFD (Arabic tashkeel too, tatweel not)");

  // normalisation forms
  check(wp::nfd(S{0xE9}) == S{U'e', 0x301}, "NFD of e-acute");
  check(wp::nfd(S{0x1E69}) == S{U's', 0x323, 0x307}, "NFD of s with dot below and above (recursive decomposition)");
  check(wp::nfd(S{U'a', 0x301, 0x323}) == S{U'a', 0x323, 0x301}, "canonical reordering by combining class");
  check(wp::nfd(S{0xD55C}) == S{0x1112, 0x1161, 0x11AB}, "NFD of a Hangul syllable (algorithmic)");
  check(wp::nfd(S{0xFB01}) == S{0xFB01}, "ligature fi is not canonically decomposable");
  check(wp::nfc(S{U'e', 0x301}) == S{0xE9}, "NFC composes e + acute");
  check(wp::nfc(S{U'a', 0x323, 0x301}) == S{0x1EA1, 0x301}, "NFC composes the first mark only when blocked rules say so");
  check(wp::nfc(S{0x1112, 0x1161, 0x11AB}) == S{0xD55C}, "NFC composes Hangul jamo");
  check(wp::nfc(S{0x958}) == S{0x915, 0x93C}, "composition-excluded U+0958 stays decomposed");
  check(wp::nfc(wp::nfd(S{0xC5, 0x1E9B, 0x323, 0xD4DB})) == S{0xC5, 0x1E9B, 0x323, 0xD4DB}, "NFC(NFD(x)) round trip");
  check(wp::lowercase(S{U'A', U'Z', 0xC9, 0x3A3, 0x130, 0x1E9E, 0x10400}) == S{U'a', U'z', 0xE9, 0x3C3, U'i', 0x307, 0xDF, 0x10428}, "lowercase: Latin, accented, Greek sigma, I with dot (two code points), sharp S capital, Deseret");
  check(wp::lowercase(S{0x3A3, 0x3A3}) == S{0x3C3, 0x3C3}, "no final-sigma context rule");
  std::string big(200000, 'a');
  S marks = S{U'a'};
  for (int i = 0; i < 100000; ++i) { marks.push_back(i % 2 ? 0x301 : 0x323); marks.push_back(i % 3 ? 0x316 : 0x35C); }
  const auto t0 = std::chrono::steady_clock::now();
  S r = wp::nfd(marks);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  check(r.size() == marks.size() && ms < 1000, "NFD of 200k combining marks is not quadratic (" + std::to_string(static_cast<int>(ms)) + " ms)");
}

// ---- golden comparisons --------------------------------------------------------------------------------------
static int g_golden_checked = 0;

static void compare_encode(const WordPieceTokenizer& tok, const io::Json& list, const std::string& what) {
  size_t bad = 0, shown = 0;
  for (const io::Json& c : list.a) {
    const std::string& text = c.a[0].s;
    const std::vector<int> want = ints(c.a[1]);
    const std::vector<int> got = tok.encode(text);
    if (got != want) { ++bad; if (shown++ < 3) std::cout << "    MISMATCH " << show(text) << "\n      ours " << str_ids(got) << "\n      hf   " << str_ids(want) << "\n"; }
  }
  g_golden_checked += static_cast<int>(list.a.size());
  check(bad == 0, what + ": " + std::to_string(list.a.size()) + " strings identical to Hugging Face");
}

static void test_variant(const std::string& name) {
  std::cout << "[wordpiece_" << name << "]\n";
  const std::string dir = data_dir() + "/wordpiece_" + name;
  check(io::is_wordpiece_dir(dir), "is_wordpiece_dir");
  const WordPieceTokenizer tok = WordPieceTokenizer::from_dir(dir);
  const io::Json g = io::parse_json(io::read_file(dir + "/golden.json"));
  const io::Json& enc = *g.get("encode");
  check(enc.a.size() >= 500, "golden has >= 500 strings (" + std::to_string(enc.a.size()) + ")");
  check(tok.vocab_size() == static_cast<int>(g.num("vocab_size", -1)), "vocab_size");
  const io::Json& ids = *g.get("ids");
  check(tok.cls_id() == static_cast<int>(ids.num("[CLS]", -2)) && tok.sep_id() == static_cast<int>(ids.num("[SEP]", -2)) && tok.pad_id() == static_cast<int>(ids.num("[PAD]", -2)) &&
            tok.unk_id() == static_cast<int>(ids.num("[UNK]", -2)) && tok.mask_id() == static_cast<int>(ids.num("[MASK]", -2)),
        "cls / sep / pad / unk / mask ids");
  check(tok.declared_max_len() == (name == "uncased" ? 128 : 0), "declared_max_len follows the file's truncation setting (" + std::to_string(tok.declared_max_len()) + ")");
  compare_encode(tok, enc, "encode");

  size_t bad = 0;
  for (const io::Json& c : g.get("for_model")->a) {
    const std::vector<int> got = tok.encode_for_model(c.a[0].s, static_cast<int>(c.a[1].n));
    if (got != ints(c.a[2])) { if (bad++ < 3) std::cout << "    MISMATCH for_model " << show(c.a[0].s) << " max_len " << c.a[1].n << "\n      ours " << str_ids(got) << "\n      hf   " << str_ids(ints(c.a[2])) << "\n"; }
    if (got.size() > static_cast<size_t>(std::max(2.0, c.a[1].n))) ++bad;
  }
  check(bad == 0, "encode_for_model: " + std::to_string(g.get("for_model")->a.size()) + " strings identical, never longer than max_len");

  bad = 0;
  for (const io::Json& c : g.get("pairs")->a) {
    std::vector<int> types;
    const std::vector<int> got = tok.encode_pair_for_model(c.a[0].s, c.a[1].s, static_cast<int>(c.a[2].n), &types);
    if (got != ints(c.a[3]) || types != ints(c.a[4])) { if (bad++ < 3) std::cout << "    MISMATCH pair " << show(c.a[0].s) << " | " << show(c.a[1].s) << "\n      ours " << str_ids(got) << "\n      hf   " << str_ids(ints(c.a[3])) << "\n"; }
  }
  check(bad == 0, "encode_pair_for_model: " + std::to_string(g.get("pairs")->a.size()) + " pairs identical (ids and segment ids)");

  bad = 0;
  for (const io::Json& c : g.get("decode")->a) {
    const std::string a = tok.decode(ints(c.a[0]), true), b = tok.decode(ints(c.a[0]), false);
    if (a != c.a[1].s || b != c.a[2].s) { if (bad++ < 3) std::cout << "    MISMATCH decode " << str_ids(ints(c.a[0])) << "\n      ours " << show(a) << " / " << show(b) << "\n      hf   " << show(c.a[1].s) << " / " << show(c.a[2].s) << "\n"; }
  }
  check(bad == 0, "decode: " + std::to_string(g.get("decode")->a.size()) + " id lists identical (with and without special tokens)");

  bad = 0;
  for (const io::Json& c : g.get("invalid")->a) {
    const std::vector<int> got = tok.encode(from_hex(c.a[0].s));
    if (got != ints(c.a[1])) { if (bad++ < 3) std::cout << "    MISMATCH invalid UTF-8 " << c.a[0].s << "\n      ours " << str_ids(got) << "\n      hf   " << str_ids(ints(c.a[1])) << "\n"; }
  }
  check(bad == 0, "invalid UTF-8: " + std::to_string(g.get("invalid")->a.size()) + " byte strings read as U+FFFD like Python's errors=\"replace\"");

  // the fallback: only vocab.txt + tokenizer_config.json, compared with what BertTokenizerFast gives for such a folder
  if (fs::exists(dir + "/golden_vocabtxt.json")) {
    const fs::path tmp = fs::temp_directory_path() / ("aic_wp_fallback_" + name);
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    fs::copy_file(dir + "/vocab.txt", tmp / "vocab.txt");
    fs::copy_file(dir + "/tokenizer_config.json", tmp / "tokenizer_config.json");
    check(io::is_wordpiece_dir(tmp.string()), "is_wordpiece_dir on vocab.txt only");
    const WordPieceTokenizer fb = WordPieceTokenizer::from_dir(tmp.string());
    compare_encode(fb, *io::parse_json(io::read_file(dir + "/golden_vocabtxt.json")).get("encode"), "vocab.txt fallback");
    check(fb.vocab_size() == tok.vocab_size() && fb.cls_id() == tok.cls_id() && fb.mask_id() == tok.mask_id(), "fallback ids of the special tokens");
    fs::remove_all(tmp);
  }
}

// ---- the loader ----------------------------------------------------------------------------------------------
static void test_loader() {
  std::cout << "[loader and format variants]\n";
  {
    Mini m;
    WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(t.encode("Hello, World!") == std::vector<int>({5, 15, 6, 10}), "tiny tokenizer: hello , world !");
    check(t.encode("hellos unable un able") == std::vector<int>({5, 7, 12, 13, 12, 14}), "WordPiece pieces with ##: hello+##s, un+##able");
    check(t.encode("hello [MASK] [mask]") == std::vector<int>({5, 4, 1, 1, 1}), "[MASK] is its id; [mask] is not an added token: '[' 'mask' ']' are three unknown words");
    check(t.encode("zzz") == std::vector<int>({1}) && t.encode("") .empty() && t.encode("   \t\n").empty(), "unknown word -> [UNK]; empty and blank -> no ids");
    check(t.encode_for_model("hello world", 100) == std::vector<int>({2, 5, 6, 3}), "encode_for_model adds [CLS] [SEP]");
    check(t.encode_for_model("hello world a b", 4) == std::vector<int>({2, 5, 6, 3}), "truncation keeps [SEP]");
    check(t.encode_for_model("hello", 2) == std::vector<int>({2, 3}) && t.encode_for_model("hello", 1) == std::vector<int>({2, 3}), "max_len below the specials: only the specials");
    check(throws_with([&] { t.encode_for_model("a", 0); }, "max_len"), "max_len 0 throws");
    check(t.decode({2, 5, 7, 6, 10, 3}) == "hellos world!", "decode glues ## and cleans ' !'");
    check(t.decode({2, 5, 3}, false) == "[CLS] hello [SEP]" && t.decode({99999, 5}) == "hello", "decode keeps specials on request, skips unknown ids");
    check(t.id_to_token(6) == "world" && t.id_to_token(77).empty() && t.vocab_size() == 16, "id_to_token / vocab_size");
  }
  {  // normalizer variants
    Mini m; m.normalizer = "null";
    WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(t.encode("Hello hello") == std::vector<int>({1, 5}), "normalizer null: case is kept");
    m.normalizer = R"({"type":"Sequence","normalizers":[{"type":"NFD"},{"type":"Lowercase"},{"type":"StripAccents"}]})";
    WordPieceTokenizer s = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(s.encode("H\xC3\x89LLO") == std::vector<int>({5}) && s.encode("\xC3\x80 \xC3\x81 B") == std::vector<int>({8, 8, 9}), "Sequence [NFD, Lowercase, StripAccents]: HELLO with accent -> hello");
    m.normalizer = R"({"type":"Sequence","normalizers":[{"type":"Strip","strip_left":true,"strip_right":false},{"type":"NFC"},{"type":"BertNormalizer","clean_text":false,"handle_chinese_chars":false,"strip_accents":false,"lowercase":false}]})";
    WordPieceTokenizer q = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(q.encode("  a") == std::vector<int>({8}), "Sequence with Strip, NFC, BertNormalizer");
    for (const char* bad : {"NFKC", "NFKD", "Replace", "Prepend", "Precompiled"}) {
      m.normalizer = std::string("{\"type\":\"") + bad + "\"}";
      std::string msg;
      check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, bad, &msg) && msg.find("not supported") != std::string::npos, std::string("unsupported normalizer ") + bad + " is named in the error");
    }
  }
  {
    Mini m;
    m.pre = R"({"type":"Whitespace"})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "Whitespace"), "unsupported pre_tokenizer is named");
    m.pre = "null";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "pre_tokenizer"), "null pre_tokenizer is refused");
    Mini b; b.model_type = "BPE";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(b.text()); }, "BPE"), "model type BPE is named");
    Mini sw; sw.added = R"([{"id":0,"content":"[PAD]","single_word":true,"lstrip":false,"rstrip":false,"normalized":false,"special":true}])";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(sw.text()); }, "single_word"), "single_word added token is refused by name");
    Mini pp; pp.post = R"({"type":"RobertaProcessing","sep":["</s>",2],"cls":["<s>",0]})";
    WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(pp.text());
    check(t.encode("hello").size() == 1 && throws_with([&] { t.encode_for_model("hello", 8); }, "RobertaProcessing"), "unsupported post_processor: encode works, encode_for_model names it");
    Mini bp; bp.post = R"({"type":"BertProcessing","sep":["[SEP]",3],"cls":["[CLS]",2]})";
    check(WordPieceTokenizer::from_tokenizer_json(bp.text()).encode_for_model("hello", 8) == std::vector<int>({2, 5, 3}), "BertProcessing");
    {  // corrupt templates, found by the fuzzer (a $B in the single template used to dereference a null pointer; ids were cast from doubles unchecked):
       // the file still loads and encode() works, encode_for_model() names the problem
      const std::string cls = R"({"SpecialToken":{"id":"[CLS]","type_id":0}})", sep = R"({"SpecialToken":{"id":"[SEP]","type_id":0}})";
      const std::string seqa = R"({"Sequence":{"id":"A","type_id":0}})", seqb = R"({"Sequence":{"id":"B","type_id":1}})";
      auto specials = [](const std::string& sep_ids) {
        return R"("special_tokens":{"[CLS]":{"id":"[CLS]","ids":[2],"tokens":["[CLS]"]},"[SEP]":{"id":"[SEP]","ids":[)" + sep_ids + R"(],"tokens":["[SEP]"]}}})";
      };
      auto refused = [&](const std::string& post, const std::string& needle, const std::string& what) {
        Mini m;
        m.post = post;
        WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(m.text());
        check(t.encode("hello world") == std::vector<int>({5, 6}) && throws_with([&] { t.encode_for_model("hello", 8); }, needle), what);
      };
      refused(R"({"type":"TemplateProcessing","single":[)" + cls + "," + seqb + "," + sep + R"(],"pair":[],)" + specials("3"), "$B", "the single template may not use $B");
      for (const char* bad : {"1e300", "-1", "2.5", "99999999999", "\"x\""}) {
        const std::string b = bad;
        refused(R"({"type":"TemplateProcessing","single":[)" + cls + "," + seqa + "," + sep + R"(],"pair":[],)" + specials(b), "non-negative integer", "template token id " + b + " is refused");
        refused(R"({"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"[CLS]","type_id":)" + b + "}}," + seqa + "," + sep + R"(],"pair":[],)" + specials("3"),
                "non-negative integer", "template type_id " + b + " is refused");
        refused(R"({"type":"BertProcessing","sep":["[SEP]",)" + b + R"(],"cls":["[CLS]",2]})", "non-negative integer", "BertProcessing id " + b + " is refused");
      }
    }
    Mini np; np.post = "null";
    check(WordPieceTokenizer::from_tokenizer_json(np.text()).encode_for_model("hello", 8) == std::vector<int>({2, 5, 3}), "post_processor null: BERT convention from [CLS] / [SEP]");
    Mini nd; nd.decoder = "null";
    check(WordPieceTokenizer::from_tokenizer_json(nd.text()).decode({5, 7, 6}) == "hello ##s world", "decoder null: tokens joined by spaces");
    Mini ud; ud.decoder = R"({"type":"ByteLevel"})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(ud.text()).decode({5}); }, "ByteLevel"), "unsupported decoder is named when decoding");
    Mini mc; mc.model_type = "WordPiece"; mc.extra_model = "";
    mc.normalizer = R"({"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":false,"strip_accents":false,"lowercase":false})";
    check(WordPieceTokenizer::from_tokenizer_json(mc.text()).encode("a\xE4\xBD\xA0" "b") == std::vector<int>({1}), "handle_chinese_chars false: 'a<CJK>b' is one word, unknown");
    check(WordPieceTokenizer::from_tokenizer_json(Mini().text()).encode("a\xE4\xBD\xA0" "b") == std::vector<int>({8, 1, 9}), "handle_chinese_chars true: spaces around the CJK character");
  }
  {  // unknown token missing from the vocabulary
    Mini m;
    m.vocab = R"({"[PAD]":0,"a":1,"[CLS]":2,"[SEP]":3,"##b":4})";
    m.added = "[]";
    WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(t.encode("a ab") == std::vector<int>({1, 1, 4}) && t.unk_id() == -1, "vocabulary without [UNK]: known text works, unk_id() is -1");
    check(throws_with([&] { t.encode("zz"); }, "[UNK]"), "an unsplittable word without [UNK] throws a readable error");
  }
  {  // added tokens: ids outside the vocabulary, overlapping tokens, normalized flag
    Mini m;
    m.added = R"([{"id":0,"content":"[PAD]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
              R"({"id":1,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
              R"({"id":20,"content":"<a>","single_word":false,"lstrip":true,"rstrip":true,"normalized":false,"special":true},)"
              R"({"id":21,"content":"<a><b>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},)"
              R"({"id":22,"content":"Hello World","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":false}])";
    WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(m.text());
    check(t.encode("a<a>b<a><b>a") == std::vector<int>({8, 20, 9, 21, 8}), "leftmost-longest: <a><b> wins over <a>");
    check(t.encode("say HELLO WORLD now") == std::vector<int>({1, 22, 1}), "normalized token matches after lower-casing");
    check(t.vocab_size() == 23 && t.id_to_token(22) == "hello world" && t.decode({22, 20}, true) == "hello world", "ids outside the vocabulary: vocab_size, id_to_token, decode (a normalized added token shows its normalized text, as in tokenizers)");
  }
  {  // vocab.txt
    const std::string txt = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\n##s\nworld\n";
    WordPieceTokenizer t = WordPieceTokenizer::from_vocab_txt(txt, R"({"do_lower_case":true})");
    check(t.encode("Hello Worlds [MASK]") == std::vector<int>({5, 7, 6, 4}), "vocab.txt: lower-case, world+##s, [MASK] literal");
    check(t.encode("Hello Worlds") == std::vector<int>({5, 7, 6}) && t.cls_id() == 2 && t.sep_id() == 3 && t.mask_id() == 4 && t.pad_id() == 0 && t.unk_id() == 1, "vocab.txt: ids and specials");
    WordPieceTokenizer crlf = WordPieceTokenizer::from_vocab_txt("[UNK]\r\n[CLS]\r\n[SEP]\r\nab\r\n", "");
    check(crlf.encode("ab") == std::vector<int>({3}) && crlf.vocab_size() == 4, "vocab.txt with CRLF line ends");
    WordPieceTokenizer cased = WordPieceTokenizer::from_vocab_txt("[UNK]\n[CLS]\n[SEP]\nAb\nab\n\xC3\xA9\n", R"({"do_lower_case":false,"strip_accents":false})");
    check(cased.encode("Ab ab \xC3\xA9") == std::vector<int>({3, 4, 5}), "vocab.txt cased: do_lower_case false keeps case and accents");
    WordPieceTokenizer dup = WordPieceTokenizer::from_vocab_txt("[UNK]\nx\nx\n", "");
    check(dup.encode("x") == std::vector<int>({2}), "duplicate token: the later line wins");
    check(throws_with([&] { WordPieceTokenizer::from_vocab_txt("", ""); }, "empty"), "empty vocab.txt throws");
    check(throws_with([&] { WordPieceTokenizer::from_vocab_txt("a\n", "{broken"); }, "tokenizer_config.json"), "broken tokenizer_config.json is reported");
    check(throws_with([&] { WordPieceTokenizer::from_vocab_txt("a\n", R"({"do_lower_case":"yes"})"); }, "do_lower_case"), "wrong type in tokenizer_config.json is reported");
  }
  {  // from_dir errors and detection
    const fs::path tmp = fs::temp_directory_path() / "aic_wp_dirs";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "empty");
    fs::create_directories(tmp / "bpe");
    { std::ofstream(tmp / "bpe" / "tokenizer.json") << R"({"model":{"type":"BPE","vocab":{"a":0},"merges":[]}})"; std::ofstream(tmp / "bpe" / "vocab.json") << "{}"; }
    check(!io::is_wordpiece_dir((tmp / "empty").string()) && !io::is_wordpiece_dir((tmp / "bpe").string()) && !io::is_wordpiece_dir((tmp / "missing").string()), "is_wordpiece_dir: no for empty, BPE and missing folders");
    check(throws_with([&] { WordPieceTokenizer::from_dir((tmp / "empty").string()); }, "neither tokenizer.json nor vocab.txt"), "from_dir on an empty folder names what is missing");
    check(throws_with([&] { WordPieceTokenizer::from_dir((tmp / "bpe").string()); }, "BPE"), "from_dir on a BPE folder says so");
    { std::ofstream(tmp / "empty" / "tokenizer.json") << "{"; }
    check(!io::is_wordpiece_dir((tmp / "empty").string()) && throws_with([&] { WordPieceTokenizer::from_dir((tmp / "empty").string()); }, "tokenizer.json"), "truncated tokenizer.json: not a WordPiece dir, readable error");
    fs::remove_all(tmp);
  }
  {  // hostile numbers
    Mini m;
    m.vocab = R"({"[UNK]":0,"a":2147483647})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "not dense"), "huge vocabulary id is refused instead of allocating gigabytes");
    m.vocab = R"({"[UNK]":0,"a":-1})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "non-negative"), "negative id");
    m.vocab = R"({"[UNK]":0,"a":1.5})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "integers"), "fractional id");
    m.vocab = R"({"[UNK]":0,"a\ud800":1})";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(m.text()); }, "surrogate"), "lone surrogate escape");
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(std::string(100000, '[')); }, "{"), "100000 nested brackets: error, no stack overflow");
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json("{\"normalizer\":" + std::string(5000, '[') + "}"); }, "too deep"), "deeply nested normalizer: error, no stack overflow");
    Mini w; w.extra_model = R"(,"max_input_chars_per_word":-5)";
    check(throws_with([&] { WordPieceTokenizer::from_tokenizer_json(w.text()); }, "max_input_chars_per_word"), "negative max_input_chars_per_word");
  }
}

// ---- robustness ---------------------------------------------------------------------------------------------
static void test_robustness() {
  std::cout << "[robustness]\n";
  const std::string dir = data_dir() + "/wordpiece_added";
  const WordPieceTokenizer tok = WordPieceTokenizer::from_dir(dir);
  std::mt19937_64 rng(12345);
  // random bytes, biased to the interesting ones
  size_t total_ids = 0;
  bool ok = true;
  for (int i = 0; i < 4000; ++i) {
    std::string s(rng() % 200, '\0');
    for (char& c : s) { const unsigned r = static_cast<unsigned>(rng() % 10); c = static_cast<char>(r < 4 ? rng() % 256 : r < 6 ? 0x80 + rng() % 64 : r < 8 ? 0xC0 + rng() % 56 : "[]<>MASK #x"[rng() % 11]); }
    try { total_ids += tok.encode(s).size(); } catch (...) { ok = false; }
  }
  check(ok, "4000 random byte strings (mostly invalid UTF-8): no exception, no crash (" + std::to_string(total_ids) + " ids)");

  // very long and degenerate inputs
  const auto t0 = std::chrono::steady_clock::now();
  size_t n = 0;
  n += tok.encode(std::string(2000000, 'a')).size();                      // one 2M-character word -> [UNK]
  std::string many; for (int i = 0; i < 100000; ++i) many += "[MASK]";
  n += tok.encode(many).size();
  std::string sp(3000000, ' ');
  n += tok.encode(sp).size();
  std::string lstrip_run; for (int i = 0; i < 20000; ++i) lstrip_run += "  <<x>>  ";
  n += tok.encode(lstrip_run).size();
  std::string comb = "a"; for (int i = 0; i < 300000; ++i) comb += "\xCC\x81\xCC\xA3";  // 600k combining marks after one letter
  n += tok.encode(comb).size();
  std::string words; for (int i = 0; i < 100000; ++i) words += "word" + std::to_string(i) + " ";
  n += tok.encode(words).size();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  check(n > 100000 && secs < 20, "2M-char word, 100k [MASK], 3M spaces, 600k marks, 100k words: finished in " + std::to_string(secs) + " s");

  // corrupt tokenizer.json files must be rejected or loaded, never crash or hang
  const std::string good = io::read_file(dir + "/tokenizer.json");
  int rejected = 0, loaded = 0;
  for (int i = 0; i < 1500; ++i) {
    std::string s = good;
    switch (rng() % 5) {
      case 0: s.resize(rng() % s.size()); break;                                                          // truncated
      case 1: for (int k = 0, e = 1 + static_cast<int>(rng() % 8); k < e; ++k) s[rng() % s.size()] = static_cast<char>(rng()); break;  // random bytes
      case 2: { const size_t a = rng() % s.size(); s.erase(a, rng() % 200); break; }                       // deleted range
      case 3: { const size_t a = rng() % s.size(); s.insert(a, s.substr(rng() % s.size(), rng() % 100)); break; }  // duplicated piece
      default: { const size_t a = rng() % s.size(); s[a] = "{}[]\",:0-9tfn\\"[rng() % 14]; break; }          // structural character
    }
    try { WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(s); ++loaded; try { t.encode("Hello wörld [MASK] 你好"); t.decode({1, 2, 3, 4000}); } catch (const std::runtime_error&) {} }
    catch (const std::runtime_error&) { ++rejected; }
  }
  check(rejected + loaded == 1500 && rejected > 100, "1500 corrupted tokenizer.json files: " + std::to_string(rejected) + " rejected with std::runtime_error, " + std::to_string(loaded) + " loaded, none crashed");
  rejected = loaded = 0;
  const std::string vt = io::read_file(dir + "/../wordpiece_uncased/vocab.txt");
  for (int i = 0; i < 300; ++i) {
    std::string s = vt;
    for (int k = 0, e = 1 + static_cast<int>(rng() % 20); k < e; ++k) s[rng() % s.size()] = static_cast<char>(rng());
    try { WordPieceTokenizer t = WordPieceTokenizer::from_vocab_txt(s, rng() % 2 ? "" : "{\"do_lower_case\":false}"); try { t.encode("Hello wörld"); } catch (const std::runtime_error&) {} ++loaded; }
    catch (const std::runtime_error&) { ++rejected; }
  }
  check(rejected + loaded == 300, "300 corrupted vocab.txt files: all loaded or rejected cleanly");
}

// ---- scale ---------------------------------------------------------------------------------------------------
static void test_scale() {
  std::cout << "[120k vocabulary]\n";
  Mini m;
  m.vocab = R"({"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4)";
  std::mt19937_64 rng(7);
  const int N = 120000;
  std::vector<std::string> toks;
  for (int i = 5; i < N; ++i) {
    std::string t;
    const int len = 1 + static_cast<int>(rng() % 9);
    for (int k = 0; k < len; ++k) t += static_cast<char>('a' + rng() % 26);
    if (i % 3 == 0) t = "##" + t;
    toks.push_back(t);
    m.vocab += ",\"" + t + "_" + std::to_string(i) + "\":" + std::to_string(i);  // unique keys
  }
  for (char c = 'a'; c <= 'z'; ++c) { m.vocab += std::string(",\"") + c + "\":" + std::to_string(N + c - 'a'); m.vocab += std::string(",\"##") + c + "\":" + std::to_string(N + 26 + c - 'a'); }
  m.vocab += "}";
  const std::string text = m.text();
  const auto t0 = std::chrono::steady_clock::now();
  const WordPieceTokenizer t = WordPieceTokenizer::from_tokenizer_json(text);
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  check(t.vocab_size() == N + 52, "120k-entry vocabulary loaded (" + std::to_string(text.size() / 1024) + " KB of JSON)");
  check(load_s < 1.0, "loads in " + std::to_string(static_cast<int>(load_s * 1000)) + " ms (limit 1000 ms)");
  std::string doc;
  for (int i = 0; i < 200000; ++i) { doc += toks[rng() % toks.size()].substr(0, 2) + "x"; doc += i % 7 ? " " : ", "; }
  const auto t1 = std::chrono::steady_clock::now();
  const size_t n = t.encode(doc).size();
  const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  std::cout << "  info  encoded " << doc.size() / 1024 << " KB (" << n << " ids) in " << static_cast<int>(enc_s * 1000) << " ms\n";
  check(n > 200000 && enc_s < 5.0, "encoding throughput is sane");
  // single letters spell every word, so the greedy match is exercised against a large vocabulary
  check(t.encode("abc") == std::vector<int>({N, N + 26 + 1, N + 26 + 2}), "letters fall back to single pieces: a ##b ##c");
}

int main(int argc, char** argv) {
  try {
    test_helpers();
    for (const char* v : {"uncased", "cased", "arabic", "uncased_nostrip", "seqnorm", "nonorm", "added"}) test_variant(v);
    test_loader();
    test_robustness();
    test_scale();
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  (void)argc; (void)argv;
  std::cout << "\n" << g_golden_checked << " golden strings compared\n";
  if (g_fail) { std::cout << g_fail << " FAILED\n"; return 1; }
  std::cout << "wordpiece tests passed\n";
  return 0;
}
