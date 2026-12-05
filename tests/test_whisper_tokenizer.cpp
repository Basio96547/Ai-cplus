// io/whisper_tokenizer against transformers' WhisperTokenizer (v5, tokenizers backend), scripts/make_whisper_tokenizer_fixture.py:
//   * encode: 2456 strings (Arabic, accents, numbers in several scripts, emoji, whitespace variants, random Unicode, special tokens and
//     timestamps inside the text, near misses, long repeats) give the same ids, from a tokenizer.json folder and from the
//     vocab.json + merges.txt + added_tokens.json folder
//   * decode: the same strings and 701 random id sequences (cut multi-byte characters, specials, timestamps, prompts, unknown ids),
//     with and without skip_special_tokens
//   * the UTF-8 repair against Python's errors="replace"
//   * pre-tokenizer pieces, timestamp removal, error messages for hostile files, mutation fuzz of every file, hostile texts
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/json.h"
#include "io/whisper_tokenizer.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;
using io::WhisperTokenizer;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string find_dir() {
  for (const char* d : {"tests/data/whisper_tok", "../tests/data/whisper_tok", "../../tests/data/whisper_tok", "data/whisper_tok"}) {
    std::ifstream f(std::string(d) + "/cases.json");
    if (f) return d;
  }
  throw std::runtime_error("tests/data/whisper_tok/cases.json not found (run from the repository root)");
}
static std::string hex_to_bytes(const std::string& h) {
  std::string r;
  for (size_t i = 0; i + 1 < h.size(); i += 2) r += static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16));
  return r;
}
static std::vector<int> ids_of(const io::Json& j) {
  std::vector<int> r;
  for (const io::Json& e : j.a) r.push_back(static_cast<int>(e.n));
  return r;
}
static bool throws_with(const std::function<void()>& f, const std::string& needle) {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}
static std::string show(const std::string& s) {
  std::string r;
  for (unsigned char c : s) {
    if (c >= 0x20 && c < 0x7f) r += static_cast<char>(c);
    else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); r += b; }
    if (r.size() > 90) { r += "..."; break; }
  }
  return r;
}

struct Cases { io::Json root; };

static void run_differential(const std::string& label, const WhisperTokenizer& tok, const io::Json& cases) {
  const io::Json& enc = *cases.get("encode");
  int bad_enc = 0, bad_dec = 0, bad_skip = 0, shown = 0;
  for (const io::Json& c : enc.a) {
    const std::string text = c.get("text")->s;
    const std::vector<int> want = ids_of(*c.get("ids"));
    const std::vector<int> got = tok.encode(text);
    if (got != want) {
      ++bad_enc;
      if (shown++ < 5) {
        std::printf("   encode mismatch for \"%s\"\n     got ", show(text).c_str());
        for (int i : got) std::printf("%d ", i);
        std::printf("\n     want ");
        for (int i : want) std::printf("%d ", i);
        std::printf("\n");
      }
    }
    // decoding the reference ids (not ours), so an encode difference does not hide a decode one
    if (tok.decode(want, false) != c.get("decoded")->s) ++bad_dec;
    if (tok.decode(want, true) != c.get("decoded_skip")->s) ++bad_skip;
  }
  char b[200];
  std::snprintf(b, sizeof b, "%s: encode == transformers on %zu strings (%d differ)", label.c_str(), enc.a.size(), bad_enc);
  check(bad_enc == 0 && enc.a.size() >= 2000, b);
  std::snprintf(b, sizeof b, "%s: decode == transformers on the same %zu id lists, skip_special_tokens False / True (%d / %d differ)", label.c_str(), enc.a.size(), bad_dec, bad_skip);
  check(bad_dec == 0 && bad_skip == 0, b);
  const io::Json& dec = *cases.get("decode");
  int bd = 0, bs = 0;
  shown = 0;
  for (const io::Json& c : dec.a) {
    const std::vector<int> ids = ids_of(*c.get("ids"));
    const std::string p = tok.decode(ids, false), s = tok.decode(ids, true);
    if (p != c.get("plain")->s) { ++bd; if (shown++ < 4) std::printf("   plain mismatch: got \"%s\" want \"%s\"\n", show(p).c_str(), show(c.get("plain")->s).c_str()); }
    if (s != c.get("skip")->s) { ++bs; if (shown++ < 4) std::printf("   skip mismatch: got \"%s\" want \"%s\"\n", show(s).c_str(), show(c.get("skip")->s).c_str()); }
  }
  std::snprintf(b, sizeof b, "%s: decode == transformers on %zu random id lists (%d / %d differ)", label.c_str(), dec.a.size(), bd, bs);
  check(bd == 0 && bs == 0, b);
  // own property: text without added-token syntax survives encode -> decode (all bytes are kept)
  int rt_bad = 0, rt_n = 0;
  for (const io::Json& c : enc.a) {
    const std::string text = c.get("text")->s;
    if (text.find("<|") != std::string::npos || WhisperTokenizer::utf8_lossy(text) != text) continue;
    ++rt_n;
    if (tok.decode(tok.encode(text), false) != text) ++rt_bad;
  }
  std::snprintf(b, sizeof b, "%s: decode(encode(text)) == text for %d strings without added-token syntax (%d differ)", label.c_str(), rt_n, rt_bad);
  check(rt_bad == 0 && rt_n > 1500, b);
}

static void test_basics(const WhisperTokenizer& tok, const io::Json& cases) {
  const int sot = static_cast<int>(cases.num("sot", -1)), prev = static_cast<int>(cases.num("prev", -1)), eot = static_cast<int>(cases.num("eot", -1));
  check(tok.token_id("<|startoftranscript|>") == sot && tok.token_id("<|startofprev|>") == prev && tok.token_id("<|endoftext|>") == eot && tok.token_id("<|en|>") == sot + 1 && tok.token_id("<|nonexistent|>") == -1,
        "token ids of the special tokens");
  check(tok.vocab_size() == static_cast<int>(cases.num("vocab_size", 0)), "vocab_size counts the added tokens");
  check(tok.is_special(sot) && tok.is_special(eot) && !tok.is_special(tok.token_id("<|0.00|>")) && !tok.is_special(5) && !tok.is_special(-1) && !tok.is_special(1 << 30),
        "special flags: specials yes, timestamps and ordinary tokens no");
  check(tok.known(5) && !tok.known(-1) && !tok.known(tok.vocab_size()) && tok.token_text(tok.vocab_size()).empty(), "known() / token_text() reject ids outside the vocabulary");
  check(tok.merge_count() > 1500, "merges loaded");
}

static void test_pretokenizer() {
  auto split = [](const std::string& s) {
    std::vector<std::string> r;
    for (const auto& [a, b] : WhisperTokenizer::pretokenize(s)) r.push_back(s.substr(a, b - a));
    return r;
  };
  using V = std::vector<std::string>;
  check(split("Hello, world!") == V({"Hello", ",", " world", "!"}), "pieces: words, punctuation, the space belongs to the next word");
  check(split("I'm don't we're it's she'll I'd they've") == V({"I", "'m", " don", "'t", " we", "'re", " it", "'s", " she", "'ll", " I", "'d", " they", "'ve"}), "pieces: contractions");
  check(split("I'M DON'T") == V({"I", "'", "M", " DON", "'", "T"}), "pieces: contractions are case-sensitive");
  check(split("123 456") == V({"123", " 456"}) && split("a1b2") == V({"a", "1", "b", "2"}) && split("3.14") == V({"3", ".", "14"}), "pieces: digit runs stay together (not one by one)");
  check(split("  a") == V({" ", " a"}) && split("a  ") == V({"a", "  "}) && split("a   b") == V({"a", "  ", " b"}), "pieces: whitespace runs leave one space for the next word");
  check(split("a\n\nb") == V({"a", "\n", "\n", "b"}) && split(" \n") == V({" \n"}) && split("\n a") == V({"\n", " a"}), "pieces: newlines are whitespace");
  check(split("") == V() && split(" ") == V({" "}) && split("!!") == V({"!!"}) && split(" !!") == V({" !!"}) && split("a!!b") == V({"a", "!!", "b"}), "pieces: edges");
  check(split("مرحبا بالعالم") == V({"مرحبا", " بالعالم"}), "pieces: Arabic letters are \\p{L}");
  check(split("e\xCC\x81") == V({"e", "\xCC\x81"}), "pieces: a combining mark is neither a letter nor a number");
  check(split("\xC2\xA0x") == V({"\xC2\xA0", "x"}) && split("x\xE3\x80\x80y") == V({"x", "\xE3\x80\x80", "y"}), "pieces: no-break and ideographic space are \\s, not the optional ' '");
  check(split("\xD9\xA1\xD9\xA2 x") == V({"\xD9\xA1\xD9\xA2", " x"}), "pieces: Arabic-Indic digits are \\p{N}");
}

static void test_timestamps_and_lossy(const io::Json& cases) {
  check(WhisperTokenizer::strip_timestamps("a<|0.00|>b<|12.34|>c") == "abc" && WhisperTokenizer::strip_timestamps("<|1.2|>") == "" &&
            WhisperTokenizer::strip_timestamps("<|1|>") == "<|1|>" && WhisperTokenizer::strip_timestamps("<|1.|>") == "<|1.|>" && WhisperTokenizer::strip_timestamps("<|.5|>") == "<|.5|>" &&
            WhisperTokenizer::strip_timestamps("<|1.2.3|>") == "<|1.2.3|>" && WhisperTokenizer::strip_timestamps("<|1.2|") == "<|1.2|" && WhisperTokenizer::strip_timestamps("<<|1.2|>>") == "<>" &&
            WhisperTokenizer::strip_timestamps("<|en|>") == "<|en|>" && WhisperTokenizer::strip_timestamps("<|\xD9\xA1.\xD9\xA2|>") == "",
        "timestamp removal follows re.sub(r\"<\\|(\\d+\\.\\d+)\\|>\")");
  int bad = 0;
  const io::Json& l = *cases.get("lossy");
  for (const io::Json& c : l.a)
    if (WhisperTokenizer::utf8_lossy(hex_to_bytes(c.get("hex")->s)) != c.get("text")->s) ++bad;
  char b[160];
  std::snprintf(b, sizeof b, "UTF-8 repair == Python errors=\"replace\" on %zu byte strings (%d differ)", l.a.size(), bad);
  check(bad == 0 && l.a.size() > 400, b);
}

static void test_errors(const std::string& dir) {
  const std::string vocab = io::read_file(dir + "/files/vocab.json"), merges = io::read_file(dir + "/files/merges.txt"), added = io::read_file(dir + "/files/added_tokens.json");
  const std::string tj = io::read_file(dir + "/json/tokenizer.json");
  auto from = [&](const std::string& v, const std::string& m, const std::string& a = "") { return WhisperTokenizer::from_files(v, m, a); };
  check(throws_with([&] { from("[1]", merges); }, "not a JSON object"), "error: vocab.json is not an object");
  check(throws_with([&] { from("{\"a\": 1}", merges); }, "no token for byte"), "error: a vocabulary without the byte symbols is refused");
  std::string v2 = vocab;
  v2.replace(v2.rfind("1999"), 4, "99999999");
  check(throws_with([&] { from(v2, merges); }, "not a token id"), "error: a token id of 99999999 is refused (no huge allocation)");
  std::string v3 = vocab;
  v3.replace(v3.rfind("1999"), 4, "1998");
  check(throws_with([&] { from(v3, merges); }, "id 1998"), "error: two tokens with the same id");
  check(throws_with([&] { from(vocab, merges + "zzz yyy\n"); }, "not in the vocabulary"), "error: a merge that uses an unknown token");
  check(throws_with([&] { from(vocab, merges + "onlyone\n"); }, "merges.txt line"), "error: a merge line without two tokens");
  check(throws_with([&] { from(vocab, merges + "a b c\n"); }, "merges.txt line"), "error: a merge line with three tokens");
  check(throws_with([&] { from(vocab, merges, "{\"<|x|>\": -4}"); }, "not a token id"), "error: a negative added token id");
  check(throws_with([&] { from(vocab, merges, "{\"<|x|>\": 1.5}"); }, "not a token id"), "error: a fractional added token id");
  check(throws_with([&] { from(vocab, merges, "{\"\": 5000}"); }, "no content"), "error: an added token without content");
  check(throws_with([&] { WhisperTokenizer::from_tokenizer_json("[]"); }, "not a JSON object"), "error: tokenizer.json is an array");
  check(throws_with([&] { WhisperTokenizer::from_tokenizer_json("{}"); }, "no model"), "error: tokenizer.json without a model");
  auto swap = [&](const std::string& what, const std::string& with) { std::string t = tj; const size_t p = t.find(what); if (p == std::string::npos) throw std::runtime_error("fixture: " + what + " not found"); t.replace(p, what.size(), with); return t; };
  check(throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"normalizer\":null", "\"normalizer\":{\"type\":\"NFC\"}")); }, "normalizer") ||
            throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"normalizer\": null", "\"normalizer\": {\"type\":\"NFC\"}")); }, "normalizer"),
        "error: a normalizer is refused");
  check(throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"type\": \"BPE\"", "\"type\": \"WordPiece\"")); }, "not BPE") ||
            throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"type\":\"BPE\"", "\"type\":\"WordPiece\"")); }, "not BPE"),
        "error: another model type is refused");
  check(throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"lstrip\": false", "\"lstrip\": true")); }, "lstrip") || throws_with([&] { WhisperTokenizer::from_tokenizer_json(swap("\"lstrip\":false", "\"lstrip\":true")); }, "lstrip"),
        "error: added tokens with lstrip are refused");
  check(throws_with([&] { WhisperTokenizer::from_dir("/nonexistent/whisper"); }, ""), "error: a missing folder");
}

static void test_fuzz(const std::string& dir) {
  std::mt19937 rng(777);
  const std::string files[] = {dir + "/files/vocab.json", dir + "/files/merges.txt", dir + "/files/added_tokens.json", dir + "/json/tokenizer.json", dir + "/files/tokenizer_config.json"};
  std::string content[5];
  for (int i = 0; i < 5; ++i) content[i] = io::read_file(files[i]);
  auto mutate = [&](std::string s) {
    const int n = 1 + static_cast<int>(rng() % 5);
    for (int k = 0; k < n && !s.empty(); ++k) {
      const size_t pos = rng() % s.size();
      switch (rng() % 7) {
        case 0: s[pos] = static_cast<char>(rng()); break;
        case 1: s.erase(pos, 1 + rng() % 12); break;
        case 2: s.insert(pos, std::string(1 + rng() % 3, "{}[]\":,-.0123456789eE \n\\u"[rng() % 24])); break;
        case 3: s.resize(pos); break;
        case 4: { const char* big[] = {"99999999999", "-1", "1e400", "0.5", "null", "[]", "{}", "\"x\"", "4000001", "true"}; s.replace(pos, 1 + rng() % 3, big[rng() % 10]); break; }
        case 5: s.insert(pos, s.substr(rng() % s.size(), 1 + rng() % 30)); break;
        default: s[pos] = static_cast<char>('0' + rng() % 10); break;
      }
    }
    return s;
  };
  int built = 0, refused = 0, other = 0, used = 0;
  const std::string probe = "Hello, world! مرحبا ١٢٣ <|en|> <|0.00|> \xF0\x9F\x98\x80 caf\xC3\xA9";
  for (int i = 0; i < 1200; ++i) {
    const int which = i % 5;
    std::string c[5] = {content[0], content[1], content[2], content[3], content[4]};
    c[which] = mutate(c[which]);
    try {
      const WhisperTokenizer t = which == 3 ? WhisperTokenizer::from_tokenizer_json(c[3]) : WhisperTokenizer::from_files(c[0], c[1], c[2], which == 4 ? c[4] : std::string());
      ++built;
      const std::vector<int> ids = t.encode(probe);
      (void)t.decode(ids, false);
      (void)t.decode(ids, true);
      std::vector<int> junk;
      for (int k = 0; k < 40; ++k) junk.push_back(static_cast<int>(rng() % 5000) - 100);
      (void)t.decode(junk, true);
      ++used;
    } catch (const std::runtime_error&) { ++refused; } catch (...) { ++other; }
  }
  char b[200];
  std::snprintf(b, sizeof b, "1200 mutated tokenizer files: %d refused with a readable error, %d built and used, %d other exceptions", refused, built, other);
  check(other == 0 && refused > 300 && used == built, b);
}

static void test_hostile_text(const WhisperTokenizer& tok) {
  std::mt19937 rng(99);
  bool ok = true;
  for (int i = 0; i < 300; ++i) {  // random bytes: invalid UTF-8 everywhere
    std::string s;
    const int n = static_cast<int>(rng() % 200);
    for (int k = 0; k < n; ++k) s += static_cast<char>(rng());
    try {
      const std::vector<int> ids = tok.encode(s);
      const std::string back = tok.decode(ids, false);
      ok = ok && WhisperTokenizer::utf8_lossy(back) == back;  // the output is always valid UTF-8
    } catch (...) { ok = false; }
  }
  check(ok, "random bytes encode without a crash and decode to valid UTF-8");
  double t0 = now_ms();
  const std::string long_a(1 << 20, 'a');
  const std::vector<int> ia = tok.encode(long_a);
  const double t_a = now_ms() - t0;
  check(tok.decode(ia, false) == long_a, "1 MiB of 'a' (one huge word) round-trips");
  t0 = now_ms();
  const std::string spaces(1 << 20, ' ');
  const std::vector<int> is = tok.encode(spaces);
  const double t_s = now_ms() - t0;
  check(tok.decode(is, false) == spaces, "1 MiB of spaces round-trips");
  std::string text;
  while (text.size() < (1 << 20)) text += "The quick brown fox, \xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 123 jumps over the lazy dog. ";
  t0 = now_ms();
  const std::vector<int> it = tok.encode(text);
  const double t_t = now_ms() - t0;
  check(tok.decode(it, false) == text, "1 MiB of mixed text round-trips");
  check(t_a < 4000 && t_s < 4000 && t_t < 4000, "encode of 1 MiB stays linear-ish: one huge word " + std::to_string(static_cast<int>(t_a)) + " ms, spaces " + std::to_string(static_cast<int>(t_s)) + " ms, text " + std::to_string(static_cast<int>(t_t)) + " ms");
  bool emptyok = tok.encode("").empty() && tok.decode({}, false).empty() && tok.decode({}, true).empty() && tok.decode({-5, 1 << 30, -1}, true).empty();
  check(emptyok, "empty text, empty ids, ids outside the vocabulary");
}

// The merge-free byte vocabulary used by the self-contained test model (engine/whisper.cpp make_tiny_whisper_model): id = byte value.
static void test_byte_vocab() {
  const WhisperTokenizer tok = WhisperTokenizer::from_files(WhisperTokenizer::byte_level_vocab_json(), "#version: 0.2\n", "{\"<|endoftext|>\": 256}");
  check(tok.vocab_size() == 257 && tok.is_special(256) && tok.merge_count() == 0, "byte vocabulary: 256 bytes + <|endoftext|>, no merges");
  std::string every;
  for (int b = 0; b < 256; ++b) every += static_cast<char>(b);
  const std::vector<int> ids = tok.encode(std::string("hi \"q\" \\ \xd8\xa7\xd9\x84"));
  bool same = true;
  for (size_t i = 0; i < ids.size(); ++i) same = same && ids[i] == static_cast<int>(static_cast<unsigned char>(std::string("hi \"q\" \\ \xd8\xa7\xd9\x84")[i]));
  check(same && ids.size() == std::string("hi \"q\" \\ \xd8\xa7\xd9\x84").size(), "byte vocabulary: every UTF-8 byte of a text is one token with id = byte");
  std::vector<int> all(256);
  for (int b = 0; b < 256; ++b) all[static_cast<size_t>(b)] = b;
  check(tok.decode_bytes(all, false) == every, "byte vocabulary: ids 0..255 decode to the bytes 0..255");
  check(tok.decode(ids, true) == "hi \"q\" \\ \xd8\xa7\xd9\x84", "byte vocabulary: decode(encode(text)) == text");
}

int main() {
  try {
    test_byte_vocab();
    const std::string dir = find_dir();
    const io::Json cases = io::parse_json(io::read_file(dir + "/cases.json"));
    const WhisperTokenizer from_files = WhisperTokenizer::from_dir(dir + "/files");
    const WhisperTokenizer from_json = WhisperTokenizer::from_dir(dir + "/json");
    test_basics(from_files, cases);
    test_basics(from_json, cases);
    double t0 = now_ms();
    run_differential("vocab.json + merges.txt + added_tokens.json", from_files, cases);
    run_differential("tokenizer.json", from_json, cases);
    std::printf("      differential test time %.0f ms\n", now_ms() - t0);
    test_pretokenizer();
    test_timestamps_and_lossy(cases);
    test_errors(dir);
    test_fuzz(dir);
    test_hostile_text(from_files);
  } catch (const std::exception& e) {
    check(false, std::string("whisper tokenizer test: ") + e.what());
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
