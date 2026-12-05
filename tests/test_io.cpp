// CPU-only tests for the model I/O layer: JSON, safetensors (F32/BF16/F16), the byte-level BPE tokenizer,
// the SentencePiece-Unigram tokenizer (checked against Hugging Face's own output stored in tests/data/unigram_tiny)
// and PEFT-layout LoRA save/load.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <functional>
#include <iostream>

#include "io/json.h"
#include "io/safetensors.h"
#include "io/tokenizer.h"
#include "io/unigram.h"
#include "nn/llama.h"
#include "nn/lora_io.h"

using namespace aic;
static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
static std::string tmpdir() {
  auto p = std::filesystem::temp_directory_path() / "aic_test_io";
  std::filesystem::create_directories(p);
  return p.string();
}

static void test_json() {
  std::cout << "[json]\n";
  io::Json j = io::parse_json(R"({"a": 1.5, "b": [true, null, "x\ny"], "c": {"d": -2e2}, "e": "café 😀"})");
  check(j.num("a", 0) == 1.5, "number");
  check(j.get("b")->a.size() == 3 && j.get("b")->a[0].b && j.get("b")->a[2].s == "x\ny", "array / bool / escape");
  check(j.get("c")->num("d", 0) == -200.0, "nested exponent");
  check(j.get("e")->s == "caf\xC3\xA9 \xF0\x9F\x98\x80", "\\u escapes and surrogate pair -> UTF-8");
  check(j.num("missing", 7) == 7, "fallback");
  bool threw = false;
  try { io::parse_json("{\"a\": "); } catch (const std::exception&) { threw = true; }
  check(threw, "malformed input throws");
}

static void write_raw_safetensors(const std::string& path, const std::string& header, const std::string& data) {
  std::ofstream f(path, std::ios::binary);
  uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

static void test_safetensors() {
  std::cout << "[safetensors]\n";
  const std::string d = tmpdir();
  Tensor a = Tensor::randn({3, 5}, 1), b = Tensor::randn({7}, 2);
  io::write_safetensors(d + "/rt.safetensors", {{"a", a}, {"b.weight", b}});
  io::SafetensorsFile f(d + "/rt.safetensors");
  Tensor a2 = f.load("a"), b2 = f.load("b.weight");
  bool same = a2.shape() == a.shape() && b2.shape() == b.shape() && std::memcmp(a2.data(), a.data(), a.numel() * 4) == 0 &&
              std::memcmp(b2.data(), b.data(), b.numel() * 4) == 0;
  check(same, "F32 write/read roundtrip is exact");
  check(f.has("a") && !f.has("zzz"), "has()");

  // Hand-built BF16 and F16 tensors: 1.0, -2.0, 0.5 in each format.
  const uint16_t bf[3] = {0x3F80, 0xC000, 0x3F00};
  const uint16_t hf[3] = {0x3C00, 0xC000, 0x3800};
  std::string data(12, '\0');
  std::memcpy(&data[0], bf, 6);
  std::memcpy(&data[6], hf, 6);
  write_raw_safetensors(d + "/h.safetensors",
                        R"({"__metadata__":{"format":"pt"},"x":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]},"y":{"dtype":"F16","shape":[1,3],"data_offsets":[6,12]}})",
                        data);
  io::SafetensorsFile h(d + "/h.safetensors");
  Tensor x = h.load("x"), y = h.load("y");
  check(x[0] == 1.0f && x[1] == -2.0f && x[2] == 0.5f, "BF16 -> float");
  check(y.rank() == 2 && y[0] == 1.0f && y[1] == -2.0f && y[2] == 0.5f, "F16 -> float, shape kept");
  check(io::f16_to_float(0x0001) > 0 && io::f16_to_float(0x7C00) > 1e30f, "F16 subnormal / inf");
}

// A synthetic GPT-2-style vocab: the 256 byte symbols (in ids 0..255 order of byte value) plus a few merges.
static std::string byte_symbol(int b) {
  int n = 0;
  for (int i = 0; i < 256; ++i) {
    const bool printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
    const unsigned cp = printable ? static_cast<unsigned>(i) : 256u + static_cast<unsigned>(n++);
    if (i == b) {
      std::string s;
      if (cp < 0x80) s += static_cast<char>(cp);
      else { s += static_cast<char>(0xC0 | (cp >> 6)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
      return s;
    }
  }
  return "";
}

static io::Tokenizer make_tokenizer() {
  std::string vocab = "{\"<|endoftext|>\": 0";
  std::string merges = "#version: 0.2\n";
  int id = 1;
  for (int b = 0; b < 256; ++b) vocab += ", \"" + (byte_symbol(b) == "\"" ? std::string("\\\"") : byte_symbol(b) == "\\" ? std::string("\\\\") : byte_symbol(b)) + "\": " + std::to_string(id++);
  const char* ms[][2] = {{"h", "e"}, {"he", "l"}, {"hel", "l"}, {"hell", "o"}, {"\xC4\xA0", "w"}};  // "Ġ" is the space symbol
  for (auto& m : ms) {
    merges += std::string(m[0]) + " " + m[1] + "\n";
    vocab += ", \"" + std::string(m[0]) + m[1] + "\": " + std::to_string(id++);
  }
  vocab += "}";
  return io::Tokenizer(vocab, merges);
}

static void test_tokenizer() {
  std::cout << "[tokenizer]\n";
  using V = std::vector<std::string>;
  check(io::Tokenizer::pretokenize("Hello world 123") == V({"Hello", " world", " ", "1", "2", "3"}), "digits split one by one, space kept");
  check(io::Tokenizer::pretokenize("don't stop") == V({"don", "'t", " stop"}), "contraction");
  check(io::Tokenizer::pretokenize("a  b") == V({"a", " ", " b"}), "double space: last space joins next word");
  check(io::Tokenizer::pretokenize("x=1+2;\n") == V({"x", "=", "1", "+", "2", ";", "\n"}), "punctuation and newline");
  check(io::Tokenizer::pretokenize("") == V{}, "empty");

  io::Tokenizer t = make_tokenizer();
  const std::vector<std::string> texts = {"hello world", "Hello, World! 2024", "a  b\n\tc", "caf\xC3\xA9", "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 \xD8\xA8\xD8\xA7\xD9\x84\xD8\xB9\xD8\xA7\xD9\x84\xD9\x85 \xD9\xA1\xD9\xA2\xD9\xA3", "emoji \xF0\x9F\x98\x80 ok", "quote \" and \\ slash"};
  bool all = true;
  for (const auto& s : texts) {
    const bool ok = t.decode(t.encode(s)) == s;
    if (!ok) std::cout << "    roundtrip failed for: " << s << "\n";
    all = all && ok;
  }
  check(all, "encode/decode roundtrip (ASCII, Latin-1, Arabic with digits, emoji, escapes)");
  auto ids = t.encode("hello");
  check(ids.size() == 1, "merges apply: 'hello' is one token");
  check(t.encode("hello world").size() == 6, "'hello' + merged 'Ġw' + o,r,l,d");
  auto e = t.encode("a<|endoftext|>b");
  check(e.size() == 3 && e[1] == 0, "special token recognised in text");
  check(t.decode({0}) == "<|endoftext|>", "special token decodes literally");

  // merges whose first symbol is '#' are real merges, only the "#version" header is a comment
  {
    std::string vocab = "{\"<|endoftext|>\": 0"; int id = 1;
    for (int b = 0; b < 256; ++b) vocab += ", \"" + (byte_symbol(b) == "\"" ? std::string("\\\"") : byte_symbol(b) == "\\" ? std::string("\\\\") : byte_symbol(b)) + "\": " + std::to_string(id++);
    vocab += ", \"##\": " + std::to_string(id) + "}";
    io::Tokenizer th(vocab, "#version: 0.2\n# #\n");
    check(th.encode("##").size() == 1, "merge line starting with '#' is applied");
  }
  // Qwen2 style: pre-tokenizer regex, added tokens from tokenizer.json (ids beyond vocab.json), eos from them
  {
    const std::string head = "{\"version\":\"1.0\",\"added_tokens\":[{\"id\":300,\"content\":\"<|endoftext|>\",\"special\":true},"
                             "{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true},{\"id\":302,\"content\":\"<|im_end|>\",\"special\":true}],"
                             "\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":"
                             "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?\\\\p{L}+|\\\\p{N}\"},\"behavior\":\"Isolated\"}]},\"model\":{\"type\":\"BPE\"}}";
    std::string vocab = "{"; bool first = true;
    for (int b = 0; b < 256; ++b) { vocab += (first ? "" : ", ") + std::string("\"") + (byte_symbol(b) == "\"" ? std::string("\\\"") : byte_symbol(b) == "\\" ? std::string("\\\\") : byte_symbol(b)) + "\": " + std::to_string(b); first = false; }
    vocab += "}";
    io::Tokenizer q(vocab, "#version: 0.2\n", head);
    check(q.style() == io::Tokenizer::Style::Qwen2 && q.declares_nfc(), "tokenizer.json selects the Qwen2 style and reports NFC");
    check(q.eos_id() == 300, "<|endoftext|> id comes from added_tokens, not vocab.json");
    auto ids = q.encode("hi<|im_start|>x<|im_end|>");
    check(ids.size() == 5 && ids[2] == 301 && ids[4] == 302, "added tokens are matched literally");
    check(q.decode({301, 302, 300}) == "<|im_start|><|im_end|><|endoftext|>", "added tokens beyond vocab.json decode literally");
    using Q = io::Tokenizer::Style;
    using V = std::vector<std::string>;
    check(io::Tokenizer::pretokenize("(hello", Q::Qwen2) == V({"(hello"}), "Qwen2: one non-letter prefix joins the word");
    check(io::Tokenizer::pretokenize("I'M can't", Q::Qwen2) == V({"I", "'M", " can", "'t"}), "Qwen2: contractions are case-insensitive");
    check(io::Tokenizer::pretokenize("a\r\nb", Q::Qwen2) == V({"a", "\r\n", "b"}), "Qwen2: CRLF is one piece");
    check(io::Tokenizer::pretokenize(".\n\nx", Q::Qwen2) == V({".\n\n", "x"}), "Qwen2: punctuation takes trailing newlines");
    check(io::Tokenizer::pretokenize("x  \ny", Q::Qwen2) == V({"x", "  \n", "y"}), "Qwen2: whitespace run ends at its last newline");
    check(io::Tokenizer::pretokenize("a 12", Q::Qwen2) == V({"a", " ", "1", "2"}), "Qwen2: digits are single");
  }
}

// ---- SentencePiece-Unigram ------------------------------------------------------------------------------------------------------

// tests/data/unigram_tiny holds tokenizer.json + golden.json made by scripts/make_unigram_fixture.py. The scripts run from the
// repo root; AIC_TEST_DATA (the tests/data folder) overrides the search.
static std::string unigram_fixture_dir() {
  namespace fs = std::filesystem;
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / "unigram_tiny");
  cands.push_back(fs::path(__FILE__).parent_path() / "data" / "unigram_tiny");
  cands.push_back("tests/data/unigram_tiny");
  cands.push_back("../tests/data/unigram_tiny");
  for (const fs::path& c : cands) if (fs::exists(c / "tokenizer.json") && fs::exists(c / "golden.json")) return c.string();
  return "";
}

static std::vector<int> json_ids(const io::Json* j) {
  std::vector<int> v;
  if (j) for (const io::Json& x : j->a) v.push_back(static_cast<int>(x.n));
  return v;
}
static std::string show_ids(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size() && i < 24; ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return s + (v.size() > 24 ? " ...]" : "]");
}
static std::string show_text(const std::string& t) {  // printable: escapes everything outside ASCII
  std::string s;
  for (unsigned char c : t) {
    if (c >= 0x20 && c < 0x7f) s += static_cast<char>(c);
    else { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", c); s += b; }
    if (s.size() > 80) { s += "..."; break; }
  }
  return s;
}

// A double-array trie in darts-clone's layout, built by hand: keys "a" -> pool[2] "X", "c" -> pool[7] "" (delete), "xy" -> pool[4] "YY".
// Unit layout (sentencepiece's Darts::DoubleArray): bit 31 leaf, bits 0-7 label, bit 8 has_leaf, bits 10.. offset. A node at index p
// with offset o has its children at (p ^ o) ^ label; its leaf (label 0, value = offset into the replacement pool) at p ^ o.
static std::string tiny_charsmap_blob() {
  std::vector<uint32_t> u(0x7A, 0);
  auto unit = [](unsigned label, unsigned offset, bool has_leaf) { return label | (has_leaf ? 1u << 8 : 0u) | (offset << 10); };
  u[0] = unit(0, 1, false);                       // root: children at 1 ^ label
  u[1 ^ 'a'] = unit('a', (1 ^ 'a') ^ 4, true);    // "a": leaf at 4
  u[4] = 0x80000000u | 2;
  u[1 ^ 'c'] = unit('c', (1 ^ 'c') ^ 12, true);   // "c": leaf at 12
  u[12] = 0x80000000u | 7;
  u[1 ^ 'x'] = unit('x', (1 ^ 'x') ^ 16, false);  // "x" has no rule of its own; its child 'y' sits at 16 ^ 'y'
  u[16 ^ 'y'] = unit('y', (16 ^ 'y') ^ 20, true);  // "xy": leaf at 20
  u[20] = 0x80000000u | 4;
  std::string blob(4, '\0');
  const uint32_t bytes = static_cast<uint32_t>(u.size() * 4);
  std::memcpy(blob.data(), &bytes, 4);
  blob.append(reinterpret_cast<const char*>(u.data()), u.size() * 4);
  blob.append("Q\0X\0YY\0\0", 8);
  return blob;
}

static std::vector<std::string> clusters(const std::string& s) {
  std::vector<std::string> out;
  size_t b = 0;
  for (size_t e : io::grapheme_cluster_ends(s)) { out.push_back(s.substr(b, e - b)); b = e; }
  return out;
}

static bool throws_with(const std::function<void()>& f, const std::string& needle) {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}

// A hand-checkable model: 0 <s>, 1 <pad>, 2 </s>, 3 <unk>, 4 "▁", 5 "a", 6 "b", 7 "▁a", 8 "▁b", 9 "ab".
static std::string mini_json(const std::string& normalizer, const std::string& pre, const std::string& model_type = "Unigram",
                             const std::string& extra_top = "") {
  return "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{\"id\":0,\"content\":\"<s>\",\"special\":true,\"normalized\":false},"
         "{\"id\":2,\"content\":\"</s>\",\"special\":true,\"normalized\":false},{\"id\":3,\"content\":\"<unk>\",\"special\":true,\"normalized\":false}],"
         "\"normalizer\":" + normalizer + ",\"pre_tokenizer\":" + pre + ",\"post_processor\":{\"type\":\"TemplateProcessing\","
         "\"single\":[{\"SpecialToken\":{\"id\":\"<s>\",\"type_id\":0}},{\"Sequence\":{\"id\":\"A\",\"type_id\":0}},{\"SpecialToken\":{\"id\":\"</s>\",\"type_id\":0}}],"
         "\"pair\":[],\"special_tokens\":{\"<s>\":{\"id\":\"<s>\",\"ids\":[0],\"tokens\":[\"<s>\"]},\"</s>\":{\"id\":\"</s>\",\"ids\":[2],\"tokens\":[\"</s>\"]}}},"
         "\"decoder\":null," + extra_top + "\"model\":{\"type\":\"" + model_type + "\",\"unk_id\":3,\"vocab\":[[\"<s>\",0.0],[\"<pad>\",0.0],[\"</s>\",0.0],[\"<unk>\",0.0],"
         "[\"\xE2\x96\x81\",-2.0],[\"a\",-1.0],[\"b\",-1.5],[\"\xE2\x96\x81" "a\",-1.0],[\"\xE2\x96\x81" "b\",-1.5],[\"ab\",-1.2]]}}";
}
static const char* kMetaspace = "{\"type\":\"Metaspace\",\"replacement\":\"\xE2\x96\x81\",\"prepend_scheme\":\"always\",\"split\":true}";

static void test_unigram() {
  std::cout << "[unigram tokenizer]\n";
  using V = std::vector<int>;

  // base64 (RFC 4648 vectors, padding optional, bytes >= 0x80)
  check(io::base64_decode("") == "" && io::base64_decode("Zg==") == "f" && io::base64_decode("Zm8=") == "fo" && io::base64_decode("Zm9v") == "foo" &&
        io::base64_decode("Zm9vYg==") == "foob" && io::base64_decode("Zm9vYmE=") == "fooba" && io::base64_decode("Zm9vYmFy") == "foobar", "base64: RFC 4648 test vectors");
  check(io::base64_decode("Zg") == "f" && io::base64_decode("Zm8") == "fo", "base64: padding is optional");
  check(io::base64_decode("AAEC/w==") == std::string("\x00\x01\x02\xff", 4) && io::base64_decode("+/+/") == "\xfb\xff\xbf", "base64: all 64 symbols and bytes >= 0x80");
  check(throws_with([] { io::base64_decode("Zm9v!"); }, "base64") && throws_with([] { io::base64_decode("Z"); }, "base64") &&
        throws_with([] { io::base64_decode("Zg==Zg"); }, "base64"), "base64: bad character, truncated data and data after padding are rejected");

  // charsmap trie: darts-clone lookup returns the SHORTEST matching key (what spm_precompiled does), per-cluster normalisation
  {
    const std::string blob = tiny_charsmap_blob();
    io::CharsMap m(blob);
    uint32_t v = 99;
    check(m.first_prefix_value("a", &v) && v == 2 && m.first_prefix_value("xy", &v) && v == 4 && m.first_prefix_value("c", &v) && v == 7, "trie: exact keys");
    check(m.first_prefix_value("abc", &v) && v == 2 && m.first_prefix_value("xy!", &v) && v == 4 && m.first_prefix_value("c!", &v) && v == 7, "trie: a key that is a prefix of a longer input");
    check(!m.first_prefix_value("b", &v) && !m.first_prefix_value("", &v) && !m.first_prefix_value("\xE2\x96\x81", &v) && !m.first_prefix_value("x", &v) &&
          !m.first_prefix_value("xz", &v) && !m.first_prefix_value("zz", &v), "trie: absent keys (incl. empty, a bare inner node and non-ASCII)");
    std::string_view rep;
    check(m.transform("ab", &rep) && rep == "X" && m.transform("xy", &rep) && rep == "YY" && m.transform("c", &rep) && rep.empty() && !m.transform("z", &rep),
          "charsmap: replacement strings, empty replacement deletes");
    check(m.normalize("abcz") == "Xbz" && m.normalize("xyxy") == "xyxy" && m.normalize("") == "" && m.normalize("zzz") == "zzz",
          "charsmap: normalize applies the rules per cluster, keys never span two clusters");
    check(m.normalize("a\xCC\x81") == "X" && m.normalize("c\xCC\x81") == "" && m.normalize("a\xCC\x81\xCC\x82\xCC\x83") == "X\xCC\x81\xCC\x82\xCC\x83",
          "charsmap: a cluster under 6 bytes is looked up whole (the mark goes with it), a longer one character by character");
    check(m.trie_units() == 0x7A, "charsmap: trie unit count");
    std::string cut = blob.substr(0, blob.size() - 20);
    check(throws_with([&] { io::CharsMap x(cut); }, "trie size") && throws_with([] { io::CharsMap x(std::string("ab")); }, "header"), "charsmap: truncated blobs are rejected");
    std::string bad = blob.substr(0, blob.size() - 8) + std::string("\xff\xfe\0\0\0\0\0\0", 8);
    check(throws_with([&] { io::CharsMap x(bad); }, "UTF-8"), "charsmap: replacement pool must be UTF-8");
  }

  // grapheme clusters (UAX #29, as the unicode-segmentation crate cuts them)
  {
    using S = std::vector<std::string>;
    check(clusters("ab") == S({"a", "b"}) && clusters("") == S{}, "graphemes: plain characters");
    check(clusters("\r\n") == S({"\r\n"}) && clusters("\n\r") == S({"\n", "\r"}) && clusters("a\nb") == S({"a", "\n", "b"}), "graphemes: CR LF is one cluster, other controls split");
    check(clusters("e\xCC\x81x") == S({"e\xCC\x81", "x"}) && clusters("\xCC\x81" "e") == S({"\xCC\x81", "e"}), "graphemes: combining marks attach to the previous character only");
    check(clusters("\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7") .size() == 1, "graphemes: emoji ZWJ sequence is one cluster");
    check(clusters("a\xE2\x80\x8D" "b") == S({"a\xE2\x80\x8D", "b"}), "graphemes: ZWJ after a non-emoji stays attached, the next character starts anew");
    check(clusters("\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD").size() == 1, "graphemes: emoji + skin tone modifier");
    check(clusters("\xF0\x9F\x87\xB8\xF0\x9F\x87\xA6\xF0\x9F\x87\xBA\xF0\x9F\x87\xB8").size() == 2 && clusters("\xF0\x9F\x87\xB8\xF0\x9F\x87\xA6\xF0\x9F\x87\xBA").size() == 2,
          "graphemes: regional indicators pair up (flags)");
    check(clusters("\xE1\x84\x92\xE1\x85\xA1\xE1\x86\xAB").size() == 1, "graphemes: Hangul jamo L V T");
    check(clusters("\xE0\xA4\x95\xE0\xA5\x8D\xE0\xA4\xB7").size() == 1 && clusters("\xE0\xA4\x95\xE0\xA4\xBF").size() == 1, "graphemes: Devanagari conjunct (GB9c) and spacing mark");
    check(clusters("\xD8\x80" "1").size() == 1 && clusters("1\xD8\x80").size() == 2, "graphemes: Prepend characters attach to the following one");
  }

  // a hand-checkable model
  {
    auto t = io::UnigramTokenizer::from_json(mini_json("null", kMetaspace));
    check(t.encode("a b") == V({7, 8}) && t.encode("ab") == V({7, 6}) && t.encode("") == V{} && t.encode("   ") == V({4, 4, 4}), "mini: Viterbi picks the best path, empty string, only spaces (one piece per U+2581)");
    check(t.encode("cc") == V({4, 3}) && t.encode("acca") == V({7, 3, 5}), "mini: consecutive unknown characters become ONE <unk> (fuse_unk)");
    check(t.encode("a<s>b") == V({7, 0, 8}) && t.encode("<s></s>") == V({0, 2}), "mini: added tokens are matched literally before the model");
    check(t.encode_for_model("a b", 8) == V({0, 7, 8, 2}) && t.encode_for_model("a b", 3) == V({0, 7, 2}) && t.encode_for_model("a b", 2) == V({0, 2}) && t.encode_for_model("", 5) == V({0, 2}),
          "mini: encode_for_model adds <s> </s> and truncates keeping </s>");
    check(throws_with([&] { t.encode_for_model("a", 1); }, "max_len"), "mini: max_len below the number of special tokens is an error");
    check(t.vocab_size() == 10 && t.cls_id() == 0 && t.sep_id() == 2 && t.pad_id() == 1 && t.unk_id() == 3, "mini: vocab_size and special ids");
    std::string invalid = "a\xC3(b";  // invalid UTF-8 is read as U+FFFD, like Python would have to
    check(t.encode(invalid) == t.encode("a\xEF\xBF\xBD(b"), "mini: invalid UTF-8 becomes U+FFFD");
  }
  {
    auto t = io::UnigramTokenizer::from_json(mini_json("{\"type\":\"Sequence\",\"normalizers\":[{\"type\":\"Precompiled\",\"precompiled_charsmap\":\"" +
                                                       std::string("AAAAAA==") + "\"},{\"type\":\"Replace\",\"pattern\":{\"Regex\":\" {2,}\"},\"content\":\" \"}]}", kMetaspace));
    check(t.encode("a    b") == V({7, 8}) && t.normalize("a    b  c ") == "a b c ", "mini: Sequence[Precompiled, Replace(\" {2,}\")]");
  }
  {
    auto first = io::UnigramTokenizer::from_json(mini_json("null", "{\"type\":\"Metaspace\",\"replacement\":\"\xE2\x96\x81\",\"prepend_scheme\":\"never\",\"split\":true}"));
    check(first.encode("a b") == V({5, 8}), "mini: prepend_scheme never");
    auto old = io::UnigramTokenizer::from_json(mini_json("null", "{\"type\":\"Metaspace\",\"replacement\":\"\xE2\x96\x81\",\"add_prefix_space\":true}"));
    check(old.encode("a b") == V({7, 8}), "mini: old add_prefix_space key");
    check(throws_with([] { io::UnigramTokenizer::from_json(mini_json("null", "{\"type\":\"Metaspace\",\"replacement\":\"\xE2\x96\x81\",\"add_prefix_space\":false}")); }, "add_prefix_space"),
          "mini: add_prefix_space=false without prepend_scheme never is rejected (as Hugging Face does)");
  }
  // unsupported shapes fail with a readable message
  check(throws_with([] { io::UnigramTokenizer::from_json(mini_json("{\"type\":\"NFKC\"}", kMetaspace)); }, "unsupported normalizer type \"NFKC\""), "error: unsupported normalizer");
  check(throws_with([] { io::UnigramTokenizer::from_json(mini_json("null", "{\"type\":\"Whitespace\"}")); }, "pre_tokenizer"), "error: unsupported pre_tokenizer");
  check(throws_with([] { io::UnigramTokenizer::from_json(mini_json("null", kMetaspace, "BPE")); }, "not \"Unigram\""), "error: model.type BPE");
  check(throws_with([] { io::UnigramTokenizer::from_json(mini_json("{\"type\":\"Replace\",\"pattern\":{\"Regex\":\"\\\\s+\"},\"content\":\" \"}", kMetaspace)); }, "Replace regex"), "error: unsupported Replace regex");
  check(throws_with([] { io::UnigramTokenizer::from_json("{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",-1.0]"); }, "tokenizer.json"), "error: truncated file");
  check(throws_with([] { io::UnigramTokenizer::from_json("{\"model\":{\"type\":\"Unigram\",\"unk_id\":0,\"vocab\":[[\"a\",\"x\"]]}}"); }, "number"), "error: score is not a number");
  check(throws_with([] { io::UnigramTokenizer::from_dir("/nonexistent/aic_dir"); }, "tokenizer.json"), "error: missing directory names the file");

  // is_unigram_dir: cheap detection, whatever order the keys come in
  {
    namespace fs = std::filesystem;
    const fs::path d = fs::path(tmpdir()) / "unigram_detect";
    fs::remove_all(d);
    fs::create_directories(d / "bpe"); fs::create_directories(d / "uni"); fs::create_directories(d / "big"); fs::create_directories(d / "empty");
    { std::ofstream(d / "bpe" / "tokenizer.json") << "{\"version\":\"1.0\",\"added_tokens\":[],\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":0},\"merges\":[]}}"; }
    { std::ofstream(d / "uni" / "tokenizer.json") << mini_json("null", kMetaspace); }
    { std::ofstream f(d / "big" / "tokenizer.json");  // 3 MB of added tokens before the model: more than the first read
      f << "{\"added_tokens\":[";
      for (int i = 0; i < 60000; ++i) f << (i ? "," : "") << "{\"id\":" << i << ",\"content\":\"<t" << i << ">\",\"special\":true}";
      f << "],\"model\":{\"unk_id\":0,\"vocab\":[[\"a\",-1.0]],\"type\":\"Unigram\"}}"; }
    check(io::is_unigram_dir((d / "uni").string()) && io::is_unigram_dir((d / "big").string()), "is_unigram_dir: Unigram files, also when the model comes late and \"type\" last");
    check(!io::is_unigram_dir((d / "bpe").string()) && !io::is_unigram_dir((d / "empty").string()) && !io::is_unigram_dir((d / "nope").string()), "is_unigram_dir: BPE file, missing file, missing dir");
    check(fs::file_size(d / "big" / "tokenizer.json") > (2u << 20), "is_unigram_dir: the 'late model' file really exceeds the first read");
  }

  // the real thing: Hugging Face tokenizers' output on the fixture (scripts/make_unigram_fixture.py)
  const std::string dir = unigram_fixture_dir();
  check(!dir.empty(), "fixture tests/data/unigram_tiny found");
  if (dir.empty()) return;
  const io::UnigramTokenizer tok = io::UnigramTokenizer::from_dir(dir);
  check(io::is_unigram_dir(dir) && tok.vocab_size() == 601 && tok.cls_id() == 0 && tok.pad_id() == 1 && tok.sep_id() == 2 && tok.unk_id() == 3 && tok.truncation_max_length() == 128,
        "fixture: ids of the special tokens, vocab size 601, truncation 128");
  const io::Json golden = io::parse_json(io::read_file(dir + "/golden.json"));
  const io::Json* cases = golden.get("cases");
  const int for_len = static_cast<int>(golden.num("for_model_len", 16));
  size_t n = 0, bad_ids = 0, bad_norm = 0, bad_fm = 0, n_fm = 0, bad_dec = 0, n_unk = 0;
  for (const io::Json& c : cases->a) {
    const std::string& text = c.get("text")->s;
    const V want = json_ids(c.get("ids"));
    const V got = tok.encode(text);
    ++n;
    if (std::find(want.begin(), want.end(), 3) != want.end()) ++n_unk;
    if (got != want) { if (bad_ids++ < 5) std::cout << "    ids differ for \"" << show_text(text) << "\"\n      ours " << show_ids(got) << "\n      hf   " << show_ids(want) << "\n"; }
    if (tok.normalize(text) != c.get("norm")->s) { if (bad_norm++ < 5) std::cout << "    normalised text differs for \"" << show_text(text) << "\"\n"; }
    if (tok.decode(want) != c.get("decode")->s) { if (bad_dec++ < 5) std::cout << "    decode differs for \"" << show_text(text) << "\"\n"; }
    if (const io::Json* fm = c.get("for_model_" + std::to_string(for_len))) {
      ++n_fm;
      const V fm_want = json_ids(fm);
      const V fm_got = tok.encode_for_model(text, for_len);
      if (fm_got != fm_want) { if (bad_fm++ < 5) std::cout << "    for_model differs for \"" << show_text(text) << "\"\n      ours " << show_ids(fm_got) << "\n      hf   " << show_ids(fm_want) << "\n"; }
      if (tok.decode(fm_want, false) != c.get("decode_keep_special")->s) { if (bad_dec++ < 5) std::cout << "    decode(keep special) differs for \"" << show_text(text) << "\"\n"; }
    }
  }
  check(n >= 400 && bad_ids == 0, "golden: encode == Hugging Face on " + std::to_string(n) + " strings (" + std::to_string(n_unk) + " with <unk>), " + std::to_string(bad_ids) + " differ");
  check(bad_norm == 0, "golden: Precompiled + Replace normaliser == Hugging Face's normalize_str on all strings, " + std::to_string(bad_norm) + " differ");
  check(n_fm >= 100 && bad_fm == 0, "golden: encode_for_model(max_len " + std::to_string(for_len) + ") == Hugging Face on " + std::to_string(n_fm) + " strings, " + std::to_string(bad_fm) + " differ");
  size_t n_dec = 0, bad_dec2 = 0;
  for (const io::Json& c : golden.get("decode_cases")->a) {
    ++n_dec;
    const V ids = json_ids(c.get("ids"));
    if (tok.decode(ids) != c.get("text")->s || tok.decode(ids, false) != c.get("text_keep_special")->s) ++bad_dec2;
  }
  check(bad_dec == 0 && bad_dec2 == 0 && n_dec >= 50, "golden: decode == Hugging Face on " + std::to_string(n) + " round trips and " + std::to_string(n_dec) + " random id sequences");
}

static void test_lora_io() {
  std::cout << "[lora io]\n";
  nn::LlamaConfig c;
  c.lora_rank = 3; c.lora_alpha = 6; c.layers = 1;
  nn::LlamaModel m = nn::build_llama(c);
  std::map<std::string, Tensor> vals;
  uint64_t seed = 1;
  for (int id : m.lora_params) vals[m.g.node(id).name] = Tensor::randn(m.g.node(id).shape, seed++);
  const std::string d = tmpdir() + "/adapter";
  nn::save_lora(d, c, "dummy/base", vals);
  io::SafetensorsFile f(d + "/adapter_model.safetensors");
  check(f.has("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight") && f.tensors().size() == vals.size(),
        "PEFT key names (…q_proj.lora_A.weight)");
  check(f.tensors().at("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight").shape == std::vector<int64_t>({3, 16}), "lora_A stored [r, in]");
  auto back = nn::load_lora(d, c, m);
  bool same = back.size() == vals.size();
  for (auto& [k, v] : vals) same = same && back.count(k) && std::memcmp(back[k].data(), v.data(), v.numel() * 4) == 0;
  check(same, "save -> load roundtrip is exact (A/B transposed and back)");
  io::Json cfg = io::parse_json(io::read_file(d + "/adapter_config.json"));
  check(cfg.num("r", 0) == 3 && cfg.num("lora_alpha", 0) == 6 && cfg.get("target_modules")->a.size() == 7, "adapter_config.json");
  nn::LlamaConfig c2 = c; c2.lora_rank = 4;
  nn::LlamaModel m2 = nn::build_llama(c2);
  bool threw = false;
  try { nn::load_lora(d, c2, m2); } catch (const std::exception&) { threw = true; }
  check(threw, "rank mismatch is rejected");
}

int main() {
  test_json();
  test_safetensors();
  test_tokenizer();
  test_unigram();
  test_lora_io();
  std::cout << (g_fail ? "\nSOME IO TESTS FAILED\n" : "\nALL IO TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
