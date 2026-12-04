// CPU-only tests for the model I/O layer: JSON, safetensors (F32/BF16/F16), the byte-level BPE tokenizer
// and PEFT-layout LoRA save/load.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "io/json.h"
#include "io/safetensors.h"
#include "io/tokenizer.h"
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
  test_lora_io();
  std::cout << (g_fail ? "\nSOME IO TESTS FAILED\n" : "\nALL IO TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
