// Hostile-input fuzzing of everything the esm-* features read from files and users: vocab.txt / tokenizer input, config.json,
// model.safetensors, embedding and head files, FASTA / TSV input, mutation specs and token ids. Every input is a mutation of a valid
// one (bit flips, special bytes, insertions, deletions, truncation, numeric extremes in JSON) or random bytes; each call must either
// succeed or throw a std::exception - never crash, hang or allocate wildly. Built with -fsanitize=address,undefined this finds
// out-of-bounds reads and integer overflow too (scripts of the task: clang++ -fsanitize=address,undefined ... tests/test_esm_fuzz.cpp).
// AIC_FUZZ_ITERS scales the work (default 300 iterations per target; the sanitizer run used 20000).
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "engine/esm_data.h"
#include "engine/esm_engine.h"
#include "engine/esm_head.h"
#include "esm_fixture.h"
#include "io/esm_tokenizer.h"
#include "io/safetensors.h"
#include "nn/esm.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 99) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  size_t below(size_t n) { return n ? static_cast<size_t>(next() % n) : 0; }
};

static std::string mutate(std::string s, Rng& r, bool json) {
  const int edits = 1 + static_cast<int>(r.below(4));
  static const char special[] = {0, 1, '\xff', '\x80', '"', '{', '}', '[', ']', ',', ':', '\n', '\t', '-', '9', 'e', '<', '>', '\\', ' '};
  static const char* numbers[] = {"-1", "0", "1e999", "99999999999999999999", "0.5", "1e-999", "null", "true", "\"x\"", "2147483648", "-2147483649", "1e308", "4294967296", "[]", "{}"};
  for (int e = 0; e < edits; ++e) {
    if (s.empty()) { s.push_back(special[r.below(sizeof special)]); continue; }
    switch (r.below(json ? 8 : 7)) {
      case 0: s[r.below(s.size())] ^= static_cast<char>(1u << r.below(8)); break;
      case 1: s[r.below(s.size())] = special[r.below(sizeof special)]; break;
      case 2: { std::string ins; for (size_t i = 0, n = 1 + r.below(8); i < n; ++i) ins.push_back(static_cast<char>(r.next())); s.insert(r.below(s.size() + 1), ins); break; }
      case 3: { const size_t at = r.below(s.size()); s.erase(at, 1 + r.below(16)); break; }
      case 4: { const size_t at = r.below(s.size()), n = 1 + r.below(24); s.insert(at, s.substr(at, n)); break; }
      case 5: s.resize(r.below(s.size() + 1)); break;
      case 6: s[r.below(s.size())] = static_cast<char>(r.next()); break;
      default: {  // replace a digit run by an extreme value
        std::vector<size_t> starts;
        for (size_t i = 0; i < s.size(); ++i) if (std::isdigit(static_cast<unsigned char>(s[i])) && (i == 0 || !std::isdigit(static_cast<unsigned char>(s[i - 1])))) starts.push_back(i);
        if (starts.empty()) break;
        size_t a = starts[r.below(starts.size())], b = a;
        while (b < s.size() && (std::isdigit(static_cast<unsigned char>(s[b])) || s[b] == '.')) ++b;
        s.replace(a, b - a, numbers[r.below(sizeof numbers / sizeof *numbers)]);
      }
    }
  }
  return s;
}

static std::string random_bytes(Rng& r, size_t max_len, const std::string& alphabet = "") {
  std::string s;
  const size_t n = r.below(max_len + 1);
  for (size_t i = 0; i < n; ++i) s.push_back(alphabet.empty() ? static_cast<char>(r.next()) : alphabet[r.below(alphabet.size())]);
  return s;
}

static std::string read_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), {});
}
static void write_bytes(const std::string& path, const std::string& b) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(b.data(), static_cast<std::streamsize>(b.size()));
}

static int g_ok = 0, g_threw = 0;
template <class F> static void survive(F f) {
  try { f(); ++g_ok; } catch (const std::exception&) { ++g_threw; }
}

int main() {
  const int iters = std::getenv("AIC_FUZZ_ITERS") ? std::max(1, std::atoi(std::getenv("AIC_FUZZ_ITERS"))) : 300;
  Rng r(2024);
  const std::string dir = esmtest::scratch_dir("fuzz");

  // a tiny valid model folder to mutate
  EsmRandomSpec spec;
  spec.hidden = 16; spec.layers = 1; spec.heads = 2; spec.inter = 32;
  write_random_esm_model(dir + "/model", spec);
  const std::string config = read_bytes(dir + "/model/config.json"), weights = read_bytes(dir + "/model/model.safetensors");
  std::string vocab;
  for (const std::string& t : esm2_alphabet()) vocab += t + "\n";
  const nn::EsmConfig good_cfg = nn::read_esm_config(dir + "/model");
  std::cout << "iterations per target: " << iters << "\n";

  std::cout << "[tokenizer: vocab.txt and text]\n";
  const io::EsmTokenizer good_tok = io::EsmTokenizer::from_text(vocab);
  for (int i = 0; i < iters; ++i) {
    survive([&] {
      const io::EsmTokenizer t = io::EsmTokenizer::from_text(mutate(vocab, r, false));
      for (int k = 0; k < 3; ++k) { const std::string text = random_bytes(r, 300); t.encode(text, static_cast<int>(r.below(40)) - 3, r.below(2) == 0); t.tokenize(text); }
    });
    survive([&] {
      const std::string text = random_bytes(r, 600);
      const auto ids = good_tok.encode(text, static_cast<int>(r.below(50)) - 5, r.below(2) == 0);
      for (int id : ids) good_tok.token(id);
    });
    survive([&] { good_tok.encode(random_bytes(r, 80, "ACDEFGHIKLMNPQRSTVWY<>mask_cl pne.-XBUZO"), 0, true); });
  }
  survive([&] { good_tok.encode(std::string(200000, 'A')); });
  survive([&] { good_tok.encode(std::string(5000, '<')); });
  survive([&] { io::EsmTokenizer::from_text(std::string(100000, '\n')); });
  survive([&] { io::EsmTokenizer::from_text(std::string(300, 'x') + "\n"); });

  std::cout << "[config.json]\n";
  for (int i = 0; i < iters * 4; ++i)
    survive([&] {
      const nn::EsmConfig c = nn::parse_esm_config(mutate(config, r, true));
      nn::EsmConfig b = c;
      b.batch = 1; b.seq = 8; b.lm_rows = static_cast<int>(r.below(3)) - 1;
      nn::build_esm(b);
    });

  std::cout << "[model.safetensors]\n";
  const std::string wpath = dir + "/mut.safetensors";
  for (int i = 0; i < iters; ++i)
    survive([&] {
      write_bytes(wpath, mutate(weights, r, false));
      const nn::EsmWeights w(wpath, good_cfg);
      nn::EsmConfig c = good_cfg;
      c.batch = 1; c.seq = 8; c.lm_rows = w.has_lm_head() ? 1 : 0;
      const nn::EsmModel m = nn::build_esm(c);
      for (const auto& [name, id] : m.params) { w.check(name, m.g.node(id).shape); w.param(name, m.g.node(id).shape); }
    });
  // header-focused: the 8-byte length and the JSON header (the data part rarely matters for parsing)
  for (int i = 0; i < iters; ++i)
    survive([&] {
      const uint64_t hlen = static_cast<unsigned char>(weights[0]) | static_cast<uint64_t>(static_cast<unsigned char>(weights[1])) << 8;
      std::string head = weights.substr(0, static_cast<size_t>(8 + hlen));
      write_bytes(wpath, mutate(head, r, true) + weights.substr(static_cast<size_t>(8 + hlen)));
      io::SafetensorsFile f(wpath);
      for (const auto& [name, info] : f.tensors()) { if (info.shape.size() <= 2 && numel_of(info.shape) < (1 << 20)) f.load(name); }
    });

  std::cout << "[engine on a mutated model folder, hostile texts]\n";
  const std::string edir = dir + "/engine";
  fs::create_directories(edir);
  EsmOptions eopt;
  eopt.max_tokens = 12;
  eopt.rows = 48;
  for (int i = 0; i < iters / 2 + 1; ++i)
    survive([&] {
      write_bytes(edir + "/config.json", r.below(2) ? mutate(config, r, true) : config);
      write_bytes(edir + "/vocab.txt", r.below(3) == 0 ? mutate(vocab, r, false) : vocab);
      write_bytes(edir + "/model.safetensors", r.below(3) == 0 ? mutate(weights, r, false) : weights);
      EsmOptions o = eopt;
      o.long_mode = r.below(2) ? EsmOptions::Long::Window : EsmOptions::Long::Truncate;
      o.uppercase = r.below(2);
      EsmEngine e(edir, esm_cpu_backend(), o);
      std::vector<std::string> texts;
      for (int k = 0; k < 3; ++k) texts.push_back(random_bytes(r, 60, r.below(2) ? "ACDEFGHIKLMNPQRSTVWY<mask>" : ""));
      e.embed(texts, static_cast<nn::EsmPool>(r.below(3)), r.below(2));
      const std::string wt = random_bytes(r, 30, "ACDEFGHIKLMNPQRSTVWY");
      e.score_variants(wt, {random_bytes(r, 10, "ACDEFGHIKL0123456789:,"), "A1C"});
      e.masked_marginals(wt);
    });
  // a good folder with hostile texts and variants
  write_bytes(edir + "/config.json", config);
  write_bytes(edir + "/vocab.txt", vocab);
  write_bytes(edir + "/model.safetensors", weights);
  {
    EsmEngine e(edir, esm_cpu_backend(), eopt);
    for (int i = 0; i < iters; ++i) {
      survive([&] { e.embed({random_bytes(r, 100), random_bytes(r, 100, "ACGT<>mask_pad ")}, nn::EsmPool::MeanResidues, true); });
      survive([&] { e.score_variants("ACDEFGHIKLMNPQ", {mutate("A1C:C2D", r, false), mutate("K9L", r, false)}); });
      survive([&] { parse_esm_mutations(random_bytes(r, 20, "ACG0123456789:,; -x")); });
    }
    survive([&] { e.embed({std::string(300000, 'A')}); });
    survive([&] { e.embed({std::string(50000, '<')}); });
  }

  std::cout << "[embedding and head files]\n";
  EsmEmbeddingSet set;
  set.n = 6; set.dim = 4; set.tag = "tag"; set.classes = {"a", "b"}; set.names = {"n1", "n2", "n3", "n4", "n5", "n6"};
  for (int i = 0; i < 24; ++i) set.x.push_back(static_cast<float>(i) * 0.25f);
  set.y = {0, 1, 0, 1, 0, 1};
  save_embedding_set(dir + "/set.safetensors", set);
  EsmHead head;
  head.dim = 4; head.outputs = 2; head.w = {1, 2, 3, 4, 5, 6, 7, 8}; head.b = {0, 1}; head.classes = {"a", "b"}; head.tag = "tag";
  save_esm_head(dir + "/head.safetensors", head);
  const std::string sbytes = read_bytes(dir + "/set.safetensors"), hbytes = read_bytes(dir + "/head.safetensors");
  for (int i = 0; i < iters * 2; ++i) {
    survive([&] {
      write_bytes(dir + "/m_set.safetensors", mutate(sbytes, r, true));
      const EsmEmbeddingSet s = load_embedding_set(dir + "/m_set.safetensors");
      EsmHead h;
      HeadOptions o;
      o.epochs = 3;
      o.val_fraction = 0.3;
      train_esm_head(s, o, h);
    });
    survive([&] {
      write_bytes(dir + "/m_head.safetensors", mutate(hbytes, r, true));
      const EsmHead h = load_esm_head(dir + "/m_head.safetensors");
      std::vector<float> x(static_cast<size_t>(h.dim), 0.5f), out(static_cast<size_t>(h.outputs));
      esm_head_scores(h, x.data(), out.data());
      esm_head_class(h, x.data());
    });
  }

  std::cout << "[FASTA / TSV input, labels]\n";
  for (int i = 0; i < iters * 4; ++i)
    survive([&] {
      const std::string text = random_bytes(r, 160, ">ACGT \t\n\r#x1.-");
      const bool labelled = r.below(2);
      const auto recs = parse_esm_records(text, "fuzz", labelled);
      if (labelled) { EsmEmbeddingSet s; encode_esm_labels(recs, r.below(2) ? HeadTask::Classify : HeadTask::Regress, "fuzz", s); }
    });

  std::cout << "[token ids into esm_fill_inputs]\n";
  {
    const nn::EsmWeights w(dir + "/model/model.safetensors", good_cfg);
    const std::vector<char> special = good_tok.structural_ids();
    for (int i = 0; i < iters * 2; ++i)
      survive([&] {
        nn::EsmConfig c = good_cfg;
        c.batch = 1 + static_cast<int>(r.below(3));
        c.seq = 1 + static_cast<int>(r.below(10));
        c.lm_rows = static_cast<int>(r.below(3)) - 1;
        std::vector<std::vector<int>> rows(r.below(5));
        for (auto& row : rows) for (size_t k = 0, n = r.below(14); k < n; ++k) row.push_back(static_cast<int>(r.next() % 80) - 20);
        std::vector<int> sel;
        for (size_t k = 0, n = r.below(5); k < n; ++k) sel.push_back(static_cast<int>(r.next() % 100) - 10);
        nn::esm_fill_inputs(c, w.tables(), special, rows, static_cast<nn::EsmPool>(r.below(3)), sel);
      });
  }

  fs::remove_all(dir);
  std::cout << g_ok << " inputs accepted, " << g_threw << " refused with an exception, none crashed\n";
  std::cout << "\nall passed\n";
  return 0;
}
