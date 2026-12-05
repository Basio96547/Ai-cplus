#pragma once
// Shared by tests/test_encoder_train.cpp (CPU executor) and tests/test_encoder_train_gpu.cpp (OpenCL): small model folders and
// synthetic data sets for the three encoder tasks. Everything is generated here, nothing is read except the committed tiny
// checkpoints (tests/data/bert_tiny, tests/data/embed_tiny) and the Unigram tokenizer of tests/data/unigram_tiny.
//
// The data is deliberately easy: a class is a set of letters, a pair shares three pseudo-words. A random-weight tiny encoder can
// fit it in a few dozen steps, so a loss that does not go down means a bug, not a hard problem. It says nothing about real text.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "io/safetensors.h"

namespace fx {

namespace fs = std::filesystem;
using aic::engine::Rng;

inline fs::path find_data(const std::string& name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  throw std::runtime_error("tests/data/" + name + " not found");
}

inline void write_file(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f << text;
  if (!f) throw std::runtime_error("cannot write " + path);
}
inline std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// WordPiece model: bert_tiny's weights (vocab 64) and a vocab.txt of exactly 64 entries. The last seven are whole words and word
// pieces so alignment tests know the pieces: "playing" = play ##ing, "unable" = un ##able, "xyz" = x ##y ##z.
inline std::string wordpiece_vocab() {
  std::string v = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n";
  for (char c = 'a'; c <= 'z'; ++c) v += std::string(1, c) + "\n";
  for (char c = 'a'; c <= 'z'; ++c) v += std::string("##") + c + "\n";
  v += "play\n##ing\n##ed\nun\n##able\nhello\nworld\n";
  return v;
}
inline std::string make_wordpiece_model(const std::string& root, const std::string& name = "wp_model") {
  const std::string d = root + "/" + name;
  fs::create_directories(d);
  const fs::path src = find_data("bert_tiny");
  fs::copy_file(src / "config.json", d + "/config.json", fs::copy_options::overwrite_existing);
  fs::copy_file(src / "model.safetensors", d + "/model.safetensors", fs::copy_options::overwrite_existing);
  write_file(d + "/vocab.txt", wordpiece_vocab());
  return d;
}
// Unigram (XLM-R layout) model: embed_tiny's weights (vocab 601) and tests/data/unigram_tiny/tokenizer.json.
inline std::string make_unigram_model(const std::string& root, const std::string& name = "ug_model") {
  const std::string d = root + "/" + name;
  fs::create_directories(d);
  const fs::path src = find_data("embed_tiny");
  fs::copy_file(src / "config.json", d + "/config.json", fs::copy_options::overwrite_existing);
  fs::copy_file(src / "model.safetensors", d + "/model.safetensors", fs::copy_options::overwrite_existing);
  fs::copy_file(find_data("unigram_tiny") / "tokenizer.json", d + "/tokenizer.json", fs::copy_options::overwrite_existing);
  return d;
}

inline std::string word_of(Rng& r, const std::string& letters, int lo, int hi) {
  const int n = lo + static_cast<int>(r.below(static_cast<size_t>(hi - lo + 1)));
  std::string w;
  for (int i = 0; i < n; ++i) w += letters[r.below(letters.size())];
  return w;
}

// n lines "label<TAB>text": class k writes words from its own letters (a-i, j-r, s-z).
inline std::string make_cls_data(size_t n, uint64_t seed, const std::vector<std::string>& labels = {"alpha", "beta", "gamma"}) {
  static const std::vector<std::string> sets = {"abcdefghi", "jklmnopqr", "stuvwxyz"};
  Rng r(seed);
  std::string out;
  for (size_t i = 0; i < n; ++i) {
    const size_t k = i % labels.size();
    std::string text;
    const int words = 3 + static_cast<int>(r.below(3));
    for (int w = 0; w < words; ++w) text += (w ? " " : "") + word_of(r, sets[k % sets.size()], 2, 4);
    out += labels[k] + "\t" + text + "\n";
  }
  return out;
}

// CoNLL-style: PER words use letters a-e, LOC words f-j, everything else k-z; a blank line ends a sentence.
inline std::string make_ner_data(size_t sentences, uint64_t seed) {
  Rng r(seed);
  std::string out;
  for (size_t s = 0; s < sentences; ++s) {
    const int words = 3 + static_cast<int>(r.below(3));
    for (int w = 0; w < words; ++w) {
      const size_t kind = r.below(3);
      const std::string letters = kind == 0 ? "abcde" : kind == 1 ? "fghij" : "klmnopqrstuvwxyz";
      out += word_of(r, letters, 2, 3) + "\t" + (kind == 0 ? "B-PER" : kind == 1 ? "B-LOC" : "O") + "\n";
    }
    out += "\n";
  }
  return out;
}

// anchor<TAB>positive[<TAB>hard negative]: a pair shares three pseudo-words, the rest of each side is random filler.
inline std::string make_pair_data(size_t pairs, uint64_t seed, bool hard_negatives = false) {
  Rng r(seed);
  std::vector<std::string> pool;
  while (pool.size() < 150) {
    const std::string w = word_of(r, "abcdefghijklmnopqrstuvwxyz", 3, 4);
    if (std::find(pool.begin(), pool.end(), w) == pool.end()) pool.push_back(w);
  }
  auto pick = [&] { return pool[r.below(pool.size())]; };
  std::string out;
  for (size_t i = 0; i < pairs; ++i) {
    std::vector<std::string> shared = {pick(), pick(), pick()};
    std::vector<std::string> a = shared, p = shared;
    a.push_back(pick()); a.push_back(pick());
    p.push_back(pick()); p.push_back(pick());
    std::vector<size_t> ord(p.size());
    for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
    r.shuffle(ord);
    auto join = [](const std::vector<std::string>& v, const std::vector<size_t>* o) {
      std::string s;
      for (size_t k = 0; k < v.size(); ++k) s += (k ? " " : "") + v[o ? (*o)[k] : k];
      return s;
    };
    out += join(a, nullptr) + "\t" + join(p, &ord);
    if (hard_negatives) out += "\t" + pick() + " " + pick() + " " + pick();
    out += "\n";
  }
  return out;
}

inline aic::engine::EncoderTrainSpec base_spec(const std::string& model, const std::string& data, const std::string& out, aic::engine::EncoderTask task) {
  aic::engine::EncoderTrainSpec sp;
  sp.model_dir = model;
  sp.data_file = data;
  sp.out_dir = out;
  sp.task = task;
  sp.steps = 40;
  sp.batch = 8;
  sp.seq = 32;
  sp.lr = 3e-3;
  sp.log_every = 10;
  sp.thermal = "off";  // no sleeping in tests
  sp.cpu = true;
  sp.seed = 7;
  sp.keep_predictions = 6;
  return sp;
}

// Every file of a result folder, name -> bytes (determinism checks compare whole folders). encoder_metrics.json holds wall-clock
// timings and the peak memory, which differ from run to run by design, so it is left out.
inline std::map<std::string, std::string> folder_bytes(const std::string& dir) {
  std::map<std::string, std::string> m;
  for (const auto& e : fs::directory_iterator(dir))
    if (e.is_regular_file() && e.path().filename() != "encoder_metrics.json") m[e.path().filename().string()] = slurp(e.path().string());
  return m;
}

}  // namespace fx
