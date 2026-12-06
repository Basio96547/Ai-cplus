#pragma once
// Shared by test_esm.cpp and test_esm_gpu.cpp: loads the transformers reference fixtures of scripts/make_esm_fixture.py
// (tests/data/esm/<name>/) and compares outputs with them.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

#include "engine/esm_engine.h"
#include "io/json.h"
#include "nn/esm.h"

namespace esmtest {

namespace fs = std::filesystem;

inline fs::path find_data(const std::string& name) {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / name);
  cands.push_back(fs::path("tests/data") / name);
  cands.push_back(fs::path("../tests/data") / name);
  for (const auto& c : cands) if (fs::exists(c)) return c;
  return {};
}

struct Case {
  std::vector<int> ids;
  int len = 0;
  std::vector<float> hidden, mean, cls, logits;  // logits empty for the long fixture
};

// Masked marginals of one residue sequence: logp[p * vocab + v] = log p(v | sequence with position p masked), from transformers.
struct Marginal {
  std::vector<int> ids;  // residue ids (no <cls>/<eos>)
  std::vector<float> logp;
};

struct Fixture {
  std::string dir;
  aic::nn::EsmConfig cfg;
  std::vector<Case> cases;
  Marginal marginal;  // empty ids when the fixture has none
};

inline std::vector<float> read_floats(const std::string& path, size_t at, size_t n, const std::vector<float>& all) {
  (void)path;
  if (at + n > all.size()) throw std::runtime_error("expected.bin is shorter than expected.json says");
  return std::vector<float>(all.begin() + static_cast<std::ptrdiff_t>(at), all.begin() + static_cast<std::ptrdiff_t>(at + n));
}

inline Fixture load(const std::string& name) {
  Fixture f;
  const fs::path d = find_data("esm/" + name);
  if (d.empty()) throw std::runtime_error("fixture tests/data/esm/" + name + " not found");
  f.dir = d.string();
  f.cfg = aic::nn::read_esm_config(f.dir);
  const aic::io::Json j = aic::io::parse_json(aic::io::read_file(f.dir + "/expected.json"));
  std::ifstream bin(f.dir + "/expected.bin", std::ios::binary);
  std::vector<float> all(static_cast<size_t>(j.num("floats", 0)));
  bin.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(all.size() * sizeof(float)));
  if (!bin) throw std::runtime_error("expected.bin is shorter than expected.json says");
  const size_t H = static_cast<size_t>(f.cfg.hidden), V = static_cast<size_t>(f.cfg.vocab);
  for (const aic::io::Json& c : j.get("cases")->a) {
    Case k;
    for (const aic::io::Json& v : c.get("ids")->a) k.ids.push_back(static_cast<int>(v.n));
    k.len = static_cast<int>(c.num("len", 0));
    const size_t L = static_cast<size_t>(k.len);
    k.hidden = read_floats(f.dir, static_cast<size_t>(c.num("hidden", 0)), L * H, all);
    k.mean = read_floats(f.dir, static_cast<size_t>(c.num("mean", 0)), H, all);
    k.cls = read_floats(f.dir, static_cast<size_t>(c.num("cls", 0)), H, all);
    if (c.get("logits")) k.logits = read_floats(f.dir, static_cast<size_t>(c.num("logits", 0)), L * V, all);
    f.cases.push_back(std::move(k));
  }
  if (const aic::io::Json* m = j.get("marginal")) {
    for (const aic::io::Json& v : m->get("ids")->a) f.marginal.ids.push_back(static_cast<int>(v.n));
    f.marginal.logp = read_floats(f.dir, static_cast<size_t>(m->num("offset", 0)), f.marginal.ids.size() * V, all);
  }
  return f;
}

// Engine tests need a model FOLDER: the fixture's config.json + model.safetensors plus a vocab.txt that gives the fixture's
// ids their surface tokens. The 33-token models use the ESM-2 alphabet; rotary_nt (72 ids, a made-up DNA-like vocabulary, not the real
// Nucleotide Transformer layout: see tests/data/esm/nt_v1) gets <cls> <pad> <eos> <unk> <mask>, the letters A C G T N and 62 three-mers,
// so that concatenated token strings tokenise back to the same ids.
inline std::vector<std::string> fixture_vocab(int vocab) {
  if (vocab == 33) return aic::engine::esm2_alphabet();
  std::vector<std::string> v = {"<cls>", "<pad>", "<eos>", "<unk>", "<mask>", "A", "C", "G", "T", "N"};
  const std::string acgt = "ACGT";
  for (int i = 0; static_cast<int>(v.size()) < vocab; ++i) v.push_back(std::string{acgt[static_cast<size_t>(i / 16)], acgt[static_cast<size_t>((i / 4) % 4)], acgt[static_cast<size_t>(i % 4)]});
  return v;
}

inline std::string scratch_dir(const std::string& leaf) {
  const fs::path p = fs::temp_directory_path() / ("aic_esm_" + std::to_string(static_cast<long>(::getpid())) + "_" + leaf);
  fs::remove_all(p);
  fs::create_directories(p);
  return p.string();
}

inline std::string model_folder(const Fixture& f, const std::string& leaf) {
  const std::string d = scratch_dir(leaf);
  fs::copy_file(f.dir + "/config.json", d + "/config.json", fs::copy_options::overwrite_existing);
  fs::copy_file(f.dir + "/model.safetensors", d + "/model.safetensors", fs::copy_options::overwrite_existing);
  std::ofstream v(d + "/vocab.txt");
  for (const std::string& t : fixture_vocab(f.cfg.vocab)) v << t << "\n";
  return d;
}

// Peak resident memory of this process (VmHWM of /proc/self/status) in MB, 0 where /proc is unavailable.
inline double vm_hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0.0;
}

// Text whose tokenisation (without specials) is ids[1 .. size-2].
inline std::string text_of(const std::vector<int>& ids, const std::vector<std::string>& vocab) {
  std::string s;
  for (size_t i = 1; i + 1 < ids.size(); ++i) s += vocab.at(static_cast<size_t>(ids[i]));
  return s;
}

// ESM-2 / transformers: ids 0 <cls>, 1 <pad>, 2 <eos> never count as residues.
inline std::vector<char> structural(int vocab) {
  std::vector<char> s(static_cast<size_t>(vocab), 0);
  s[0] = s[1] = s[2] = 1;
  return s;
}

inline double max_abs_diff(const float* a, const std::vector<float>& want, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - want[i]));
  return m;
}

inline double scale_of(const std::vector<float>& v) {
  double m = 0;
  for (float x : v) m = std::max(m, static_cast<double>(std::fabs(x)));
  return m;
}

}  // namespace esmtest
