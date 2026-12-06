#pragma once
// Shared by tests/test_whisper.cpp (CPU) and tests/test_whisper_gpu.cpp: the random-init transformers Whisper written by
// scripts/make_whisper_fixture.py (tests/data/whisper): a tiny checkpoint (model/config.json, generation_config.json,
// model.safetensors) and float32 goldens (encoder output, cross K / V, teacher-forced decoder logits, greedy generations).
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "nn/whisper.h"

namespace wfx {

using namespace aic;

struct TRef { std::vector<int64_t> shape; size_t off = 0; };
struct Gen {
  std::string mel, name;
  std::vector<int> prompt, tokens;
  int max_new = 0;
  bool stopped_by_eos = false;
};
struct Golden {
  std::string dir;  // tests/data/whisper
  std::vector<float> data;
  std::map<std::string, TRef> t;
  std::vector<Gen> gens;
  std::vector<int> suppress, begin_suppress;
  int eos = -1, sot = -1, notimestamps = -1;
  std::string model_dir() const { return dir + "/model"; }
  Tensor tensor(const std::string& k) const {
    const TRef& r = t.at(k);
    Tensor x(r.shape);
    std::copy(data.begin() + static_cast<std::ptrdiff_t>(r.off), data.begin() + static_cast<std::ptrdiff_t>(r.off + x.numel()), x.data());
    return x;
  }
};

inline std::string find_dir() {
  std::string tried;
  for (const char* d : {"tests/data/whisper", "../tests/data/whisper", "../../tests/data/whisper", "data/whisper"}) {
    std::ifstream f(std::string(d) + "/index.json");
    if (f) return d;
    tried += std::string(" ") + d;
  }
  throw std::runtime_error("whisper fixture: tests/data/whisper/index.json not found (run from the repository root; tried:" + tried + ")");
}

inline std::vector<int> int_list(const io::Json* j) {
  std::vector<int> r;
  if (j) for (const io::Json& e : j->a) r.push_back(static_cast<int>(e.n));
  return r;
}

inline Golden load() {
  Golden g;
  g.dir = find_dir();
  const io::Json j = io::parse_json(io::read_file(g.dir + "/index.json"));
  std::ifstream bin(g.dir + "/" + j.get("file")->s, std::ios::binary);
  const size_t n = static_cast<size_t>(j.num("floats", 0));
  g.data.resize(n);
  bin.read(reinterpret_cast<char*>(g.data.data()), static_cast<std::streamsize>(n * 4));
  if (!bin || bin.gcount() != static_cast<std::streamsize>(n * 4)) throw std::runtime_error("whisper fixture: golden.bin is shorter than index.json says");
  for (const auto& m : j.get("tensors")->o) {
    TRef r;
    for (const io::Json& d : m.second.get("shape")->a) r.shape.push_back(static_cast<int64_t>(d.n));
    r.off = static_cast<size_t>(m.second.num("off", 0));
    if (r.off + static_cast<size_t>(numel_of(r.shape)) > n) throw std::runtime_error("whisper fixture: tensor " + m.first + " lies outside golden.bin");
    g.t[m.first] = r;
  }
  for (const io::Json& e : j.get("generation")->a) {
    Gen x;
    x.mel = e.get("mel")->s;
    x.name = e.get("name")->s;
    x.prompt = int_list(e.get("prompt"));
    x.tokens = int_list(e.get("tokens"));
    x.max_new = static_cast<int>(e.num("max_new", 0));
    x.stopped_by_eos = e.get("stopped_by_eos")->b;
    g.gens.push_back(std::move(x));
  }
  g.suppress = int_list(j.get("suppress_tokens"));
  g.begin_suppress = int_list(j.get("begin_suppress_tokens"));
  g.eos = static_cast<int>(j.num("eos", -1));
  g.sot = static_cast<int>(j.num("sot", -1));
  g.notimestamps = static_cast<int>(j.num("notimestamps", -1));
  return g;
}

// max |a - ref| / max(max |ref|, floor): the error relative to the tensor's own scale; a NaN gives infinity
inline double scaled_err(const float* a, const float* ref, size_t n, double floor = 1e-6) {
  double worst = 0.0, mx = floor;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - ref[i]));
    mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
  }
  return worst / mx;
}

// mel golden [b] of the first mel tensor ([2, 80, 80] -> [80, 80] of batch b)
inline Tensor mel_of_batch(const Golden& g, int b) {
  const Tensor all = g.tensor("mel");
  const int64_t per = all.shape()[1] * all.shape()[2];
  Tensor t({all.shape()[1], all.shape()[2]});
  std::copy(all.data() + b * per, all.data() + (b + 1) * per, t.data());
  return t;
}

}  // namespace wfx
