#pragma once
// Real-size ESM-2 forward passes (esm2_t12_35M_UR50D: 12 layers, hidden 480, 20 heads, FFN 1920, vocab 33; esm2_t6_8M_UR50D: 6 layers,
// hidden 320, 20 heads, FFN 1280) with RANDOM weights of the right shapes: the numbers measure speed and memory of the real
// architecture, not the quality of the pretrained model (no hub access). Shared by test_esm_realsize.cpp (CPU) and test_esm_gpu.cpp.
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "engine/esm_engine.h"
#include "esm_fixture.h"

namespace esmtest {

inline aic::engine::EsmRandomSpec spec_35m() {
  aic::engine::EsmRandomSpec s;
  s.hidden = 480; s.layers = 12; s.heads = 20; s.inter = 1920; s.max_pos = 1026; s.seed = 35;
  return s;
}
inline aic::engine::EsmRandomSpec spec_8m() {
  aic::engine::EsmRandomSpec s;
  s.hidden = 320; s.layers = 6; s.heads = 20; s.inter = 1280; s.max_pos = 1026; s.seed = 8;
  return s;
}

inline std::vector<std::string> residue_texts(int count, int length, uint64_t salt) {
  const std::string aa = "LAGVSERTIDPKQNFYMHWC";
  uint64_t s = salt * 0x9E3779B97F4A7C15ull + 7;
  std::vector<std::string> out;
  for (int i = 0; i < count; ++i) {
    std::string t;
    for (int k = 0; k < length; ++k) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; t.push_back(aa[s % 20]); }
    out.push_back(t);
  }
  return out;
}

struct RealRun {
  double construct_s = 0, first_s = 0, steady_s = 0;  // engine construction; first embed (graph, weights, kernels); second embed
  double hwm_mb = 0;                                    // process peak after the runs
  std::vector<aic::engine::EsmEmbedding> out;
};

// One graph of `batch` rows of `seq` tokens (every text is seq - 2 residues), embedded twice (once with repeat = false).
inline RealRun run_real(const std::string& dir, aic::engine::EsmBackend backend, int batch, int seq, const std::vector<std::string>& texts, bool repeat = true) {
  using clock = std::chrono::steady_clock;
  RealRun r;
  aic::engine::EsmOptions o;
  o.rows = batch * seq;
  o.max_tokens = seq;
  o.buckets = {seq};
  const auto t0 = clock::now();
  aic::engine::EsmEngine eng(dir, std::move(backend), o);
  const auto t1 = clock::now();
  r.out = eng.embed(texts);
  const auto t2 = clock::now();
  const auto again = repeat ? eng.embed(texts) : std::vector<aic::engine::EsmEmbedding>();
  const auto t3 = clock::now();
  r.construct_s = std::chrono::duration<double>(t1 - t0).count();
  r.first_s = std::chrono::duration<double>(t2 - t1).count();
  r.steady_s = repeat ? std::chrono::duration<double>(t3 - t2).count() : 0.0;
  r.hwm_mb = vm_hwm_mb();
  for (size_t i = 0; i < again.size(); ++i)
    for (size_t k = 0; k < again[i].pooled.size(); ++k)
      if (again[i].pooled[k] != r.out[i].pooled[k]) { r.out.clear(); return r; }  // a repeated run must give the same numbers
  return r;
}

inline double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size(); ++i) { ab += static_cast<double>(a[i]) * b[i]; aa += static_cast<double>(a[i]) * a[i]; bb += static_cast<double>(b[i]) * b[i]; }
  return ab / std::sqrt(aa * bb + 1e-300);
}

inline bool all_finite(const std::vector<float>& v) {
  for (float x : v) if (!std::isfinite(x)) return false;
  return true;
}

}  // namespace esmtest
