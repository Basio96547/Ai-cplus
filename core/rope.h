#pragma once
// RoPE frequency scaling (Hugging Face `rope_scaling` / `rope_parameters`) shared by the graph IR and the CPU kernels.
// The OpenCL kernels repeat the same formulas (backends/adreno/kernels_src.cpp: rope_freq); tests compare both with the
// inverse-frequency tables of the real transformers classes.
//
// A Rope / RopePos node carries the scaling in attr[4..7]: attr[4] = kind, attr[5..7] = three floats stored bit-for-bit.
// All kinds are cheap functions of the pair index, so the node needs no extra tensor input: forward, inverse (backward)
// and decode (RopePos) nodes simply copy the same four attributes.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace aic {

struct RopeScaling {
  enum Kind : int { None = 0, Linear = 1, Llama3 = 2 };
  int kind = None;
  float factor = 1.0f;        // Linear / Llama3: HF `factor`
  float low_wavelen = 0.0f;   // Llama3: original_max_position_embeddings / low_freq_factor
  float high_wavelen = 0.0f;  // Llama3: original_max_position_embeddings / high_freq_factor

  static RopeScaling linear(float factor) { RopeScaling s; s.kind = Linear; s.factor = factor; return s; }
  // HF `_compute_llama3_parameters`; the smoothing ramp only depends on the two wavelengths (original_max_position_embeddings
  // cancels), so (factor, low_wavelen, high_wavelen) is all a kernel needs.
  static RopeScaling llama3(float factor, float low_freq_factor, float high_freq_factor, float original_max_pos) {
    RopeScaling s; s.kind = Llama3; s.factor = factor;
    s.low_wavelen = original_max_pos / low_freq_factor; s.high_wavelen = original_max_pos / high_freq_factor;
    return s;
  }
  bool operator==(const RopeScaling& o) const { return kind == o.kind && factor == o.factor && low_wavelen == o.low_wavelen && high_wavelen == o.high_wavelen; }
};

// attr[4..7] <-> RopeScaling
inline void rope_scaling_pack(const RopeScaling& s, int* attr4) {
  attr4[0] = s.kind;
  std::memcpy(attr4 + 1, &s.factor, 4);
  std::memcpy(attr4 + 2, &s.low_wavelen, 4);
  std::memcpy(attr4 + 3, &s.high_wavelen, 4);
}
inline RopeScaling rope_scaling_unpack(const int* attr4) {
  RopeScaling s;
  s.kind = attr4[0];
  std::memcpy(&s.factor, attr4 + 1, 4);
  std::memcpy(&s.low_wavelen, attr4 + 2, 4);
  std::memcpy(&s.high_wavelen, attr4 + 3, 4);
  return s;
}

// Inverse frequency of rotation pair i (angle = position * inv_freq), pairs (i, i + D/2) as in the rotate-half layout.
inline float rope_inv_freq(int i, int D, float theta, const RopeScaling& s) {
  const float f = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(D));
  if (s.kind == RopeScaling::Linear) return f / s.factor;
  if (s.kind != RopeScaling::Llama3) return f;
  const float wavelen = 6.28318530717958647692f / f;
  if (wavelen < s.high_wavelen) return f;               // high frequencies: untouched
  if (wavelen > s.low_wavelen) return f / s.factor;     // low frequencies: stretched
  const float smooth = (1.0f / wavelen - 1.0f / s.low_wavelen) / (1.0f / s.high_wavelen - 1.0f / s.low_wavelen);
  return (1.0f - smooth) * f / s.factor + smooth * f;   // in between: linear ramp
}

}  // namespace aic
