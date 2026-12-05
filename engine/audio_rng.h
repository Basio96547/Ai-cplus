#pragma once
// Small deterministic generator for the audio pipeline (augmentation, mixup, synthetic data, shuffling). The standard <random>
// distributions are implementation-defined, so a seed would give different clips on libstdc++ and libc++; this one gives the same
// numbers on every platform (SplitMix64 + our own transforms).
#include <cmath>
#include <cstdint>

namespace aic::engine::audio {

inline uint64_t splitmix64(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Combines seeds: mix(seed, epoch, example) selects an independent stream per (run, epoch, example).
inline uint64_t mix(uint64_t a, uint64_t b = 0, uint64_t c = 0) {
  uint64_t s = a * 0xD6E8FEB86659FD93ULL + 0x1234567ULL;
  s ^= splitmix64(s) + b;
  s ^= splitmix64(s) + c;
  return splitmix64(s);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ^ 0xA5A5A5A55A5A5A5AULL) { splitmix64(s); }
  uint64_t next() { return splitmix64(s); }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
  uint32_t below(uint32_t n) { return n ? static_cast<uint32_t>(next() % n) : 0; }              // [0, n)
  double normal() {
    const double u1 = std::fmax(uniform(), 1e-300), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  // Gamma(a, 1) by Marsaglia-Tsang (a < 1 through the boost a + 1 and u^(1/a)).
  double gamma(double a) {
    if (a < 1.0) return gamma(a + 1.0) * std::pow(std::fmax(uniform(), 1e-300), 1.0 / a);
    const double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      double x, v;
      do { x = normal(); v = 1.0 + c * x; } while (v <= 0.0);
      v = v * v * v;
      const double u = uniform();
      if (u < 1.0 - 0.0331 * x * x * x * x) return d * v;
      if (std::log(std::fmax(u, 1e-300)) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v;
    }
  }
};

}  // namespace aic::engine::audio
