#pragma once
// Pieces of a model tag: the label a saved index keeps of the model that made its vectors, so that vectors of another model are
// refused instead of being ranked together. A tag names what the vectors depend on (sizes, a fingerprint of the weights, a hash of
// the settings) and NOT where the model lives: the same folder spelled "m", "m/", "./m" or moved elsewhere gives the same tag.
#include <cstdint>
#include <cstdio>
#include <string>

namespace aic::engine {

inline uint64_t tag_hash(const std::string& s, uint64_t h = 1469598103934665603ull) {  // FNV-1a, 64 bit
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

inline std::string tag_hex(uint64_t v) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

}  // namespace aic::engine
