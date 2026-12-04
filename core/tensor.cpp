#include "core/tensor.h"

#include <cmath>
#include <stdexcept>

namespace aic {

int64_t numel_of(const std::vector<int64_t>& shape) {
  int64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("negative dimension");
    n *= d;
  }
  return n;
}

Tensor::Tensor(std::vector<int64_t> shape, float fill)
    : shape_(std::move(shape)), data_(static_cast<size_t>(numel_of(shape_)), fill) {}

Tensor::Tensor(std::vector<int64_t> shape, std::vector<float> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
  if (static_cast<int64_t>(data_.size()) != numel_of(shape_))
    throw std::invalid_argument("data size does not match shape");
}

Tensor Tensor::randn(std::vector<int64_t> shape, uint64_t seed, float scale) {
  Tensor t(std::move(shape));
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  auto next = [&s]() {  // xorshift64*
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (s * 0x2545F4914F6CDD1Dull) >> 11;  // 53 bits
  };
  auto uni = [&]() { return (static_cast<double>(next()) + 1.0) / 9007199254740994.0; };
  for (size_t i = 0; i < t.numel(); i += 2) {  // Box-Muller
    double u1 = uni(), u2 = uni();
    double r = std::sqrt(-2.0 * std::log(u1));
    t[i] = static_cast<float>(r * std::cos(6.283185307179586 * u2)) * scale;
    if (i + 1 < t.numel()) t[i + 1] = static_cast<float>(r * std::sin(6.283185307179586 * u2)) * scale;
  }
  return t;
}

}  // namespace aic
