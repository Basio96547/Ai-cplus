#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace aic {

// Dense row-major float32 tensor. Phase 0: CPU-only, owns its storage.
// Device buffers (Adreno/Hexagon) arrive behind the same shape API in phase 2.
class Tensor {
 public:
  Tensor() = default;
  explicit Tensor(std::vector<int64_t> shape, float fill = 0.0f);
  Tensor(std::vector<int64_t> shape, std::vector<float> data);

  const std::vector<int64_t>& shape() const { return shape_; }
  int64_t dim(size_t i) const { return shape_.at(i); }
  size_t rank() const { return shape_.size(); }
  size_t numel() const { return data_.size(); }

  float* data() { return data_.data(); }
  const float* data() const { return data_.data(); }
  float& operator[](size_t i) { return data_[i]; }
  float operator[](size_t i) const { return data_[i]; }

  bool same_shape(const Tensor& o) const { return shape_ == o.shape_; }

  // Deterministic fill (xorshift) so tests are reproducible on every platform.
  static Tensor randn(std::vector<int64_t> shape, uint64_t seed, float scale = 1.0f);

 private:
  std::vector<int64_t> shape_;
  std::vector<float> data_;
};

int64_t numel_of(const std::vector<int64_t>& shape);

}  // namespace aic
