#pragma once
// Geometry shared by the vision ops (pooling, resampling, padding): the graph builders use it for shape
// inference, the CPU kernels and the OpenCL launcher for the per-element index math. Everything follows
// PyTorch's NCHW conventions exactly (floor/ceil rules, ceil_mode window rule, bilinear source index and
// clamping), because the golden tests compare against PyTorch.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace aic {

enum class PadMode : int { Constant = 0, Reflect = 1, Replicate = 2 };

namespace vision {

// A float travels through the integer attribute slots of a Node as its bit pattern.
inline int f2i(float f) { return std::bit_cast<int>(f); }
inline float i2f(int i) { return std::bit_cast<float>(i); }

// PyTorch pooling_output_shape: floor/ceil of the window count; with ceil_mode the last window must start
// inside the input or the left padding (otherwise it is dropped). Returns <= 0 for an empty output.
inline int64_t pool_out_size(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
  const int64_t num = in + 2 * p - d * (k - 1) - 1 + (ceil_mode ? s - 1 : 0);
  if (num < 0) return 0;
  int64_t out = num / s + 1;
  if (ceil_mode && (out - 1) * s >= in + p) --out;
  return out;
}

// Adaptive pooling bin of output index o: [floor(o*in/out), ceil((o+1)*in/out)) (PyTorch start/end_index).
inline int64_t adaptive_start(int64_t o, int64_t in, int64_t out) { return o * in / out; }
inline int64_t adaptive_end(int64_t o, int64_t in, int64_t out) { return ((o + 1) * in + out - 1) / out; }

// Nearest: source = min(floor(dst * scale), in - 1) with scale = in/out, or 1/scale_factor when the caller
// gave a scale factor (PyTorch uses the given factor, not the rounded size ratio). Float math, like PyTorch.
inline float nearest_scale(int64_t in, int64_t out, double scale_factor) {
  return scale_factor > 0 ? static_cast<float>(1.0 / scale_factor) : static_cast<float>(in) / static_cast<float>(out);
}
inline int64_t nearest_src(int64_t dst, float scale, int64_t in) {
  return std::min<int64_t>(static_cast<int64_t>(std::floor(static_cast<float>(dst) * scale)), in - 1);
}

// Bilinear ratio (area_pixel_compute_scale): (in-1)/(out-1) with align_corners, else in/out or 1/scale_factor.
inline float bilinear_scale(int64_t in, int64_t out, bool align_corners, double scale_factor) {
  if (align_corners) return out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.0f;
  return scale_factor > 0 ? static_cast<float>(1.0 / scale_factor) : static_cast<float>(in) / static_cast<float>(out);
}
// Source taps of destination index `dst`: i0, i1 (= i0 + 1 except at the last column) and weight l1 for i1.
struct Tap { int64_t i0, i1; float l0, l1; };
inline Tap bilinear_tap(int64_t dst, int64_t in, int64_t out, float scale, bool align_corners) {
  if (in == out) return {dst, dst, 1.0f, 0.0f};  // identity resize (PyTorch copies)
  float src = align_corners ? scale * static_cast<float>(dst) : scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
  if (!align_corners && src < 0.0f) src = 0.0f;
  const int64_t i0 = std::min<int64_t>(static_cast<int64_t>(std::floor(src)), in - 1);
  const float l1 = std::min(std::max(src - static_cast<float>(i0), 0.0f), 1.0f);
  return {i0, i0 + (i0 < in - 1 ? 1 : 0), 1.0f - l1, l1};
}

// Padding: input index read by output index `o` of an axis of size n padded by lo on the left, or -1 when the
// output is a constant fill. Reflect mirrors around the edge pixel (edge excluded) and needs pad < n, which the
// builder enforces, so one mirror is enough; replicate repeats the edge pixel. The CPU backward scatters through
// this function; the OpenCL backward gathers with the inverse (see kernels_vision_src.cpp) and the tests compare both.
inline int64_t pad_src(int64_t o, int64_t n, int64_t lo, PadMode m) {
  int64_t i = o - lo;
  if (i >= 0 && i < n) return i;
  if (m == PadMode::Constant) return -1;
  if (m == PadMode::Reflect) {
    if (i < 0) i = -i;                         // mirror around index 0 (edge excluded)
    if (i >= n) i = 2 * (n - 1) - i;           // mirror around n-1
    return i;
  }
  return i < 0 ? 0 : n - 1;                     // replicate
}

}  // namespace vision
}  // namespace aic
