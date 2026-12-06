#pragma once
// 3-D point clouds on the host: loaders for the usual file formats, resampling to a fixed point count, normalisation and
// seeded augmentation. Nothing here needs OpenCL, a model or Python.
//
// Formats (the extension chooses; matching is case-insensitive):
//   .xyz .txt .pts .csv   one point per line: x y z [nx ny nz], separated by whitespace, commas or semicolons; blank lines and
//                         lines starting with '#' or '//' are skipped. With label_column the LAST column of every line is a
//                         per-point integer label (4 columns: x y z label, 7: x y z nx ny nz label; ShapeNet-part ".txt" style).
//                         A UTF-8 byte-order mark at the start of any text file (.xyz .txt .pts .csv .off .seg) is skipped; UTF-16 text is
//                         refused with a message. The decimal point is '.': a line whose blank- or ';'-separated numbers contain
//                         decimal commas ("0,5 1,25 3,0") is an error naming the token, never read as six numbers.
//   .seg                  per-point labels only, one integer per line (the ShapeNet-part "points_label/*.seg" files); see load_labels()
//   .npy                  NumPy array, format versions 1.0 and 2.0, little-endian float32 / float64 (also int32 / int64 / uint8 / int8 /
//                         int16 / uint16 / uint32 / float16 are converted), C or Fortran order, shape [n, 3|6] (+1 with label_column)
//   .off                  OFF / COFF / NOFF meshes (also the "OFF12 10 0" header ModelNet40 really has): triangles / polygons are
//                         fan-triangulated and `mesh_points` points are sampled on the surface proportionally to the triangle area
//                         with a seeded generator; a file without faces gives its vertices
//   .ply                  ASCII and binary little-endian; the vertex element's x y z (float or double, any other property is skipped,
//                         nx ny nz are kept as normals); faces are optional: when present the surface is sampled like .off,
//                         unless mesh_points is 0 (vertices only). Binary big-endian files are refused with a clear message.
//
// Robustness: every file is checked against its own size before anything is allocated (a header claiming 2^31 vertices in a
// 100-byte file is an error, not an allocation), counts are capped by PointLoadOptions, non-finite coordinates are rejected, face
// indices are range-checked, and every error is a std::runtime_error naming the file and the line / element. The parsers are
// fuzzed (tests/test_pointcloud.cpp) and run under -fsanitize=address,undefined.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aic::io {

struct PointCloud {
  std::vector<float> xyz;          // 3 * n, row-major
  std::vector<float> normals;      // empty or 3 * n
  std::vector<int32_t> labels;     // empty or n (per-point part / class ids)
  size_t size() const { return xyz.size() / 3; }
};

struct PointLoadOptions {
  size_t max_points = 50'000'000;          // refuse more points / vertices than this
  size_t max_faces = 50'000'000;
  uint64_t max_file_bytes = 4ull << 30;    // refuse bigger files before reading them
  bool label_column = false;               // text / npy: the last column is the per-point label; ply: a property named label / scalar_label / class / part
  size_t mesh_points = 4096;               // points sampled on the surface of an .off / .ply mesh (0: use the vertices)
  uint64_t seed = 1;                       // mesh sampling
};

// Dispatches on the extension. Throws std::runtime_error (readable) on any malformed input.
PointCloud load_point_cloud(const std::string& path, const PointLoadOptions& opt = {});
// The parsers work on memory (they are what the fuzzer calls); `name` only decorates error messages.
PointCloud parse_xyz_text(const std::string& text, const PointLoadOptions& opt, const std::string& name = "xyz");
PointCloud parse_npy(const std::string& bytes, const PointLoadOptions& opt, const std::string& name = "npy");
PointCloud parse_off(const std::string& text, const PointLoadOptions& opt, const std::string& name = "off");
PointCloud parse_ply(const std::string& bytes, const PointLoadOptions& opt, const std::string& name = "ply");
// One integer per line (blank lines skipped). `expected` > 0: the count must match.
std::vector<int32_t> parse_labels(const std::string& text, size_t expected = 0, const std::string& name = "labels");
std::vector<int32_t> load_labels(const std::string& path, size_t expected = 0, uint64_t max_file_bytes = 1ull << 30);
// Writers (round trip with the loaders; used by make-synthetic-points and the tests).
void write_xyz(const std::string& path, const PointCloud& pc);                       // "x y z [nx ny nz] [label]" lines
void write_npy(const std::string& path, const PointCloud& pc, bool with_labels = false);  // float32 [n, 3] (or [n, 4] with the label as last column)
void write_off(const std::string& path, const std::vector<float>& vertices, const std::vector<int32_t>& triangles);
void write_ply(const std::string& path, const PointCloud& pc, bool binary);
void write_labels(const std::string& path, const std::vector<int32_t>& labels);

// ---- host-side preprocessing -------------------------------------------------------------------------------------------
enum class Resample { Random, Farthest };

// Exactly `n` points: fewer than that are kept once and topped up with seeded random repeats; more are subsampled without
// replacement: Random = uniform, Farthest = farthest point sampling from a random start (O(n_in * n); inputs of more than
// max(8 n, 20000) points are first randomly thinned to that many so the cost stays bounded). Normals and labels follow.
PointCloud resample(const PointCloud& pc, size_t n, Resample method, uint64_t seed);
// Centre on the centroid and scale so the farthest point sits at distance 1 (the usual "unit sphere"). A single point or
// a cloud whose points all coincide is only centred.
void normalize_unit_sphere(PointCloud& pc);

// For every point of `query_xyz` (3 floats each) the index of the nearest point of `ref_xyz`: Euclidean distance, the lower index on an
// exact tie, so the result is deterministic. A k-d tree over the reference points: O((n_ref + n_query) log n_ref) (a million queries against
// a few thousand points take about a second). Carries the predictions made for a resampled cloud back to every point of the original one.
std::vector<uint32_t> nearest_points(const std::vector<float>& ref_xyz, const std::vector<float>& query_xyz);

struct Augment {
  int up_axis = 2;                  // 0 x, 1 y, 2 z: the axis the random rotation turns about
  float rotate_max_deg = 180.0f;    // angle uniform in [-max, max]; 180 = any yaw, 0 = off
  float scale_lo = 0.8f, scale_hi = 1.25f;  // isotropic random scale (1,1 = off)
  float jitter_sigma = 0.01f, jitter_clip = 0.05f;  // gaussian noise clipped to +-clip (sigma 0 = off)
  float shift = 0.0f;               // uniform translation in [-shift, shift] per axis
};
// In place on the xyz (normals are rotated too). Fully determined by `seed`: rotate, then scale, shift, jitter.
void augment(PointCloud& pc, const Augment& a, uint64_t seed);

// Platform-independent generator (splitmix64) shared by the sampling code, the augmentation and the synthetic shapes.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull) {}
  uint64_t next_u64() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
  size_t below(size_t n) { return n ? static_cast<size_t>(next_u64() % n) : 0; }
  double normal();  // Box-Muller
};

}  // namespace aic::io
