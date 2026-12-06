#pragma once
// PointNet data on the host: datasets of point clouds (classification: a folder per class or a path<TAB>label list;
// segmentation: per-point labels), the built-in synthetic shape generators, batch assembly with seeded augmentation, and the
// metrics (accuracy, mean IoU). No OpenCL, no model: this is linked into the CPU test suite.
//
// DATASETS THE LOADER READS (the cloud formats are those of io/pointcloud.h: .xyz .txt .pts .csv .npy .off .ply)
//   classification
//     DIR/<class>/*.ext                       a folder per class (class id = position in the sorted folder names)
//     DIR/<class>/train/*.ext + test/*.ext    ModelNet40 as distributed (modelnet40 .off meshes): the split is taken from the folders
//     DIR with <name>_shape_names.txt, <name>_train.txt, <name>_test.txt
//                                             modelnet40_normal_resampled: lists of "airplane_0001", files DIR/airplane/airplane_0001.txt
//     LIST.tsv                                lines "path<TAB>label" (path relative to the list's folder, label = any string); classes are the
//                                             distinct labels, sorted (numerically when all are integers)
//   segmentation (per-point part / semantic labels, ids 0..K-1; negative = ignored)
//     DIR/points/*.ext + DIR/points_label/*.seg     the ShapeNet-part layout (also one level down: DIR/<category>/points + points_label); the
//                                                   .seg files hold one integer per line. The published ShapeNet-part .seg files are 1-based:
//                                                   pass label_offset = -1 (the loader prints the label range it saw to make a mistake visible)
//     DIR/*.ext  with label_column                  x y z [nx ny nz] label per line (.txt / .xyz), [n,4|7] .npy, or a PLY with a label property
//     LIST.tsv                                      lines "cloud<TAB>labelfile" (or just "cloud" with label_column)
//   Not read: HDF5 (modelnet40_ply_hdf5_2048), .npz, .las / .pcd, S3DIS room blocks.
// Every cloud is resampled to exactly N points (random or farthest point), centred and scaled into the unit sphere once at load
// time; augmentation (yaw rotation, scale, jitter) is applied per batch from a seed, so a run is reproducible.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/pointcloud.h"

namespace aic::engine {

struct PointsExample {
  std::vector<float> xyz;      // 3 * N, normalised
  std::vector<int32_t> part;   // segmentation: N labels (negative = ignored); empty for classification
  int label = -1;              // classification
  std::string name;
};

struct PointsDataset {
  bool seg = false;
  int points = 0;
  int classes = 0;                          // classification: class count; segmentation: part count
  std::vector<std::string> class_names;     // classification: sorted class names; segmentation: empty (or the names the caller knows)
  std::vector<PointsExample> train, test;
  bool predefined_split = false;            // the split came from the dataset (ModelNet40 folders / lists), not from the seed
  size_t skipped = 0;                       // unreadable files left out
};

struct PointsLoadOptions {
  bool seg = false;
  int points = 1024;
  io::Resample resample = io::Resample::Random;
  uint64_t seed = 1;
  size_t mesh_points = 4096;                // points sampled on .off / .ply meshes before the resampling to `points`
  bool label_column = false;                // segmentation: the labels are a column of the cloud files
  int label_offset = 0;                     // segmentation: added to every non-negative label read from a file (negative = ignored stays)
  int classes = 0;                          // segmentation: 0 = largest label + 1
  double test_fraction = 0.2;               // random split (stratified for classification); below 10 clouds nothing is held out
  size_t max_per_class = 0;                 // 0 = all (classification)
  size_t max_clouds = 0;                    // 0 = all (segmentation)
  uint64_t max_bytes = 3ull << 30;          // refuse datasets whose resampled clouds would not fit
  int threads = 0;                          // 0 = hardware concurrency, at most 4
  std::function<void(const std::string&)> log;
};

// A per-point label read from a file, renumbered by label_offset. Negative labels mean "ignored" and are left alone: the offset converts
// the numbering of the real parts (1-based files: -1), it must not turn an ignore marker (-1) into a real class when it is positive. A real
// label that the offset pushes below 0 (label 0 of a 1-based file, offset -1) becomes negative, i.e. ignored, as before.
int32_t apply_label_offset(int32_t label, int offset);

// Throws std::runtime_error with a readable message (the offending file and line / element for a malformed cloud). Up to 20 % of
// the files may be unreadable (they are skipped and counted in `skipped`, the first few are logged); beyond that it is an error.
PointsDataset load_points_dataset(const std::string& path, const PointsLoadOptions& opt);

// ---- built-in synthetic shapes ------------------------------------------------------------------------------------------------
// Classification: kSynthShapes surface-sampled primitives (random proportions, random yaw, gaussian noise), centred and scaled to
// the unit sphere. Segmentation: pedestal objects built from kSynthParts parts: 0 base disc, 1 column, 2 head (sphere, cube or
// cone), 3 ring (a torus around the column; present in 60 % of the objects). Points are spread over the parts by surface area.
constexpr int kSynthShapes = 5, kSynthParts = 4;
const char* synth_shape_name(int shape);  // sphere cube cylinder cone torus
const char* synth_part_name(int part);    // base column head ring
io::PointCloud synth_shape(int shape, size_t n, uint64_t seed, float noise = 0.01f);
io::PointCloud synth_composite(size_t n, uint64_t seed, float noise = 0.01f);   // labels = part ids

// In-memory dataset: classification with `per_class` clouds per shape, segmentation with `per_class * kSynthShapes` objects.
PointsDataset synth_points_dataset(bool seg, int per_class, int points, uint64_t seed, double test_fraction = 0.2, float noise = 0.01f);

// Writes files in the layouts above. format: xyz | npy | ply | off (vertices only) | mix (cycles through the four, to exercise every
// loader). Classification: DIR/<shape>/<shape>_0001.<ext>. Segmentation: DIR/points/NNNN.<ext> + DIR/points_label/NNNN.seg (layout
// "shapenet"), or DIR/NNNN.txt with a trailing label column (layout "column"). Returns the number of files written.
size_t write_synthetic_points(const std::string& dir, bool seg, int per_class, int points, uint64_t seed, const std::string& format = "mix",
                              const std::string& layout = "shapenet", float noise = 0.01f);

// ---- batches --------------------------------------------------------------------------------------------------------------------
// points [B,3,1,N] (channels first), labels [B] (classification) or [B*N] (segmentation, row b*N + n). Takes order[first + b] (wrapping
// around), optionally augments each cloud with seed aug_seed + b. Returns how many rows are distinct examples (< B only when the
// set is smaller than B).
int fill_points_batch(const std::vector<PointsExample>& set, const std::vector<size_t>& order, size_t first, int B, int N, bool seg,
                      const io::Augment* aug, uint64_t aug_seed, Tensor& points, Tensor& labels);

// ---- metrics ------------------------------------------------------------------------------------------------------------------
struct Confusion {
  int k = 0;
  std::vector<int64_t> m;  // m[true * k + predicted]
  explicit Confusion(int classes = 0) : k(classes), m(static_cast<size_t>(classes) * static_cast<size_t>(classes), 0) {}
  void add(int truth, int pred) { if (truth >= 0 && truth < k && pred >= 0 && pred < k) ++m[static_cast<size_t>(truth) * static_cast<size_t>(k) + static_cast<size_t>(pred)]; }
  int64_t total() const { int64_t t = 0; for (int64_t v : m) t += v; return t; }
  double accuracy() const;            // overall: correct / all
  double mean_class_accuracy() const; // mean over the classes that occur of correct / occurrences (ModelNet "mAcc")
  double iou(int c) const;            // TP / (TP + FP + FN), NaN when the class neither occurs nor is predicted
  double mean_iou() const;            // mean over the classes with a defined IoU
};

}  // namespace aic::engine
