#pragma once
// PointNet on the device: training (classification and part / semantic segmentation) and prediction, UI-free like engine/train.cpp:
// progress goes to an EventSink, pause / cancel come through a Control. The model is nn/pointnet.h (fxia22/pointnet.pytorch
// semantics), the data side engine/points_data.h and io/pointcloud.h.
//
//   train_points(session, spec, sink, control)        OpenCL device (Adreno on the phone, PoCL on a PC)
//   train_points_cpu(spec, sink, control)             the CPU reference executor: same code path, no OpenCL needed (tests, fallback)
//   predict_points(session, pspec, sink, control)     / predict_points_cpu(...)
//
// A training run: load or generate the clouds (resampled to N points, unit sphere), build the batch-statistics graph (BatchNorm in
// train form, T-Nets, orthogonality regulariser) and the frozen-statistics graph for evaluation, train with SGD / AdamW (linear
// warm-up, cosine decay), fold each step's batch statistics into the running statistics on the host (momentum 0.1, like torch),
// evaluate on the held-out clouds (accuracy and mean class accuracy; for segmentation point accuracy and mean IoU) before and after,
// and save <out>/model.safetensors (torch state_dict names, float32) + <out>/pointnet.json (architecture, class names, N).
// Deterministic for a seed (per backend: the OpenCL and CPU summation orders differ in the last bits).
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engine/engine.h"
#include "engine/points_data.h"
#include "nn/pointnet.h"
#include "runtime/executor.h"

namespace aic::engine {

struct PointsSpec {
  // ---- data
  std::string data;                 // folder / list file (engine/points_data.h) or "synthetic": the built-in generator
  std::string task = "cls";         // cls | seg
  int points = 1024;                // N: points per cloud (fixed per graph)
  std::string resample = "random";  // random | fps (farthest point sampling) when a cloud has more than N points
  size_t mesh_points = 4096;        // surface samples taken on .off / .ply meshes before the resampling
  bool label_column = false;        // segmentation: the labels are the last column of the cloud files
  int label_offset = 0;             // segmentation: added to the labels read from files (ShapeNet-part .seg files are 1-based: -1); negative labels (ignored) stay
  int classes = 0;                  // segmentation: 0 = largest label + 1
  double test_fraction = 0.2;       // held-out share when the data has no split of its own (0 = none: metrics on the training set)
  size_t max_per_class = 0, max_clouds = 0;  // caps (0 = all)
  int synth_per_class = 40;         // data == "synthetic": clouds per shape (segmentation: per_class * 5 objects)
  float synth_noise = 0.01f;
  // ---- model
  std::string size = "full";        // full (the published widths, 3.5 M parameters) | small | tiny
  bool input_transform = true, feature_transform = true;  // the two T-Nets
  double reg_weight = 0.001;        // weight of ||I - A A^T|| (feature transform)
  // Frozen BatchNorm: the training graph normalises with the running statistics (from `init`; they are not updated and are saved unchanged)
  // instead of the batch statistics, like torch's model.eval() on the BatchNorm layers. gamma / beta and all weights still train. This is
  // what fine-tuning pretrained weights with a small batch needs: batch statistics of 2 or 4 clouds are noise, and a batch of 1 is only
  // possible this way (with batch statistics the FC BatchNorms of the T-Nets and the classification head need at least 2 clouds). Without
  // `init` the statistics are the initial ones (mean 0, variance 1) and the run warns.
  bool freeze_bn = false;
  std::string init;                 // start from a checkpoint (safetensors, fxia22 / torch-pointcloud names); empty = random init
  bool reset_head = false;          // with init: keep everything but the last layer (a new number of classes)
  std::map<std::string, std::string> rename;  // checkpoint name -> our name (nn/pointnet.h)
  // ---- optimisation
  int steps = 0, epochs = 0;        // steps wins; both 0 = 300 steps
  int batch = 32;
  std::string optimizer = "adamw";  // adamw | sgd
  double lr = 1e-3, weight_decay = 1e-4, momentum = 0.9;
  double warmup = 0.05, lr_final = 0.05;  // warm-up share of the steps; final lr as a fraction of lr (cosine)
  bool augment = true;              // yaw rotation + scale + jitter per batch (seeded)
  float rotate_deg = 180.0f, scale_lo = 0.8f, scale_hi = 1.25f, jitter = 0.01f, jitter_clip = 0.05f;
  uint64_t seed = 1;
  int log_every = 0, eval_every = 0;  // 0: about 20 log lines; evaluation only before / after training
  std::string out_dir = "points_out";
};

struct PointsResult {
  bool cancelled = false, seg = false, held_out = false;
  int steps_done = 0, classes = 0, points = 0, batch = 0;
  size_t train_clouds = 0, test_clouds = 0;
  double loss_first = kNaN, loss_last = kNaN;                       // mean training loss of the first / last logging window
  double accuracy_before = kNaN, accuracy_after = kNaN;             // clouds (cls) or points (seg), held-out when held_out
  double class_accuracy_before = kNaN, class_accuracy_after = kNaN; // mean over classes
  double miou_before = kNaN, miou_after = kNaN;                     // seg only
  std::vector<double> iou_after;                                    // seg: per part
  double seconds = 0, ms_per_step = kNaN, peak_mb = kNaN;
  std::string out_dir, device;
  std::vector<std::string> class_names;
};

// ---- prediction ---------------------------------------------------------------------------------------------------------------
struct PointsPredictSpec {
  std::string model_dir;            // a train-points output folder (pointnet.json + model.safetensors) ...
  std::string weights;              // ... or a checkpoint file, then `config` or the architecture flags below describe it
  std::string config;               // pointnet.json of ours, or a torch-pointcloud / hub config.json ("hparams", "classes")
  bool inspect = false;             // only list the checkpoint's tensors and how many of the model's names they cover
  std::string task = "cls";         // without a config file
  int points = 1024, classes = 40;
  std::string size = "full";
  bool input_transform = true, feature_transform = true;
  std::vector<std::string> class_names;
  std::map<std::string, std::string> rename;
  std::vector<std::string> inputs;  // cloud files, or folders of them
  int top_k = 5, batch = 8;
  std::string resample = "random";
  size_t mesh_points = 4096;
  bool label_column = false;        // segmentation: the inputs carry labels (a column) -> point accuracy over ALL input points is reported
  int label_offset = 0;             // added to the non-negative labels of the inputs (1-based labels: -1); negative = ignored
  std::string out_dir;              // segmentation: one <name>.seg (a label per input point) per cloud; <name> is the file stem, made unique
                                    // within the run by prefixing parent folder names when stems repeat (a/x.xyz, b/x.xyz -> a_x.seg, b_x.seg)
  uint64_t seed = 1;
};

struct PointsPrediction {
  std::string input;
  std::vector<std::pair<std::string, double>> top;  // cls: best classes with their softmax probabilities
  // seg: one predicted label per point of the input cloud, in the order of the input (a mesh's points are its vertices). The network sees
  // `sampled` points (the cloud resampled to the model's N, or the mesh sampled on its surface); the label of every other point is that of
  // its nearest sampled point (io::nearest_points), so len(part) always equals the number of input points.
  std::vector<int32_t> part;
  size_t sampled = 0;                               // seg: how many distinct points were fed to the network (N)
  std::vector<int> part_counts;                     // seg: points per predicted part (over `part`)
  std::string seg_file;                             // seg with an out_dir: the .seg file written for this input
  double accuracy = kNaN;                           // seg with labels
};

// ---- building blocks (shared by the two backends, used by the tests) ------------------------------------------------------------
nn::PointNetConfig points_model_config(const std::string& size, bool seg, int batch, int points, int classes, bool input_transform, bool feature_transform, double reg_weight);

struct PointsModelInfo {
  nn::PointNetConfig cfg;             // widths, transforms, task, classes, points (batch is the caller's)
  std::vector<std::string> class_names;
  std::string resample = "random";
};
void save_points_model(const std::string& dir, const nn::PointNetModel& m, const nn::PointNetWeights& w, const PointsModelInfo& info, long batches_tracked);
// Reads <dir>/pointnet.json; also understands the torch-pointcloud hub config.json ("hparams", "classes"). Throws a readable error for
// checkpoints that need more than the 3 coordinates per point.
PointsModelInfo read_points_model_info(const std::string& json_path);

// One compiled graph on one executor.
class PointsDevice {
 public:
  virtual ~PointsDevice() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;               // forward (and backward when the graph has a loss) without an update
  virtual float train_step() = 0;       // forward + backward + optimizer update, returns the loss
  virtual Tensor read(int node) = 0;    // a kept value (logits, BatchNorm statistics, ...)
  virtual void set_lr(float lr) = 0;
};
struct PointsOptim {
  std::string kind = "adamw";           // adamw | sgd
  float lr = 1e-3f, weight_decay = 1e-4f, momentum = 0.9f;
};
// train = true: the batch-statistics graph with loss + backward + optimizer; false: the frozen-statistics forward graph.
using PointsDeviceFactory = std::function<std::unique_ptr<PointsDevice>(const nn::PointNetModel& m, bool train, const PointsOptim& optim)>;
PointsDeviceFactory cpu_points_device();
// The OpenCL device of `session` (engine/points_train.cpp; the session must outlive the devices it makes). Weights are kept in fp32, so its
// logits equal the CPU executor's to float rounding at every batch size.
PointsDeviceFactory gpu_points_device(Session& session);

PointsResult run_points_training(const PointsSpec& spec, const EventSink& sink, Control& control, const PointsDeviceFactory& factory, const std::string& device_name);
std::vector<PointsPrediction> run_points_predict(const PointsPredictSpec& spec, const EventSink& sink, Control& control, const PointsDeviceFactory& factory);

PointsResult train_points_cpu(const PointsSpec& spec, const EventSink& sink, Control& control);
std::vector<PointsPrediction> predict_points_cpu(const PointsPredictSpec& spec, const EventSink& sink, Control& control);
// OpenCL (points_train.cpp)
PointsResult train_points(Session& session, const PointsSpec& spec, const EventSink& sink, Control& control);
std::vector<PointsPrediction> predict_points(Session& session, const PointsPredictSpec& spec, const EventSink& sink, Control& control);

}  // namespace aic::engine
