#pragma once
// Command line of the PointNet engine (engine/points_train.h); aic_lora forwards three subcommands here:
//
//   aic_lora make-synthetic-points --out DIR [--task cls|seg] [--per-class N=40] [--points N=1024] [--format xyz|npy|ply|off|mix=mix]
//                                  [--layout shapenet|column] [--noise 0.01] [--seed 1]
//       writes the built-in synthetic shapes (cls: sphere cube cylinder cone torus, DIR/<shape>/<shape>_0001.ext; seg: pedestal objects with
//       base / column / head / ring parts, DIR/points/NNNN.ext + DIR/points_label/NNNN.seg) in the file formats the loaders read
//
//   aic_lora train-points --data DIR|LIST|synthetic [--task cls|seg] [--out points_out] [--points 1024] [--batch 32] [--steps N | --epochs E]
//                         [--size full|small|tiny] [--optimizer adamw|sgd] [--lr 1e-3] [--wd 1e-4] [--momentum 0.9] [--seed 1]
//                         [--input-transform 1] [--feature-transform 1] [--reg-weight 0.001] [--freeze-bn 0] [--augment 1] [--rotate 180] [--jitter 0.01]
//                         [--jitter-clip 0.05] [--scale-min 0.8] [--scale-max 1.25] [--warmup 0.05] [--lr-final 0.05]
//                         [--resample random|fps] [--mesh-points 4096] [--test-fraction 0.2] [--max-per-class N] [--max-clouds N]
//                         [--label-column 0] [--label-offset 0] [--classes K] [--per-class 40] [--noise 0.01]   (the last two: data synthetic)
//                         [--init FILE.safetensors] [--reset-head 0] [--rename FILE.tsv] [--log N] [--eval-every N]
//                         [--backend auto|gpu|cpu] [--gpu-share F] [--slice-ms MS]
//       trains from scratch (or from --init weights in torch state_dict names), evaluates held-out accuracy (cls) or point accuracy and mean
//       IoU (seg) before and after, prints ms/step and peak memory, saves DIR/model.safetensors + DIR/pointnet.json, and ends with one
//       "result: ..." line (accuracy, ms_per_step, peak_mb) for scripts. --backend auto (default) uses OpenCL and falls back to the CPU
//       reference executor without a device; gpu fails with exit code 2 without one. Ctrl-C stops cleanly (exit code 130, nothing saved).
//       --rename FILE.tsv: lines "checkpoint tensor name<TAB>our name" (`predict-points --inspect 1` lists both sides).
//       --freeze-bn 1: BatchNorm normalises with the running statistics (from --init) instead of the batch statistics, which are not updated
//       (torch's model.eval() on the BatchNorm layers; gamma / beta and the weights still train): fine-tuning pretrained weights with a small
//       batch. Without it batch statistics need --batch >= 2 (T-Nets / classification head); a segmentation model without T-Nets
//       (--input-transform 0 --feature-transform 0) trains on single clouds either way.
//       Data layouts (also ModelNet40 and ShapeNet-part): engine/points_data.h. In short:
//         ModelNet40 (.off meshes)  DIR/<class>/train/*.off + DIR/<class>/test/*.off, or the "normal_resampled" txt layout with
//                                   <name>_shape_names.txt / _train.txt / _test.txt   -> --task cls --data DIR [--mesh-points 4096]
//         ShapeNet-part             DIR/<category>/points/*.pts + DIR/<category>/points_label/*.seg (1-based labels) -> --task seg --label-offset -1
//         any folder of clouds      DIR/<class>/*.xyz|.txt|.npy|.off|.ply (a folder per class), or a TSV "path<TAB>label"
//
//   aic_lora predict-points (--model DIR | --weights FILE [--config JSON] [--task cls|seg --classes K --size ... --points N])
//                           --input FILE|DIR[,FILE|DIR...] [--top 5] [--batch 8] [--class-names FILE] [--out DIR (seg: writes .seg files)]
//                           [--label-column 0] [--label-offset 0] [--rename FILE.tsv] [--inspect 1] [--backend auto|gpu|cpu]
//       classifies clouds (top-k with probabilities) or labels every point: --out DIR writes DIR/<name>.seg with one integer per INPUT point in
//       the order of the file (the network sees N points; every other point takes the label of its nearest sampled one; a mesh's points are
//       its vertices). <name> is the file stem, prefixed with parent folder names when two inputs have the same stem (a/x.xyz, b/x.xyz ->
//       a_x.seg, b_x.seg). With --label-column 1 the point accuracy is over all input points. --inspect 1 lists a checkpoint's tensors and how many of the
//       model's names they cover (no device needed). --config accepts a hub config.json of torch-pointcloud ("hparams", "classes").
//       Text clouds may start with a UTF-8 byte-order mark; decimal commas (0,5) and UTF-16 files are errors, not silently misread.
//       Options must be spelled exactly: an unknown option or a non-numeric value is an error, not ignored.
#include <map>
#include <string>

namespace aic::engine {

// Returns the process exit code (0 ok, 2 = no OpenCL device). Throws std::runtime_error with a readable message for bad options / data.
int points_cli(const std::string& mode, const std::map<std::string, std::string>& options);

}  // namespace aic::engine
