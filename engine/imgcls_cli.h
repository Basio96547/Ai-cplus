#pragma once
// Command line of the image classifier, dispatched from tools/aic_lora.cpp:
//
//   aic_lora imgcls-train   --model DIR --data TSV|FOLDER [--out DIR] [--mode head|full] [--steps N] [--batch B] [--image PX]
//                           [--lr X] [--freeze-bn 1|0] [--bn-affine 1|0] [--aug-copies N] [--augment 1|0] [--holdout F]
//                           [--weight-decay X] [--label-smoothing X] [--head-lr X] [--head-l2 X] [--cache-mb N] [--fast-jpeg 1|0]
//                           [--threads N] [--seed N] [--log N] [--device auto|gpu|cpu] [--gpu-share F] [--slice-ms MS]
//                           [--thermal auto|off|log] [--temp-soft C] [--temp-hard C] [--cpu-soft C] [--cpu-hard C] [--min-duty F]
//                           [--power any|plugged] [--pause-above C] [--min-battery PCT]
//   aic_lora imgcls-predict --model DIR (--image FILE ... | --dir FOLDER | --list FILE) [--head FILE|DIR] [--labels FILE]
//                           [--topk K] [--batch B] [--fast-jpeg 1|0] [--json 1] [--device auto|gpu|cpu] [--gpu-share F] [--slice-ms MS]
//
// --cache-mb N: budget of the decoded-photo cache, 0 (default) = automatic (512 MB head-only, 384 MB full: the process stays well
// under 1.5 GB). --fast-jpeg 1: decode big JPEGs at 1/2..1/8 size, faster but a few 1e-2 away from timm's probabilities (default 0 = exact).
// --out must be a different folder than --model.
//
// --model is a timm hub folder (config.json + model.safetensors, e.g. timm/mobilenetv3_large_100.ra_in1k) or an --out folder of an
// earlier imgcls-train. --image may be repeated. Options take their value as "--key value" or "--key=value"; a bare boolean option
// means 1. Exit code 0 ok, 1 error, 2 no OpenCL device (so scripts/aic.sh tries the next library path), 130 cancelled.
namespace aic::engine {

int imgcls_cli(int argc, char** argv);

}  // namespace aic::engine
