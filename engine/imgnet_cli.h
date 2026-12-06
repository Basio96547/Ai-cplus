#pragma once
// Command line of the image-to-image networks, called from tools/aic_lora.cpp:
//
//   aic_lora train-sr      --net fsrcnn|fsrcnn-s|espcn --scale 2|3|4 [--data DIR] --out DIR [--steps N] [--batch B] [--patch P] [--lr X]
//   aic_lora train-denoise --net dncnn [--sigma 25 [--sigma-max 55]] [--data DIR] --out DIR ...
//   aic_lora train-seg     --net unet|unet-small [--classes K] [--base C] [--levels L] [--norm batch|group] [--upsample bilinear|transposed]
//                          [--data DIR (images/ + masks/, or masks next to the photos as name_mask.png)] [--mask-dir DIR] --out DIR ...
//   aic_lora apply-sr      --model DIR --image FILE --out FILE.png [--tile N] [--overlap N] [--reference FILE | --downscale 1]
//   aic_lora apply-denoise --model DIR --image FILE --out FILE.png [--add-noise SIGMA] [--noisy-out FILE.png]
//   aic_lora apply-seg     --model DIR --image FILE --out FILE.png [--labels-out FILE.png] [--mask FILE (reference ids)]
// Common: [--device auto|cpu|gpu] [--gpu-share F] [--seed N] [--channels 1|3] [--residual 1 (SR: add the bicubic image to the output)]
//         [--loss l2|l1|huber|ce|bce] [--wd X] [--init DIR|FILE.safetensors [--name-map none|kair|FILE.json]] [--val-dir DIR]
//         [--eval-patches N] [--eval-every N] [--log N] [--synthetic-images N] [--synthetic-size N] [--max-side N]
//   Architecture flags (also needed to load a foreign checkpoint with --weights FILE.safetensors --net NAME [--name-map ...]):
//         --d --s --m (FSRCNN)  --f1 --f2 --act tanh|relu (ESPCN)  --depth --features (DnCNN)  --base --levels --classes (U-Net)
//         --head-bias 0|1 --body-bias 0|1 --tail-bias 0|1 (DnCNN conv biases; default 1 / 0 / 1: a checkpoint whose convs in front of
//         the BatchNorm have biases, like some ports of KAIR's DnCNN, needs --body-bias 1; a checkpoint tensor the network did not take
//         is reported as a warning on stderr)
//   --classes 1 (with --loss bce) is the binary U-Net: one logit, mask ids 0 / 1, label 1 where the logit is > 0.
// Without --data the built-in synthetic generator is used, so every command runs without any dataset.
#include <string>

namespace aic::engine {

bool is_imgnet_command(const std::string& command);  // train-sr | train-denoise | train-seg | apply-sr | apply-denoise | apply-seg
// Runs the command; prints to stdout, errors as "error: ..." on stderr. Returns the process exit code (0 ok, 1 error, 2 no OpenCL
// device with --device gpu, 130 cancelled).
int imgnet_cli(int argc, char** argv);

}  // namespace aic::engine
