#pragma once
// Command line of the OCR trainer, called from tools/aic_lora.cpp with the parsed --key value pairs.
//
//   aic_lora train-ocr   [--device gpu|cpu] [--preset small|standard] [--steps N] [--batch B] [--lr X] [--seed N] [--out DIR]
//                        synthetic lines (default):  [--alphabet STR] [--min-len N] [--max-len N] [--eval-lines N] [--noise X] [--jitter X]
//                        a folder of images + labels.tsv:  --data DIR [--charset FILE] [--holdout F]
//                        model size:  [--img-h N] [--img-w N] [--hidden N] [--fused-rnn 0|1]
//                        optimiser:   [--clip G] [--weight-decay X] [--warmup N]   decoding report: [--beam W]   [--log N]
//   aic_lora predict-ocr --model DIR (--image FILE | --list FILE | --synth TEXT) [--beam W] [--device gpu|cpu]
//                        --list: one image path per line; --synth renders TEXT with the built-in font (a self-test of a trained model)
//
// Both print a final machine-readable line:  RESULT key=value ...   Exit codes: 0 ok, 1 error, 2 no OpenCL device, 130 cancelled.
#include <map>
#include <string>

namespace aic::engine {

int ocr_cli(const std::string& mode, const std::map<std::string, std::string>& args);

}  // namespace aic::engine
