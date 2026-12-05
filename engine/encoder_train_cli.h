#pragma once
// Command line of encoder fine-tuning, called from tools/aic_lora.cpp with one dispatch line. Kept apart because its flags include
// switches without a value (--cpu, --one-sided), which the older commands' parser does not allow.
//
//   aic_lora train-encoder   --model DIR --task cls|ner|embed --data FILE [--out DIR] [--init DIR] [--subset all|last|head|norm]
//                            [--last-layers N] [--lora-rank R] [--lora-alpha A] [--pool mean|cls] [--steps N] [--batch B] [--seq S]
//                            [--accum N] [--lr X] [--wd X] [--clip G] [--label-smoothing X] [--temperature T] [--one-sided]
//                            [--seed N] [--log N] [--eval-max N] [--cpu] [--thermal auto|off|log] [--power plugged]
//                            [--pause-above C] [--min-battery P] [--gpu-share F] [--slice-ms MS] [--summary FILE.json]
//   aic_lora predict-encoder --model DIR --result DIR (--text TEXT | --file FILE) [--batch N] [--top K] [--cpu] [--out FILE.json]
//
// --data: cls  label<TAB>text; ner  CoNLL token<TAB>tag, blank line between sentences; embed  anchor<TAB>positive[<TAB>hard negative].
#include <string>

namespace aic::engine {

bool is_encoder_command(const std::string& command);  // "train-encoder" | "predict-encoder"
// argv[1] is the command. Returns the process exit code (0 ok, 1 error, 2 no OpenCL device, 130 cancelled); errors are printed to stderr.
int run_encoder_command(int argc, char** argv);
const char* encoder_usage();

}  // namespace aic::engine
