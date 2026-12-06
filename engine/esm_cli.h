#pragma once
// Command line of the ESM-2 / Nucleotide Transformer features, reached from tools/aic_lora.cpp by one dispatch line:
//   aic_lora esm-embed      --model DIR --input FILE --out FILE.safetensors [--tsv FILE] [--per-residue FILE] [--pool mean|cls|all] ...
//   aic_lora esm-train-head --model DIR (--data FILE.tsv | --embeddings FILE) --out HEAD.safetensors --task classify|regress ...
//   aic_lora esm-predict    --model DIR --head HEAD.safetensors --input FILE [--out FILE.tsv]
//   aic_lora esm-score      --model DIR (--sequence SEQ | --fasta FILE) (--variants A12G,K45R:L7P | --variants-file FILE | --scan) [--out FILE.tsv]
//   aic_lora esm-make-tiny  --out DIR [--hidden N --layers N --heads N --inter N --nt|--dna]   random model for smoke tests and demos (--nt: the real Nucleotide Transformer v1 layout)
//   aic_lora esm-make-data  --out FILE.tsv [--n N --len N --task classify|regress --seed N]    synthetic motif data
// `esm-help` prints the full option list. Input formats: FASTA (">name [label]" headers) or text lines "sequence",
// "name<TAB>sequence" or, with --labels / for training, "label<TAB>sequence".
#include <string>

namespace aic::engine {

bool is_esm_command(const std::string& mode);
// Runs the command; never throws (errors go to stderr, the result is the process exit code).
int run_esm_command(int argc, char** argv);

}  // namespace aic::engine
