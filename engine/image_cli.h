#pragma once
// Command line side of the vision models (called by one dispatch line in tools/aic_lora.cpp):
//   clip-embed-image  --model DIR (--image FILE|DIR | --list FILE) [--out FILE.json] [--normalize 1|0] [--batch N]
//   clip-embed-text   --model DIR (--text TEXT | --file FILE) [--out FILE.json] [--normalize 1|0]
//   clip-search       --model DIR [--index FILE] [--add FILE|DIR] [--add-list FILE] [--reindex 1]
//                     [--query TEXT] [--queries-file FILE] [--query-image FILE] [--k 5] [--min-score S]
//                     [--classify FILE|DIR --labels a,b,c | --labels-file FILE [--template "a photo of {}."] [--topk 3]]
//   vit-predict       --model DIR (--image FILE|DIR | --list FILE) [--topk 5] [--out FILE.json] [--batch N]
// All of them take [--device gpu|cpu] (default gpu; cpu needs no OpenCL) and [--gpu-share F] [--slice-ms MS], and print
// timings and the peak memory of the process. DIR is a Hugging Face model folder (clip: config.json, model.safetensors,
// vocab.json + merges.txt or tokenizer.json, optionally preprocessor_config.json).
#include <map>
#include <string>

namespace aic::engine {

bool is_image_command(const std::string& mode);
// kv holds the "--key value" pairs. Returns the exit code: 0 ok, 1 error (message on stderr), 2 no OpenCL device.
int run_image_command(const std::string& mode, const std::map<std::string, std::string>& kv);
const char* image_command_usage();

}  // namespace aic::engine
