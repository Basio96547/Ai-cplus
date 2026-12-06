#pragma once
// Command line side of the vision models (called by one dispatch line in tools/aic_lora.cpp):
//   clip-embed-image  --model DIR (--image FILE|DIR | --list FILE) [--out FILE.json] [--normalize 1|0] [--batch N]
//   clip-embed-text   --model DIR (--text TEXT | --file FILE) [--out FILE.json] [--normalize 1|0]
//   clip-search       --model DIR [--index FILE] [--add FILE|DIR] [--add-list FILE] [--reindex 1]
//                     [--query TEXT] [--queries-file FILE] [--query-image FILE] [--k 5] [--min-score S]
//                     [--classify FILE|DIR | --classify-index 1  --labels a,b,c | --labels-file FILE [--template "a photo of {}."] [--topk 3]
//                      [--classify-lines 20]]
//                     --classify-index 1 classifies the photos already in --index from the vectors it stores: nothing is decoded or embedded
//                     again (with a big folder, a line is printed for the first --classify-lines photos and the best label of every photo is counted)
//   vit-predict       --model DIR (--image FILE|DIR | --list FILE) [--topk 5] [--out FILE.json] [--batch N]
// All of them take [--device gpu|cpu] (default gpu; cpu needs no OpenCL) and [--gpu-share F] [--slice-ms MS], and print
// timings and the peak memory of the process. --batch N is the photos per model run (default 0 = automatic: at least 4, and a number
// whose rows are a multiple of 8, which keeps the weights in fp16 on the device: 4 for ViT-B/32, 8 for ViT-B/16 and ViT-L/14; for one or
// two photos of a ViT-B/16, --batch 1 or 2 pads fewer empty images, at the price of fp32 weights on the device).
// A photo that cannot be decoded, or that the image processor refuses, is reported on stderr and skipped; the rest goes on. A JPEG is
// turned upright from its EXIF orientation before it is embedded (transformers' processors keep the stored pixels: see image_embed.h).
// clip-search --index FILE keeps every embedded batch (the file is rewritten every ~20 s and at the end), so a run that is stopped
// or fails halfway loses almost nothing: run it again and only the photos not yet in the index are embedded. DIR is a Hugging Face model folder (clip: config.json, model.safetensors,
// vocab.json + merges.txt or tokenizer.json, optionally preprocessor_config.json).
#include <map>
#include <string>

namespace aic::engine {

bool is_image_command(const std::string& mode);
// kv holds the "--key value" pairs. Returns the exit code: 0 ok, 1 error (message on stderr), 2 no OpenCL device.
int run_image_command(const std::string& mode, const std::map<std::string, std::string>& kv);
const char* image_command_usage();

}  // namespace aic::engine
