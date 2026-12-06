#pragma once
// CLIP on the engine: photo and text embeddings in one shared vector space (openai/clip-vit-*, laion/CLIP-*: any
// "clip" checkpoint folder with config.json, model.safetensors, vocab.json + merges.txt and optionally preprocessor_config.json).
//
//   ClipEmbedder::embed_images  photo -> io::process_image (transformers' CLIPImageProcessor, PIL backend) -> vision tower
//                               -> visual_projection (get_image_features), L2-normalised unless options say otherwise
//   ClipEmbedder::embed         text  -> io::ClipTokenizer -> text tower -> text_projection (get_text_features)
//
// The token table (49408 x 512 floats) stays on disk: only the rows a batch needs are read. The vision tower runs as one
// compiled graph of `image_batch` images (a partial batch is padded with zeros), the text tower in two sequence buckets
// (short prompts, and the full 77) built when first needed. Everything goes through a GraphRunner, so the same code runs
// on the OpenCL device and on the CPU executor.
//
// Photos: the engine's decoder (io::decode_image_file) turns a JPEG upright from its EXIF orientation, which transformers' image
// processors do NOT do (PIL.Image.open() keeps the stored, sideways pixels). For phone photos that is the point: a sideways file and
// its upright copy get the same vector, and a text query describes what a person sees. So a vector made here from a file with an EXIF
// rotation differs from a stock transformers pipeline fed PIL.Image.open(path); it equals one fed ImageOps.exif_transpose(...)
// (tests/test_vitclip_robust.cpp pins this down). Everything after decoding (embed_images, io::process_image) follows transformers
// exactly. io::DecodeImageOptions::apply_exif_orientation = false decodes the stored pixels instead, for a bit-for-bit comparison.
//
// Real pretrained weights were not available when this was written (huggingface.co is blocked from the build machine);
// the numerics are verified against random-initialised transformers models.
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "engine/graph_runner.h"
#include "engine/image_rejected.h"
#include "engine/semantic_memory.h"
#include "io/image.h"
#include "io/image_processor.h"
#include "nn/clip.h"

namespace aic::engine {

// Whatever turns photos into vectors (the CLIP vision tower in the app, a fake in tests).
class ImageEmbedder {
 public:
  virtual ~ImageEmbedder() = default;
  virtual int dim() const = 0;
  // Identifies model + settings; vectors with different tags are not comparable.
  virtual std::string tag() const = 0;
  // One vector per photo. Throws ImageRejected (image_rejected.h) when one photo cannot be processed, any other exception when the
  // call as a whole failed.
  virtual std::vector<std::vector<float>> embed_images(const std::vector<io::Image>& images) = 0;
  // exp(logit_scale) of the model: the factor between a cosine similarity and a zero-shot logit (100 for the released OpenAI and
  // LAION checkpoints, which sit at ln 100 = 4.6052; a fine-tune can have another value, and transformers does not clamp it).
  virtual float logit_scale() const { return 100.0f; }
};

struct ClipOptions {
  // Images per run of the vision tower (its graph is built for exactly this many). 0 = automatic: at least 4, and the smallest number
  // whose rows (images * tokens) are a multiple of 8, which is what keeps the weights in fp16 on the OpenCL device (see
  // nn::aligned_batch: 4 for ViT-B/32, 8 for ViT-B/16 and ViT-L/14). A number you give is used as it is.
  int image_batch = 0;
  int text_rows = 256;     // batch * sequence rows of one text run (rounded up to a multiple of 8 rows, the same fp16 reason)
  int short_seq = 16;      // the short text bucket (tokens including <|startoftext|> / <|endoftext|>)
  bool normalize = true;   // unit-length vectors; false gives get_image_features / get_text_features as they are
};

class ClipEmbedder : public ImageEmbedder, public TextEmbedder {
 public:
  ClipEmbedder(RunnerFactory factory, const std::string& model_dir, ClipOptions options = {});
  ~ClipEmbedder() override;
  ClipEmbedder(const ClipEmbedder&) = delete;
  ClipEmbedder& operator=(const ClipEmbedder&) = delete;

  int dim() const override;
  // Sizes of both towers, a fingerprint of the weights (io::SafetensorsFile::fingerprint) and a hash of the configuration and the
  // image processor settings. The folder's name or spelling is NOT part of it: a path with a trailing slash, "." or a renamed folder
  // opens the same index, and another checkpoint of the same architecture (a fine-tune saved to the same folder name) does not.
  std::string tag() const override;
  float logit_scale() const override;
  int image_batch() const;  // the images per run actually used (ClipOptions::image_batch, or what "automatic" chose)
  // Photos, preprocessed like CLIPImageProcessor (preprocessor_config.json of the folder, or the OpenAI defaults).
  std::vector<std::vector<float>> embed_images(const std::vector<io::Image>& images) override;
  // Texts (no prefix is added: `prefix` is simply put in front of each text). Throws when the folder has no tokenizer files.
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string& prefix) override;

  // The same from what the processor / tokenizer would hand over: pixel_values [3, S, S] per image, token ids per text
  // (<|startoftext|> .. <|endoftext|>, at most max_position_embeddings; positions after the pooled token are ignored).
  std::vector<std::vector<float>> embed_pixels(const std::vector<Tensor>& pixel_values);
  std::vector<std::vector<float>> embed_token_ids(const std::vector<std::vector<int>>& ids);

  const nn::ClipConfig& config() const;
  const io::ImageProcessorConfig& processor() const;
  bool processor_from_file() const;  // false: preprocessor_config.json was absent, the OpenAI defaults are used
  bool has_tokenizer() const;
  std::vector<int> tokenize(const std::string& text) const;  // <|startoftext|> ... <|endoftext|>, cut to max_position_embeddings

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace aic::engine
