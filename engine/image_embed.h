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
// Real pretrained weights were not available when this was written (huggingface.co is blocked from the build machine);
// the numerics are verified against random-initialised transformers models.
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "engine/graph_runner.h"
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
  virtual std::vector<std::vector<float>> embed_images(const std::vector<io::Image>& images) = 0;
  // exp(logit_scale) of the model: the factor between a cosine similarity and a zero-shot logit (100 for every released CLIP).
  virtual float logit_scale() const { return 100.0f; }
};

struct ClipOptions {
  int image_batch = 4;     // images per run of the vision tower (its graph is built for exactly this many)
  int text_rows = 256;     // batch * sequence rows of one text run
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
  std::string tag() const override;
  float logit_scale() const override;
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
