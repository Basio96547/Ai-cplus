#pragma once
// Image classification / image features with a Hugging Face ViT or DeiT checkpoint folder (config.json, model.safetensors,
// optionally preprocessor_config.json): ViTForImageClassification (google/vit-base-patch16-224, ...), DeiT (with or without the
// teacher head), and ViTModel / DeiTModel without a head (features only).
// Photos go through io::process_image (the checkpoint's image processor, PIL backend), then the encoder of nn/vit.cpp. A JPEG file
// is decoded upright from its EXIF orientation (io::decode_image_file), which transformers' processors do not do: for a file with an
// EXIF rotation the result equals a stock pipeline fed ImageOps.exif_transpose(image), not PIL.Image.open(path) (see image_embed.h).
// Real pretrained weights were not available when this was written; the numerics are verified against random-initialised
// transformers models.
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "engine/graph_runner.h"
#include "engine/image_rejected.h"
#include "io/image.h"
#include "io/image_processor.h"
#include "nn/vit.h"

namespace aic::engine {

struct VitOptions {
  // Images per run (the graph is built for exactly this many; a partial batch is padded with zeros). 0 = automatic: at least 4, and the
  // smallest number whose rows (images * tokens) are a multiple of 8, which keeps the weights in fp16 on the OpenCL device (nn::aligned_batch:
  // 8 for ViT-B/16 with its 197 tokens, 4 for a model with 50). A number you give is used as it is.
  int batch = 0;
};

struct VitPrediction {
  int id = 0;
  std::string label;  // config.json id2label, "LABEL_<id>" without one
  float prob = 0;     // softmax over all labels
  float logit = 0;
};

class VitClassifier {
 public:
  VitClassifier(RunnerFactory factory, const std::string& model_dir, VitOptions options = {});
  ~VitClassifier();
  VitClassifier(const VitClassifier&) = delete;
  VitClassifier& operator=(const VitClassifier&) = delete;

  const nn::VitConfig& config() const;
  const io::ImageProcessorConfig& processor() const;
  bool processor_from_file() const;  // false: preprocessor_config.json was absent, the ViT defaults are used
  bool has_classifier() const;
  // Sizes, a fingerprint of the weights and a hash of the configuration and image processor settings; not the folder's name or
  // spelling (see ClipEmbedder::tag).
  std::string tag() const;
  int batch() const;  // the images per run actually used (VitOptions::batch, or what "automatic" chose)

  // The calls below throw ImageRejected (image_rejected.h) when one photo cannot be processed, any other exception when the call as a
  // whole failed.
  // Logits per image (num_labels floats); throws when the checkpoint has no classifier head.
  std::vector<std::vector<float>> logits(const std::vector<io::Image>& images);
  // The top-k labels per image, best first.
  std::vector<std::vector<VitPrediction>> predict(const std::vector<io::Image>& images, size_t topk);
  // The image vector: pooler_output when the checkpoint has a pooler, else the [CLS] row after the final LayerNorm.
  std::vector<std::vector<float>> features(const std::vector<io::Image>& images);

  // The same from preprocessed pixel_values [channels, image, image].
  std::vector<std::vector<float>> logits_pixels(const std::vector<Tensor>& pixel_values);
  std::vector<std::vector<float>> features_pixels(const std::vector<Tensor>& pixel_values);

  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

std::vector<VitPrediction> top_predictions(const std::vector<float>& logits, const std::vector<std::string>& labels, size_t topk);

}  // namespace aic::engine
