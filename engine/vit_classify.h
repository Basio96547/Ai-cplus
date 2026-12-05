#pragma once
// Image classification / image features with a Hugging Face ViT or DeiT checkpoint folder (config.json, model.safetensors,
// optionally preprocessor_config.json): ViTForImageClassification (google/vit-base-patch16-224, ...), DeiT (with or without the
// teacher head), and ViTModel / DeiTModel without a head (features only).
// Photos go through io::process_image (the checkpoint's image processor, PIL backend), then the encoder of nn/vit.cpp.
// Real pretrained weights were not available when this was written; the numerics are verified against random-initialised
// transformers models.
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "engine/graph_runner.h"
#include "io/image.h"
#include "io/image_processor.h"
#include "nn/vit.h"

namespace aic::engine {

struct VitOptions {
  int batch = 4;  // images per run (the graph is built for exactly this many; a partial batch is padded with zeros)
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
  std::string tag() const;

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
