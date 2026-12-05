#pragma once
// CLIP (Hugging Face CLIPModel) as ordinary Graphs for inference: a vision tower and a text tower that share the pre-LN
// transformer stack of nn/vit.cpp.
//   vision: conv patch embedding (no bias) + class_embedding + learned positions -> pre_layrnorm -> blocks (bidirectional
//           attention) -> post_layernorm on the [CLS] row -> visual_projection (no bias)
//   text:   token + position embeddings (summed on the host: the 49408 x H token table stays on disk) -> blocks with CAUSAL
//           attention -> final_layer_norm -> the row of the end-of-text token -> text_projection (no bias)
// Parameter names are the checkpoint's: text_model.*, vision_model.*, visual_projection.weight, text_projection.weight,
// logit_scale. Real pretrained weights were not available when this was written (huggingface.co is blocked from the
// build machine); the numerics are verified against random-initialised transformers models.
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "nn/vit.h"

namespace aic::nn {

struct ClipTextConfig {
  int vocab = 49408, hidden = 512, layers = 12, heads = 8, inter = 2048, max_pos = 77;
  float ln_eps = 1e-5f;
  HiddenAct act = HiddenAct::QuickGelu;
  // transformers pools at argmax(input_ids) when this is 2 (the id of old configs, from before the tokenizer had its own
  // end-of-text id: 49407 is the largest id, so argmax finds it) and at the first position holding this id otherwise.
  int eos_token_id = 49407;
};

struct ClipVisionConfig {
  int hidden = 768, layers = 12, heads = 12, inter = 3072;
  int image = 224, patch = 32, channels = 3;
  float ln_eps = 1e-5f;
  HiddenAct act = HiddenAct::QuickGelu;
  int grid() const { return image / patch; }
  int tokens() const { return grid() * grid() + 1; }
};

struct ClipConfig {
  ClipTextConfig text;
  ClipVisionConfig vision;
  int projection_dim = 512;
  float logit_scale_init = 2.6592f;  // only the checkpoint's logit_scale tensor matters at inference
};

// Reads config.json of a "clip" checkpoint (nested text_config / vision_config; the legacy text_config_dict /
// vision_config_dict override them like transformers does). Missing keys take the transformers defaults. Throws a readable
// std::runtime_error for other model types, unsupported activations and sizes that cannot work.
ClipConfig read_clip_config(const std::string& model_dir);
ClipConfig parse_clip_config(const std::string& config_json);

struct ClipVisionModel {
  Graph g;
  int pixels = -1;       // Input [batch, channels, image, image]
  int lens = -1;         // Input [batch]: every sequence holds all tokens
  int hidden_out = -1;   // [batch*tokens, hidden] after the last block (before post_layernorm)
  int pooled = -1;       // [batch, hidden] post_layernorm(CLS row)
  int embeds = -1;       // [batch, projection_dim] visual_projection(pooled) = get_image_features
  std::map<std::string, int> params;
};
ClipVisionModel build_clip_vision(const ClipConfig& cfg, int batch);

struct ClipTextModel {
  Graph g;
  int emb = -1;          // Input [batch*seq, hidden]: token + position embeddings (summed on the host)
  int pick = -1;         // Input [batch, batch*seq]: one-hot row selector of each text's end-of-text position
  int hidden_out = -1;   // [batch*seq, hidden] after final_layer_norm
  int pooled = -1;       // [batch, hidden] the selected rows
  int embeds = -1;       // [batch, projection_dim] text_projection(pooled) = get_text_features
  std::map<std::string, int> params;
};
// Texts are padded to `seq` (<= max_pos). Causal attention makes the padding after the end-of-text token irrelevant.
ClipTextModel build_clip_text(const ClipConfig& cfg, int batch, int seq);

// The position transformers pools at for these token ids (see ClipTextConfig::eos_token_id). Never throws; 0 for an empty list.
int clip_eos_index(const std::vector<int>& ids, int eos_token_id);

}  // namespace aic::nn
