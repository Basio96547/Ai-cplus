#pragma once
// Vision Transformer encoder (Hugging Face ViTModel / ViTForImageClassification, DeiT) built as an ordinary Graph for
// inference: patch embedding as a strided convolution, [CLS] token (DeiT: + distillation token), learned positions, pre-LayerNorm
// blocks with bidirectional attention, final LayerNorm, optional tanh pooler and classifier head.
// Parameter names are the Hugging Face ones without the "vit." / "deit." prefix:
//   embeddings.cls_token [1,1,H]  embeddings.position_embeddings [1,T,H]  embeddings.patch_embeddings.projection.{weight [H,C,p,p],bias}
//   encoder.layer.N.layernorm_before / layernorm_after .{weight,bias}
//   encoder.layer.N.attention.attention.{query,key,value}.{weight,bias}   encoder.layer.N.attention.output.dense
//   encoder.layer.N.intermediate.dense   encoder.layer.N.output.dense   layernorm   [pooler.dense]   classifier
// (DeiT: embeddings.distillation_token, cls_classifier + distillation_classifier averaged, as DeiTForImageClassificationWithTeacher.)
//
// The shared pre-LN transformer stack (build_preln_layers) is also what nn/clip.cpp uses for both CLIP towers.
// Checkpoints with real pretrained weights were NOT available when this was written (huggingface.co is blocked from the build
// machine): the numerics are verified against random-initialised transformers models only.
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"

namespace aic::nn {

// Activation of the MLP (config.json hidden_act). gelu = exact erf form; the "gelu_new" / "gelu_pytorch_tanh" / "gelu_fast"
// names of transformers are the tanh approximation.
enum class HiddenAct { Gelu, GeluTanh, QuickGelu, Relu, Silu, Tanh };
HiddenAct parse_hidden_act(const std::string& name);  // throws std::runtime_error naming the unsupported activation
int apply_hidden_act(Graph& g, HiddenAct a, int x);

struct VitConfig {
  int hidden = 768, layers = 12, heads = 12, inter = 3072;
  int image = 224, patch = 16, channels = 3;
  float ln_eps = 1e-12f;
  HiddenAct act = HiddenAct::Gelu;
  bool qkv_bias = true;
  int num_labels = 0;                  // 0: no classifier head
  std::vector<std::string> id2label;   // size num_labels, "LABEL_i" when config.json has none
  bool pooler = false;                 // ViTModel's dense + tanh pooler on the [CLS] row (not in ViTForImageClassification)
  int pooler_size = 0;                 // pooler.dense output width (config pooler_output_size); 0 = hidden
  int special_tokens = 1;              // 1: [CLS]; 2: [CLS] + distillation token (DeiT)
  bool teacher_heads = false;          // DeiT with two classifier heads (cls_classifier, distillation_classifier), averaged
  int batch = 1;                       // the graph is static
  int grid() const { return image / patch; }
  int tokens() const { return special_tokens + grid() * grid(); }
  int head_dim() const { return hidden / heads; }
};

struct VitModel {
  Graph g;
  int pixels = -1;      // Input [batch, channels, image, image]
  int lens = -1;        // Input [batch]: every sequence holds all `tokens` tokens (set to tokens())
  int hidden_out = -1;  // [batch*tokens, hidden]: final LayerNorm output (last_hidden_state)
  int cls = -1;         // [batch, hidden]: its [CLS] row
  int pooled = -1;      // [batch, pooler_size or hidden] tanh(dense(cls)) when cfg.pooler, else -1
  int logits = -1;      // [batch, num_labels] when cfg.num_labels > 0, else -1
  std::map<std::string, int> params;
};

VitModel build_vit(const VitConfig& cfg);

// The smallest batch >= at_least whose rows (batch * rows_per_item) are a multiple of 8. The OpenCL device keeps a frozen weight in
// fp16 (half the memory, faster products) only when every product with it has a multiple of 8 rows; otherwise the weight stays fp32.
// A ViT-B/16 has 197 tokens per photo, so a batch of 4 (788 rows) loses that while a batch of 8 (1576 rows) keeps it; ViT-B/32's 50
// tokens already work with 4 (200 rows). This is what "batch 0 = automatic" of the vision options picks.
inline int aligned_batch(int rows_per_item, int at_least) {
  int a = rows_per_item < 1 ? 1 : rows_per_item, b = 8;
  while (b) { const int t = a % b; a = b; b = t; }  // gcd(rows_per_item, 8)
  const int step = 8 / a;
  const int n = at_least < 1 ? 1 : at_least;
  return (n + step - 1) / step * step;
}

// Reads config.json of a "vit" or "deit" checkpoint. Throws a readable error for anything the encoder does not implement
// (other model types, unsupported activations, non-square images) instead of silently computing something else.
VitConfig read_vit_config(const std::string& model_dir);

// ---- shared with nn/clip.cpp -------------------------------------------------------------------------------------------
struct EncoderSpec {
  enum class Names { Vit, Clip } names = Names::Vit;
  std::string prefix;       // prepended to every parameter name ("vision_model." / "text_model." for CLIP)
  int layers = 12, hidden = 768, heads = 12, inter = 3072;
  int batch = 1, seq = 1;   // rows of x: batch * seq
  float eps = 1e-5f;
  HiddenAct act = HiddenAct::Gelu;
  bool qkv_bias = true;
  bool causal = false;      // true: causal self-attention (CLIP text), `lens` unused
  int lens = -1;            // Input [batch] for bidirectional attention
};
// x [batch*seq, hidden] -> x after `layers` pre-LN blocks: x + attn(LN1(x)); x + mlp(LN2(x)). Parameters are created
// through `params` (name -> node).
int build_preln_layers(Graph& g, std::map<std::string, int>& params, int x, const EncoderSpec& s);

}  // namespace aic::nn
