// CPU tests for nn/clip + engine/image_embed: get_image_features / get_text_features / logits_per_image of random-initialised
// transformers CLIPModels (every parameter randomised, both end-of-text rules, quick_gelu and exact gelu towers;
// scripts/make_clip_fixture.py), the whole path photo -> image processor -> vision tower and text -> tokenizer -> text tower,
// the real openai/clip-vit-base-patch32 config.json, config / loader errors and corrupted files (nothing may crash).
#include <random>

#include "engine/image_embed.h"
#include "io/image_decode.h"
#include "nn/clip.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;
using engine::ClipEmbedder;
using engine::ClipOptions;

namespace {

void write_text(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

// A model folder: the weights + configs of a clip_tiny case and the tokenizer files of tests/data/clip_tokenizer.
fs::path model_dir(const fs::path& data, const std::string& name, const std::string& tmp_name, bool with_tokenizer = true) {
  const fs::path dst = fs::path(temp_dir(tmp_name));
  fs::copy(data / "clip_tiny" / name, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  if (with_tokenizer)
    for (const char* f : {"vocab.json", "merges.txt", "tokenizer.json"}) fs::copy_file(data / "clip_tokenizer" / f, dst / f, fs::copy_options::overwrite_existing);
  return dst;
}

std::string replace_in(std::string s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  if (at == std::string::npos) throw std::runtime_error("test bug: " + from + " not found");
  return s.replace(at, from.size(), to);
}

std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}

double worst_rows(const std::vector<std::vector<float>>& got, const Tensor& want) {
  const size_t W = want.numel() / got.size();
  double e = 0;
  for (size_t i = 0; i < got.size(); ++i) e = std::max(e, max_abs_diff(got[i].data(), want.data() + i * W, W));
  return e;
}

std::vector<std::vector<float>> l2(std::vector<std::vector<float>> v) {
  for (auto& r : v) {
    double s = 0;
    for (float x : r) s += static_cast<double>(x) * x;
    for (float& x : r) x = static_cast<float>(x / std::sqrt(s));
  }
  return v;
}

}  // namespace

int main() {
  const fs::path data = data_dir();
  double worst_img = 0, worst_txt = 0, worst_raw = 0, worst_logit = 0, worst_e2e = 0, biggest = 0;

  for (const std::string name : {"clip_quick", "clip_gelu"}) {
    std::cout << "[" << name << "]\n";
    const fs::path src = data / "clip_tiny" / name;
    const io::Json meta = io::parse_json(io::read_file((src / "case.json").string()));
    const Golden gold = load_golden(src, *meta.get("tensors"));
    const fs::path dir = model_dir(data, name, "clip_" + name);
    char msg[300];

    ClipOptions raw_opt;
    raw_opt.normalize = false;  // get_image_features / get_text_features as they are
    raw_opt.short_seq = 8;      // two text buckets: <= 8 tokens and the full 16
    raw_opt.text_rows = 24;     // several runs per bucket
    raw_opt.image_batch = 2;    // 3 images: a full batch and a padded one
    ClipEmbedder raw(engine::cpu_runner_factory(), dir.string(), raw_opt);
    const nn::ClipConfig& cfg = raw.config();
    check(raw.dim() == 24 && raw.has_tokenizer() && raw.processor_from_file() && cfg.text.eos_token_id == (meta.get("eos_rule")->s == "argmax" ? 2 : static_cast<int>(meta.num("eos", 0))),
          "config.json: projection 24, tokenizer found, preprocessor_config.json used, eos_token_id " + std::to_string(cfg.text.eos_token_id));

    // vision tower
    {
      const Tensor px = gold.tensor("pixel_values"), want = gold.tensor("image_features");
      std::vector<Tensor> list;
      for (int b = 0; b < 3; ++b) {
        Tensor one({3, 32, 32});
        std::memcpy(one.data(), px.data() + static_cast<size_t>(b) * one.numel(), one.numel() * sizeof(float));
        list.push_back(one);
      }
      const auto got = raw.embed_pixels(list);
      const double e = worst_rows(got, want);
      worst_img = std::max(worst_img, e);
      biggest = std::max(biggest, max_abs(want));
      std::snprintf(msg, sizeof msg, "get_image_features [3 x 24] (image batch 2: a full and a padded run): max error %.3g (values up to %.2f)", e, max_abs(want));
      check(got.size() == 3 && e < 5e-4, msg);
    }
    // text tower, both rules; the texts of the fixture one by one inside buckets of 8 and 16 tokens
    const std::vector<std::vector<int>> text_ids = [&] { std::vector<std::vector<int>> v; for (const io::Json& t : meta.get("text_ids")->a) v.push_back(ints(t)); return v; }();
    {
      const Tensor want = gold.tensor("text_features");
      const auto got = raw.embed_token_ids(text_ids);
      const double e = worst_rows(got, want);
      worst_txt = std::max(worst_txt, e);
      std::snprintf(msg, sizeof msg, "get_text_features for %zu texts of 3..16 tokens (two buckets, several runs): max error %.3g (values up to %.2f)", text_ids.size(), e, max_abs(want));
      check(got.size() == text_ids.size() && e < 5e-4, msg);
      // tokenizer: the fixture's ids are what CLIPTokenizer made; ours must be the same
      bool same = true;
      std::vector<std::string> texts;
      for (const io::Json& t : meta.get("texts")->a) texts.push_back(t.s);
      for (size_t i = 0; i < texts.size(); ++i) same = same && raw.tokenize(texts[i]) == text_ids[i];
      check(same, "tokenizer: ids of all fixture texts equal transformers' (model max length 16)");
      const auto via_text = raw.embed(texts, "");
      check(worst_rows(via_text, want) < 5e-4, "embed(texts): tokenizer + text tower give the same features");
    }
    {
      std::vector<std::vector<int>> raw_ids;
      for (const io::Json& t : meta.get("raw_ids")->a) raw_ids.push_back(ints(t));
      const Tensor want = gold.tensor("raw_features");
      const auto got = raw.embed_token_ids(raw_ids);
      const double e = worst_rows(got, want);
      worst_raw = std::max(worst_raw, e);
      std::snprintf(msg, sizeof msg, "ids that separate the rules (eos %s): max error %.3g", meta.get("eos_rule")->s == "argmax" ? "argmax" : "first match", e);
      check(got.size() == raw_ids.size() && e < 5e-4, msg);
    }
    // normalised embeddings and the logits of forward()
    {
      ClipOptions o;
      o.image_batch = 3;
      ClipEmbedder norm(engine::cpu_runner_factory(), dir.string(), o);
      const Tensor px = gold.tensor("pixel_values");
      std::vector<Tensor> list;
      for (int b = 0; b < 3; ++b) {
        Tensor one({3, 32, 32});
        std::memcpy(one.data(), px.data() + static_cast<size_t>(b) * one.numel(), one.numel() * sizeof(float));
        list.push_back(one);
      }
      const auto img = norm.embed_pixels(list);
      std::vector<std::string> texts;
      for (const io::Json& t : meta.get("texts")->a) texts.push_back(t.s);
      const auto txt = norm.embed(texts, "");
      bool unit = true;
      for (const auto& v : img) { double s = 0; for (float x : v) s += static_cast<double>(x) * x; unit = unit && std::abs(s - 1) < 1e-5; }
      for (const auto& v : txt) { double s = 0; for (float x : v) s += static_cast<double>(x) * x; unit = unit && std::abs(s - 1) < 1e-5; }
      check(unit, "normalised embeddings have unit length");
      const Tensor want = gold.tensor("logits_per_image");  // [3, n_texts]
      double e = 0;
      for (size_t i = 0; i < img.size(); ++i)
        for (size_t j = 0; j < txt.size(); ++j) e = std::max(e, std::abs(static_cast<double>(norm.logit_scale()) * cosine(img[i], txt[j]) - want[i * txt.size() + j]));
      worst_logit = std::max(worst_logit, e);
      const double scale_err = std::abs(static_cast<double>(norm.logit_scale()) - gold.tensor("logit_scale_exp")[0]);
      std::snprintf(msg, sizeof msg, "logits_per_image = exp(logit_scale) * cosine: max error %.3g; logit_scale %.4f (transformers %.4f)", e, static_cast<double>(norm.logit_scale()), static_cast<double>(gold.tensor("logit_scale_exp")[0]));
      check(want.shape() == std::vector<int64_t>({3, static_cast<int64_t>(txt.size())}) && e < 5e-3 && scale_err < 1e-4, msg);
      const Tensor per_text = gold.tensor("logits_per_text");
      double e2 = 0;
      for (size_t j = 0; j < txt.size(); ++j)
        for (size_t i = 0; i < img.size(); ++i) e2 = std::max(e2, std::abs(static_cast<double>(norm.logit_scale()) * cosine(txt[j], img[i]) - per_text[j * img.size() + i]));
      check(e2 < 5e-3, "logits_per_text is the transpose");
    }
    // photos through the image processor
    for (const io::Json& p : meta.get("e2e")->a) {
      const std::string path = p.s, key = fs::path(path).filename().string();
      const io::Image img = io::decode_image_file((data / path.substr(path.find("tests/data/") == 0 ? 11 : 0)).string());
      const Tensor want = gold.tensor("e2e_features_" + key);
      const auto got = raw.embed_images({img});
      const double e = worst_rows(got, want);
      worst_e2e = std::max(worst_e2e, e);
      std::snprintf(msg, sizeof msg, "photo %s -> CLIPImageProcessor -> get_image_features: max error %.3g", key.c_str(), e);
      check(got.size() == 1 && e < 5e-4, msg);
    }
  }
  std::printf("\nsummary: image %.3g, text %.3g, rule-separating ids %.3g, logits %.3g, photos %.3g (largest feature value %.2f)\n", worst_img, worst_txt, worst_raw, worst_logit, worst_e2e, biggest);

  std::cout << "[eos rule]\n";
  {
    check(nn::clip_eos_index({5, 9, 7, 9, 3}, 2) == 1, "eos_token_id 2: argmax of the ids (first maximum)");
    check(nn::clip_eos_index({5, 9, 7, 9, 3}, 7) == 2 && nn::clip_eos_index({5, 7, 7}, 7) == 1, "other eos_token_id: first position equal to it");
    check(nn::clip_eos_index({5, 9, 3}, 100) == 0 && nn::clip_eos_index({}, 2) == 0 && nn::clip_eos_index({}, 9) == 0, "no eos in the ids (or no ids): position 0, as argmax of an all-false mask");
  }

  std::cout << "[openai/clip-vit-base-patch32 config.json]\n";
  {
    const nn::ClipConfig c = nn::read_clip_config((data / "clip_hub").string());
    check(c.text.vocab == 49408 && c.text.hidden == 512 && c.text.layers == 12 && c.text.heads == 8 && c.text.inter == 2048 && c.text.max_pos == 77 &&
              c.text.act == nn::HiddenAct::QuickGelu && c.text.eos_token_id == 2 && std::abs(c.text.ln_eps - 1e-5f) < 1e-12f,
          "text tower: 49408 x 512, 12 layers, 8 heads, 2048, 77 positions, quick_gelu, eos_token_id 2 (the legacy rule)");
    check(c.vision.hidden == 768 && c.vision.layers == 12 && c.vision.heads == 12 && c.vision.inter == 3072 && c.vision.image == 224 && c.vision.patch == 32 && c.vision.tokens() == 50 &&
              c.vision.act == nn::HiddenAct::QuickGelu && c.projection_dim == 512,
          "vision tower: 768, 12 layers, 12 heads, 3072, 224 / 32 = 49 patches + CLS, projection 512");
    // laion/CLIP-ViT-B-32-laion2B-s34B-b79K (ships model.safetensors; the file the phone script uses when the OpenAI repo has none):
    // plain "gelu" in both towers, spelled out in text_config / vision_config and again in the legacy *_config_dict
    const nn::ClipConfig l = nn::read_clip_config((data / "clip_hub" / "laion_b32").string());
    check(l.text.act == nn::HiddenAct::Gelu && l.vision.act == nn::HiddenAct::Gelu && l.text.eos_token_id == 2 && l.text.vocab == 49408 && l.text.max_pos == 77 && l.vision.tokens() == 50 && l.projection_dim == 512,
          "laion/CLIP-ViT-B-32-laion2B-s34B-b79K config.json: exact gelu in both towers, same ViT-B/32 sizes");
    bool found = false;
    const io::ImageProcessorConfig lp = io::read_image_processor_config((data / "clip_hub" / "laion_b32").string(), io::ProcessorFamily::Clip, 224, &found);
    const io::ImageProcessorConfig op = io::default_image_processor(io::ProcessorFamily::Clip, 224);
    check(found && lp.resize_shortest == 224 && lp.crop_height == 224 && lp.mean == op.mean && lp.std == op.std && lp.resample == op.resample, "its preprocessor_config.json equals the OpenAI defaults used when the file is absent");
    nn::ClipConfig d = nn::parse_clip_config("{\"model_type\": \"clip\"}");
    check(d.text.hidden == 512 && d.vision.patch == 32 && d.text.eos_token_id == 49407 && d.vision.act == nn::HiddenAct::QuickGelu, "an empty clip config takes the transformers 5 defaults (eos 49407)");
    d = nn::parse_clip_config("{\"model_type\":\"clip\",\"text_config\":{\"hidden_size\":64,\"num_attention_heads\":4},\"text_config_dict\":{\"hidden_size\":128},\"vision_config\":null}");
    check(d.text.hidden == 128 && d.text.heads == 4, "text_config_dict overrides text_config key by key");
    const char* bad[] = {"[]", "{}", "{\"model_type\":\"vit\"}", "{\"model_type\":\"clip_text_model\"}", "{\"model_type\":\"clip\",\"text_config\":3}",
                         "{\"model_type\":\"clip\",\"text_config\":{\"hidden_size\":0}}", "{\"model_type\":\"clip\",\"text_config\":{\"hidden_size\":30,\"num_attention_heads\":8}}",
                         "{\"model_type\":\"clip\",\"vision_config\":{\"image_size\":100,\"patch_size\":32}}", "{\"model_type\":\"clip\",\"vision_config\":{\"patch_size\":1000}}",
                         "{\"model_type\":\"clip\",\"vision_config\":{\"hidden_act\":\"nope\"}}", "{\"model_type\":\"clip\",\"text_config\":{\"layer_norm_eps\":-1}}",
                         "{\"model_type\":\"clip\",\"projection_dim\":0}", "{\"model_type\":\"clip\",\"text_config\":{\"num_hidden_layers\":1e9}}",
                         "{\"model_type\":\"clip\",\"text_config\":{\"max_position_embeddings\":1}}", "{\"model_type\":\"clip\",\"text_config\":{\"vocab_size\":\"many\"}}", "{\"model_type\":", ""};
    int thrown = 0;
    for (const char* b : bad) thrown += throws([&] { nn::parse_clip_config(b); });
    check(thrown == static_cast<int>(sizeof bad / sizeof bad[0]), "bad configs throw (" + std::to_string(thrown) + " of " + std::to_string(sizeof bad / sizeof bad[0]) + ")");
  }

  std::cout << "[errors]\n";
  {
    const fs::path dir = model_dir(data, "clip_quick", "clip_err");
    ClipEmbedder e(engine::cpu_runner_factory(), dir.string());
    check(throws([&] { e.embed_token_ids({{}}); }) && throws([&] { e.embed_token_ids({std::vector<int>(17, 5)}); }) && throws([&] { e.embed_token_ids({{1, -3}}); }) &&
              throws([&] { e.embed_token_ids({{1, 5000}}); }),
          "token ids: empty, longer than 16, negative, outside the vocabulary all throw");
    check(e.embed_token_ids({}).empty() && e.embed({}, "").empty() && e.embed_images({}).empty(), "no input: nothing happens");
    check(throws([&] { e.embed_pixels({Tensor({3, 16, 16})}); }) && throws([&] { e.embed_pixels({Tensor({1, 32, 32})}); }), "pixel_values of the wrong shape throw");
    // an empty text is two tokens (<|startoftext|><|endoftext|>) and works
    const auto empty = e.embed({""}, "");
    check(empty.size() == 1 && empty[0].size() == 24, "an empty string embeds as [<|startoftext|>, <|endoftext|>]");
    // images only: no tokenizer files
    const fs::path nt = model_dir(data, "clip_quick", "clip_notok", false);
    ClipEmbedder img_only(engine::cpu_runner_factory(), nt.string());
    check(!img_only.has_tokenizer() && throws([&] { img_only.embed({"a cat"}, ""); }) && img_only.embed_pixels({Tensor({3, 32, 32}, 0.1f)}).size() == 1, "a folder without tokenizer files still embeds images; text throws");
    // weights
    {
      const fs::path d = model_dir(data, "clip_quick", "clip_nost");
      fs::remove(d / "model.safetensors");
      auto m = [&] { try { ClipEmbedder x(engine::cpu_runner_factory(), d.string()); } catch (const std::exception& ex) { return std::string(ex.what()); } return std::string(); };
      check(m().find("model.safetensors not found") != std::string::npos, "no weights: readable error");
      write_text(d / "pytorch_model.bin", "x");
      const std::string msg = m();
      check(msg.find("pytorch_model.bin") != std::string::npos && msg.find("safe_serialization=True") != std::string::npos, "only pytorch_model.bin (as openai/clip-vit-base-patch32 ships): the error says how to convert");
    }
    {
      const fs::path d = model_dir(data, "clip_quick", "clip_shape");
      write_text(d / "config.json", replace_in(io::read_file((d / "config.json").string()), "\"projection_dim\": 24", "\"projection_dim\": 25"));
      check(throws([&] { ClipEmbedder x(engine::cpu_runner_factory(), d.string()); }), "config.json that disagrees with the weights throws");
      const fs::path d2 = model_dir(data, "clip_quick", "clip_vocab");
      write_text(d2 / "config.json", replace_in(io::read_file((d2 / "config.json").string()), "\"vocab_size\": 1089", "\"vocab_size\": 1000"));
      check(throws([&] { ClipEmbedder x(engine::cpu_runner_factory(), d2.string()); }), "a vocab_size that disagrees with the token table throws");
    }
    {
      const fs::path d = model_dir(data, "clip_quick", "clip_proc");
      write_text(d / "preprocessor_config.json", "{\"size\": {\"shortest_edge\": 40}, \"crop_size\": {\"height\": 40, \"width\": 40}}");
      ClipEmbedder x(engine::cpu_runner_factory(), d.string());
      io::Image im;
      im.width = im.height = 50; im.channels = 3; im.pixels.assign(50 * 50 * 3, 100);
      check(throws([&] { x.embed_images({im}); }), "a preprocessor_config.json that produces 40 x 40 for a 32 x 32 model: readable error");
      fs::remove(d / "preprocessor_config.json");
      ClipEmbedder y(engine::cpu_runner_factory(), d.string());
      check(!y.processor_from_file() && y.processor().resize_shortest == 32 && y.embed_images({im}).size() == 1, "without preprocessor_config.json the OpenAI defaults for the model's image size apply");
    }
  }

  std::cout << "[corrupted files]\n";
  {
    std::mt19937 rng(13);
    const fs::path src = data / "clip_tiny" / "clip_quick";
    const std::string cfg_text = io::read_file((src / "config.json").string());
    int ok = 0, rej = 0;
    for (int i = 0; i < 1500; ++i) {
      std::string s = cfg_text;
      for (int k = 0, n = 1 + static_cast<int>(rng() % 3); k < n; ++k) {
        const size_t at = rng() % s.size();
        switch (rng() % 4) {
          case 0: s[at] = static_cast<char>(rng() % 256); break;
          case 1: s.erase(at, 1 + rng() % 6); break;
          case 2: s.insert(at, std::string(1 + rng() % 5, "0123456789-e.\"[]{}tnf:,"[rng() % 23])); break;
          default: s.resize(at); break;
        }
        if (s.empty()) s = "x";
      }
      try {
        const nn::ClipConfig c = nn::parse_clip_config(s);
        if (c.text.hidden % c.text.heads || c.vision.hidden % c.vision.heads || c.vision.image % c.vision.patch || c.projection_dim < 1) { check(false, "an accepted config is inconsistent"); break; }
        ++ok;
      } catch (const std::exception&) { ++rej; }
    }
    check(ok + rej == 1500, "1500 corrupted config.json: " + std::to_string(ok) + " accepted (and consistent), " + std::to_string(rej) + " rejected, no crash");

    const fs::path d = model_dir(data, "clip_quick", "clip_fuzz");
    std::ifstream f(src / "model.safetensors", std::ios::binary);
    const std::string st_bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int built = 0, refused = 0;
    for (int i = 0; i < 200; ++i) {
      std::string s = st_bytes;
      const size_t head = std::min<size_t>(s.size(), 8 + 8000);
      for (int k = 0, n = 1 + static_cast<int>(rng() % 3); k < n; ++k) {
        const size_t at = std::min(s.size() - 1, (rng() % 3 == 0) ? rng() % s.size() : rng() % head);
        switch (rng() % 3) {
          case 0: s[at] = static_cast<char>(rng() % 256); break;
          case 1: s.erase(at, 1 + rng() % 40); break;
          default: s.resize(at); break;
        }
        if (s.empty()) s = "x";
      }
      write_text(d / "model.safetensors", s);
      try {
        ClipEmbedder c(engine::cpu_runner_factory(), d.string());
        c.embed_pixels({Tensor({3, 32, 32}, 0.5f)});
        c.embed({"a photo of a cat"}, "");
        ++built;
      } catch (const std::exception&) { ++refused; }
    }
    check(built + refused == 200, "200 corrupted model.safetensors: " + std::to_string(built) + " still ran (a flipped weight byte), " + std::to_string(refused) + " refused with an error, no crash");
  }

  std::cout << (g_fail ? "\nSOME CLIP TESTS FAILED\n" : "\nALL CLIP TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
