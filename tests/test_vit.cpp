// CPU tests for nn/vit + engine/vit_classify: last_hidden_state, pooler_output and logits equal to transformers' ViTModel,
// ViTForImageClassification and DeiTForImageClassificationWithTeacher with random weights (small configs, every parameter
// randomised; scripts/make_vit_fixture.py), the whole path photo -> image processor -> logits, labels and ranking, config
// errors, loader errors, and corrupted config / checkpoint files (nothing may crash).
#include <random>

#include "engine/graph_runner.h"
#include "engine/vit_classify.h"
#include "io/image_decode.h"
#include "io/safetensors.h"
#include "nn/vit.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;
using engine::VitClassifier;

namespace {

void write_text(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

// config.json of a case with one key replaced / added (textual edit of the one-line `"key": value` pattern)
std::string with_config(const fs::path& dir, const std::string& from, const std::string& to) {
  std::string s = io::read_file((dir / "config.json").string());
  const size_t at = s.find(from);
  if (at == std::string::npos) throw std::runtime_error("test bug: " + from + " not in config.json");
  return s.replace(at, from.size(), to);
}

fs::path clone(const fs::path& src, const std::string& name) {
  const fs::path dst = fs::path(temp_dir(name));
  fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  return dst;
}

}  // namespace

int main() {
  const fs::path data = data_dir(), root = data / "vit_tiny";
  double worst_hidden = 0, worst_pooled = 0, worst_logits = 0, worst_e2e = 0, scale = 0;
  int cases = 0;

  for (const std::string name : {"vit_model", "vit_cls", "vit_p4", "deit_teacher"}) {
    std::cout << "[" << name << "]\n";
    const fs::path dir = root / name;
    const io::Json meta = io::parse_json(io::read_file((dir / "case.json").string()));
    const Golden gold = load_golden(dir, *meta.get("tensors"));
    nn::VitConfig cfg = nn::read_vit_config(dir.string());
    const int B = static_cast<int>(meta.num("batch", 0));
    cfg.batch = B;
    io::SafetensorsFile st((dir / "model.safetensors").string());
    std::string prefix;
    for (const char* p : {"", "vit.", "deit."}) if (st.has(std::string(p) + "embeddings.cls_token")) { prefix = p; break; }
    cfg.pooler = cfg.pooler && st.has(prefix + "pooler.dense.weight");
    nn::VitModel m = nn::build_vit(cfg);
    std::vector<int> keep = {m.hidden_out, m.cls};
    if (m.pooled >= 0) keep.push_back(m.pooled);
    if (m.logits >= 0) keep.push_back(m.logits);
    auto runner = engine::cpu_runner_factory()(m.g, keep);
    std::map<std::string, int> body, heads;
    for (const auto& [n, id] : m.params) (n.find("classifier") != std::string::npos ? heads : body)[n] = id;
    engine::load_runner_params(st, prefix, m.g, body, *runner);
    engine::load_runner_params(st, "", m.g, heads, *runner);
    const Tensor px = gold.tensor("pixel_values");
    runner->set_input(m.pixels, px);
    runner->set_input(m.lens, Tensor({B}, static_cast<float>(cfg.tokens())));
    runner->run();
    char msg[300];
    if (gold.has("last_hidden_state")) {
      const Tensor want = gold.tensor("last_hidden_state"), got = runner->read(m.hidden_out);
      const double e = max_abs_diff(got.data(), want.data(), want.numel());
      worst_hidden = std::max(worst_hidden, e);
      scale = std::max(scale, max_abs(want));
      std::snprintf(msg, sizeof msg, "last_hidden_state [%lld tokens x %d]: max |ours - transformers| = %.3g (values up to %.2f)", static_cast<long long>(cfg.tokens()), cfg.hidden, e, max_abs(want));
      check(got.numel() == want.numel() && e < 5e-4, msg);
    }
    if (gold.has("pooler_output")) {
      const Tensor want = gold.tensor("pooler_output"), got = runner->read(m.pooled);
      const double e = max_abs_diff(got.data(), want.data(), want.numel());
      worst_pooled = std::max(worst_pooled, e);
      std::snprintf(msg, sizeof msg, "pooler_output (dense + tanh on the [CLS] row): max error %.3g", e);
      check(m.pooled >= 0 && got.numel() == want.numel() && e < 5e-4, msg);
    }
    if (gold.has("logits")) {
      const Tensor want = gold.tensor("logits"), got = runner->read(m.logits);
      const double e = max_abs_diff(got.data(), want.data(), want.numel());
      worst_logits = std::max(worst_logits, e);
      std::snprintf(msg, sizeof msg, "logits [%d x %d]: max error %.3g (values up to %.2f)", B, cfg.num_labels, e, max_abs(want));
      check(got.numel() == want.numel() && e < 5e-4, msg);
    }
    ++cases;

    // the engine class: pixel tensors in, and photos through the image processor
    VitClassifier clf(engine::cpu_runner_factory(), dir.string());
    check(clf.processor_from_file(), "preprocessor_config.json of the folder is used");
    std::vector<Tensor> pixels;
    for (int b = 0; b < B; ++b) {
      Tensor one({3, cfg.image, cfg.image});
      std::memcpy(one.data(), px.data() + static_cast<size_t>(b) * one.numel(), one.numel() * sizeof(float));
      pixels.push_back(one);
    }
    if (clf.has_classifier()) {
      const auto lg = clf.logits_pixels(pixels);
      const Tensor want = gold.tensor("logits");
      double e = 0;
      for (size_t b = 0; b < lg.size(); ++b) e = std::max(e, max_abs_diff(lg[b].data(), want.data() + b * lg[b].size(), lg[b].size()));
      check(lg.size() == pixels.size() && e < 5e-4, "VitClassifier::logits_pixels equals transformers (3 images in a batch of 4: the padding row does not leak)");
    } else {
      const auto ft = clf.features_pixels(pixels);
      const Tensor want = gold.tensor("pooler_output");
      double e = 0;
      for (size_t b = 0; b < ft.size(); ++b) e = std::max(e, max_abs_diff(ft[b].data(), want.data() + b * ft[b].size(), ft[b].size()));
      check(ft.size() == pixels.size() && e < 5e-4, "VitClassifier::features_pixels (pooler_output) equals transformers");
    }
    for (const io::Json& e : meta.get("e2e")->a) {
      const std::string path = e.get("image")->s, key = fs::path(path).filename().string();
      const io::Image img = io::decode_image_file((data / path.substr(path.find("tests/data/") == 0 ? 11 : 0)).string());
      Tensor want;
      std::vector<float> got;
      if (clf.has_classifier()) {
        want = gold.tensor("e2e_logits_" + key);
        got = clf.logits({img})[0];
      } else {
        want = gold.tensor("e2e_pooler_" + key);
        got = clf.features({img})[0];
      }
      const double d = max_abs_diff(got.data(), want.data(), want.numel());
      worst_e2e = std::max(worst_e2e, d);
      std::snprintf(msg, sizeof msg, "photo %s -> image processor -> %s: max error %.3g", key.c_str(), clf.has_classifier() ? "logits" : "pooler_output", d);
      check(got.size() == want.numel() && d < 5e-4, msg);
      if (clf.has_classifier()) {
        const auto top = clf.predict({img}, 3)[0];
        std::vector<size_t> order(want.numel());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return want[a] > want[b]; });
        double psum = 0;
        for (const auto& p : top) psum += p.prob;
        check(top.size() == std::min<size_t>(3, order.size()) && top[0].id == static_cast<int>(order[0]) && top[0].label == cfg.id2label[order[0]] &&
                  top[0].prob >= top.back().prob && psum <= 1.0 + 1e-6,
              "predict(): best label " + top[0].label + " is transformers' argmax, probabilities sorted and <= 1");
      }
    }
  }
  std::printf("\nsummary over %d checkpoints: hidden %.3g, pooler %.3g, logits %.3g, photos %.3g (largest value %.2f)\n", cases, worst_hidden, worst_pooled, worst_logits, worst_e2e, scale);

  std::cout << "[config.json]\n";
  {
    const fs::path cls = root / "vit_cls";
    const nn::VitConfig c = nn::read_vit_config(cls.string());
    check(c.hidden == 32 && c.layers == 3 && c.heads == 4 && c.inter == 64 && c.image == 32 && c.patch == 8 && !c.qkv_bias && c.act == nn::HiddenAct::GeluTanh &&
              c.num_labels == 5 && c.id2label.size() == 5 && c.id2label[2] == "\xd9\x82\xd8\xb7\xd8\xa9" && !c.pooler && c.special_tokens == 1,
          "ViTForImageClassification config: sizes, qkv_bias false, gelu_new = tanh GELU, 5 labels (one Arabic), no pooler");
    const nn::VitConfig d = nn::read_vit_config((root / "deit_teacher").string());
    check(d.special_tokens == 2 && d.teacher_heads && d.num_labels == 4 && d.id2label[3] == "LABEL_3", "DeiT with teacher: two special tokens, teacher heads");
    const nn::VitConfig v = nn::read_vit_config((root / "vit_model").string());
    check(v.num_labels == 0 && v.pooler && v.qkv_bias && v.act == nn::HiddenAct::Gelu && std::abs(v.ln_eps - 1e-6f) < 1e-12f, "ViTModel config: pooler, no labels, exact GELU, layer_norm_eps 1e-6");
    const char* edits[][2] = {{"\"model_type\": \"vit\"", "\"model_type\": \"bert\""}, {"\"hidden_act\": \"gelu_new\"", "\"hidden_act\": \"mish2\""},
                              {"\"image_size\": 32", "\"image_size\": 30"}, {"\"patch_size\": 8", "\"patch_size\": 64"}, {"\"num_attention_heads\": 4", "\"num_attention_heads\": 5"},
                              {"\"hidden_size\": 32", "\"hidden_size\": 0"}, {"\"num_hidden_layers\": 3", "\"num_hidden_layers\": 100000"}, {"\"image_size\": 32", "\"image_size\": [32, 16]"},
                              {"\"image_size\": 32", "\"image_size\": 1.5"}, {"\"pooler_act\": \"tanh\"", "\"pooler_act\": \"relu\""}, {"\"0\": \"tench\"", "\"zero\": \"tench\""},
                              {"\"0\": \"tench\"", "\"7\": \"tench\""}, {"\"image_size\": 32", "\"image_size\": \"big\""}};
    int thrown = 0, total = 0;
    for (const auto& e : edits) {
      const fs::path d2 = clone(cls, "vit_cfg");
      std::string text;
      try { text = with_config(cls, e[0], e[1]); } catch (const std::exception&) { continue; }
      write_text(d2 / "config.json", text);
      ++total;
      thrown += throws([&] { nn::read_vit_config(d2.string()); });
    }
    check(total >= 10 && thrown == total - 1, "unsupported or inconsistent config values throw (" + std::to_string(thrown) + " of " + std::to_string(total) + "; pooler_act is only checked for pooler models)");
    check(throws([&] { nn::read_vit_config((root / "no_such_dir").string()); }), "a folder without config.json throws");
    check(throws([] { nn::parse_hidden_act("swiglu"); }) && nn::parse_hidden_act("gelu_pytorch_tanh") == nn::HiddenAct::GeluTanh && nn::parse_hidden_act("quick_gelu") == nn::HiddenAct::QuickGelu,
          "hidden_act names");
  }

  std::cout << "[loader errors]\n";
  {
    const fs::path cls = root / "vit_cls";
    auto message = [&](const fs::path& d) {
      try { VitClassifier c(engine::cpu_runner_factory(), d.string()); c.logits_pixels({Tensor({3, 32, 32})}); } catch (const std::exception& e) { return std::string(e.what()); }
      return std::string();
    };
    {
      const fs::path d = clone(cls, "vit_nost");
      fs::remove(d / "model.safetensors");
      check(message(d).find("model.safetensors not found") != std::string::npos, "no weights file: readable error");
      write_text(d / "pytorch_model.bin", "x");
      const std::string m = message(d);
      check(m.find("pytorch_model.bin") != std::string::npos && m.find("safe_serialization=True") != std::string::npos, "only pytorch_model.bin: the error says what to do (convert with save_pretrained(..., safe_serialization=True))");
    }
    {
      const fs::path d = clone(cls, "vit_wrong");
      write_text(d / "config.json", with_config(cls, "\"hidden_size\": 32", "\"hidden_size\": 48"));
      const std::string m = message(d);
      check(m.find("shape mismatch") != std::string::npos, "config.json disagreeing with the weights: \"" + m.substr(0, 90) + "...\"");
      const fs::path d2 = clone(root / "vit_model", "vit_notvit");
      write_text(d2 / "config.json", with_config(root / "vit_model", "\"hidden_size\": 32", "\"hidden_size\": 32, \"architectures\": [\"ViTForImageClassification\"], \"num_labels\": 3"));
      check(message(d2).find("classifier") != std::string::npos, "a labelled config without a classifier tensor: readable error");
    }
    {
      const fs::path d = clone(cls, "vit_wrongpx");
      VitClassifier c(engine::cpu_runner_factory(), d.string());
      check(throws([&] { c.logits_pixels({Tensor({3, 16, 16})}); }), "pixel_values of the wrong size throw");
      VitClassifier m(engine::cpu_runner_factory(), (root / "vit_model").string());
      check(throws([&] { m.logits_pixels({Tensor({3, 32, 32})}); }) && !m.has_classifier(), "logits() of a model without a head throws");
      check(c.logits_pixels({}).empty(), "no images: nothing happens");
    }
  }

  std::cout << "[corrupted files]\n";
  {
    const fs::path cls = root / "vit_cls";
    std::mt19937 rng(11);
    const std::string cfg_text = io::read_file((cls / "config.json").string());
    int ok = 0, rej = 0;
    for (int i = 0; i < 1500; ++i) {
      std::string s = cfg_text;
      for (int e = 0, n = 1 + static_cast<int>(rng() % 3); e < n; ++e) {
        const size_t at = rng() % s.size();
        switch (rng() % 4) {
          case 0: s[at] = static_cast<char>(rng() % 256); break;
          case 1: s.erase(at, 1 + rng() % 6); break;
          case 2: s.insert(at, std::string(1 + rng() % 5, "0123456789-e.\"[]{}tnf:,"[rng() % 23])); break;
          default: s.resize(at); break;
        }
        if (s.empty()) s = "x";
      }
      const fs::path d = fs::path(temp_dir("vit_fuzzcfg"));
      write_text(d / "config.json", s);
      try {
        const nn::VitConfig c = nn::read_vit_config(d.string());
        if (c.hidden < 1 || c.layers < 1 || c.image < 1 || c.hidden % c.heads || c.image % c.patch || c.num_labels < 0 || c.num_labels > (1 << 20)) { check(false, "an accepted config is inconsistent"); break; }
        ++ok;
      } catch (const std::exception&) { ++rej; }
    }
    check(ok + rej == 1500, "1500 corrupted config.json: " + std::to_string(ok) + " accepted (and consistent), " + std::to_string(rej) + " rejected, no crash");

    std::ifstream f(cls / "model.safetensors", std::ios::binary);
    const std::string st_bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    int built = 0, refused = 0;
    const fs::path d = clone(cls, "vit_fuzzst");
    for (int i = 0; i < 300; ++i) {
      std::string s = st_bytes;
      const size_t head = std::min<size_t>(s.size(), 8 + 6000);
      for (int e = 0, n = 1 + static_cast<int>(rng() % 3); e < n; ++e) {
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
        VitClassifier c(engine::cpu_runner_factory(), d.string());
        c.logits_pixels({Tensor({3, 32, 32}, 0.5f)});
        ++built;
      } catch (const std::exception&) { ++refused; }
    }
    check(built + refused == 300, "300 corrupted model.safetensors: " + std::to_string(built) + " still ran (a flipped weight byte), " + std::to_string(refused) + " refused with an error, no crash");
  }

  std::cout << (g_fail ? "\nSOME VIT TESTS FAILED\n" : "\nALL VIT TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
