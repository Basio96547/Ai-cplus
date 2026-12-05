#pragma once
// Shared by tests/test_decoder_parity.cpp (CPU executor) and tests/test_decoder_parity_gpu.cpp: loads the committed
// ground truth in tests/data/decoder_<name>/ (written by scripts/make_decoder_fixture.py with the real transformers
// classes): config.json + model.safetensors (a complete HF checkpoint folder) and expected.json.
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/json.h"

namespace aic::test {

struct DecoderFixture {
  std::string name, dir, dtype;
  int vocab = 0;
  struct Seq { std::vector<int> ids; std::vector<float> logits; std::vector<float> native;  };  // logits [T * vocab]; native: HF computing in bf16 / f16 (else empty)
  std::vector<Seq> seqs;
  std::vector<int> prompt, continuation;
  double min_margin = 0;                                 // smallest top-1 / top-2 logit gap along the greedy continuation
  std::vector<std::vector<int>> loss_ids, loss_labels;   // [B][S]; labels in the HF convention (-100 = ignored, shifted inside the loss)
  double loss = 0;
  double discrimination = 0;                             // how far HF's logits move when the feature under test is removed
  double native_noise = 0;                               // max |logits| difference between HF's native bf16 / f16 compute and its float32 compute
  std::vector<float> inv_freq;                           // rope variants: the real rotary embedding's table
  int rope_head_dim = 0;
};

inline std::vector<std::string> decoder_fixture_names() {
  return {"smollm2", "llama_untied", "qwen2", "qwen3", "llama3_rope", "linear_rope", "llama_bias", "qwen3_bf16", "qwen2_f16"};
}

inline std::string decoder_fixture_dir(const std::string& name) {
  namespace fs = std::filesystem;
  std::vector<std::string> roots;
  if (const char* e = std::getenv("AIC_TEST_DATA")) roots.push_back(e);
  roots.push_back("tests/data");                                                    // run from the repository root (scripts/run_tests.sh)
  roots.push_back((fs::path(__FILE__).parent_path() / "data").string());           // path of this header as the compiler saw it
  for (const std::string& r : roots) {
    const std::string d = r + "/decoder_" + name;
    if (fs::exists(d + "/expected.json")) return d;
  }
  throw std::runtime_error("fixture decoder_" + name + " not found (run from the repository root, or set AIC_TEST_DATA)");
}

inline std::vector<int> json_ints(const io::Json& a) { std::vector<int> v; for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n)); return v; }
inline std::vector<float> json_floats(const io::Json& a) { std::vector<float> v; for (const io::Json& x : a.a) v.push_back(static_cast<float>(x.n)); return v; }

inline DecoderFixture load_decoder_fixture(const std::string& name) {
  DecoderFixture f;
  f.name = name;
  f.dir = decoder_fixture_dir(name);
  const io::Json j = io::parse_json(io::read_file(f.dir + "/expected.json"));
  auto need = [&](const io::Json& o, const char* k) -> const io::Json& {
    const io::Json* p = o.get(k);
    if (!p) throw std::runtime_error(f.dir + "/expected.json: missing \"" + k + "\"");
    return *p;
  };
  f.dtype = need(j, "dtype").s;
  f.vocab = static_cast<int>(need(j, "vocab").n);
  const io::Json& nc = need(j, "native_compute");
  const io::Json* native = nc.get("logits_native");
  f.native_noise = nc.num("max_abs_logit_diff_vs_float32_compute", 0);
  size_t k = 0;
  for (const io::Json& s : need(j, "sequences").a) {
    DecoderFixture::Seq q;
    q.ids = json_ints(need(s, "ids"));
    q.logits = json_floats(need(s, "logits"));
    if (q.logits.size() != q.ids.size() * static_cast<size_t>(f.vocab)) throw std::runtime_error(f.dir + ": logits size does not match ids * vocab");
    if (native && native->type == io::Json::Type::Arr && k < native->a.size()) q.native = json_floats(native->a[k]);
    f.seqs.push_back(std::move(q));
    ++k;
  }
  const io::Json& g = need(j, "greedy");
  f.prompt = json_ints(need(g, "prompt"));
  f.continuation = json_ints(need(g, "continuation"));
  f.min_margin = g.num("min_margin", 0);
  const io::Json& l = need(j, "loss");
  for (const io::Json& r : need(l, "ids").a) f.loss_ids.push_back(json_ints(r));
  for (const io::Json& r : need(l, "labels").a) f.loss_labels.push_back(json_ints(r));
  f.loss = need(l, "loss").n;
  f.discrimination = need(j, "discrimination").num("max_abs_logit_change_without_it", 0);
  if (const io::Json* r = j.get("rope")) { f.inv_freq = json_floats(need(*r, "inv_freq")); f.rope_head_dim = static_cast<int>(need(*r, "head_dim").n); }
  return f;
}

// HF labels (-100 = ignore, position i holds the target of position i-1) -> the engine's convention (label i is the target
// predicted AT position i; negative = ignored; the last position has no target), as fill_sft_batch produces for SFT data.
inline Tensor engine_labels(const std::vector<std::vector<int>>& hf) {
  const size_t B = hf.size(), S = hf[0].size();
  Tensor t({static_cast<int64_t>(B * S)});
  for (size_t b = 0; b < B; ++b)
    for (size_t i = 0; i < S; ++i) t[b * S + i] = (i + 1 < S && hf[b][i + 1] != -100) ? static_cast<float>(hf[b][i + 1]) : -1.0f;
  return t;
}

inline Tensor flat_ids(const std::vector<std::vector<int>>& ids) {
  Tensor t({static_cast<int64_t>(ids.size() * ids[0].size())});
  size_t k = 0;
  for (const auto& r : ids) for (int x : r) t[k++] = static_cast<float>(x);
  return t;
}

}  // namespace aic::test
