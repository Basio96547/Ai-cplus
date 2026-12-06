// nn/esm (ESM-2 / Nucleotide Transformer encoder) on the CPU executor against transformers' EsmForMaskedLM with random
// weights (tests/data/esm/*, scripts/make_esm_fixture.py): hidden states, pooled vectors, masked-LM logits, rotary and
// absolute positions, token dropout, padding, batches, checkpoint naming and refusal of unsupported configurations.
// Real pretrained checkpoints are not covered (no hub access when the fixtures were made).
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>

#include "esm_fixture.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "nn/esm.h"
#include "runtime/executor.h"

using namespace aic;
namespace fs = std::filesystem;
using namespace esmtest;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

// One compiled graph + the checkpoint: run(rows of ids) -> hidden / pooled / logits.
struct Run {
  nn::EsmConfig cfg;
  nn::EsmModel model;
  std::unique_ptr<Executor> ex;
  const nn::EsmWeights* weights = nullptr;
  std::vector<char> special;

  Run(const nn::EsmConfig& base, const nn::EsmWeights& w, int batch, int seq, int lm_rows) : cfg(base), weights(&w), special(structural(base.vocab)) {
    cfg.batch = batch;
    cfg.seq = seq;
    cfg.lm_rows = lm_rows;
    model = nn::build_esm(cfg);
    std::vector<int> keep = {model.pooled, model.hidden_out};
    if (model.logits >= 0) keep.push_back(model.logits);
    ex = std::make_unique<Executor>(compile(model.g, model.pooled, keep, 16, false));
    for (const auto& [name, id] : model.params) ex->param(id) = w.param(name, model.g.node(id).shape);
  }
  void run(const std::vector<std::vector<int>>& ids, nn::EsmPool pooling, const std::vector<int>& lm_sel = {}) {
    const nn::EsmInputs in = nn::esm_fill_inputs(cfg, weights->tables(), special, ids, pooling, lm_sel);
    ex->set_input(model.emb, in.emb);
    ex->set_input(model.lens, in.lens);
    ex->set_input(model.pool, in.pool);
    if (model.sel >= 0) ex->set_input(model.sel, in.sel);
    ex->run();
  }
  const float* hidden(size_t row) const { return ex->value(model.hidden_out) + row * static_cast<size_t>(cfg.seq) * static_cast<size_t>(cfg.hidden); }
};

// Worst error of a model against every case, each one alone at its exact length.
struct Errors { double hidden = 0, mean = 0, cls = 0, logits = 0, rel = 0; };

static Errors check_alone(const Fixture& fx, const nn::EsmWeights& w, bool with_lm) {
  Errors e;
  const size_t H = static_cast<size_t>(fx.cfg.hidden), V = static_cast<size_t>(fx.cfg.vocab);
  for (const Case& c : fx.cases) {
    Run r(fx.cfg, w, 1, c.len, with_lm ? -1 : 0);
    r.run({c.ids}, nn::EsmPool::MeanResidues);
    const double sc = std::max(1.0, scale_of(c.hidden));
    e.hidden = std::max(e.hidden, max_abs_diff(r.hidden(0), c.hidden, c.hidden.size()));
    e.mean = std::max(e.mean, max_abs_diff(r.ex->value(r.model.pooled), c.mean, H));
    e.rel = std::max(e.rel, e.hidden / sc);
    r.run({c.ids}, nn::EsmPool::Cls);
    e.cls = std::max(e.cls, max_abs_diff(r.ex->value(r.model.pooled), c.cls, H));
    if (with_lm && !c.logits.empty()) e.logits = std::max(e.logits, max_abs_diff(r.ex->value(r.model.logits), c.logits, static_cast<size_t>(c.len) * V));
  }
  return e;
}

// float -> nearest fp16 -> float (what a checkpoint saved from a half-precision module holds)
static float fp16_round(float x) {
  if (x == 0.0f || !std::isfinite(x)) return x;
  int e;
  const float m = std::frexp(std::fabs(x), &e);  // x = m * 2^e, m in [0.5, 1)
  const int ulp_exp = std::max(e - 11, -24);      // 11 significant bits; subnormals below 2^-14
  const double ulp = std::ldexp(1.0, ulp_exp);
  const double r = std::nearbyint(std::fabs(static_cast<double>(x)) / ulp) * ulp;
  (void)m;
  return static_cast<float>(x < 0 ? -r : r);
}

int main() {
  const double tol = 2e-4;  // HF runs in float32, this executor accumulates in double: the gap is float32 round-off, ~1e-6 at these sizes

  std::cout << "[config.json]\n";
  const nn::EsmConfig c33 = nn::read_esm_config(find_data("esm/rotary_td").string());
  check(c33.vocab == 33 && c33.hidden == 48 && c33.layers == 3 && c33.heads == 4 && c33.inter == 96 && c33.rotary && c33.token_dropout && c33.mask_id == 32 && c33.pad_id == 1, "ESM-2 style dimensions and flags");
  check(std::fabs(c33.ln_eps - 1e-5f) < 1e-12f && c33.rope_theta == 10000.0f && !c33.emb_ln_before && c33.max_tokens() == 1024, "eps, theta, emb_layer_norm_before, 1024 tokens");
  const nn::EsmConfig cnt = nn::read_esm_config(find_data("esm/rotary_nt").string());
  check(cnt.rope_theta == 1000.0f && !cnt.token_dropout && cnt.mask_id == 4 && cnt.max_tokens() == 1000, "NT style: rope_theta read, no token dropout, 1000 tokens");
  const nn::EsmConfig cab = nn::read_esm_config(find_data("esm/absolute_eln").string());
  check(!cab.rotary && cab.emb_ln_before && cab.max_tokens() == 62, "ESM-1b style: absolute positions, emb_layer_norm_before");

  // base config with some keys replaced / added: key -> raw JSON value
  auto cfg_text = [](std::map<std::string, std::string> over) {
    std::map<std::string, std::string> m = {{"model_type", "\"esm\""}, {"vocab_size", "33"}, {"hidden_size", "32"}, {"num_hidden_layers", "2"}, {"num_attention_heads", "4"},
                                            {"intermediate_size", "64"}, {"position_embedding_type", "\"rotary\""}, {"mask_token_id", "32"}, {"pad_token_id", "1"}, {"layer_norm_eps", "1e-5"}};
    for (const auto& [k, v] : over) m[k] = v;
    std::string t = "{";
    for (const auto& [k, v] : m) t += (t.size() > 1 ? "," : "") + std::string("\"") + k + "\":" + v;
    return t + "}";
  };
  using Over = std::map<std::string, std::string>;
  auto bad = [&](Over o) { return throws([&] { nn::parse_esm_config(cfg_text(std::move(o))); }); };
  check(!bad({}), "a minimal config parses");
  check(bad({{"hidden_act", "\"swiglu\""}}), "SwiGLU feed-forward (Nucleotide Transformer v2) is refused");
  check(!bad({{"hidden_act", "\"gelu\""}}), "hidden_act gelu is accepted");
  check(bad({{"add_bias_fnn", "false"}}), "add_bias_fnn=false is refused");
  check(bad({{"is_decoder", "true"}}) && bad({{"add_cross_attention", "true"}}), "decoder / cross attention is refused");
  check(bad({{"is_folding_model", "true"}}), "ESMFold is refused");
  check(bad({{"position_embedding_type", "\"relative_key\""}}), "relative positions are refused");
  check(bad({{"rope_scaling", "{\"type\":\"linear\",\"factor\":2.0}"}}), "rope scaling is refused");
  check(bad({{"rope_parameters", "{\"rope_type\":\"yarn\",\"rope_theta\":10000.0}"}}), "non-default rope_type is refused");
  check(bad({{"hidden_size", "30"}}) && bad({{"hidden_size", "0"}}) && bad({{"num_hidden_layers", "-1"}}) && bad({{"vocab_size", "1.5"}}) && bad({{"hidden_size", "1e12"}}) && bad({{"vocab_size", "\"x\""}}),
        "hidden not divisible by heads, zero, negative, fractional, absurd and non-numeric sizes are refused");
  check(bad({{"num_attention_heads", "32"}}), "an odd rotary head size (1) is refused");
  check(!bad({{"num_attention_heads", "32"}, {"position_embedding_type", "\"absolute\""}}), "an odd head size is fine without rotary");
  check(bad({{"token_dropout", "true"}, {"mask_token_id", "null"}}) && bad({{"mask_token_id", "33"}}) && bad({{"pad_token_id", "40"}}), "token dropout without a mask id, mask / pad ids outside the vocabulary are refused");
  check(bad({{"layer_norm_eps", "0"}}) && bad({{"rope_theta", "0.5"}}) && bad({{"mask_ratio_train", "1.0"}}), "eps, theta and the mask ratio are range checked");
  check(bad({{"max_position_embeddings", "2"}}), "a position range too small for <cls> residue <eos> is refused");
  check(throws([&] { nn::parse_esm_config("{\"model_type\":\"bert\"}"); }) && throws([&] { nn::parse_esm_config("[1,2]"); }) && throws([&] { nn::parse_esm_config("{"); }), "other model types and malformed JSON are refused");
  check(nn::parse_esm_config(cfg_text({{"rope_parameters", "{\"rope_type\":\"default\",\"rope_theta\":500.0}"}})).rope_theta == 500.0f, "transformers 5 rope_parameters layout is understood");

  for (const char* name : {"rotary_td", "rotary_nt", "absolute_eln"}) {
    std::cout << "[" << name << " against transformers]\n";
    const Fixture fx = load(name);
    const nn::EsmWeights w(fx.dir + "/model.safetensors", fx.cfg);
    check(w.has_lm_head() && w.prefix() == "esm.", "EsmForMaskedLM checkpoint: esm. prefix and lm_head found");
    const Errors e = check_alone(fx, w, true);
    std::cout << "      " << fx.cases.size() << " sequences alone: hidden " << e.hidden << ", mean-pooled " << e.mean << ", <cls> " << e.cls << ", logits " << e.logits << "\n";
    check(e.hidden < tol && e.mean < tol && e.cls < tol, std::string(name) + ": hidden states, mean over residues and <cls> vectors equal transformers");
    check(e.logits < tol, std::string(name) + ": masked-LM logits equal transformers");

    // all cases in one padded batch (graph built for the longest), then half-empty batches
    int longest = 0;
    for (const Case& c : fx.cases) longest = std::max(longest, c.len);
    const int B = static_cast<int>(fx.cases.size());
    Run batch(fx.cfg, w, B, longest, -1);
    std::vector<std::vector<int>> all;
    for (const Case& c : fx.cases) all.push_back(c.ids);
    batch.run(all, nn::EsmPool::MeanResidues);
    double worst = 0, worst_logits = 0;
    const size_t V = static_cast<size_t>(fx.cfg.vocab), H = static_cast<size_t>(fx.cfg.hidden);
    for (int b = 0; b < B; ++b) {
      const Case& c = fx.cases[static_cast<size_t>(b)];
      worst = std::max({worst, max_abs_diff(batch.hidden(static_cast<size_t>(b)), c.hidden, c.hidden.size()), max_abs_diff(batch.ex->value(batch.model.pooled) + static_cast<size_t>(b) * H, c.mean, H)});
      worst_logits = std::max(worst_logits, max_abs_diff(batch.ex->value(batch.model.logits) + static_cast<size_t>(b) * static_cast<size_t>(longest) * V, c.logits, static_cast<size_t>(c.len) * V));
    }
    std::cout << "      padded batch of " << B << " x " << longest << ": hidden/pooled " << worst << ", logits " << worst_logits << "\n";
    check(worst < tol && worst_logits < tol, std::string(name) + ": a mixed-length padded batch gives every sequence its reference");
    batch.run({fx.cases[0].ids}, nn::EsmPool::MeanResidues);
    bool finite = true;
    for (size_t i = 0; i < static_cast<size_t>(B) * H; ++i) finite = finite && std::isfinite(batch.ex->value(batch.model.pooled)[i]);
    for (size_t i = 0; i < static_cast<size_t>(B) * static_cast<size_t>(longest) * H; ++i) finite = finite && std::isfinite(batch.ex->value(batch.model.hidden_out)[i]);
    check(finite && max_abs_diff(batch.ex->value(batch.model.pooled), fx.cases[0].mean, H) < tol, "empty batch rows stay finite and do not disturb the real one");

    // gathered logits: the rows of the masked positions only
    Run sel(fx.cfg, w, 2, longest, 3);
    const Case& a = fx.cases[1];
    const Case& b = fx.cases[fx.cases.size() - 1];
    sel.run({a.ids, b.ids}, nn::EsmPool::MeanResidues, {0 * longest + 1, 1 * longest + 2});
    const double g0 = max_abs_diff(sel.ex->value(sel.model.logits), std::vector<float>(a.logits.begin() + static_cast<std::ptrdiff_t>(V), a.logits.begin() + static_cast<std::ptrdiff_t>(2 * V)), V);
    const double g1 = max_abs_diff(sel.ex->value(sel.model.logits) + V, std::vector<float>(b.logits.begin() + static_cast<std::ptrdiff_t>(2 * V), b.logits.begin() + static_cast<std::ptrdiff_t>(3 * V)), V);
    bool zero_row = true;
    for (size_t i = 0; i < V; ++i) zero_row = zero_row && std::isfinite(sel.ex->value(sel.model.logits)[2 * V + i]);
    check(g0 < tol && g1 < tol && zero_row, "lm_rows > 0: only the selected rows get logits (and an unused slot stays finite)");
  }

  std::cout << "[token dropout, pooling modes, input checks]\n";
  {
    const Fixture fx = load("rotary_td");
    const nn::EsmWeights w(fx.dir + "/model.safetensors", fx.cfg);
    const std::vector<char> sp = structural(fx.cfg.vocab);
    nn::EsmConfig c = fx.cfg;
    c.batch = 1; c.seq = 8;
    std::vector<int> row = {0, 5, 32, 6, 7, 32, 8, 2};  // 2 of 8 tokens masked
    const nn::EsmInputs in = nn::esm_fill_inputs(c, w.tables(), sp, {row}, nn::EsmPool::MeanResidues);
    const double scale = (1.0 - 0.12) / (1.0 - 2.0 / 8.0);
    bool ok = true;
    for (int h = 0; h < c.hidden; ++h) {
      ok = ok && in.emb[2 * static_cast<size_t>(c.hidden) + static_cast<size_t>(h)] == 0.0f;  // <mask> embedding zeroed
      ok = ok && std::fabs(in.emb[1 * static_cast<size_t>(c.hidden) + static_cast<size_t>(h)] - w.tables().words[5 * static_cast<size_t>(c.hidden) + static_cast<size_t>(h)] * scale) < 1e-6;
    }
    check(ok, "<mask> rows are zeroed, the others scaled by (1 - 0.12) / (1 - observed ratio)");
    float s = 0;
    for (int t = 0; t < 8; ++t) s += in.pool[static_cast<size_t>(t)];
    check(std::fabs(s - 1.0f) < 1e-6f && in.pool[0] == 0.0f && in.pool[7] == 0.0f && in.pool[1] > 0.0f, "mean pooling weights sum to 1 and skip <cls> and <eos>");
    check(throws([&] { nn::esm_fill_inputs(c, w.tables(), sp, {{32, 32}}, nn::EsmPool::MeanResidues); }), "a row of only <mask> is refused");
    check(throws([&] { nn::esm_fill_inputs(c, w.tables(), sp, {{0, 99, 2}}, nn::EsmPool::MeanResidues); }) && throws([&] { nn::esm_fill_inputs(c, w.tables(), sp, {{0, -1, 2}}, nn::EsmPool::MeanResidues); }), "ids outside the vocabulary are refused");
    check(throws([&] { nn::esm_fill_inputs(c, w.tables(), sp, std::vector<std::vector<int>>(2, row), nn::EsmPool::MeanResidues); }), "more rows than the batch is refused");
    check(throws([&] { nn::esm_fill_inputs(c, w.tables(), sp, {std::vector<int>(9, 5)}, nn::EsmPool::MeanResidues); }), "a row longer than seq is refused");
    check(throws([&] { nn::build_esm(nn::EsmConfig{}); }), "an empty configuration is refused by the builder");
  }

  std::cout << "[rotary at long positions]\n";
  {
    const Fixture fx = load("long_rotary");
    const nn::EsmWeights w(fx.dir + "/model.safetensors", fx.cfg);
    double worst = 0, scale = 0;
    for (const Case& c : fx.cases) {
      Run r(fx.cfg, w, 1, c.len, 0);
      r.run({c.ids}, nn::EsmPool::MeanResidues);
      worst = std::max({worst, max_abs_diff(r.hidden(0), c.hidden, c.hidden.size()), max_abs_diff(r.ex->value(r.model.pooled), c.mean, static_cast<size_t>(fx.cfg.hidden))});
      scale = std::max(scale, scale_of(c.hidden));
    }
    std::cout << "      1024- and 700-token sequences (angles up to 1023 rad): worst error " << worst << " (hidden scale " << scale << ")\n";
    check(worst < 5e-3 * std::max(1.0, scale), "hidden states at positions up to 1023 equal transformers");
    // pure rope against HF's EsmRotaryEmbedding + apply_rotary_pos_emb on 1026 positions
    const fs::path rd = find_data("esm/rope_long");
    const io::Json meta = io::parse_json(io::read_file((rd / "meta.json").string()));
    const int T = static_cast<int>(meta.num("T", 0)), D = static_cast<int>(meta.num("D", 0));
    std::vector<float> x(static_cast<size_t>(T) * static_cast<size_t>(D)), y(x.size());
    std::ifstream(rd / "x.bin", std::ios::binary).read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * 4));
    std::ifstream(rd / "y.bin", std::ios::binary).read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(y.size() * 4));
    Graph g;
    const int in = g.input({T, D}, "x");
    const int out = g.rope(in, T, 1, D, 10000.0f);
    Executor ex(compile(g, out, {out}, 16, false));
    ex.set_input(in, Tensor({T, D}, x));
    ex.run();
    double m = 0;
    for (size_t i = 0; i < y.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(ex.value(out)[i] - y[i])));
    std::cout << "      rope op vs EsmRotaryEmbedding, positions 0.." << T - 1 << ", head_dim " << D << ": max error " << m << "\n";
    check(m < 5e-4, "the engine's rotate-half rope op equals HF's rotary embedding at every position up to 1025");
  }

  std::cout << "[checkpoint naming and rotary frequencies]\n";
  {
    const Fixture fx = load("rotary_td");
    const io::SafetensorsFile st(fx.dir + "/model.safetensors");
    const std::string tmp = (fs::temp_directory_path() / "aic_test_esm").string();
    fs::create_directories(tmp);
    auto rewrite = [&](const std::string& path, auto&& rename) {
      std::vector<std::pair<std::string, Tensor>> out;
      for (const auto& [name, info] : st.tensors()) {
        const std::string n = rename(name);
        if (!n.empty()) out.emplace_back(n, st.load(name));
      }
      io::write_safetensors(path, out);
    };
    const Case& c = fx.cases[4];
    auto pooled_of = [&](const std::string& path) {
      const nn::EsmWeights w(path, fx.cfg);
      Run r(fx.cfg, w, 1, c.len, 0);
      r.run({c.ids}, nn::EsmPool::MeanResidues);
      return max_abs_diff(r.ex->value(r.model.pooled), c.mean, static_cast<size_t>(fx.cfg.hidden));
    };
    const auto strip = [](const std::string& n) { return n.rfind("esm.", 0) == 0 ? n.substr(4) : n.rfind("lm_head", 0) == 0 ? std::string() : n; };
    rewrite(tmp + "/bare.safetensors", strip);
    check(pooled_of(tmp + "/bare.safetensors") < tol, "EsmModel naming (no esm. prefix, no lm_head) loads");
    // the fixture itself uses the .gamma/.beta LayerNorm names transformers 5 writes; the usual .weight/.bias names must load too
    rewrite(tmp + "/wb.safetensors", [](const std::string& n) {
      auto swap = [&](const std::string& from, const std::string& to) {
        return n.size() > from.size() && n.compare(n.size() - from.size(), from.size(), from) == 0 && n.find("LayerNorm") != std::string::npos ? n.substr(0, n.size() - from.size()) + to : n;
      };
      return swap(".gamma", ".weight") != n ? swap(".gamma", ".weight") : swap(".beta", ".bias");
    });
    check(pooled_of(tmp + "/wb.safetensors") < tol, "LayerNorm weight/bias names load");
    rewrite(tmp + "/per_layer.safetensors", [](const std::string& n) { return n == "esm.encoder.layer.*.attention.self.rotary_embeddings.inv_freq" ? "esm.encoder.layer.0.attention.self.rotary_embeddings.inv_freq" : n; });
    check(pooled_of(tmp + "/per_layer.safetensors") < tol, "stored rotary inv_freq that equals the formula is accepted (also per-layer names)");
    // the real facebook/esm2_* checkpoints store inv_freq rounded to fp16 (0.316162 for 0.316228): accepted, the angles still come from
    // rope_theta (transformers >= 5), and the deviation is reported
    {
      std::vector<std::pair<std::string, Tensor>> out;
      for (const auto& [name, info] : st.tensors()) {
        Tensor t = st.load(name);
        if (name.find("inv_freq") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] = fp16_round(t[i]);
        out.emplace_back(name, std::move(t));
      }
      io::write_safetensors(tmp + "/fp16like.safetensors", out);
    }
    check(pooled_of(tmp + "/fp16like.safetensors") < tol, "inv_freq stored rounded to fp16 (real ESM-2 checkpoints) is accepted and gives the same embeddings");
    {
      const nn::EsmWeights w(tmp + "/fp16like.safetensors", fx.cfg);
      check(w.rotary_stored_deviation() > 0 && w.rotary_stored_deviation() < 5e-4, "the deviation of the stored frequencies from rope_theta is reported (fp16 rounding)");
    }
    // a deviation that 16-bit rounding cannot explain is another rotary base: refuse it
    {
      std::vector<std::pair<std::string, Tensor>> out;
      for (const auto& [name, info] : st.tensors()) {
        Tensor t = st.load(name);
        if (name.find("inv_freq") != std::string::npos) for (size_t i = 0; i < t.numel(); ++i) t[i] *= 1.01f;
        out.emplace_back(name, std::move(t));
      }
      io::write_safetensors(tmp + "/otherbase.safetensors", out);
    }
    check(throws([&] { nn::EsmWeights w(tmp + "/otherbase.safetensors", fx.cfg); }), "rotary frequencies that deviate from rope_theta by more than 16-bit rounding are refused");
    rewrite(tmp + "/noword.safetensors", [](const std::string& n) { return n.find("word_embeddings") != std::string::npos ? std::string() : n; });
    check(throws([&] { nn::EsmWeights w(tmp + "/noword.safetensors", fx.cfg); }), "a checkpoint without the word table is refused");
    rewrite(tmp + "/nolayer.safetensors", [](const std::string& n) { return n.find("encoder.layer.1.attention.self.key") != std::string::npos ? std::string() : n; });
    check(throws([&] { const nn::EsmWeights w(tmp + "/nolayer.safetensors", fx.cfg); Run r(fx.cfg, w, 1, 4, 0); }), "a missing layer tensor is reported when the model is loaded");
    nn::EsmConfig wrong = fx.cfg;
    wrong.hidden = 64;
    check(throws([&] { nn::EsmWeights w(fx.dir + "/model.safetensors", wrong); }), "a config that disagrees with the tensor shapes is refused");
    check(throws([&] { nn::EsmWeights w(tmp + "/nonexistent.safetensors", fx.cfg); }), "a missing file is refused");
    const Fixture ab = load("absolute_eln");
    nn::EsmConfig no_pos = ab.cfg;
    check(!throws([&] { nn::EsmWeights w(ab.dir + "/model.safetensors", no_pos); }), "absolute-position checkpoint with its position table loads");
    check(throws([&] { nn::EsmWeights w(fx.dir + "/model.safetensors", [&] { nn::EsmConfig x = fx.cfg; x.rotary = false; return x; }()); }), "absolute positions requested but the checkpoint has no table: refused");
    fs::remove_all(tmp);
  }

  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nall passed") << "\n";
  return g_fail ? 1 : 0;
}
