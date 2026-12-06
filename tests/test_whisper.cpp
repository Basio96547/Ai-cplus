// Whisper on the CPU reference executor (nn/whisper): the graphs against transformers (random-init WhisperForConditionalGeneration,
// scripts/make_whisper_fixture.py, tests/data/whisper), the KV-cache decoder against full recomputation, the greedy loop against the
// transformers generations, the checkpoint loader and the untrusted-file readers (config.json, generation_config.json, safetensors).
//   * encoder hidden states, cross-attention K / V, teacher-forced decoder hidden states and logits, the sinusoid table
//   * incremental decoding (decode graph, one token at a time) == full-sequence logits at EVERY step, also after a previous
//     sequence left stale values in the cache
//   * whisper_greedy_decode with the suppress / begin-suppress rules == an explicit full-recompute loop == model.generate
//   * config / generation_config parsing: valid files, every readable error, 3000 mutations of each (never a crash, only runtime_error)
//   * loader: missing tensor, wrong shape, names without "model.", missing encoder positions, corrupted safetensors headers
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "io/safetensors.h"
#include "nn/whisper.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/whisper_fixture.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}
static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b, c);
  return buf;
}
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static Tensor rows_of(const Tensor& t, int64_t r0, int64_t n) {
  const int64_t w = t.shape()[1];
  Tensor r({n, w});
  std::copy(t.data() + r0 * w, t.data() + (r0 + n) * w, r.data());
  return r;
}

static void load_params(Executor& ex, const io::SafetensorsFile& st, const nn::WhisperConfig& c, const Graph& g, const std::map<std::string, int>& params) {
  nn::load_whisper_params(st, c, g, params, [&](int n, Tensor&& t) { ex.param(n) = std::move(t); });
}

// ---- 1. config ----------------------------------------------------------------------------------------------------------------
static bool throws_with(const std::function<void()>& f, const std::string& needle) {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(needle) != std::string::npos; } catch (...) { return false; }
  return false;
}

static void test_config(const wfx::Golden& gold) {
  const nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  check(c.vocab == 96 && c.n_mels == 80 && c.d_model == 64 && c.enc_layers == 2 && c.dec_layers == 2 && c.enc_heads == 4 && c.dec_heads == 4 &&
            c.enc_ffn == 128 && c.dec_ffn == 128 && c.max_source == 40 && c.max_target == 24 && c.mel_frames() == 80,
        "config.json of the fixture is read");
  // the real whisper-tiny config.json (only the keys the reader looks at)
  const std::string tiny = R"({"model_type":"whisper","vocab_size":51865,"num_mel_bins":80,"d_model":384,"encoder_layers":4,"decoder_layers":4,
    "encoder_attention_heads":6,"decoder_attention_heads":6,"encoder_ffn_dim":1536,"decoder_ffn_dim":1536,"max_source_positions":1500,
    "max_target_positions":448,"activation_function":"gelu","decoder_start_token_id":50258,"eos_token_id":50257})";
  const nn::WhisperConfig t = nn::parse_whisper_config(tiny);
  check(t.d_model == 384 && t.max_source == 1500 && t.enc_head_dim() == 64 && t.mel_frames() == 3000, "whisper-tiny config.json");
  auto bad = [&](const std::string& what, const std::string& json, const std::string& needle) {
    check(throws_with([&] { nn::parse_whisper_config(json); }, needle), "config error: " + what);
  };
  bad("not an object", "[1,2]", "not a JSON object");
  bad("wrong model type", R"({"model_type":"bert"})", "is not whisper");
  bad("missing d_model", R"({"model_type":"whisper","encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1})", "d_model");
  bad("fractional layers", R"({"model_type":"whisper","d_model":8,"encoder_layers":1.5,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1})", "encoder_layers");
  bad("string layers", R"({"model_type":"whisper","d_model":8,"encoder_layers":"2","decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1})", "encoder_layers");
  bad("heads do not divide d_model", R"({"model_type":"whisper","d_model":10,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":4,"decoder_attention_heads":2})", "multiple");
  bad("absurd d_model", R"({"model_type":"whisper","d_model":2000000000,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1})", "d_model");
  bad("zero layers", R"({"model_type":"whisper","d_model":8,"encoder_layers":0,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1})", "encoder_layers");
  bad("source positions above the GPU attention limit", R"({"model_type":"whisper","d_model":8,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1,"max_source_positions":4000})", "max_source_positions");
  bad("silu activation", R"({"model_type":"whisper","d_model":8,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":1,"decoder_attention_heads":1,"activation_function":"silu"})", "activation_function");
  bad("head size above 128", R"({"model_type":"whisper","d_model":512,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2})", "head size");
  bad("truncated json", R"({"model_type":"whisper","d_model":)", "");
  check(throws_with([&] { nn::read_whisper_config("/nonexistent/whisper"); }, ""), "config error: missing folder");
  nn::WhisperConfig bc = c;
  bc.decode_ctx = 0;
  check(throws_with([&] { nn::build_whisper_decode_step(bc); }, "decode_ctx"), "decode graph without a cache length is refused");
  bc.decode_ctx = c.max_target + 1;
  check(throws_with([&] { nn::build_whisper_decode_step(bc); }, "decode_ctx"), "decode graph with a cache longer than the position table is refused");
  bc = c; bc.batch = 0;
  check(throws_with([&] { nn::build_whisper_encoder(bc); }, "batch"), "batch 0 is refused");
}

// ---- 2. graphs against transformers --------------------------------------------------------------------------------------------
static void test_sinusoids(const wfx::Golden& gold) {
  // transformers computes the table in float32 (exp / product / sin in single precision), this engine in double and rounds once: the
  // difference is the float32 error of the reference, about 1e-6 for angles up to 40 rad
  const Tensor ref = gold.tensor("sinusoids"), mine = nn::whisper_sinusoids(40, 64);
  double worst = 0;
  for (size_t i = 0; i < ref.numel(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(mine[i]) - ref[i]));
  check(mine.shape() == ref.shape() && worst < 1e-5, fmt("sinusoid table == transformers' sinusoids(40, 64): max abs diff %.1e", worst));
  bool a = false, b = false;
  try { nn::whisper_sinusoids(0, 64); } catch (const std::invalid_argument&) { a = true; }
  try { nn::whisper_sinusoids(4, 3); } catch (const std::invalid_argument&) { b = true; }
  check(a && b, "sinusoids: bad sizes throw");
  const Tensor big = nn::whisper_sinusoids(1500, 384);
  bool fin = true;
  for (size_t i = 0; i < big.numel(); ++i) fin = fin && std::isfinite(big[i]) && std::fabs(big[i]) <= 1.0f;
  check(fin, "sinusoids at the real size are finite and within [-1, 1]");
}

static void test_encoder_and_cross(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  c.batch = 2;
  nn::WhisperEncoder enc = nn::build_whisper_encoder(c);
  Executor ex(compile(enc.g, enc.out, {}, 16, false));
  load_params(ex, st, c, enc.g, enc.params);
  ex.set_input(enc.mel, gold.tensor("mel"));
  const double t0 = now_ms();
  ex.run();
  const Tensor ref = gold.tensor("encoder_out");
  const double e = wfx::scaled_err(ex.value(enc.out), ref.data(), ref.numel());
  check(e < 2e-4, fmt("encoder hidden states == transformers (batch 2): scaled max err %.1e (%.0f ms)", e, now_ms() - t0));

  nn::WhisperConfig c1 = c;
  c1.batch = 1;
  nn::WhisperEncoder e1 = nn::build_whisper_encoder(c1);
  Executor x1(compile(e1.g, e1.out, {}, 16, false));
  load_params(x1, st, c1, e1.g, e1.params);
  double worst = 0;
  for (int b = 0; b < 2; ++b) {
    Tensor mel1({1, 80, 80});
    const Tensor m = wfx::mel_of_batch(gold, b);
    std::copy(m.data(), m.data() + m.numel(), mel1.data());
    x1.set_input(e1.mel, mel1);
    x1.run();
    const Tensor r = rows_of(ref, b * 40, 40);
    worst = std::max(worst, wfx::scaled_err(x1.value(e1.out), r.data(), r.numel()));
  }
  check(worst < 2e-4, fmt("encoder hidden states == transformers (batch 1, both windows): %.1e", worst));

  nn::WhisperCrossKv kv = nn::build_whisper_cross_kv(c);
  std::vector<int> extra(kv.v);
  extra.insert(extra.end(), kv.k.begin() + 1, kv.k.end());
  Executor xk(compile(kv.g, kv.k[0], extra, 16, false));
  load_params(xk, st, c, kv.g, kv.params);
  xk.set_input(kv.enc, ref);
  xk.run();
  double wk = 0;
  for (int l = 0; l < c.dec_layers; ++l) {
    const Tensor rk = gold.tensor("cross_k." + std::to_string(l)), rv = gold.tensor("cross_v." + std::to_string(l));
    wk = std::max({wk, wfx::scaled_err(xk.value(kv.k[static_cast<size_t>(l)]), rk.data(), rk.numel()), wfx::scaled_err(xk.value(kv.v[static_cast<size_t>(l)]), rv.data(), rv.numel())});
  }
  check(wk < 2e-4, fmt("cross-attention K / V of every decoder layer == transformers: %.1e", wk));
}

static double ce_loss(const float* logits, int64_t rows, int64_t vocab, const std::vector<int>& labels) {
  double sum = 0;
  int n = 0;
  for (int64_t r = 0; r < rows; ++r) {
    if (labels[static_cast<size_t>(r)] < 0) continue;
    double mx = -1e30;
    for (int64_t v = 0; v < vocab; ++v) mx = std::max<double>(mx, logits[r * vocab + v]);
    double z = 0;
    for (int64_t v = 0; v < vocab; ++v) z += std::exp(logits[r * vocab + v] - mx);
    sum += mx + std::log(z) - logits[r * vocab + labels[static_cast<size_t>(r)]];
    ++n;
  }
  return sum / std::max(1, n);
}

static void test_teacher_forced(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  c.batch = 2;
  c.dec_len = 10;
  nn::WhisperDecoder dec = nn::build_whisper_decoder(c, true);
  Executor ex(compile(dec.g, dec.loss, {dec.logits, dec.hidden}, 16, false));
  load_params(ex, st, c, dec.g, dec.params);
  ex.set_input(dec.enc, gold.tensor("encoder_out"));
  const Tensor ids = gold.tensor("dec_ids");
  ex.set_input(dec.ids, [&] { Tensor t({20}); std::copy(ids.data(), ids.data() + 20, t.data()); return t; }());
  std::vector<int> labels(20);
  Tensor lab({20});
  for (int i = 0; i < 20; ++i) {
    labels[static_cast<size_t>(i)] = (i % 10 == 9) ? -1 : static_cast<int>(ids[static_cast<size_t>(i) + 1]);  // next token, last position ignored
    lab[static_cast<size_t>(i)] = static_cast<float>(labels[static_cast<size_t>(i)]);
  }
  ex.set_input(dec.labels, lab);
  ex.run();
  const Tensor rl = gold.tensor("dec_logits"), rh = gold.tensor("dec_hidden");
  const double el = wfx::scaled_err(ex.value(dec.logits), rl.data(), rl.numel()), eh = wfx::scaled_err(ex.value(dec.hidden), rh.data(), rh.numel());
  check(eh < 2e-4, fmt("teacher-forced decoder hidden states == transformers: %.1e", eh));
  check(el < 2e-4, fmt("teacher-forced decoder logits == transformers (batch 2, 10 tokens): %.1e", el));
  const double want = ce_loss(rl.data(), 20, 96, labels), got = ex.loss();
  check(std::fabs(want - got) < 2e-4 * std::max(1.0, std::fabs(want)), fmt("decoder loss (ignored labels) == cross entropy of transformers' logits: %.5f vs %.5f", got, want));
}

// ---- 3. KV-cache decoding == full recomputation -------------------------------------------------------------------------------
static void test_kv_decode(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  c.decode_ctx = c.max_target;
  nn::WhisperDecodeStep ds = nn::build_whisper_decode_step(c);
  Executor ex(compile(ds.g, ds.logits, {}, 16, false));
  load_params(ex, st, c, ds.g, ds.params);
  nn::WhisperConfig fc = c;
  fc.batch = 2; fc.dec_len = 10;
  nn::WhisperDecoder full = nn::build_whisper_decoder(fc);
  Executor fx(compile(full.g, full.logits, {}, 16, false));
  load_params(fx, st, fc, full.g, full.params);
  fx.set_input(full.enc, gold.tensor("encoder_out"));
  const Tensor ids = gold.tensor("dec_ids");
  { Tensor t({20}); std::copy(ids.data(), ids.data() + 20, t.data()); fx.set_input(full.ids, t); }
  fx.run();
  const Tensor ref = gold.tensor("dec_logits");
  double worst_full = 0, worst_ref = 0;
  // both windows one after the other through the SAME executor: the cache of the first sequence is still there when the second starts
  for (int b = 0; b < 2; ++b) {
    for (int l = 0; l < c.dec_layers; ++l) {
      ex.set_input(ds.xk[static_cast<size_t>(l)], rows_of(gold.tensor("cross_k." + std::to_string(l)), b * 40, 40));
      ex.set_input(ds.xv[static_cast<size_t>(l)], rows_of(gold.tensor("cross_v." + std::to_string(l)), b * 40, 40));
    }
    for (int t = 0; t < 10; ++t) {
      Tensor id1({1}, ids[static_cast<size_t>(b * 10 + t)]), pos({1}, static_cast<float>(t));
      ex.set_input(ds.ids, id1);
      ex.set_input(ds.pos, pos);
      ex.run();
      const size_t row = static_cast<size_t>(b * 10 + t) * 96;
      worst_full = std::max(worst_full, wfx::scaled_err(ex.value(ds.logits), fx.value(full.logits) + row, 96));
      worst_ref = std::max(worst_ref, wfx::scaled_err(ex.value(ds.logits), ref.data() + row, 96));
    }
  }
  check(worst_full < 1e-4, fmt("incremental KV decoding == full recompute of this engine at every step (20 steps): %.1e", worst_full));
  check(worst_ref < 2e-4, fmt("incremental KV decoding == transformers logits at every step: %.1e", worst_ref));
}

// ---- 4. greedy generation ------------------------------------------------------------------------------------------------------------
static void test_greedy(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  const nn::WhisperTokens tokens = nn::read_whisper_tokens(gold.model_dir(), c);
  const nn::WhisperRules rules = nn::make_whisper_rules(tokens, c.vocab);
  check(tokens.sot == gold.sot && tokens.eos == gold.eos && tokens.notimestamps == gold.notimestamps && tokens.suppress == gold.suppress &&
            tokens.begin_suppress == gold.begin_suppress && tokens.multilingual && tokens.lang_to_id.size() == 2,
        "special tokens, suppress lists and languages are read from generation_config.json");

  nn::WhisperConfig ec = c;
  ec.batch = 1;
  nn::WhisperEncoder enc = nn::build_whisper_encoder(ec);
  Executor ex_enc(compile(enc.g, enc.out, {}, 16, false));
  load_params(ex_enc, st, ec, enc.g, enc.params);
  nn::WhisperCrossKv kv = nn::build_whisper_cross_kv(ec);
  std::vector<int> extra(kv.v);
  extra.insert(extra.end(), kv.k.begin() + 1, kv.k.end());
  Executor ex_kv(compile(kv.g, kv.k[0], extra, 16, false));
  load_params(ex_kv, st, ec, kv.g, kv.params);
  nn::WhisperConfig dc = c;
  dc.decode_ctx = c.max_target;
  nn::WhisperDecodeStep ds = nn::build_whisper_decode_step(dc);
  Executor ex_dec(compile(ds.g, ds.logits, {}, 16, false));
  load_params(ex_dec, st, dc, ds.g, ds.params);

  // full-recompute reference: one decoder graph per length
  std::map<int, std::unique_ptr<Executor>> full;
  std::map<int, nn::WhisperDecoder> full_m;
  auto full_logits_last = [&](const std::vector<int>& toks, const Tensor& enc_h) -> std::vector<float> {
    const int L = static_cast<int>(toks.size());
    if (!full.count(L)) {
      nn::WhisperConfig fc = c;
      fc.batch = 1; fc.dec_len = L;
      full_m.emplace(L, nn::build_whisper_decoder(fc));
      nn::WhisperDecoder& m = full_m.at(L);
      full[L] = std::make_unique<Executor>(compile(m.g, m.logits, {}, 16, false));
      load_params(*full[L], st, fc, m.g, m.params);
    }
    nn::WhisperDecoder& m = full_m.at(L);
    Tensor ids({L});
    for (int i = 0; i < L; ++i) ids[static_cast<size_t>(i)] = static_cast<float>(toks[static_cast<size_t>(i)]);
    full[L]->set_input(m.ids, ids);
    full[L]->set_input(m.enc, enc_h);
    full[L]->run();
    const float* p = full[L]->value(m.logits) + static_cast<size_t>(L - 1) * static_cast<size_t>(c.vocab);
    return std::vector<float>(p, p + c.vocab);
  };

  int ok_kv = 0, ok_full = 0, eos_cases = 0;
  size_t steps_total = 0;
  for (const wfx::Gen& g : gold.gens) {
    ex_enc.set_input(enc.mel, gold.tensor(g.mel));
    ex_enc.run();
    Tensor enc_h({c.max_source, c.d_model});
    std::copy(ex_enc.value(enc.out), ex_enc.value(enc.out) + enc_h.numel(), enc_h.data());
    ex_kv.set_input(kv.enc, enc_h);
    ex_kv.run();
    for (int l = 0; l < c.dec_layers; ++l) {
      Tensor k({c.max_source, c.d_model}), v({c.max_source, c.d_model});
      std::copy(ex_kv.value(kv.k[static_cast<size_t>(l)]), ex_kv.value(kv.k[static_cast<size_t>(l)]) + k.numel(), k.data());
      std::copy(ex_kv.value(kv.v[static_cast<size_t>(l)]), ex_kv.value(kv.v[static_cast<size_t>(l)]) + v.numel(), v.data());
      ex_dec.set_input(ds.xk[static_cast<size_t>(l)], k);
      ex_dec.set_input(ds.xv[static_cast<size_t>(l)], v);
    }
    std::vector<float> lg(static_cast<size_t>(c.vocab));
    size_t steps = 0;
    auto step = [&](int tok, int pos) -> const float* {
      ex_dec.set_input(ds.ids, Tensor({1}, static_cast<float>(tok)));
      ex_dec.set_input(ds.pos, Tensor({1}, static_cast<float>(pos)));
      ex_dec.run();
      ++steps;
      return ex_dec.value(ds.logits);
    };
    const nn::WhisperDecodeResult r = nn::whisper_greedy_decode(rules, g.prompt, g.max_new, c.max_target, step);
    ok_kv += r.tokens == g.tokens && r.stopped_by_eos == g.stopped_by_eos && r.hit_limit == !g.stopped_by_eos;
    steps_total += steps;
    // explicit loop with full recomputation (what scripts/make_whisper_fixture.py does in PyTorch)
    std::vector<int> toks = g.prompt, mine;
    bool eos = false;
    for (int n = 0; n < g.max_new; ++n) {
      const std::vector<float> l = full_logits_last(toks, enc_h);
      const int t = nn::whisper_pick(l.data(), rules, n == 0);
      if (t == tokens.eos) { eos = true; break; }
      toks.push_back(t);
      mine.push_back(t);
    }
    ok_full += mine == g.tokens && eos == g.stopped_by_eos;
    eos_cases += g.stopped_by_eos;
    if (r.tokens != g.tokens) {
      std::printf("   %s: KV decode gave", g.name.c_str());
      for (int t : r.tokens) std::printf(" %d", t);
      std::printf("  transformers:");
      for (int t : g.tokens) std::printf(" %d", t);
      std::printf("\n");
    }
  }
  const int n = static_cast<int>(gold.gens.size());
  check(n >= 8 && eos_cases >= 2 && eos_cases < n, fmt("fixture has %.0f generations (eos stops: %.0f)", n, eos_cases));
  check(ok_kv == n, fmt("greedy KV-cache decoding == transformers generate(): %.0f of %.0f generations identical", ok_kv, n));
  check(ok_full == n, fmt("greedy full-recompute loop == transformers generate(): %.0f of %.0f generations identical", ok_full, n));
  check(steps_total > 0, fmt("decode steps run: %.0f", static_cast<double>(steps_total)));

  // the prompts come from whisper_prefix
  std::vector<int> ar = nn::whisper_prefix(tokens, "ar", "transcribe"), en = nn::whisper_prefix(tokens, "English", "translate");
  bool prompts = false, prompts2 = false;
  for (const wfx::Gen& g : gold.gens) {
    prompts = prompts || (g.name == "multilingual_ar_transcribe" && g.prompt == ar);
    prompts2 = prompts2 || (g.name == "multilingual_en_translate" && g.prompt == en);
  }
  check(prompts && prompts2, "whisper_prefix(ar, transcribe) / (English, translate) are the prompts of the transformers generations");
  nn::WhisperTokens eng = tokens;
  eng.multilingual = false;
  bool eo = false;
  for (const wfx::Gen& g : gold.gens) eo = eo || (g.name == "english_only" && g.prompt == nn::whisper_prefix(eng, "", "transcribe"));
  check(eo, "English-only prompt is <|startoftranscript|> <|notimestamps|>");
}

// ---- 5. tokens, rules, decode driver -----------------------------------------------------------------------------------------------
static void test_rules_and_driver() {
  nn::WhisperTokens t;
  t.sot = 8; t.eos = 9; t.notimestamps = 7; t.transcribe = 6; t.translate = 5; t.multilingual = true;
  t.lang_to_id = {{"en", 1}, {"ar", 2}, {"fr", 3}};
  t.suppress = {4}; t.begin_suppress = {0, t.eos};
  const nn::WhisperRules r = nn::make_whisper_rules(t, 10);
  std::vector<float> lg(10, 0.0f);
  lg[4] = 5; lg[2] = 3; lg[3] = 3;
  check(nn::whisper_pick(lg.data(), r, false) == 2, "pick: suppressed token skipped, a tie goes to the lowest id");
  lg[0] = 10; lg[9] = 20;
  check(nn::whisper_pick(lg.data(), r, false) == 9 && nn::whisper_pick(lg.data(), r, true) == 2, "pick: begin_suppress_tokens apply to the first step only");
  lg[1] = std::nanf("");
  check(throws_with([&] { nn::whisper_pick(lg.data(), r, false); }, "NaN"), "pick: NaN logits are an error");
  nn::WhisperTokens all = t;
  all.suppress.clear();
  for (int i = 0; i < 10; ++i) all.suppress.push_back(i);
  const nn::WhisperRules ra = nn::make_whisper_rules(all, 10);
  std::vector<float> z(10, 0.0f);
  check(throws_with([&] { nn::whisper_pick(z.data(), ra, false); }, "every token is suppressed"), "pick: everything suppressed is an error");
  nn::WhisperTokens oob = t;
  oob.suppress = {10};
  check(throws_with([&] { nn::make_whisper_rules(oob, 10); }, "outside"), "rules: suppressed id outside the vocabulary");

  std::vector<float> l2(10, 0.0f);
  l2[3] = 1; l2[1] = 0.5f;
  check(nn::whisper_detect_language(l2.data(), t, 10) == "fr", "language detection: highest language-token logit wins");
  l2[3] = 0.5f;
  check(nn::whisper_detect_language(l2.data(), t, 10) == "en", "language detection: tie goes to the lowest token id");
  nn::WhisperTokens nolang = t;
  nolang.lang_to_id.clear();
  check(throws_with([&] { nn::whisper_detect_language(l2.data(), nolang, 10); }, "no language tokens"), "language detection: none available");

  check(nn::whisper_language_code("Arabic") == "ar" && nn::whisper_language_code(" AR ") == "ar" && nn::whisper_language_code("mandarin") == "zh" &&
            nn::whisper_language_code("Castilian") == "es" && nn::whisper_language_code("yue") == "yue" && nn::whisper_language_code("klingon").empty() &&
            nn::whisper_language_code("").empty(),
        "language names, codes and aliases");
  check(throws_with([&] { nn::whisper_prefix(t, "klingon", "transcribe"); }, "unknown language") && throws_with([&] { nn::whisper_prefix(t, "de", "transcribe"); }, "no token") &&
            throws_with([&] { nn::whisper_prefix(t, "ar", "dictate"); }, "task") && throws_with([&] { nn::whisper_prefix(t, "", "transcribe"); }, "unknown language"),
        "prefix errors: unknown language, language without a token, bad task, no language on a multilingual model");
  check(nn::whisper_prefix(t, "ar", "translate") == std::vector<int>({8, 2, 5, 7}) && nn::whisper_prefix(t, "ar", "") == std::vector<int>({8, 2, 6, 7}),
        "prefix: <sot> <lang> <task> <notimestamps>, transcribe by default");
  nn::WhisperTokens en_only = t;
  en_only.multilingual = false;
  check(throws_with([&] { nn::whisper_prefix(en_only, "ar", "transcribe"); }, "English-only") && throws_with([&] { nn::whisper_prefix(en_only, "en", "translate"); }, "English-only") &&
            nn::whisper_prefix(en_only, "english", "transcribe") == std::vector<int>({8, 7}),
        "prefix: an English-only checkpoint accepts English / transcribe only");

  // driver: logits that make the token sequence 3, 2, 3, then eos; the step function counts calls and checks the positions
  std::vector<std::vector<float>> script = {{}, {}, {}, {}};
  const int seq[] = {3, 2, 3, 9};
  for (int i = 0; i < 4; ++i) { script[static_cast<size_t>(i)].assign(10, 0.0f); script[static_cast<size_t>(i)][static_cast<size_t>(seq[i])] = 1.0f; }
  std::vector<int> fed_tok, fed_pos;
  // the logits returned after call c (1-based, c >= 2 = after the prompt) are script[c - 2]
  auto mk = [&](std::vector<int>* tk, std::vector<int>* ps) {
    return [&, tk, ps](int tok, int pos) -> const float* {
      tk->push_back(tok); ps->push_back(pos);
      const size_t c = tk->size();
      return script[c < 2 ? 0 : std::min<size_t>(c - 2, 3)].data();
    };
  };
  const std::vector<int> prompt = {8, 7};
  nn::WhisperDecodeResult d = nn::whisper_greedy_decode(r, prompt, 10, 24, mk(&fed_tok, &fed_pos));
  check(d.tokens == std::vector<int>({3, 2, 3}) && d.stopped_by_eos && !d.hit_limit && !d.cancelled, "driver: stops on the end token and drops it");
  check(fed_tok == std::vector<int>({8, 7, 3, 2, 3}) && fed_pos == std::vector<int>({0, 1, 2, 3, 4}), "driver: prompt then each token fed back at the next position");
  fed_tok.clear(); fed_pos.clear();
  d = nn::whisper_greedy_decode(r, prompt, 2, 24, mk(&fed_tok, &fed_pos));
  check(d.tokens == std::vector<int>({3, 2}) && d.hit_limit && !d.stopped_by_eos && fed_tok.size() == 3, "driver: max_new reached, the last token is not fed back");
  fed_tok.clear(); fed_pos.clear();
  d = nn::whisper_greedy_decode(r, prompt, 10, 4, mk(&fed_tok, &fed_pos));  // cache of 4 positions: prompt 2 + 3 tokens (the third is never fed)
  check(d.tokens.size() == 3 && d.hit_limit && fed_pos.back() == 3, "driver: the cache length bounds the generated tokens");
  fed_tok.clear(); fed_pos.clear();
  int seen = 0;
  d = nn::whisper_greedy_decode(r, prompt, 10, 24, mk(&fed_tok, &fed_pos), [&](int) { return ++seen < 2; });
  check(d.cancelled && d.tokens.size() == 2 && !d.hit_limit, "driver: on_token returning false stops after that token");
  bool inv = false;
  try { nn::whisper_greedy_decode(r, {}, 3, 24, mk(&fed_tok, &fed_pos)); } catch (const std::invalid_argument&) { inv = true; }
  bool inv2 = false;
  try { nn::whisper_greedy_decode(r, {1, 2, 3}, 3, 2, mk(&fed_tok, &fed_pos)); } catch (const std::invalid_argument&) { inv2 = true; }
  check(inv && inv2, "driver: empty prompt and a cache shorter than the prompt are refused");
  fed_tok.clear(); fed_pos.clear();
  d = nn::whisper_greedy_decode(r, prompt, 0, 24, mk(&fed_tok, &fed_pos));
  check(d.tokens.empty() && fed_tok.size() == 2, "driver: max_new 0 only feeds the prompt");
}

static void test_token_parsing(const wfx::Golden& gold) {
  const nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  const std::string gen = io::read_file(gold.model_dir() + "/generation_config.json"), cfg = io::read_file(gold.model_dir() + "/config.json");
  nn::WhisperTokens t = nn::parse_whisper_tokens(gen, cfg, c);
  check(t.lang_to_id.at("ar") == 92 && t.lang_to_id.at("en") == 91 && t.transcribe == 94 && t.translate == 93 && t.notimestamps == 95, "generation_config.json: languages, tasks, notimestamps");
  // no generation_config.json: ids from config.json, specials from the tokenizer lookup
  const std::map<std::string, int> vocab = {{"<|startoftranscript|>", 90}, {"<|endoftext|>", 89}, {"<|notimestamps|>", 95}, {"<|transcribe|>", 94}, {"<|translate|>", 93}, {"<|en|>", 91}, {"<|ar|>", 92}};
  auto lookup = [&](const std::string& s) { auto it = vocab.find(s); return it == vocab.end() ? -1 : it->second; };
  const nn::WhisperTokens t2 = nn::parse_whisper_tokens("", cfg, c, lookup);
  check(t2.sot == 90 && t2.eos == 89 && t2.notimestamps == 95 && t2.lang_to_id.size() == 2 && t2.lang_to_id.at("ar") == 92 && t2.suppress == gold.suppress && t2.multilingual,
        "without generation_config.json: config.json + tokenizer lookup give the same tokens");
  // an English-only checkpoint: no languages, no tasks
  const std::string en_gen = R"({"is_multilingual":false,"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95})";
  const nn::WhisperTokens t3 = nn::parse_whisper_tokens(en_gen, "{}", c);
  check(!t3.multilingual && t3.lang_to_id.empty() && nn::whisper_prefix(t3, "", "transcribe") == std::vector<int>({90, 95}), "English-only generation_config.json");
  auto bad = [&](const std::string& what, const std::string& g, const std::string& needle) {
    check(throws_with([&] { nn::parse_whisper_tokens(g, cfg.empty() ? "{}" : "{}", c); }, needle), "tokens error: " + what);
  };
  bad("not an object", "[1]", "not a JSON object");
  bad("no start token", R"({"eos_token_id":89,"no_timestamps_token_id":95,"is_multilingual":false})", "startoftranscript");
  bad("no end token", R"({"decoder_start_token_id":90,"no_timestamps_token_id":95,"is_multilingual":false})", "end token");
  bad("no notimestamps", R"({"decoder_start_token_id":90,"eos_token_id":89,"is_multilingual":false})", "notimestamps");
  bad("id outside the vocabulary", R"({"decoder_start_token_id":9000,"eos_token_id":89,"no_timestamps_token_id":95})", "outside the vocabulary");
  bad("negative id", R"({"decoder_start_token_id":-3,"eos_token_id":89,"no_timestamps_token_id":95})", "non-negative");
  bad("string id", R"({"decoder_start_token_id":"90","eos_token_id":89,"no_timestamps_token_id":95})", "non-negative integer");
  bad("suppress entry outside the vocabulary", R"({"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95,"is_multilingual":false,"suppress_tokens":[1,500]})", "suppress_tokens");
  bad("suppress is not a list", R"({"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95,"is_multilingual":false,"suppress_tokens":3})", "list of token ids");
  bad("multilingual without languages", R"({"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95,"is_multilingual":true})", "lang_to_id");
  bad("multilingual without tasks", R"({"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95,"lang_to_id":{"<|en|>":91}})", "task_to_id");
  bad("language id outside the vocabulary", R"({"decoder_start_token_id":90,"eos_token_id":89,"no_timestamps_token_id":95,"lang_to_id":{"<|en|>":91000},"task_to_id":{"transcribe":94,"translate":93}})", "lang_to_id");
}

// ---- 6. loader ---------------------------------------------------------------------------------------------------------------------------
static std::string tmp_dir() {
  const std::string d = (std::filesystem::temp_directory_path() / ("aic_whisper_test_" + std::to_string(std::random_device{}()))).string();
  std::filesystem::create_directories(d);
  return d;
}

static void test_loader(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  const nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  nn::WhisperEncoder enc = nn::build_whisper_encoder(c);
  nn::WhisperDecodeStep ds = [&] { nn::WhisperConfig d = c; d.decode_ctx = 24; return nn::build_whisper_decode_step(d); }();
  std::vector<std::pair<std::string, Tensor>> all;
  for (const auto& [name, info] : st.tensors()) { (void)info; all.emplace_back(name, st.load(name)); }
  check(all.size() > 40, fmt("checkpoint has %.0f tensors", static_cast<double>(all.size())));
  const std::string dir = tmp_dir();
  auto write = [&](const std::string& file, const std::vector<std::pair<std::string, Tensor>>& t) { io::write_safetensors(dir + "/" + file, t); return io::SafetensorsFile(dir + "/" + file); };
  auto loads = [&](const io::SafetensorsFile& f, const nn::WhisperEncoder& m) {
    int n = 0;
    nn::load_whisper_params(f, c, m.g, m.params, [&](int, Tensor&&) { ++n; });
    return n == static_cast<int>(m.params.size());
  };
  check(loads(st, enc), "loader: every encoder parameter found");
  // without the "model." prefix (a WhisperModel checkpoint)
  std::vector<std::pair<std::string, Tensor>> stripped;
  for (const auto& [name, t] : all) stripped.emplace_back(name.compare(0, 6, "model.") == 0 ? name.substr(6) : name, t);
  check(loads(write("stripped.safetensors", stripped), enc), "loader: names without the leading \"model.\" are accepted");
  // missing tensor
  std::vector<std::pair<std::string, Tensor>> missing;
  for (const auto& [name, t] : all) if (name != "model.decoder.layers.1.fc1.bias") missing.emplace_back(name, t);
  const io::SafetensorsFile fm = write("missing.safetensors", missing);
  check(throws_with([&] { nn::load_whisper_params(fm, c, ds.g, ds.params, [](int, Tensor&&) {}); }, "decoder.layers.1.fc1.bias"), "loader: a missing tensor is named in the error");
  // wrong shape
  std::vector<std::pair<std::string, Tensor>> wrong = all;
  for (auto& [name, t] : wrong) if (name == "model.encoder.conv1.weight") t = Tensor({64, 80, 5});
  const io::SafetensorsFile fw = write("wrong.safetensors", wrong);
  check(throws_with([&] { nn::load_whisper_params(fw, c, enc.g, enc.params, [](int, Tensor&&) {}); }, "conv1.weight"), "loader: a shape that differs from config.json is named in the error");
  // encoder positions missing: the fixed sinusoids
  std::vector<std::pair<std::string, Tensor>> nopos;
  for (const auto& [name, t] : all) if (name != "model.encoder.embed_positions.weight") nopos.emplace_back(name, t);
  const io::SafetensorsFile fn = write("nopos.safetensors", nopos);
  Tensor got;
  nn::load_whisper_params(fn, c, enc.g, enc.params, [&](int node, Tensor&& t) { if (node == enc.params.at("model.encoder.embed_positions.weight")) got = std::move(t); });
  const Tensor sin = nn::whisper_sinusoids(40, 64);
  check(got.shape() == sin.shape() && wfx::scaled_err(got.data(), sin.data(), sin.numel()) < 1e-7, "loader: a missing encoder.embed_positions falls back to the sinusoid table");
  // untied head: proj_out.weight
  nn::WhisperConfig uc = c;
  uc.tie_embeddings = false;
  uc.decode_ctx = 24;
  nn::WhisperDecodeStep us = nn::build_whisper_decode_step(uc);
  check(us.params.count("proj_out.weight") == 1 && ds.params.count("proj_out.weight") == 0, "decode graph: tied head shares embed_tokens, untied head has proj_out.weight");
  int got_head = 0;
  nn::load_whisper_params(st, uc, us.g, us.params, [&](int node, Tensor&&) { got_head += node == us.params.at("proj_out.weight"); });
  check(got_head == 1, "loader: an untied head without proj_out.weight in the file falls back to embed_tokens");
  // dtype: fp16 / bf16 files load through the safetensors reader
  std::filesystem::remove_all(dir);
}

// ---- 7. fuzz: untrusted files ----------------------------------------------------------------------------------------------------------
static void test_fuzz(const wfx::Golden& gold, const io::SafetensorsFile& st) {
  std::mt19937 rng(20260);
  const std::string cfg = io::read_file(gold.model_dir() + "/config.json"), gen = io::read_file(gold.model_dir() + "/generation_config.json");
  const nn::WhisperConfig c = nn::read_whisper_config(gold.model_dir());
  auto mutate = [&](std::string s) {
    const int n = 1 + static_cast<int>(rng() % 4);
    for (int k = 0; k < n && !s.empty(); ++k) {
      const size_t pos = rng() % s.size();
      switch (rng() % 6) {
        case 0: s[pos] = static_cast<char>(rng()); break;
        case 1: s.erase(pos, 1 + rng() % 8); break;
        case 2: s.insert(pos, std::string(1 + rng() % 3, "{}[]\":,-.0123456789eE"[rng() % 21])); break;
        case 3: s.resize(pos); break;
        case 4: { const char* big[] = {"99999999999", "-1", "1e400", "0.5", "null", "[]", "{}", "\"x\""}; s.replace(pos, 1 + rng() % 3, big[rng() % 8]); break; }
        default: s[pos] = static_cast<char>('0' + rng() % 10); break;
      }
    }
    return s;
  };
  int cfg_ok = 0, cfg_err = 0, gen_ok = 0, gen_err = 0, other = 0;
  for (int i = 0; i < 3000; ++i) {
    const std::string m = mutate(cfg);
    try { const nn::WhisperConfig v = nn::parse_whisper_config(m); ++cfg_ok; nn::validate_whisper_config(v); } catch (const std::runtime_error&) { ++cfg_err; } catch (...) { ++other; }
    const std::string g = mutate(gen);
    try { const nn::WhisperTokens t = nn::parse_whisper_tokens(g, cfg, c); nn::make_whisper_rules(t, c.vocab); ++gen_ok; } catch (const std::runtime_error&) { ++gen_err; } catch (...) { ++other; }
  }
  check(other == 0 && cfg_err > 100 && gen_err > 100, fmt("3000 mutated config.json / generation_config.json: %.0f parsed, errors only runtime_error", cfg_ok + gen_ok));
  std::printf("      config: %d parsed, %d refused; generation config: %d parsed, %d refused\n", cfg_ok, cfg_err, gen_ok, gen_err);
  // hostile configs that parse must also build graphs that are not absurd (validate caps every dimension)
  const char* hostile[] = {R"({"model_type":"whisper","d_model":8192,"encoder_layers":128,"decoder_layers":128,"encoder_attention_heads":128,"decoder_attention_heads":128,"encoder_ffn_dim":65536,"decoder_ffn_dim":65536,"vocab_size":4000000})",
                           R"({"model_type":"whisper","d_model":2,"encoder_layers":1,"decoder_layers":1,"encoder_attention_heads":2,"decoder_attention_heads":2,"max_source_positions":1})"};
  int built = 0;
  for (const char* h : hostile) {
    try { nn::WhisperConfig v = nn::parse_whisper_config(h); v.decode_ctx = 1; v.dec_len = 1; nn::WhisperEncoder e = nn::build_whisper_encoder(v); (void)e; nn::WhisperDecodeStep d = nn::build_whisper_decode_step(v); (void)d; ++built; } catch (const std::runtime_error&) {}
  }
  check(built >= 1, "extreme but valid configs build graphs without allocating weights");

  // safetensors: flipped / truncated files must give runtime_error from the reader or the loader, never a crash
  const std::string dir = tmp_dir();
  const std::string src = gold.model_dir() + "/model.safetensors";
  std::string bytes = io::read_file(src);
  nn::WhisperEncoder enc = nn::build_whisper_encoder(c);
  int survived = 0, rejected = 0, bad_type = 0;
  for (int i = 0; i < 300; ++i) {
    std::string m = bytes;
    switch (i % 3) {
      case 0: m.resize(rng() % m.size()); break;                                                      // truncated anywhere
      case 1: { uint64_t hl; std::memcpy(&hl, m.data(), 8); const size_t p = 8 + rng() % std::min<uint64_t>(hl, 2000); m[p] = static_cast<char>(rng()); break; }  // header byte
      default: { const size_t p = (rng() % 4 == 0) ? rng() % 8 : rng() % m.size(); m[p] = static_cast<char>(rng()); break; }  // anywhere (length field, data)
    }
    const std::string path = dir + "/f.safetensors";
    { FILE* f = std::fopen(path.c_str(), "wb"); std::fwrite(m.data(), 1, m.size(), f); std::fclose(f); }
    try {
      io::SafetensorsFile f(path);
      nn::load_whisper_params(f, c, enc.g, enc.params, [](int, Tensor&&) {});
      ++survived;
    } catch (const std::runtime_error&) { ++rejected; } catch (...) { ++bad_type; }
  }
  check(bad_type == 0 && rejected > 50, fmt("300 corrupted model.safetensors: %.0f refused with a readable error, the rest loads", rejected));
  (void)survived;
  std::filesystem::remove_all(dir);
  (void)st;
}

int main() {
  try {
    const wfx::Golden gold = wfx::load();
    const io::SafetensorsFile st(gold.model_dir() + "/model.safetensors");
    test_config(gold);
    test_sinusoids(gold);
    test_encoder_and_cross(gold, st);
    test_teacher_forced(gold, st);
    test_kv_decode(gold, st);
    test_greedy(gold, st);
    test_rules_and_driver();
    test_token_parsing(gold);
    test_loader(gold, st);
    test_fuzz(gold, st);
  } catch (const std::exception& e) {
    check(false, std::string("whisper test: ") + e.what());
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
