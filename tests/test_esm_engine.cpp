// engine/esm_engine (tokenise -> length buckets -> encoder graph -> pooling / windows -> masked-marginal scoring) on the CPU
// executor: against transformers' EsmForMaskedLM with random weights (tests/data/esm/*) and against itself (batch independence,
// truncation, windows, caches, refusal of bad input). Real pretrained checkpoints are not covered (no hub access).
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

#include "engine/esm_engine.h"
#include "esm_fixture.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
static double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}
static double max_diff(const Tensor& a, const Tensor& b) {
  if (a.numel() != b.numel()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < a.numel(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}

// ---- 1. transformers fixtures through the whole engine -----------------------------------------------------------------------------

static void fixture_tests(const char* name, bool want_marginal) {
  std::cout << "[engine vs transformers: " << name << "]\n";
  const Fixture fx = load(name);
  const std::string dir = model_folder(fx, name);
  const std::vector<std::string> vocab = fixture_vocab(fx.cfg.vocab);
  EsmOptions opt;
  opt.rows = 256;  // buckets 16 / 32 / 64 hold 16 / 8 / 4 rows: several runs and several graphs
  EsmEngine eng(dir, esm_cpu_backend(), opt);
  std::vector<std::string> texts;
  bool tokens_ok = true;
  for (const Case& c : fx.cases) {
    texts.push_back(text_of(c.ids, vocab));
    const std::vector<int> back = eng.encode_residues(texts.back());
    tokens_ok = tokens_ok && back == std::vector<int>(c.ids.begin() + 1, c.ids.end() - 1);
  }
  check(tokens_ok, "the fixture's ids are what the engine's tokenizer makes of the text built from them");
  const size_t H = static_cast<size_t>(fx.cfg.hidden);
  const auto mean = eng.embed(texts, nn::EsmPool::MeanResidues, true);
  const auto cls = eng.embed(texts, nn::EsmPool::Cls, false);
  double e_mean = 0, e_cls = 0, e_res = 0;
  bool shapes = mean.size() == fx.cases.size() && cls.size() == fx.cases.size();
  for (size_t i = 0; shapes && i < fx.cases.size(); ++i) {
    const Case& c = fx.cases[i];
    const size_t nres = static_cast<size_t>(c.len) - 2;
    shapes = shapes && mean[i].tokens == static_cast<int>(nres) && !mean[i].truncated && mean[i].residues.numel() == nres * H && mean[i].pooled.size() == H;
    e_mean = std::max(e_mean, max_abs_diff(mean[i].pooled.data(), c.mean, H));
    e_cls = std::max(e_cls, max_abs_diff(cls[i].pooled.data(), c.cls, H));
    if (shapes) e_res = std::max(e_res, max_abs_diff(mean[i].residues.data(), std::vector<float>(c.hidden.begin() + static_cast<std::ptrdiff_t>(H), c.hidden.end() - static_cast<std::ptrdiff_t>(H)), nres * H));
  }
  check(shapes, "one result per text, token counts, per-residue shape [tokens, hidden]");
  check(e_mean < 2e-4, "mean-over-residues vector equals transformers (max error " + std::to_string(e_mean) + ")");
  check(e_cls < 2e-4, "<cls> vector equals transformers (max error " + std::to_string(e_cls) + ")");
  check(e_res < 2e-4, "per-residue vectors equal transformers' hidden states (max error " + std::to_string(e_res) + ")");
  check(eng.stats().graphs_built >= 2 && eng.stats().runs >= 3, "mixed lengths used several bucket graphs (" + std::to_string(eng.stats().graphs_built) + " graphs, " + std::to_string(eng.stats().runs) + " runs)");
  if (!want_marginal) { fs::remove_all(dir); return; }

  // masked marginals and variant scores against transformers
  const std::string wt = text_of([&] { std::vector<int> v = {0}; v.insert(v.end(), fx.marginal.ids.begin(), fx.marginal.ids.end()); v.push_back(2); return v; }(), vocab);
  const Tensor lp = eng.masked_marginals(wt);
  const size_t V = static_cast<size_t>(fx.cfg.vocab), n = fx.marginal.ids.size();
  check(lp.rank() == 2 && lp.dim(0) == static_cast<int64_t>(n) && lp.dim(1) == static_cast<int64_t>(V), "masked marginals are [residues, vocab]");
  const double e_lp = max_abs_diff(lp.data(), fx.marginal.logp, n * V);
  check(e_lp < 5e-4, "masked marginals (log-softmax with one position masked) equal transformers (max error " + std::to_string(e_lp) + ")");
  double row_sum_err = 0;
  for (size_t p = 0; p < n; ++p) { double z = 0; for (size_t v = 0; v < V; ++v) z += std::exp(static_cast<double>(lp[p * V + v])); row_sum_err = std::max(row_sum_err, std::fabs(z - 1.0)); }
  check(row_sum_err < 1e-4, "every marginal row is a probability distribution");
  std::vector<std::string> variants;
  std::vector<double> want;
  const std::string letters = "LAGVSERTIDPKQNFYMHWC";  // ids 4..23 of the ESM-2 alphabet
  for (size_t p = 0; p < n; p += 3) {
    const int from = fx.marginal.ids[p];
    const int to = 4 + static_cast<int>((p * 7 + 3) % 20);
    variants.push_back(std::string(1, vocab[static_cast<size_t>(from)][0]) + std::to_string(p + 1) + std::string(1, vocab[static_cast<size_t>(to)][0]));
    want.push_back(static_cast<double>(fx.marginal.logp[p * V + static_cast<size_t>(to)]) - fx.marginal.logp[p * V + static_cast<size_t>(from)]);
  }
  // a double mutant is the sum of its parts
  const int f1 = fx.marginal.ids[1], f2 = fx.marginal.ids[4], t1 = 5, t2 = 9;
  variants.push_back(std::string(1, vocab[static_cast<size_t>(f1)][0]) + "2" + vocab[static_cast<size_t>(t1)] + ":" + vocab[static_cast<size_t>(f2)] + "5" + vocab[static_cast<size_t>(t2)]);
  want.push_back(static_cast<double>(fx.marginal.logp[1 * V + static_cast<size_t>(t1)]) - fx.marginal.logp[1 * V + static_cast<size_t>(f1)] + static_cast<double>(fx.marginal.logp[4 * V + static_cast<size_t>(t2)]) -
                 fx.marginal.logp[4 * V + static_cast<size_t>(f2)]);
  const std::vector<double> got = eng.score_variants(wt, variants);
  double e_sc = 0;
  for (size_t i = 0; i < want.size(); ++i) e_sc = std::max(e_sc, std::fabs(got[i] - want[i]));
  check(got.size() == want.size() && e_sc < 5e-4, "variant scores log p(mut) - log p(wt) (single and double mutants) equal transformers (max error " + std::to_string(e_sc) + ")");
  (void)letters;
  const std::string wrong = std::string(1, vocab[static_cast<size_t>(fx.marginal.ids[0])][0] == 'L' ? 'A' : 'L') + "1G";
  check(throws([&] { eng.score_variants(wt, {wrong}); }), "a variant whose wild-type letter is not the sequence's is refused");
  check(throws([&] { eng.score_variants(wt, {"A999G"}); }) && throws([&] { eng.score_variants(wt, {"A0G"}); }) && throws([&] { eng.score_variants(wt, {"nonsense"}); }), "positions beyond the sequence, 0 and malformed specs are refused");
  fs::remove_all(dir);
}

// ---- 2. engine behaviour on random models ------------------------------------------------------------------------------------------

static std::string tiny_model(const std::string& leaf, EsmRandomSpec spec) {
  const std::string d = scratch_dir(leaf);
  write_random_esm_model(d, spec);
  return d;
}

static void behaviour_tests() {
  std::cout << "[engine behaviour: batching, truncation, windows, options]\n";
  EsmRandomSpec spec;
  spec.hidden = 32; spec.layers = 2; spec.heads = 4; spec.inter = 64;
  const std::string dir = tiny_model("tiny", spec);
  EsmOptions opt;
  opt.max_tokens = 16;  // 14 residues per window
  opt.rows = 128;
  opt.buckets = {8};    // row lengths 8 and 16 (the limit is always a bucket)
  EsmEngine eng(dir, esm_cpu_backend(), opt);
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  auto seq = [&](size_t n, size_t salt) { std::string s; for (size_t i = 0; i < n; ++i) s.push_back(aa[(i * 7 + salt * 13 + i * i) % 20]); return s; };

  check(eng.dim() == 32 && eng.max_tokens() == 16 && eng.has_lm_head(), "dimension, row limit from options, lm head present");
  std::vector<std::string> texts = {seq(5, 1), seq(14, 2), seq(1, 3), seq(9, 4), seq(12, 5), seq(7, 6)};
  const auto together = eng.embed(texts);
  double worst = 0;
  for (size_t i = 0; i < texts.size(); ++i) worst = std::max(worst, max_diff(together[i].pooled, eng.embed({texts[i]})[0].pooled));
  check(worst < 2e-5, "a text embedded alone equals the same text inside a batch of mixed lengths (" + std::to_string(worst) + ")");
  std::vector<std::string> rev(texts.rbegin(), texts.rend());
  const auto reversed = eng.embed(rev);
  worst = 0;
  for (size_t i = 0; i < texts.size(); ++i) worst = std::max(worst, max_diff(together[i].pooled, reversed[texts.size() - 1 - i].pooled));
  check(worst < 2e-5, "results follow the input order, not the internal length order");
  const auto dup = eng.embed({texts[1], texts[1]});
  check(max_diff(dup[0].pooled, dup[1].pooled) == 0.0, "duplicate texts get identical vectors");
  check(max_diff(together[0].pooled, together[1].pooled) > 1e-3, "different texts get different vectors");

  // case folding, unknown letters, empty text
  const auto lower = eng.embed({"acdef", "ACDEF"});
  check(max_diff(lower[0].pooled, lower[1].pooled) == 0.0, "lower-case letters are folded to upper case");
  EsmOptions asis = opt;
  asis.uppercase = false;
  EsmEngine eng2(dir, esm_cpu_backend(), asis);
  check(eng2.embed({"acdef"})[0].tokens == 1, "without folding a lower-case word is one <unk>, like transformers");
  check(eng.embed({"AJ"})[0].tokens == 2 && eng.embed({"JJJ"})[0].tokens == 1, "an unknown letter is an <unk> token");
  const auto empty = eng.embed({""});
  bool finite = empty[0].tokens == 0 && empty[0].pooled.size() == 32;
  for (float v : empty[0].pooled) finite = finite && std::isfinite(v);
  check(finite, "an empty text has no residues and a finite (zero) vector");
  check(eng.embed({"<mask>A"})[0].tokens == 2, "<mask> inside a text is one token");

  // normalisation
  EsmOptions unit = opt;
  unit.normalize = true;
  EsmEngine eng3(dir, esm_cpu_backend(), unit);
  const auto un = eng3.embed(texts);
  bool norm_ok = true;
  for (const auto& e : un) { double s = 0; for (float v : e.pooled) s += static_cast<double>(v) * v; norm_ok = norm_ok && std::fabs(s - 1.0) < 1e-5; }
  check(norm_ok, "normalize gives unit-length vectors");

  // truncation (default): the first max_tokens-2 residues
  const std::string longer = seq(40, 9);
  const auto cut = eng.embed({longer}, nn::EsmPool::MeanResidues, true);
  const auto head14 = eng.embed({longer.substr(0, 14)}, nn::EsmPool::MeanResidues, true);
  check(cut[0].truncated && cut[0].tokens == 14 && cut[0].original_tokens == 40, "a longer text is truncated and says so");
  check(max_diff(cut[0].pooled, head14[0].pooled) < 1e-6 && max_diff(cut[0].residues, head14[0].residues) < 1e-6, "truncation keeps the first max_tokens - 2 residues, <cls> and <eos> stay");
  check(!head14[0].truncated, "a text that fits is not marked");

  // windows: stride 7 over 40 residues, window 14 -> starts 0 7 14 21 26; a residue's vector is the mean over the windows holding it
  EsmOptions win = opt;
  win.long_mode = EsmOptions::Long::Window;
  EsmEngine eng4(dir, esm_cpu_backend(), win);
  const auto w = eng4.embed({longer}, nn::EsmPool::MeanResidues, true);
  check(!w[0].truncated && w[0].tokens == 40 && w[0].residues.dim(0) == 40, "window mode embeds every residue");
  Tensor acc({40, 32}, 0.0f);
  std::vector<float> cnt(40, 0.0f);
  for (int start : {0, 7, 14, 21, 26}) {
    const auto part = eng.embed({longer.substr(static_cast<size_t>(start), 14)}, nn::EsmPool::MeanResidues, true);
    for (int r = 0; r < 14; ++r) { for (int h = 0; h < 32; ++h) acc[static_cast<size_t>(start + r) * 32 + static_cast<size_t>(h)] += part[0].residues[static_cast<size_t>(r) * 32 + static_cast<size_t>(h)]; cnt[static_cast<size_t>(start + r)] += 1; }
  }
  std::vector<float> mean_ref(32, 0.0f);
  for (int r = 0; r < 40; ++r) for (int h = 0; h < 32; ++h) { acc[static_cast<size_t>(r) * 32 + static_cast<size_t>(h)] /= cnt[static_cast<size_t>(r)]; mean_ref[static_cast<size_t>(h)] += acc[static_cast<size_t>(r) * 32 + static_cast<size_t>(h)] / 40.0f; }
  check(max_diff(acc, w[0].residues) < 2e-5, "windowed residue vectors are the mean over the overlapping windows containing them");
  check(max_diff(mean_ref, w[0].pooled) < 2e-5, "windowed pooled vector is the mean of those residue vectors");
  const auto wc = eng4.embed({longer}, nn::EsmPool::Cls);
  const auto first_cls = eng.embed({longer.substr(0, 14)}, nn::EsmPool::Cls);
  check(max_diff(wc[0].pooled, first_cls[0].pooled) < 1e-6, "windowed <cls> vector is the first window's");
  const auto fit = eng4.embed({texts[1]});
  check(max_diff(fit[0].pooled, together[1].pooled) < 2e-5, "a text that fits one window is not affected by window mode");

  // graph cache: a zero budget keeps only the graph in use
  EsmOptions nocache = opt;
  nocache.weight_budget_mb = 0;
  EsmEngine eng5(dir, esm_cpu_backend(), nocache);
  eng5.embed({seq(5, 1)});
  eng5.embed({seq(14, 1)});
  eng5.embed({seq(5, 1)});
  check(eng5.stats().graphs_built == 3, "with no cache budget alternating buckets rebuild their graphs (" + std::to_string(eng5.stats().graphs_built) + ")");
  EsmEngine eng6(dir, esm_cpu_backend(), opt);
  eng6.embed({seq(5, 1)});
  eng6.embed({seq(14, 1)});
  eng6.embed({seq(5, 1)});
  check(eng6.stats().graphs_built == 2, "with the default budget a graph is built once per bucket");

  // tag identifies model + settings
  check(eng.tag() != eng4.tag() && eng.tag() != eng3.tag() && eng.tag() != eng2.tag() && eng.tag() == EsmEngine(dir, esm_cpu_backend(), opt).tag(), "the tag changes with window mode, normalisation and folding, not between identical engines");

  // the tag also fingerprints the weights: same folder name and file size, other bytes -> other tag (no stale cached embeddings)
  {
    const std::string d3 = scratch_dir("tag_weights");
    for (const char* f : {"config.json", "vocab.txt", "model.safetensors"}) if (fs::exists(dir + "/" + f)) fs::copy_file(dir + "/" + f, d3 + "/" + f);
    const std::string before = EsmEngine(d3, esm_cpu_backend(), opt).tag();
    {
      std::fstream f(d3 + "/model.safetensors", std::ios::in | std::ios::out | std::ios::binary);
      f.seekg(0, std::ios::end);
      const std::streamoff mid = f.tellg() / 2;
      f.seekg(mid); char c = 0; f.read(&c, 1);
      f.seekp(mid); c = static_cast<char>(c ^ 0x5a); f.write(&c, 1);
    }
    const std::string after = EsmEngine(d3, esm_cpu_backend(), opt).tag();
    check(before != after, "the tag changes when one weight byte changes (same size, same folder name)");
    fs::remove_all(d3);
  }

  // masked marginals and windows around a position
  const std::string s40 = seq(40, 4);
  const Tensor m40 = eng.masked_marginals(s40);
  check(m40.dim(0) == 40, "marginals of a 40-residue sequence with 14-residue windows: one row per residue");
  double wdiff = 0;
  for (int p : {0, 3, 7, 20, 33, 39}) {
    const int start = std::clamp(p - 7, 0, 40 - 14);
    const Tensor sub = eng.masked_marginals(s40.substr(static_cast<size_t>(start), 14));
    const size_t V = static_cast<size_t>(eng.config().vocab);
    for (size_t v = 0; v < V; ++v) wdiff = std::max(wdiff, std::fabs(static_cast<double>(m40[static_cast<size_t>(p) * V + v]) - sub[static_cast<size_t>(p - start) * V + v]));
  }
  check(wdiff < 2e-5, "a position of a long sequence is scored in a window centred on it (" + std::to_string(wdiff) + ")");

  // construction errors
  check(throws([&] { EsmEngine(dir + "/nope", esm_cpu_backend(), opt); }), "a missing model folder is refused");
  { EsmOptions o = opt; o.rows = 2; check(throws([&] { EsmEngine(dir, esm_cpu_backend(), o); }), "rows < 3 is refused"); }
  { EsmOptions o = opt; o.max_tokens = 2; check(throws([&] { EsmEngine(dir, esm_cpu_backend(), o); }), "max_tokens < 3 is refused"); }
  { EsmOptions o = opt; o.window_stride = -1; check(throws([&] { EsmEngine(dir, esm_cpu_backend(), o); }), "a negative window stride is refused"); }
  { EsmBackend none; check(throws([&] { EsmEngine(dir, none, opt); }), "a backend without a factory is refused"); }
  {
    const std::string d2 = scratch_dir("novocab");
    fs::copy_file(dir + "/config.json", d2 + "/config.json");
    fs::copy_file(dir + "/model.safetensors", d2 + "/model.safetensors");
    check(throws([&] { EsmEngine(d2, esm_cpu_backend(), opt); }), "a folder without vocab.txt is refused");
    { std::ofstream v(d2 + "/vocab.txt"); for (const std::string& t : esm2_alphabet()) v << t << "\n"; v << "extra\n"; }
    check(throws([&] { EsmEngine(d2, esm_cpu_backend(), opt); }), "a vocabulary larger than the embedding table is refused");
    fs::remove_all(d2);
  }
  fs::remove_all(dir);

  // model without a masked-LM head: embeddings work, scoring is refused with a clear message
  EsmRandomSpec nolm = spec;
  nolm.lm_head = false;
  const std::string d3 = tiny_model("nolm", nolm);
  EsmEngine e3(d3, esm_cpu_backend(), opt);
  check(!e3.has_lm_head() && e3.embed({"ACD"})[0].tokens == 3, "a checkpoint without lm_head embeds");
  check(throws([&] { e3.score_variants("ACDEF", {"A1G"}); }) && throws([&] { e3.masked_marginals("ACDEF"); }), "scoring without lm_head is refused");
  fs::remove_all(d3);

  // absolute positions: the model limit is the table, options cannot exceed it
  EsmRandomSpec ab = spec;
  ab.rotary = false;
  ab.max_pos = 40;
  const std::string d4 = tiny_model("abs", ab);
  EsmOptions big;
  big.max_tokens = 100;
  check(throws([&] { EsmEngine(d4, esm_cpu_backend(), big); }), "absolute positions: max_tokens beyond the position table is refused");
  EsmEngine e4(d4, esm_cpu_backend(), EsmOptions{});
  check(e4.max_tokens() == 38 && e4.embed({seq(60, 1)})[0].truncated, "absolute positions: the row limit is the table minus the padding offset, longer texts are cut");
  fs::remove_all(d4);

  // DNA-style vocabulary of 3-mers: longest match tokenisation, no residue-letter scoring
  EsmRandomSpec dna = spec;
  dna.token_dropout = false;
  dna.vocab = {"<unk>", "<pad>", "<mask>", "<cls>", "<eos>", "<bos>"};
  for (char a : std::string("ACGT")) for (char b : std::string("ACGT")) for (char c : std::string("ACGT")) dna.vocab.push_back(std::string{a, b, c});
  for (char c : std::string("ACGTN")) dna.vocab.emplace_back(1, c);
  const std::string d5 = tiny_model("dna", dna);
  EsmEngine e5(d5, esm_cpu_backend(), opt);
  const auto de = e5.embed({"ACGTACGTAC", "ACGNNT"});
  bool dfinite = de[0].tokens == 4 && de[1].tokens == 4;  // ACG TAC GTA C | ACG N N T
  for (const auto& r : de) for (float v : r.pooled) dfinite = dfinite && std::isfinite(v);
  check(dfinite, "DNA vocabulary: 3-mers by longest match, single letters for the rest");
  check(throws([&] { e5.masked_marginals("ACGTACGT"); }) && throws([&] { e5.score_variants("ACGTACGT", {"A1C"}); }), "masked-marginal scoring needs a one-letter vocabulary: refused for k-mer models");
  fs::remove_all(d5);
}

static void mutation_parser_tests() {
  std::cout << "[mutation specs]\n";
  const auto a = parse_esm_mutations("A123G");
  check(a.size() == 1 && a[0].wt == 'A' && a[0].pos == 123 && a[0].mut == 'G', "A123G");
  const auto b = parse_esm_mutations("a5g:K7R,L9P;M11W Q13E");
  check(b.size() == 5 && b[0].wt == 'A' && b[0].mut == 'G' && b[1].pos == 7 && b[4].mut == 'E', "lower case is folded; ':' ',' ';' and spaces separate mutations");
  bool all_bad = true;
  for (const char* bad : {"", "A", "AG", "A0G", "A12", "12G", "A1x2G", "A99999999G", "*5G", "A5*", "A-1G", "A1.5G", ":::"})
    all_bad = all_bad && throws([&] { parse_esm_mutations(bad); });
  check(all_bad, "empty, too short, position 0, no mutant, non-numeric / huge positions, non-letters are refused");
}

int main() {
  mutation_parser_tests();
  fixture_tests("rotary_td", true);
  fixture_tests("rotary_nt", false);
  fixture_tests("absolute_eln", false);
  behaviour_tests();
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
