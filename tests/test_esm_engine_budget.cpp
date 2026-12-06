// EsmEngine: the graph cache is bounded by memory (every length bucket is a graph with its own copy of the weights), the tag
// identifies a model by content and the settings that change the numbers (window stride, end token), and --pool all on windowed
// sequences says what it computes. Random models, CPU executor.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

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
static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_text(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
}
static std::string seq(size_t n, size_t salt) {
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  std::string s;
  for (size_t i = 0; i < n; ++i) s.push_back(aa[(i * 7 + salt * 13 + i * i) % 20]);
  return s;
}
static std::string copy_model(const std::string& from, const std::string& leaf) {
  const std::string d = scratch_dir(leaf);
  for (const auto& e : fs::directory_iterator(from)) fs::copy_file(e.path(), d + "/" + e.path().filename().string(), fs::copy_options::overwrite_existing);
  return d;
}

// ---- 1. memory: how many graphs (copies of the weights) are alive ----------------------------------------------------------------------------

static void memory_tests() {
  std::cout << "[graph cache: bounded by memory, not by the number of buckets]\n";
  EsmRandomSpec spec;
  spec.hidden = 128; spec.layers = 2; spec.heads = 4; spec.inter = 256;
  const std::string dir = scratch_dir("budget");
  write_random_esm_model(dir, spec);
  EsmOptions base;
  base.rows = 2048;
  base.max_tokens = 128;  // buckets 16 32 64 128
  const std::vector<std::string> mixed = {seq(5, 1), seq(20, 2), seq(40, 3), seq(100, 4), seq(9, 5), seq(60, 6)};

  EsmEngine all(dir, esm_cpu_backend(), base);
  const auto want = all.embed(mixed);
  const auto& sa = all.stats();
  check(sa.graphs_built == 4 && sa.graphs_resident == 4, "mixed lengths visit four buckets: four graphs, all resident with the default budget (" + std::to_string(sa.graphs_built) + " built, " + std::to_string(sa.graphs_resident) + " resident)");
  const double graph_mb = static_cast<double>(sa.resident_bytes) / 4.0 / (1 << 20);
  check(graph_mb > 3.0, "one graph holds weights and an activation arena: about " + std::to_string(graph_mb) + " MB here");
  check(sa.peak_resident_bytes == sa.resident_bytes, "the peak of an unbounded run is its total");

  // a budget that holds one graph but not two: the graphs are replaced, never accumulated
  EsmOptions tight = base;
  tight.weight_budget_mb = static_cast<size_t>(graph_mb * 1.5);
  EsmEngine one(dir, esm_cpu_backend(), tight);
  const auto got = one.embed(mixed);
  const auto& so = one.stats();
  const size_t budget = tight.weight_budget_mb * (1u << 20);
  check(so.graphs_built == 4 && so.graphs_resident == 1, "a one-graph budget builds each bucket once and keeps one (" + std::to_string(so.graphs_built) + " built, " + std::to_string(so.graphs_resident) + " resident)");
  check(so.peak_resident_bytes <= budget && so.peak_resident_bytes < sa.resident_bytes / 2, "peak resident weights + arena stayed within the budget: " + std::to_string(so.peak_resident_bytes >> 20) + " MB of " + std::to_string(tight.weight_budget_mb) + " (all four: " + std::to_string(sa.resident_bytes >> 20) + " MB)");
  double worst = 0;
  for (size_t i = 0; i < mixed.size(); ++i) worst = std::max(worst, max_diff(got[i].pooled, want[i].pooled));
  check(worst == 0.0, "the budget changes memory, not numbers (identical vectors)");
  one.embed(mixed);
  check(one.stats().graphs_built == 8 && one.stats().graphs_resident == 1, "a second pass over the same lengths rebuilds the evicted graphs and still holds one");

  // a graph larger than the budget is built anyway (the one in use always stays), alone
  EsmOptions tiny = base;
  tiny.weight_budget_mb = 1;
  EsmEngine none(dir, esm_cpu_backend(), tiny);
  none.embed(mixed);
  check(none.stats().graphs_resident == 1 && none.stats().peak_resident_bytes < sa.resident_bytes / 2, "a budget smaller than one graph still runs, one graph at a time");

  // one graph for everything
  EsmOptions single = base;
  single.single_bucket = true;
  EsmEngine s1(dir, esm_cpu_backend(), single);
  const auto sg = s1.embed(mixed);
  worst = 0;
  for (size_t i = 0; i < mixed.size(); ++i) worst = std::max(worst, max_diff(sg[i].pooled, want[i].pooled));
  check(s1.stats().graphs_built == 1 && s1.stats().graphs_resident == 1, "single_bucket: one graph of max_tokens rows for every length");
  check(worst < 2e-5, "padding to the one graph does not change the vectors (" + std::to_string(worst) + ")");
  check(s1.stats().peak_resident_bytes < sa.resident_bytes / 2, "and holds one copy of the weights instead of four");
  fs::remove_all(dir);
}

// ---- 2. tag -----------------------------------------------------------------------------------------------------------------------------------------

static void tag_tests() {
  std::cout << "[tag: window stride, no folder name, end token]\n";
  EsmRandomSpec spec;
  spec.hidden = 32; spec.layers = 2; spec.heads = 4; spec.inter = 64;
  const std::string dir = scratch_dir("tagmodel");
  write_random_esm_model(dir, spec);
  auto tag = [&](const std::string& d, EsmOptions o) { return EsmEngine(d, esm_cpu_backend(), o).tag(); };
  EsmOptions win;
  win.max_tokens = 34;  // 32 residues per window
  win.long_mode = EsmOptions::Long::Window;
  EsmOptions s8 = win, s16 = win, s0 = win, s40 = win, s32 = win;
  s8.window_stride = 8; s16.window_stride = 16; s40.window_stride = 40; s32.window_stride = 32;
  check(tag(dir, s8) != tag(dir, s16), "window mode: stride 8 and stride 16 give different embeddings and different tags");
  check(tag(dir, s0) == tag(dir, s16), "stride 0 is half a window, the same run (and tag) as an explicit 16");
  check(tag(dir, s40) == tag(dir, s32), "a stride beyond the window is clamped to it: same run, same tag");
  EsmOptions t8 = s8, t16 = s16;
  t8.long_mode = t16.long_mode = EsmOptions::Long::Truncate;
  check(tag(dir, t8) == tag(dir, t16), "truncate mode does not use the stride: no needless new tag");

  // real effect of the stride: different stride, different vectors
  EsmEngine e8(dir, esm_cpu_backend(), s8), e16(dir, esm_cpu_backend(), s16);
  const auto a = e8.embed({seq(100, 3)}), b = e16.embed({seq(100, 3)});
  check(max_diff(a[0].pooled, b[0].pooled) > 1e-4, "(and the vectors do differ with the stride)");

  // identity is content, not location
  const EsmOptions plain;
  const std::string t0 = tag(dir, plain);
  check(t0.find(fs::path(dir).filename().string()) == std::string::npos, "the tag does not contain the folder name");
  check(tag(dir + "/", plain) == t0 && tag(dir + "//", plain) == t0, "a trailing slash on the folder gives the same tag");
  const std::string moved = copy_model(dir, "tagmodel_renamed_elsewhere");
  check(tag(moved, plain) == t0, "a copy under another name has the same tag (the weights fingerprint identifies the model)");
  {  // keys the encoder does not read do not matter
    std::string cfg = slurp(moved + "/config.json");
    cfg.insert(cfg.find('{') + 1, "\n  \"_name_or_path\": \"/some/where\",\n  \"transformers_version\": \"9.9.9\",");
    write_text(moved + "/config.json", cfg);
    check(tag(moved, plain) == t0, "config keys the encoder ignores (_name_or_path, transformers_version) do not change the tag");
  }
  {  // fields the encoder reads do
    std::string cfg = slurp(dir + "/config.json");
    const size_t p = cfg.find("\"layer_norm_eps\": ");
    cfg.replace(p, 18, "\"layer_norm_eps\": 0.5,\"x_old_eps\": ");
    write_text(moved + "/config.json", cfg);
    check(tag(moved, plain) != t0, "another layer_norm_eps (same weights file) changes the numbers and the tag");
    fs::copy_file(dir + "/config.json", moved + "/config.json", fs::copy_options::overwrite_existing);
  }
  {
    write_text(moved + "/vocab.txt", slurp(moved + "/vocab.txt") + "<extra>\n");
    check(tag(moved, plain) != t0, "another vocabulary changes the tag");
    fs::copy_file(dir + "/vocab.txt", moved + "/vocab.txt", fs::copy_options::overwrite_existing);
  }

  // the end-token policy: same weights, rows without <eos>, other vectors, other tag
  write_text(moved + "/tokenizer_config.json", "{\"eos_token\": null}");
  write_text(moved + "/special_tokens_map.json", "{\"cls_token\": \"<cls>\", \"mask_token\": \"<mask>\", \"pad_token\": \"<pad>\", \"unk_token\": \"<unk>\"}");
  const std::string t_noeos = tag(moved, plain);
  check(t_noeos != t0 && t_noeos.find("|noeos|") != std::string::npos && t0.find("|eos|") != std::string::npos, "switching the end token off changes the tag (|eos| -> |noeos|)");
  EsmEngine with(dir, esm_cpu_backend()), without(moved, esm_cpu_backend());
  const auto x = with.embed({seq(12, 7)}), y = without.embed({seq(12, 7)});
  check(x[0].tokens == 12 && y[0].tokens == 12 && max_diff(x[0].pooled, y[0].pooled) > 1e-4, "without <eos> the same 12 residues give another vector (the extra token changes attention and token dropout)");
  EsmOptions cap;
  cap.max_tokens = 16;
  EsmEngine cut_with(dir, esm_cpu_backend(), cap), cut_without(moved, esm_cpu_backend(), cap);
  const auto cw = cut_with.embed({seq(40, 1)}), cn = cut_without.embed({seq(40, 1)});
  check(cw[0].tokens == 14 && cn[0].tokens == 15 && cw[0].truncated && cn[0].truncated, "a 16-token row holds 14 residues with <eos> and 15 without");
  const Tensor mm = without.masked_marginals(seq(10, 2));
  bool finite = mm.dim(0) == 10;
  for (size_t i = 0; i < mm.numel(); ++i) finite = finite && std::isfinite(mm[i]);
  check(finite, "masked marginals work on rows without <eos> too");
  fs::remove_all(dir);
  fs::remove_all(moved);
}

// ---- 3. --pool all on windowed sequences ------------------------------------------------------------------------------------------------------------

static void pool_all_tests() {
  std::cout << "[pool all with windows]\n";
  EsmRandomSpec spec;
  spec.hidden = 32; spec.layers = 2; spec.heads = 4; spec.inter = 64;
  const std::string dir = scratch_dir("poolall");
  write_random_esm_model(dir, spec);
  EsmOptions win;
  win.max_tokens = 16;  // 14 residues per window
  win.long_mode = EsmOptions::Long::Window;
  EsmEngine eng(dir, esm_cpu_backend(), win);
  const std::vector<std::string> texts = {seq(40, 9), seq(9, 4)};  // windowed, single row
  const auto all = eng.embed(texts, nn::EsmPool::MeanAll), mean = eng.embed(texts, nn::EsmPool::MeanResidues), cls = eng.embed(texts, nn::EsmPool::Cls);
  check(all[0].windows > 1 && all[0].pool_all_is_residue_mean && !all[1].pool_all_is_residue_mean && all[1].windows == 1, "the windowed sequence is flagged (several windows, pool all = residue mean), the short one is not");
  check(max_diff(all[0].pooled, mean[0].pooled) == 0.0, "for the windowed sequence pool all equals pool mean, as flagged");
  check(max_diff(all[1].pooled, mean[1].pooled) > 1e-4, "for a single row pool all (every token, <cls> and <eos> included) differs from pool mean");
  check(!mean[0].pool_all_is_residue_mean && !cls[0].pool_all_is_residue_mean, "other poolings are never flagged");
  EsmOptions trunc;
  trunc.max_tokens = 16;
  EsmEngine t(dir, esm_cpu_backend(), trunc);
  const auto tr = t.embed(texts, nn::EsmPool::MeanAll);
  check(!tr[0].pool_all_is_residue_mean && tr[0].truncated && tr[0].windows == 1, "a truncated (not windowed) sequence is one row: pool all is the real mean over its tokens");
  fs::remove_all(dir);
}

int main() {
  memory_tests();
  tag_tests();
  pool_all_tests();
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
