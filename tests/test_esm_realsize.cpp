// Real-size ESM-2 forward passes on the CPU executor: esm2_t6_8M (6 layers, hidden 320) and esm2_t12_35M (12 layers, hidden 480,
// 20 heads, vocab 33) with random weights of the real shapes; time and peak memory (VmHWM) are printed. The CPU executor is a
// single-threaded reference (about 2 GFLOP/s), so the full "8 x 512 tokens" run of the 35M model takes minutes: by default the
// 8M model runs at 2 x 512 and the 35M model at 1 x 512; AIC_ESM_REALSIZE=1 runs both at 8 x 512, twice (what the GPU test always does).
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

#include "esm_realsize.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static void one(const char* name, const EsmRandomSpec& spec, int batch, int seq, bool repeat) {
  std::cout << "[" << name << " forward, batch " << batch << " x " << seq << " tokens on the CPU executor]\n";
  const std::string dir = scratch_dir(name);
  write_random_esm_model(dir, spec);
  const std::vector<std::string> texts = residue_texts(batch, seq - 2, 5);
  const double before = vm_hwm_mb();
  const RealRun r = run_real(dir, esm_cpu_backend(), batch, seq, texts, repeat);
  std::cout << "      engine " << r.construct_s << " s, first forward (graph + weights) " << r.first_s << " s, second forward " << (repeat ? std::to_string(r.steady_s) + " s" : std::string("(skipped)")) << ", VmHWM " << before << " -> " << r.hwm_mb << " MB\n";
  check(r.out.size() == texts.size() && !r.out.empty(), repeat ? "a repeated forward pass gives bit-identical vectors" : "the forward pass produced one vector per text");
  if (r.out.empty()) { fs::remove_all(dir); return; }
  bool fin = true, distinct = true;
  for (size_t i = 0; i < r.out.size(); ++i) {
    fin = fin && r.out[i].pooled.size() == static_cast<size_t>(spec.hidden) && all_finite(r.out[i].pooled) && r.out[i].tokens == seq - 2;
    for (size_t j = 0; j < i; ++j) distinct = distinct && cosine(r.out[i].pooled, r.out[j].pooled) < 0.9999999;
  }
  check(fin, "every row has a finite hidden-size vector over seq - 2 residues");
  check(distinct, "different sequences give different vectors");
  if (batch > 1) {  // rows are independent: row 0 alone in a 1-row graph equals row 0 of the batch
    const RealRun one_row = run_real(dir, esm_cpu_backend(), 1, seq, {texts[0]}, false);
    double worst = 0;
    for (size_t k = 0; k < one_row.out[0].pooled.size(); ++k) worst = std::max(worst, static_cast<double>(std::fabs(one_row.out[0].pooled[k] - r.out[0].pooled[k])));
    check(worst < 1e-4, "row 0 alone equals row 0 of the batch (" + std::to_string(worst) + ")");
  }
  fs::remove_all(dir);
}

int main() {
  const bool full = std::getenv("AIC_ESM_REALSIZE") != nullptr;
  one("esm2_t6_8M", spec_8m(), full ? 8 : 2, 512, full);
  one("esm2_t12_35M", spec_35m(), full ? 8 : 1, 512, full);
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed" << (full ? "" : " (8M at 2 x 512, 35M at 1 x 512; AIC_ESM_REALSIZE=1 for 8 x 512)") << "\n";
  return 0;
}
