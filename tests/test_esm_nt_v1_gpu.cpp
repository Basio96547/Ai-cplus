// aic:gpu
// The real Nucleotide Transformer v1 layout (4107-token vocabulary over a 4105-row table, no <eos>) and a rotary model run beyond its
// config's length, on the OpenCL backend, against the transformers numbers of tests/data/esm/nt_v1 and tests/data/esm/rotary_smallpos
// (scripts/make_esm_nt_fixture.py). Frozen weights live on the device as fp16: errors are relative to the value scale, like test_esm_gpu.
#include <cmath>
#include <cstdio>
#include <iostream>

#include "engine/esm_embed.h"
#include "esm_fixture.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static std::vector<float> floats(const io::Json& a) {
  std::vector<float> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<float>(x.n));
  return v;
}
static double scaled_err(const std::vector<float>& got, const std::vector<float>& want) {
  if (got.size() != want.size()) return 1e30;
  double err = 0, scale = 1.0;
  for (size_t i = 0; i < got.size(); ++i) { err = std::max(err, std::fabs(static_cast<double>(got[i]) - want[i])); scale = std::max(scale, static_cast<double>(std::fabs(want[i]))); }
  return err / scale;
}

int main() {
  Session session;
  try {
    session = open_session(1.0, 6.0);
  } catch (const std::exception& e) {
    std::printf("no OpenCL device: %s\n", e.what());
    return 2;
  }
  std::printf("device: %s\n", session.dev->name().c_str());
  const fs::path data = find_data("esm");
  if (data.empty()) { std::cout << "  FAIL tests/data/esm not found\n"; return 1; }

  std::cout << "[Nucleotide Transformer v1 layout on the GPU vs transformers]\n";
  const std::string nt = (data / "nt_v1").string();
  EsmEngine gpu(nt, esm_opencl_backend(session)), cpu(nt, esm_cpu_backend());
  check(!gpu.tokenizer().has_eos() && gpu.config().vocab == 4105 && gpu.max_tokens() == 1000, "loads on the device: no end token, 4105 rows, 1000 tokens per row");
  const io::Json j = io::parse_json(io::read_file(nt + "/expected.json"));
  std::vector<std::string> texts;
  for (const io::Json& c : j.get("cases")->a) texts.push_back(c.get("text")->s);
  const auto gm = gpu.embed(texts), gc = gpu.embed(texts, nn::EsmPool::Cls), cm = cpu.embed(texts);
  double e_mean = 0, e_cls = 0, e_cpu = 0;
  for (size_t i = 0; i < texts.size(); ++i) {
    const io::Json& c = j.get("cases")->a[i];
    e_mean = std::max(e_mean, scaled_err(gm[i].pooled, floats(*c.get("mean"))));
    e_cls = std::max(e_cls, scaled_err(gc[i].pooled, floats(*c.get("cls"))));
    e_cpu = std::max(e_cpu, scaled_err(gm[i].pooled, cm[i].pooled));
  }
  std::cout << "      mean " << e_mean << ", <cls> " << e_cls << ", GPU vs CPU engine " << e_cpu << "\n";
  check(e_mean < 1e-2 && e_cls < 1e-2 && e_cpu < 1e-2, "mean over residues and <cls> vectors equal transformers within fp16-weight rounding");
  bool long_ok = true;
  for (const io::Json& b : j.get("long")->a) {  // 999 residues fit the 1000-token graph, longer texts are cut to 999
    const auto r = gpu.embed({b.get("text")->s});
    const int full = static_cast<int>(b.num("full_len", 0));
    long_ok = long_ok && r[0].tokens == std::min(full, 1000) - 1 && r[0].truncated == (full > 1000) && scaled_err(r[0].pooled, floats(*b.get("mean"))) < 1e-2;
  }
  check(long_ok, "at and beyond the 1000-token limit (<cls> + 999 residues) the GPU engine equals transformers");

  std::cout << "[rotary model run beyond max_position_embeddings on the GPU]\n";
  const std::string rp = (data / "rotary_smallpos").string();
  EsmOptions wide;
  wide.max_tokens = 300;
  EsmEngine g2(rp, esm_opencl_backend(session), wide);
  const io::Json jr = io::parse_json(io::read_file(rp + "/expected.json"));
  double worst = 0;
  bool whole = true;
  for (const io::Json& c : jr.get("cases")->a) {
    const auto r = g2.embed({c.get("text")->s});
    whole = whole && !r[0].truncated && r[0].tokens == static_cast<int>(c.num("tokens", 0)) - 2;
    worst = std::max(worst, scaled_err(r[0].pooled, floats(*c.get("mean"))));
  }
  std::cout << "      worst scaled error " << worst << "\n";
  check(whole && worst < 1e-2, "60 to 200 residues (a 130-position config) run whole on the device and equal transformers");

  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
