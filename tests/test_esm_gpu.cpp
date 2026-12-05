// aic:gpu
// ESM-2 / Nucleotide Transformer encoder on the OpenCL backend (PoCL on a PC, Adreno on the phone): the rotate-half rope kernel
// against transformers' rotary embedding at positions up to 1025, the whole engine (tokeniser, buckets, graph, pooling, masked
// marginals) against transformers' EsmForMaskedLM fixtures and against the CPU executor, and real-size forward passes
// (esm2_t12_35M / esm2_t6_8M shapes with random weights) at 8 x 512 tokens with time and peak memory.
// Frozen weights live on the device as fp16, so GPU results differ from the fp32 references by weight rounding (~1e-3 relative).
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "backends/adreno/adreno_executor.h"
#include "engine/esm_embed.h"
#include "esm_fixture.h"
#include "esm_realsize.h"
#include "io/json.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static double scaled_err(const float* a, const std::vector<float>& want, size_t n) {
  double err = 0, scale = 1e-9;
  for (size_t i = 0; i < n; ++i) { err = std::max(err, std::fabs(static_cast<double>(a[i]) - want[i])); scale = std::max(scale, static_cast<double>(std::fabs(want[i]))); }
  return err / std::max(scale, 1.0);
}

static void rope_test(Session& s) {
  std::cout << "[rope kernel vs transformers' rotary embedding]\n";
  const fs::path rd = find_data("esm/rope_long");
  const io::Json meta = io::parse_json(io::read_file((rd / "meta.json").string()));
  const int T = static_cast<int>(meta.num("T", 0)), D = static_cast<int>(meta.num("D", 0));
  std::vector<float> x(static_cast<size_t>(T) * static_cast<size_t>(D)), y(x.size());
  std::ifstream(rd / "x.bin", std::ios::binary).read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(x.size() * 4));
  std::ifstream(rd / "y.bin", std::ios::binary).read(reinterpret_cast<char*>(y.data()), static_cast<std::streamsize>(y.size() * 4));
  Graph g;
  const int in = g.input({T, D}, "x");
  const int out = g.rope(in, T, 1, D, 10000.0f);
  AdrenoExecutor gpu(compile(g, out, {out}, AdrenoExecutor::program_alignment_floats(*s.dev), false), *s.dev);
  gpu.set_input(in, Tensor({T, D}, x));
  gpu.run();
  const Tensor r = gpu.read(out);
  double m = 0;
  for (size_t i = 0; i < y.size(); ++i) m = std::max(m, static_cast<double>(std::fabs(r[i] - y[i])));
  std::cout << "      positions 0.." << T - 1 << ", head_dim " << D << ": max error " << m << " (values up to ~6)\n";
  check(m < 1e-3, "the OpenCL rope kernel equals transformers' rotary embedding up to position 1025");
}

static void fixture_gpu(Session& s, const char* name) {
  std::cout << "[" << name << ": GPU engine vs transformers and vs the CPU engine]\n";
  const Fixture fx = load(name);
  const std::string dir = model_folder(fx, std::string("gpu_") + name);
  const std::vector<std::string> vocab = fixture_vocab(fx.cfg.vocab);
  EsmOptions opt;
  opt.rows = 256;
  EsmEngine gpu(dir, esm_opencl_backend(s), opt), cpu(dir, esm_cpu_backend(), opt);
  std::vector<std::string> texts;
  for (const Case& c : fx.cases) texts.push_back(text_of(c.ids, vocab));
  const size_t H = static_cast<size_t>(fx.cfg.hidden);
  const auto gm = gpu.embed(texts, nn::EsmPool::MeanResidues, true), cm = cpu.embed(texts, nn::EsmPool::MeanResidues, true);
  const auto gc = gpu.embed(texts, nn::EsmPool::Cls);
  double e_hf = 0, e_cpu = 0, e_cls = 0, e_res = 0, cos_min = 1;
  for (size_t i = 0; i < texts.size(); ++i) {
    const Case& c = fx.cases[i];
    e_hf = std::max(e_hf, scaled_err(gm[i].pooled.data(), c.mean, H));
    e_cpu = std::max(e_cpu, scaled_err(gm[i].pooled.data(), cm[i].pooled, H));
    e_cls = std::max(e_cls, scaled_err(gc[i].pooled.data(), c.cls, H));
    const size_t nres = static_cast<size_t>(c.len) - 2;
    e_res = std::max(e_res, scaled_err(gm[i].residues.data(), std::vector<float>(c.hidden.begin() + static_cast<std::ptrdiff_t>(H), c.hidden.end() - static_cast<std::ptrdiff_t>(H)), nres * H));
    cos_min = std::min(cos_min, cosine(gm[i].pooled, c.mean));
  }
  std::cout << "      mean vs transformers " << e_hf << ", vs CPU engine " << e_cpu << ", <cls> vs transformers " << e_cls << ", per-residue " << e_res << ", min cosine " << cos_min << "\n";
  check(e_hf < 1e-2 && e_cls < 1e-2 && e_res < 1e-2, "GPU mean / <cls> / per-residue vectors equal transformers within fp16-weight rounding");
  check(e_cpu < 1e-2 && cos_min > 0.9999, "GPU and CPU engines agree");
  if (fx.marginal.ids.empty()) { fs::remove_all(dir); return; }
  const std::string wt = text_of([&] { std::vector<int> v = {0}; v.insert(v.end(), fx.marginal.ids.begin(), fx.marginal.ids.end()); v.push_back(2); return v; }(), vocab);
  const Tensor lp = gpu.masked_marginals(wt);
  const size_t V = static_cast<size_t>(fx.cfg.vocab), n = fx.marginal.ids.size();
  double e_lp = 0;
  for (size_t i = 0; i < n * V; ++i) e_lp = std::max(e_lp, std::fabs(static_cast<double>(lp[i]) - fx.marginal.logp[i]));
  std::cout << "      masked marginals: max log-probability error " << e_lp << "\n";
  check(e_lp < 0.05, "GPU masked marginals equal transformers (log-probabilities within fp16-weight rounding)");
  // the ranking of variants is what scoring is for: GPU and transformers order the 19 substitutions at a position alike
  size_t agree = 0, total = 0;
  for (size_t p = 0; p < n; ++p) {
    size_t a = 4, b = 4;
    for (size_t v = 4; v < 24; ++v) { if (lp[p * V + v] > lp[p * V + a]) a = v; if (fx.marginal.logp[p * V + v] > fx.marginal.logp[p * V + b]) b = v; }
    agree += a == b;
    ++total;
  }
  check(agree * 10 >= total * 8, "GPU and transformers agree on the most likely residue at >= 80% of the positions (" + std::to_string(agree) + "/" + std::to_string(total) + ")");
  fs::remove_all(dir);
}

static void gpu_vs_cpu_random(Session& s) {
  std::cout << "[random model: GPU vs CPU engine, buckets, windows, truncation]\n";
  EsmRandomSpec spec;
  spec.hidden = 64; spec.layers = 3; spec.heads = 4; spec.inter = 128; spec.seed = 9;
  const std::string dir = scratch_dir("gpu_rand");
  write_random_esm_model(dir, spec);
  EsmOptions opt;
  opt.rows = 512;
  opt.max_tokens = 64;
  opt.long_mode = EsmOptions::Long::Window;
  EsmEngine gpu(dir, esm_opencl_backend(s), opt), cpu(dir, esm_cpu_backend(), opt);
  std::vector<std::string> texts = residue_texts(1, 3, 1);
  for (int len : {1, 7, 20, 31, 62, 63, 150, 200}) texts.push_back(residue_texts(1, len, static_cast<uint64_t>(len))[0]);
  const auto g = gpu.embed(texts, nn::EsmPool::MeanResidues, true), c = cpu.embed(texts, nn::EsmPool::MeanResidues, true);
  double worst = 0, cos_min = 1;
  bool shapes = g.size() == c.size();
  for (size_t i = 0; shapes && i < g.size(); ++i) {
    shapes = shapes && g[i].tokens == c[i].tokens && g[i].residues.numel() == c[i].residues.numel();
    worst = std::max(worst, scaled_err(g[i].pooled.data(), c[i].pooled, g[i].pooled.size()));
    cos_min = std::min(cos_min, cosine(g[i].pooled, c[i].pooled));
  }
  std::cout << "      " << texts.size() << " texts (up to 200 residues in 62-residue windows): worst scaled error " << worst << ", min cosine " << cos_min << "\n";
  check(shapes && worst < 1e-2 && cos_min > 0.9999, "pooled vectors of short, bucket-edge and windowed texts agree between GPU and CPU");
  const std::string wt = residue_texts(1, 40, 77)[0];
  const Tensor mg = gpu.masked_marginals(wt), mc = cpu.masked_marginals(wt);
  double e = 0;
  for (size_t i = 0; i < mg.numel(); ++i) e = std::max(e, std::fabs(static_cast<double>(mg[i]) - mc[i]));
  check(mg.numel() == mc.numel() && e < 0.05, "masked marginals agree between GPU and CPU (" + std::to_string(e) + ")");
  fs::remove_all(dir);
}

static void real_size(Session& s, const char* name, const EsmRandomSpec& spec) {
  std::cout << "[" << name << " forward, batch 8 x 512 tokens on the OpenCL device]\n";
  const std::string dir = scratch_dir(name);
  write_random_esm_model(dir, spec);
  const std::vector<std::string> texts = residue_texts(8, 510, 5);
  const double before = vm_hwm_mb();
  const RealRun r = run_real(dir, esm_opencl_backend(s), 8, 512, texts, true);
  std::cout << "      engine " << r.construct_s << " s, first forward (graph, weights, kernel compilation) " << r.first_s << " s, second forward " << r.steady_s << " s ("
            << 8 * 512 / std::max(r.steady_s, 1e-9) << " tokens/s), VmHWM " << before << " -> " << r.hwm_mb << " MB\n";
  check(r.out.size() == 8, "a repeated forward pass gives bit-identical vectors");
  if (r.out.size() != 8) { fs::remove_all(dir); return; }
  bool fin = true, distinct = true;
  for (size_t i = 0; i < 8; ++i) {
    fin = fin && r.out[i].pooled.size() == static_cast<size_t>(spec.hidden) && all_finite(r.out[i].pooled) && r.out[i].tokens == 510;
    for (size_t j = 0; j < i; ++j) distinct = distinct && cosine(r.out[i].pooled, r.out[j].pooled) < 0.9999999;
  }
  check(fin && distinct, "8 finite, distinct 510-residue vectors");
  // correctness at real size: row 0 against the CPU executor (fp32 weights), alone in a 1-row graph
  const RealRun ref = run_real(dir, esm_cpu_backend(), 1, 512, {texts[0]}, false);
  const double err = scaled_err(r.out[0].pooled.data(), ref.out[0].pooled, ref.out[0].pooled.size()), cs = cosine(r.out[0].pooled, ref.out[0].pooled);
  std::cout << "      row 0 vs CPU executor (1 x 512, fp32 weights): scaled error " << err << ", cosine " << cs << "   (CPU forward " << ref.first_s << " s, VmHWM " << ref.hwm_mb << " MB)\n";
  check(err < 2e-2 && cs > 0.9995, "row 0 of the GPU batch agrees with the CPU executor at real size");
  fs::remove_all(dir);
}

static void long_row(Session& s) {
  std::cout << "[esm2_t6_8M at the full 1024-token row: GPU vs CPU]\n";
  const std::string dir = scratch_dir("gpu_1024");
  write_random_esm_model(dir, spec_8m());
  const std::vector<std::string> texts = residue_texts(2, 1022, 3);
  const RealRun g = run_real(dir, esm_opencl_backend(s), 2, 1024, texts, false);
  const RealRun c = run_real(dir, esm_cpu_backend(), 1, 1024, {texts[0]}, false);
  const double err = scaled_err(g.out[0].pooled.data(), c.out[0].pooled, c.out[0].pooled.size());
  std::cout << "      GPU 2 x 1024 in " << g.first_s << " s; CPU 1 x 1024 in " << c.first_s << " s; scaled error " << err << ", cosine " << cosine(g.out[0].pooled, c.out[0].pooled) << "\n";
  check(err < 2e-2 && cosine(g.out[0].pooled, c.out[0].pooled) > 0.9995 && all_finite(g.out[1].pooled), "1024-token rows (rotary angles up to 1023, attention T = 1024) agree between GPU and CPU");
  fs::remove_all(dir);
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
  rope_test(session);
  fixture_gpu(session, "rotary_td");
  fixture_gpu(session, "rotary_nt");
  fixture_gpu(session, "absolute_eln");
  gpu_vs_cpu_random(session);
  real_size(session, "esm2_t6_8M", spec_8m());
  real_size(session, "esm2_t12_35M", spec_35m());
  long_row(session);
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
