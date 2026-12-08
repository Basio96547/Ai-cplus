// aic:gpu
// Is a kernel (or the queue) non-deterministic on this device? On an Adreno 830 a repeated ESM forward pass differed from the first one
// in exactly one token row per event (test_esm_determinism_gpu: first differing node = a LayerNorm row whose inputs were bit-identical),
// and the differences vanished when the host waited after every node. This test isolates the cause without the graph executor:
//   1. SELF    one kernel launched back to back many times with the same inputs into distinct output buffers; every output must be
//              bit-identical to the first (a race inside the kernel, or a hardware fault, shows as odd launches / odd rows)
//   2. CHAIN   scale_k(x, +-1) -> kernel, alternating the sign: a kernel that is odd in its input (LayerNorm with gamma 1, beta 0; a GEMM)
//              must give exactly +-y. A launch that starts before the previous one finished, or reads stale data, breaks that
//              (stale = the other sign), so this catches queue-ordering / cache-coherence problems that SELF cannot
//   3. every test again with a host wait (clFinish) after each launch
//   AIC_SKEW_SCALE=0.02  scale the delay chains of the skew tests (a CPU device runs them serially)
//   AIC_STRESS_SECTIONS=k  only some sections: s (SELF / CHAIN), v (LayerNorm variants), m (micro reductions), k (wave-skew micro-tests)
//   4. VARIANTS  copies of the LayerNorm kernel with another group width / barrier / volatile pointer / sequential sum, and a pure
//              local-memory reduction (exact integer sums, no global reads), to tell which ingredient makes a kernel go wrong
//              (kernels_diag_src.cpp, built because this program sets AIC_DIAG_KERNELS)
// Environment: AIC_STRESS_SECONDS=n  seconds per sub-test (default 4);  AIC_GPU_PRIORITY=normal  skip the low-priority context hint
// (the hint lets the display preempt the training: if preemption corrupts a work-group, the failures disappear with "normal").
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "backends/adreno/cl_api.h"

using namespace aic;
using clk = std::chrono::steady_clock;

static int g_fail = 0;
static bool section(char c) { const char* e = std::getenv("AIC_STRESS_SECTIONS"); return !e || std::strchr(e, c) != nullptr; }  // s v m k (default: all)
static double g_scale = 1.0;  // the variants run longer: a rare fault needs a few thousand launches to show
static double budget_s() { const char* e = std::getenv("AIC_STRESS_SECONDS"); return g_scale * (e && std::atof(e) > 0 ? std::atof(e) : 4.0); }
static size_t up(size_t v, size_t m) { return (v + m - 1) / m * m; }

struct Bufs {
  cl::Device& dev;
  std::vector<cl::cl_mem> all;
  explicit Bufs(cl::Device& d) : dev(d) {}
  ~Bufs() { for (cl::cl_mem m : all) dev.release(m); }
  cl::cl_mem make(size_t floats) { cl::cl_mem m = dev.alloc(floats * 4); all.push_back(m); return m; }
  cl::cl_mem upload(const std::vector<float>& v) { cl::cl_mem m = make(v.size()); dev.write(m, v.data(), v.size() * 4); return m; }
};

static std::vector<float> randv(size_t n, uint64_t seed, float scale = 1.0f) {
  std::vector<float> v(n);
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
  for (auto& x : v) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    x = (static_cast<float>(s >> 40) / static_cast<float>(1 << 24) - 0.5f) * 2.0f * scale;
  }
  return v;
}

// One launch of the kernel under test: reads the shared inputs and the "src" buffer (chains) and writes `out`.
struct Case {
  std::string name;
  size_t out_floats = 0, row_floats = 1;      // output size, and the length of one row (for "bad rows")
  std::function<void(cl::Device&, cl::cl_mem src, cl::cl_mem out)> launch;
  size_t src_floats = 0;                      // size of the chain source (0: kernel has fixed inputs)
  bool odd = false;                           // f(-x) == -f(x) exactly: usable in a CHAIN
  bool variant = false;                       // a diagnostic variant: SELF only, queued only
  bool repro = false;                         // keeps the old reused-array pattern on purpose: differences are expected, not counted
};

struct Outcome { size_t launches = 0, bad_launches = 0, bad_rows = 0, rounds = 0; };

static size_t bad_rows(const float* a, const float* b, size_t floats, size_t row) {
  if (std::memcmp(a, b, floats * 4) == 0) return 0;
  size_t n = 0;
  for (size_t r = 0; r * row < floats; ++r)
    if (std::memcmp(a + r * row, b + r * row, std::min(row, floats - r * row) * 4) != 0) ++n;
  return n ? n : 1;
}

// chain == false: SELF. chain == true: CHAIN (needs c.odd and c.src_floats).
static Outcome run_case(cl::Device& dev, const Case& c, bool chain, bool sync_each) {
  Outcome o;
  Bufs b(dev);
  const int kLaunches = 24;
  std::vector<cl::cl_mem> outs;
  for (int i = 0; i < kLaunches; ++i) outs.push_back(b.make(c.out_floats));
  cl::cl_mem src = nullptr, tmp = nullptr;
  if (chain) {
    src = b.upload(randv(c.src_floats, 3));
    tmp = b.make(c.src_floats);
  } else if (c.src_floats) {
    src = b.upload(randv(c.src_floats, 3));
  }
  std::vector<float> ref(c.out_floats), got(c.out_floats);
  bool have_ref = false;
  const auto t0 = clk::now();
  do {
    for (int i = 0; i < kLaunches; ++i) {
      if (chain) {
        dev.launch("scale_k", {static_cast<int>(c.src_floats), src, (i % 2 == 0) ? 1.0f : -1.0f, tmp}, {up(c.src_floats, 64)}, {64});
        if (sync_each) dev.finish();
        c.launch(dev, tmp, outs[static_cast<size_t>(i)]);
      } else {
        c.launch(dev, src, outs[static_cast<size_t>(i)]);
      }
      if (sync_each) dev.finish();
    }
    for (int i = 0; i < kLaunches; ++i) {
      dev.read(outs[static_cast<size_t>(i)], got.data(), c.out_floats * 4);
      if (!have_ref) { ref = got; have_ref = true; }  // launch 0 of round 0: the +1 sign
      float sign = 1.0f;
      if (chain && i % 2 == 1) sign = -1.0f;
      // compare against +-ref bit for bit: negate `got` back (exact), then memcmp
      if (sign < 0) for (auto& x : got) x = -x;
      ++o.launches;
      const size_t br = bad_rows(got.data(), ref.data(), c.out_floats, c.row_floats);
      if (br) { ++o.bad_launches; o.bad_rows += br; }
    }
    ++o.rounds;
  } while (std::chrono::duration<double>(clk::now() - t0).count() < budget_s());
  return o;
}

static void report(const char* mode, const Case& c, const Outcome& o) {
  const bool ok = o.bad_launches == 0;
  if (!ok && !c.repro) ++g_fail;
  std::printf("  %s %-5s %-34s %6zu launches, %4zu differ (%zu bad rows)\n", ok ? "ok  " : (c.repro ? "seen" : "FAIL"), mode, c.name.c_str(), o.launches,
              o.bad_launches, o.bad_rows);
}

// Pure local-memory reduction: G groups of W lanes, two exact integer tree sums each; returns launches and wrong groups.
static Outcome run_micro(cl::Device& dev, size_t W, bool two = false) {
  const int G = 8192;
  const size_t per = two ? 4 : 2;  // floats per group in the output
  std::vector<float> want(static_cast<size_t>(G) * per), got(want.size());
  for (int g = 0; g < G; ++g) {
    const size_t gg = static_cast<size_t>(g);
    float a = 0, b = 0, a2 = 0, b2 = 0;
    for (size_t l = 0; l < W; ++l) {
      a += static_cast<float>((l * 7 + gg * 3) % 13); b += static_cast<float>((l * 5 + gg) % 11);
      a2 += static_cast<float>((l * 3 + gg * 5) % 7); b2 += static_cast<float>((l * 9 + gg * 2) % 17);
    }
    if (two) { want[gg * 4] = a; want[gg * 4 + 1] = a2; want[gg * 4 + 2] = b; want[gg * 4 + 3] = b2; }
    else { want[gg * 2] = a; want[gg * 2 + 1] = b; }
  }
  Bufs b(dev);
  cl::cl_mem out = b.make(want.size());
  const std::string kn = std::string(two ? "diag_red2_w" : "diag_red_w") + std::to_string(W);
  Outcome o;
  const auto t0 = clk::now();
  do {
    for (int i = 0; i < 16; ++i) {
      dev.launch(kn.c_str(), {G, out}, {static_cast<size_t>(G) * W}, {W});
      dev.read(out, got.data(), got.size() * 4);
      ++o.launches;
      size_t bad = 0;
      for (int g = 0; g < G; ++g) {
        bool wrong = false;
        for (size_t k = 0; k < per; ++k) wrong = wrong || got[static_cast<size_t>(g) * per + k] != want[static_cast<size_t>(g) * per + k];
        if (wrong) ++bad;
      }
      if (bad) { ++o.bad_launches; o.bad_rows += bad; }
    }
    ++o.rounds;
  } while (std::chrono::duration<double>(clk::now() - t0).count() < budget_s());
  return o;
}

// Wave-skew micro-tests (kernels_diag_src.cpp): SKEW kernels write (a, b) per wave leader, TILE kernels one float per lane.
static Outcome run_skew(cl::Device& dev, const std::string& kn, size_t W, int K, bool tile) {
  const int G = 4096;
  const size_t waves = W / 64;
  std::vector<float> want, got;
  if (!tile) {
    want.resize(static_cast<size_t>(G) * waves * 2);
    for (int g = 0; g < G; ++g) {
      float a = 0, b = 0;
      for (size_t l = 0; l < W; ++l) { a += static_cast<float>((l * 7 + static_cast<size_t>(g) * 3) % 13); b += static_cast<float>((l * 5 + static_cast<size_t>(g)) % 11); }
      for (size_t w = 0; w < waves; ++w) { want[(static_cast<size_t>(g) * waves + w) * 2] = a; want[(static_cast<size_t>(g) * waves + w) * 2 + 1] = b; }
    }
  } else {
    want.resize(static_cast<size_t>(G) * W);
    for (int g = 0; g < G; ++g)
      for (size_t l = 0; l < W; ++l) {
        float acc = 0;
        for (size_t it = 0; it < 24; ++it) { const size_t src = (l + 1 + it) % W; acc += static_cast<float>((src * 3 + static_cast<size_t>(g) + it * 5) % 17); }
        want[static_cast<size_t>(g) * W + l] = acc;
      }
  }
  got.resize(want.size());
  const size_t per = want.size() / static_cast<size_t>(G);
  Bufs b(dev);
  cl::cl_mem out = b.make(want.size());
  Outcome o;
  const auto t0 = clk::now();
  do {
    for (int i = 0; i < 8; ++i) {
      dev.launch(kn.c_str(), {G, K, 0, out}, {static_cast<size_t>(G) * W}, {W});
      dev.read(out, got.data(), got.size() * 4);
      ++o.launches;
      size_t bad = 0;
      for (int g = 0; g < G; ++g)
        if (std::memcmp(&got[static_cast<size_t>(g) * per], &want[static_cast<size_t>(g) * per], per * 4) != 0) ++bad;
      if (bad) { ++o.bad_launches; o.bad_rows += bad; }
    }
    ++o.rounds;
  } while (std::chrono::duration<double>(clk::now() - t0).count() < budget_s());
  return o;
}

int main() {
  setenv("AIC_DIAG_KERNELS", "1", 1);  // build the kernels of kernels_diag_src.cpp into the program
  std::unique_ptr<cl::Device> devp;
  try {
    devp = std::make_unique<cl::Device>();
  } catch (const std::exception& e) {
    std::printf("no OpenCL device: %s\n", e.what());
    return 2;
  }
  cl::Device& dev = *devp;
  std::printf("device: %s, driver \"%s\", GPU priority: %s, %.0f s per sub-test\n", dev.name().c_str(), dev.driver_version().c_str(), dev.priority_status().c_str(), budget_s());
  if (const char* bo = std::getenv("AIC_CL_BUILD_OPTIONS")) std::printf("  kernels built with options: %s\n", bo);
  for (const char* k : {"layernorm", "attn_bidir", "gemm_blocked", "add", "dln_w64", "dln_w256", "dln_w512"}) {
    const cl::Device::KernelLimits kl = dev.kernel_limits(k);
    std::printf("  kernel %-14s max work-group %zu, preferred multiple (wave size) %zu\n", k, kl.max_group, kl.preferred_multiple);
  }
  Bufs keep(dev);
  std::vector<Case> cases;

  // LayerNorm of 4096 rows (8 sequences of 512 tokens), the two ESM widths; gamma 1, beta 0: odd in x
  for (int H : {320, 480}) {
    const int R = 4096;
    cl::cl_mem gamma = keep.upload(std::vector<float>(static_cast<size_t>(H), 1.0f));
    cl::cl_mem beta = keep.upload(std::vector<float>(static_cast<size_t>(H), 0.0f));
    Case c;
    c.name = "layernorm [4096," + std::to_string(H) + "]";
    c.out_floats = static_cast<size_t>(R) * H; c.row_floats = static_cast<size_t>(H); c.src_floats = c.out_floats; c.odd = true;
    c.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("layernorm", {R, H, 1e-5f, src, gamma, beta, out}, {static_cast<size_t>(R) * 256}, {256}); };
    cases.push_back(c);
  }
  // LayerNorm backward, production kernels (kernels_encoder_src.cpp): row statistics and dx; dx is odd in dy
  {
    const int R = 4096, H = 480;
    const size_t n = static_cast<size_t>(R) * H;
    cl::cl_mem x = keep.upload(randv(n, 11)), gamma = keep.upload(randv(static_cast<size_t>(H), 12));
    Case st;
    st.name = "ln_stats [4096,480]"; st.out_floats = static_cast<size_t>(R) * 3; st.row_floats = 3; st.src_floats = n;
    st.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("ln_stats", {R, H, 1e-5f, src, out}, {static_cast<size_t>(R) * 256}, {256}); };
    cases.push_back(st);
    Case gx;
    gx.name = "layernorm_gx [4096,480]"; gx.out_floats = n; gx.row_floats = static_cast<size_t>(H); gx.src_floats = n; gx.odd = true;
    gx.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("layernorm_gx", {R, H, 1e-5f, x, gamma, src, out}, {static_cast<size_t>(R) * 256}, {256}); };
    cases.push_back(gx);
  }
  // LayerNorm variants (kernels_diag_src.cpp), H = 480: the width, the barrier and the way the lanes meet are what changes
  {
    const int R = 4096, H = 480;
    cl::cl_mem gamma = keep.upload(std::vector<float>(static_cast<size_t>(H), 1.0f));
    cl::cl_mem beta = keep.upload(std::vector<float>(static_cast<size_t>(H), 0.0f));
    // repro = true: one array reused by both sums with only a barrier in between (the pattern that failed on the Adreno 830);
    // "seen" marks a difference there, which documents the driver issue rather than a bug in the kernels the executor runs.
    struct V { const char* kernel; size_t w; bool repro = false; };
    for (const V& v : {V{"dln_w32", 32, true}, V{"dln_w64", 64, true}, V{"dln_w128", 128, true}, V{"dln_w256", 256, true}, V{"dln_w256_fence", 256, true}, V{"dln_w256_seq", 256, true},
                       V{"dln_w256_vol", 256, true}, V{"dln_w512", 512, true}, V{"dln_w256_f1", 256, true}, V{"dln_w256_f1sep", 256}, V{"dln_w256_sep2", 256}, V{"dln_w128_sep2", 128}, V{"dln_w256_sepT", 256},
                       V{"dln_w256_slot", 256}, V{"dln_w256_consume", 256}, V{"dln_w256_self", 256}}) {
      Case c;
      c.name = std::string(v.kernel) + " [4096,480]";
      c.out_floats = static_cast<size_t>(R) * H; c.row_floats = static_cast<size_t>(H); c.src_floats = c.out_floats; c.odd = true; c.variant = true; c.repro = v.repro;
      const std::string kn = v.kernel;
      const size_t w = v.w;
      c.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch(kn.c_str(), {R, H, 1e-5f, src, gamma, beta, out}, {static_cast<size_t>(R) * w}, {w}); };
      cases.push_back(c);
    }
  }
  // elementwise kernels as the executor launches them: global = up(n, 64), local 64
  {
    const int R = 4096, N = 480;
    const size_t n = static_cast<size_t>(R) * N;
    cl::cl_mem bias = keep.upload(randv(N, 5));
    cl::cl_mem other = keep.upload(randv(n, 6));
    Case a;
    a.name = "add_bias [4096,480]"; a.out_floats = n; a.row_floats = N; a.src_floats = n;
    a.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("add_bias", {R, N, src, bias, out}, {up(n, 64)}, {64}); };
    cases.push_back(a);
    Case g;
    g.name = "gelu [4096,480]"; g.out_floats = n; g.row_floats = N; g.src_floats = n;
    g.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("gelu", {static_cast<int>(n), src, out}, {up(n, 64)}, {64}); };
    cases.push_back(g);
    Case ad;
    ad.name = "add [4096,480] (residual)"; ad.out_floats = n; ad.row_floats = N; ad.src_floats = n; ad.odd = false;
    ad.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("add", {static_cast<int>(n), src, other, out}, {up(n, 64)}, {64}); };
    cases.push_back(ad);
  }
  // the 8x4-blocked GEMM, fp32 and fp16 weights (A^T [K][M], B [K][N]); odd in A
  for (bool half : {false, true}) {
    const int M = 4096, K = 480, N = 480;
    cl::cl_mem w;
    if (half) {
      std::vector<float> wf = randv(static_cast<size_t>(K) * N, 7, 0.1f);
      std::vector<uint16_t> wh(wf.size());
      for (size_t i = 0; i < wf.size(); ++i) wh[i] = float_to_half(wf[i]);
      w = keep.make((wh.size() * 2 + 3) / 4);
      dev.write(w, wh.data(), wh.size() * 2);
    } else {
      w = keep.upload(randv(static_cast<size_t>(K) * N, 7, 0.1f));
    }
    Case c;
    c.name = std::string("gemm_blocked") + (half ? "_h" : "") + " [4096,480]x[480,480]";
    c.out_floats = static_cast<size_t>(M) * N; c.row_floats = N; c.src_floats = static_cast<size_t>(K) * M; c.odd = true;
    const size_t gx = N / 4, gy = M / 8;
    const bool loc = gx % 16 == 0 && gy % 16 == 0;
    c.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) {
      d.launch(half ? "gemm_blocked_h" : "gemm_blocked", {M, K, N, src, w, out}, {gx, gy}, loc ? std::vector<size_t>{16, 16} : std::vector<size_t>{});
    };
    cases.push_back(c);
  }
  // bidirectional attention, 2 sequences x 512 tokens, 20 heads of 24 (esm2_t12_35M); one 64-lane group per (row, head)
  {
    const int R = 1024, T = 512, H = 20, D = 24;
    const size_t n = static_cast<size_t>(R) * H * D;
    cl::cl_mem k = keep.upload(randv(n, 8)), v = keep.upload(randv(n, 9));
    cl::cl_mem lens = keep.upload(std::vector<float>{512.0f, 512.0f});
    Case c;
    c.name = "attn_bidir [1024 rows, 20 heads x 24]"; c.out_floats = n; c.row_floats = static_cast<size_t>(H) * D; c.src_floats = n;
    c.launch = [=](cl::Device& d, cl::cl_mem src, cl::cl_mem out) { d.launch("attn_bidir", {R, T, H, D, src, k, v, lens, out}, {static_cast<size_t>(R) * H * 64}, {64}); };
    cases.push_back(c);
  }

  for (bool sync_each : {false, true}) {
    if (!section('s') && !(section('v') || section('m') || section('k'))) break;
    if (section('s')) std::printf("%s\n", sync_each ? "[with a host wait after every launch]" : "[launches queued back to back]");
    if (section('s')) {
      for (const Case& c : cases) if (!c.variant) report("SELF", c, run_case(dev, c, false, sync_each));
      for (const Case& c : cases)
        if (c.odd && !c.variant) report("CHAIN", c, run_case(dev, c, true, sync_each));
    }
    if (sync_each) break;
    g_scale = 2.0;
    if (section('v')) {
      std::printf("[LayerNorm variants, queued back to back; dln_w256 is a copy of the failing production kernel]\n");
      for (const Case& c : cases) if (c.variant) report("SELF", c, run_case(dev, c, false, false));
    }
    if (section('m')) {
      std::printf("[pure local-memory reduction, 8192 groups per launch, exact integer sums]\n");
      for (size_t w : {32, 64, 128, 256, 512}) {
        Case c; c.name = "diag_red_w" + std::to_string(w) + " (8192 groups)";
        report("MICRO", c, run_micro(dev, w));
      }
      for (size_t w : {128, 256}) {
        Case c; c.name = "diag_red2_w" + std::to_string(w) + " (float2 local, 8192 groups)";
        report("MICRO", c, run_micro(dev, w, true));
      }
    }
    if (section('k')) {
      g_scale = 1.0;
      std::printf("[wave-skew micro-tests: K = delay steps per wave index; a reused local array must stay correct]\n");
      struct Sk { const char* kernel; size_t w; bool tile; };
      for (const Sk& sk : {Sk{"dskew_reuse_trail_w256", 256, false}, Sk{"dskew_reuse_notrail_w256", 256, false}, Sk{"dskew_two_w256", 256, false},
                           Sk{"dskew_dbl_w256", 256, false}, Sk{"dskew_reuse_trail_w64", 64, false}, Sk{"dskew_reuse_notrail_w64", 64, false},
                           Sk{"dtile_single_w256", 256, true}, Sk{"dtile_double_w256", 256, true}, Sk{"dtile_single_w64", 64, true}})
        for (int K0 : {0, 200, 3000}) {
          const char* ks = std::getenv("AIC_SKEW_SCALE");  // a PC CPU runs the delay chains serially: scale them down there
          const int K = ks ? static_cast<int>(K0 * std::atof(ks)) : K0;
          Case c; c.name = std::string(sk.kernel) + " K=" + std::to_string(K);
          report("SKEW", c, run_skew(dev, sk.kernel, sk.w, K, sk.tile));
        }
    }
  }
  if (g_fail) { std::printf("\n%d FAILED\n", g_fail); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
