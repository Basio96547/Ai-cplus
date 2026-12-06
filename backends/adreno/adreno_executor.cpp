#include "backends/adreno/adreno_executor.h"

#include "backends/adreno/tensor_ops_gpu.h"
#include "core/tensor_ops.h"
#include "backends/adreno/index_gpu.h"
#include "backends/adreno/loss_ops.h"
#include "backends/adreno/ctc_launch.h"
#include "backends/adreno/rnn_launch.h"
#include "core/graph_ctc.h"
#include "core/graph_loss.h"
#include "backends/adreno/encoder_gpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "backends/adreno/conv_launch.h"
#include "core/conv_geom.h"  // node_scratch_floats
#include "backends/adreno/vision_launch.h"
#include "backends/adreno/xattn_launch.h"
#include "core/xattn.h"

namespace aic {

using cl::cl_mem;

int64_t AdrenoExecutor::program_alignment_floats(const cl::Device& dev) {
  // Offsets must be multiples of the device's sub-buffer alignment; never go below the CPU default.
  return std::max<int64_t>(16, static_cast<int64_t>(dev.sub_buffer_align_bytes() / sizeof(float)));
}

uint16_t float_to_half(float f) {  // round to nearest even
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t e = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t m = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (m ? 0x200u : 0u));  // inf / nan
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);                                         // overflow
  if (e <= 0) {                                                                                       // subnormal / zero
    if (e < -10) return static_cast<uint16_t>(sign);
    m |= 0x800000u;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return static_cast<uint16_t>(sign | h);
  }
  uint32_t h = (static_cast<uint32_t>(e) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;  // may carry into the exponent, which is correct
  return static_cast<uint16_t>(sign | h);
}

float half_to_float(uint16_t h) {
  const uint32_t sign = (h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, x;
  if (e == 0) {
    if (m == 0) x = sign;
    else { e = 127 - 15 + 1; while (!(m & 0x400u)) { m <<= 1; --e; } x = sign | (e << 23) | ((m & 0x3FFu) << 13); }
  } else if (e == 31) x = sign | 0x7F800000u | (m << 13);
  else x = sign | ((e + 127 - 15) << 23) | (m << 13);
  float f; std::memcpy(&f, &x, 4); return f;
}

// AIC_NO_OPT=1 turns off the transposed-activation cache and the skinny kernels, to A/B them on a device.
static bool no_opt() { static const bool v = std::getenv("AIC_NO_OPT") != nullptr; return v; }
static bool skinny_ok(int64_t N, int64_t K) { return !no_opt() && (N == 4 || N == 8 || N == 16) && K >= 128; }
// One-row products (decoding) read the whole weight once: a dedicated GEMV over the fp16 [K][N] copy.
static bool gemv_ok(int64_t M, int64_t N) { return M == 1 && N % 4 == 0; }

size_t AdrenoExecutor::bytes(int node) const { return sizeof(float) * static_cast<size_t>(numel_of(prog_.graph.node(node).shape)); }

AdrenoExecutor::AdrenoExecutor(Program p, cl::Device& dev, const Options& options) : prog_(std::move(p)), dev_(dev) {
  const Graph& g = prog_.graph;
  for (const Node& n : g.nodes())  // the attention kernel keeps one query head and all scores of a row in local memory
    if (n.op == Op::AttnBidir && (n.attr[2] > 128 || n.attr[0] > 1024))
      throw std::runtime_error("gpu attn_bidir: needs head_dim D <= 128 and T <= 1024, got D=" + std::to_string(n.attr[2]) + ", T=" + std::to_string(n.attr[0]));
  for (const Node& n : g.nodes()) if (is_xattn_op(n.op)) xattn_check_gpu_limits(n);  // ---- xattn ----
  if (sizeof(float) * prog_.plan.arena_floats > dev_.max_alloc_bytes())
    throw std::runtime_error("activation arena of " + std::to_string(sizeof(float) * prog_.plan.arena_floats >> 20) + " MiB exceeds the device's max single allocation of " + std::to_string(dev_.max_alloc_bytes() >> 20) + " MiB: reduce batch*seq");
  arena_ = dev_.alloc(sizeof(float) * prog_.plan.arena_floats);
  // Frozen weights used only as the right operand of fast-path matmuls are stored as fp16 (as laid out and,
  // when used as x W^T, transposed). Anything else that touches the weight keeps the fp32 buffer; so does everything
  // when Options::fp16_frozen_weights is off (then no product is a "fast" one: the weight is read as fp32).
  std::vector<char> updated(g.size(), 0), need_f32(g.size(), 0), need_w(g.size(), 0), need_wt(g.size(), 0);
  for (const auto& pg : prog_.param_grads) updated[static_cast<size_t>(pg.first)] = 1;
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    for (size_t k = 0; k < n.in.size(); ++k) {
      const size_t src = static_cast<size_t>(n.in[k]);
      if (g.node(n.in[k]).op != Op::Param) continue;
      const bool fast = options.fp16_frozen_weights && n.op == Op::MatMul && k == 1 && !updated[src] && (n.shape[0] % 8 == 0 || gemv_ok(n.shape[0], n.shape[1])) && n.shape[1] % 4 == 0 &&
                        !skinny_ok(n.shape[1], g.node(n.in[0]).shape[n.attr[0] ? 0 : 1]);
      if (!fast) need_f32[src] = 1;
      else (n.attr[1] ? need_wt : need_w)[src] = 1;
    }
  }
  hw_.assign(g.size(), nullptr); hwt_.assign(g.size(), nullptr); half_only_.assign(g.size(), 0);
  buf_.assign(g.size(), nullptr);
  external_.assign(g.size(), 0);
  size_t sa = 1, sb = 1, sr = 1;  // scratch sizes in floats
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    if (n.op == Op::Param && !updated[static_cast<size_t>(i)] && !need_f32[static_cast<size_t>(i)] && (need_w[static_cast<size_t>(i)] || need_wt[static_cast<size_t>(i)])) {
      half_only_[static_cast<size_t>(i)] = 1;
      buf_[i] = dev_.alloc(16); external_[i] = 1;  // placeholder; the values live in the fp16 copies
      const size_t hb = bytes(i) / 2;
      if (need_w[static_cast<size_t>(i)]) hw_[static_cast<size_t>(i)] = dev_.alloc(hb);
      if (need_wt[static_cast<size_t>(i)]) hwt_[static_cast<size_t>(i)] = dev_.alloc(hb);
    }
    else if (n.op == Op::Input || n.op == Op::Param) { buf_[i] = dev_.alloc(bytes(i)); external_[i] = 1; }
    else buf_[i] = dev_.sub_buffer(arena_, sizeof(float) * static_cast<size_t>(prog_.plan.offset[i]), bytes(i));
    if (n.op == Op::MatMul) {  // transposed copies for the fast GEMM path
      const auto& sa_ = g.node(n.in[0]).shape; const auto& sb_ = g.node(n.in[1]).shape;
      sa = std::max(sa, static_cast<size_t>(sa_[0] * sa_[1])); sb = std::max(sb, static_cast<size_t>(sb_[0] * sb_[1]));
    }
    if (n.op == Op::SoftmaxCE) sr = std::max(sr, static_cast<size_t>(g.node(n.in[0]).shape[0]));
    if (n.op == Op::RmsNormGradW) sr = std::max(sr, static_cast<size_t>(g.node(n.in[0]).shape[0]));
    sr = std::max(sr, vision_scratch_floats(g, n));  // vision ops keep per-channel / per-group statistics between their kernels
    if (n.op == Op::Mse) sr = std::max(sr, static_cast<size_t>(numel_of(g.node(n.in[0]).shape)));
    if (is_loss_family(n.op)) sr = std::max(sr, loss_scratch_floats(g, n));  // ---- loss ----
    if (is_ctc_op(n.op)) sr = std::max(sr, ctc_shared_scratch(g, n));  // ---- ctc ----
    sr = std::max(sr, encoder_scratch_floats(g, n));  // encoder backward: LayerNorm row statistics
  }
  // Frozen weights used as x W^T ([out][in] layout, e.g. HF checkpoints and the tied embedding) get a
  // [in][out] copy made once at upload time, so those products run on the coalesced 8x4 kernel.
  bt_.assign(g.size(), nullptr);
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    if (n.op != Op::MatMul || n.attr[0] || !n.attr[1]) continue;
    const Node& w = g.node(n.in[1]);
    const int M = static_cast<int>(n.shape[0]), N = static_cast<int>(n.shape[1]);
    if (w.op == Op::Param && !updated[static_cast<size_t>(n.in[1])] && !half_only_[static_cast<size_t>(n.in[1])] && !skinny_ok(N, g.node(n.in[0]).shape[1]) && M % 8 == 0 && N % 4 == 0 && !bt_[static_cast<size_t>(n.in[1])])
      bt_[static_cast<size_t>(n.in[1])] = dev_.alloc(bytes(n.in[1]));
  }
  // Transposed-activation cache: the same activation feeds several products per layer (q/k/v, gate/up, and the
  // LoRA branches), so keep a few transposed copies per run() instead of re-transposing each time.
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    if (n.op != Op::MatMul || n.attr[0]) continue;
    const size_t numel = static_cast<size_t>(numel_of(g.node(n.in[0]).shape));
    if (!no_opt() && numel <= (4u << 20)) tcap_floats_ = std::max(tcap_floats_, numel);
  }
  if (tcap_floats_) for (auto& t : tslot_) t.buf = dev_.alloc(tcap_floats_ * 4);
  scratch_a_ = dev_.alloc(sa * 4); scratch_b_ = dev_.alloc(sb * 4); scratch_r_ = dev_.alloc(sr * 4);
  node_scratch_.assign(g.size(), nullptr);  // transient per-node scratch lives in the arena, placed by the planner
  for (size_t i = 0; i < g.size(); ++i)
    if (i < prog_.plan.scratch_offset.size() && prog_.plan.scratch_offset[i] >= 0)
      node_scratch_[i] = dev_.sub_buffer(arena_, sizeof(float) * static_cast<size_t>(prog_.plan.scratch_offset[i]),
                                         sizeof(float) * static_cast<size_t>(node_scratch_floats(g, static_cast<int>(i))));
  index_ = std::make_unique<IndexGpu>(g, dev_, buf_);
}

AdrenoExecutor::~AdrenoExecutor() {
  try { dev_.finish(); } catch (...) {}
  for (size_t i = 0; i < buf_.size(); ++i) dev_.release(buf_[i]);  // sub-buffers before their parent
  for (cl_mem m : node_scratch_) if (m) dev_.release(m);
  for (cl_mem m : state1_) dev_.release(m);
  for (cl_mem m : state2_) dev_.release(m);
  for (cl_mem m : gacc_) dev_.release(m);
  if (gnorm_) dev_.release(gnorm_);
  for (auto& t : tslot_) if (t.buf) dev_.release(t.buf);
  for (cl_mem m : bt_) if (m) dev_.release(m);
  for (cl_mem m : hw_) if (m) dev_.release(m);
  for (cl_mem m : hwt_) if (m) dev_.release(m);
  dev_.release(scratch_a_); dev_.release(scratch_b_); dev_.release(scratch_r_);
  dev_.release(arena_);
}

void AdrenoExecutor::set_param(int node, const Tensor& t) {
  if (prog_.graph.node(node).op != Op::Param || t.shape() != prog_.graph.node(node).shape) throw std::invalid_argument("gpu: bad param");
  if (half_only_[static_cast<size_t>(node)]) {
    const size_t r = static_cast<size_t>(t.dim(0)), c = static_cast<size_t>(t.dim(1));
    std::vector<uint16_t> h(r * c);
    for (size_t i = 0; i < r * c; ++i) h[i] = float_to_half(t[i]);
    if (hw_[static_cast<size_t>(node)]) dev_.write(hw_[static_cast<size_t>(node)], h.data(), h.size() * 2);
    if (hwt_[static_cast<size_t>(node)]) {
      std::vector<uint16_t> ht(r * c);
      for (size_t i = 0; i < r; ++i) for (size_t j = 0; j < c; ++j) ht[j * r + i] = h[i * c + j];
      dev_.write(hwt_[static_cast<size_t>(node)], ht.data(), ht.size() * 2);
    }
    return;
  }
  dev_.write(buf_[node], t.data(), bytes(node));
  if (bt_[static_cast<size_t>(node)]) {
    const size_t r = static_cast<size_t>(t.dim(0)), c = static_cast<size_t>(t.dim(1));
    std::vector<float> tr(r * c);
    for (size_t i = 0; i < r; ++i) for (size_t j = 0; j < c; ++j) tr[j * r + i] = t[i * c + j];
    dev_.write(bt_[static_cast<size_t>(node)], tr.data(), bytes(node));
  }
}
Tensor AdrenoExecutor::get_param(int node) {
  if (prog_.graph.node(node).op != Op::Param || half_only_[static_cast<size_t>(node)]) throw std::invalid_argument("gpu: not a readable param");
  return read(node);
}
void AdrenoExecutor::set_input(int node, const Tensor& t) {
  if (prog_.graph.node(node).op != Op::Input || t.shape() != prog_.graph.node(node).shape) throw std::invalid_argument("gpu: bad input");
  validate_index_input(prog_.graph, node, t);  // ids / masks of the index ops: reject bad values here, not inside a kernel
  dev_.write(buf_[node], t.data(), bytes(node));
  index_->on_set_input(node, t);
}
Tensor AdrenoExecutor::read(int node) {
  Tensor t(prog_.graph.node(node).shape);
  dev_.read(buf_[node], t.data(), bytes(node));
  return t;
}
Tensor AdrenoExecutor::read_rows(int node, int64_t row0, int64_t rows) {
  const auto& sh = prog_.graph.node(node).shape;
  if (sh.size() != 2 || row0 < 0 || row0 + rows > sh[0]) throw std::invalid_argument("gpu: bad row range");
  Tensor t({rows, sh[1]});
  dev_.read(buf_[node], t.data(), sizeof(float) * t.numel(), sizeof(float) * static_cast<size_t>(row0 * sh[1]));
  return t;
}
float AdrenoExecutor::loss() { float v = 0; dev_.read(buf_[prog_.loss], &v, sizeof v); return v; }

static size_t up(size_t v, size_t m) { return (v + m - 1) / m * m; }

cl_mem AdrenoExecutor::transposed_a(int node, int M, int K) {
  const size_t numel = static_cast<size_t>(M) * static_cast<size_t>(K);
  cl_mem src = buf_[static_cast<size_t>(node)];
  if (numel > tcap_floats_) {  // too large to cache: use the single scratch buffer
    dev_.launch("transpose", {M, K, src, scratch_a_}, {up(K, 16), up(M, 16)}, {16, 16});
    return scratch_a_;
  }
  TSlot* victim = &tslot_[0];
  for (auto& s : tslot_) {
    if (s.node == node) { s.used = ++tclock_; return s.buf; }
    if (s.used < victim->used) victim = &s;
  }
  dev_.launch("transpose", {M, K, src, victim->buf}, {up(K, 16), up(M, 16)}, {16, 16});
  victim->node = node; victim->used = ++tclock_;
  return victim->buf;
}

// C[M,N] = op(A) op(B). Aligned shapes use the 8x4 blocked kernel (after transposing into the layout
// it wants); everything else uses the generic kernel so every shape is correct.
void AdrenoExecutor::launch_matmul(const Node& n, int id) {
  const Graph& g = prog_.graph;
  const auto& sa = g.node(n.in[0]).shape;
  const bool ta = n.attr[0], tb = n.attr[1];
  const int M = static_cast<int>(n.shape[0]), N = static_cast<int>(n.shape[1]), K = static_cast<int>(ta ? sa[0] : sa[1]);
  cl_mem A = buf_[n.in[0]], B = buf_[n.in[1]], C = buf_[id];
  cl_mem hb = tb ? hwt_[static_cast<size_t>(n.in[1])] : hw_[static_cast<size_t>(n.in[1])];
  if (hb) {  // frozen fp16 weight: [K][N] layout in both cases
    if (M == 1) {  // decoding: [1,K] x [K,N]
      batch_flops_ += 2.0 * K * N;
      dev_.launch("gemv_h", {K, N, A, hb, C}, {up(static_cast<size_t>(N / 4), 16), 16}, {16, 16});
      return;
    }
    cl_mem at = A;
    if (!ta) at = transposed_a(n.in[0], M, K);
    const size_t gx = static_cast<size_t>(N / 4), gy = static_cast<size_t>(M / 8);
    std::vector<size_t> local;
    if (gx % 16 == 0 && gy % 16 == 0) local = {16, 16};
    launch_gemm2d("gemm_blocked_h", {M, K, N, at, hb, C}, gx, gy, local, 2.0 * M * N * K);
    return;
  }
  if (skinny_ok(N, K)) {
    const char* name = N == 4 ? "gemm_skinny4" : N == 8 ? "gemm_skinny8" : "gemm_skinny16";
    dev_.launch(name, {M, K, N, static_cast<int>(ta), static_cast<int>(tb), A, B, C}, {static_cast<size_t>(M) * 64}, {64});
    return;
  }
  cl_mem wt = tb ? bt_[static_cast<size_t>(n.in[1])] : nullptr;  // pre-transposed frozen weight, if any
  const bool use_wt = wt && M % 8 == 0 && N % 4 == 0 && K > 0;
  if (!use_wt && !ta && tb && M % 4 == 0 && N % 4 == 0 && K % 4 == 0 && K > 0) {  // C = A B^T, both read along K
    const size_t gx = static_cast<size_t>(N / 4), gy = static_cast<size_t>(M / 4);
    std::vector<size_t> local;
    if (gx % 16 == 0 && gy % 16 == 0) local = {16, 16};
    launch_gemm2d("gemm_nt", {M, K, N, A, B, C}, gx, gy, local, 2.0 * M * N * K);
  } else if (M % 8 == 0 && N % 4 == 0 && K > 0) {
    cl_mem at = A, bk = B;
    if (!ta) at = transposed_a(n.in[0], M, K);  // A is [M][K]; the kernel wants [K][M]
    if (use_wt) bk = wt;
    else if (tb) {   // B is [N][K]; the kernel wants [K][N]
      dev_.launch("transpose", {N, K, B, scratch_b_}, {up(K, 16), up(N, 16)}, {16, 16});
      bk = scratch_b_;
    }
    const size_t gx = static_cast<size_t>(N / 4), gy = static_cast<size_t>(M / 8);
    std::vector<size_t> local;
    if (gx % 16 == 0 && gy % 16 == 0) local = {16, 16};  // measured best shape on Adreno 830
    launch_gemm2d("gemm_blocked", {M, K, N, at, bk, C}, gx, gy, local, 2.0 * M * N * K);
  } else {
    dev_.launch("gemm_generic", {M, K, N, static_cast<int>(ta), static_cast<int>(tb), A, B, C}, {up(N, 8), up(M, 8)}, {8, 8});
  }
}

void AdrenoExecutor::set_pacing(Pacing p) {
  p.share = std::min(1.0, std::max(0.2, p.share));
  p.slice_ms = std::min(50.0, std::max(0.5, p.slice_ms));
  pacing_ = p;
  pace_on_ = p.share < 0.999;
}

void AdrenoExecutor::launch_gemm2d(const char* kernel, std::initializer_list<cl::Arg> args, size_t gx, size_t gy, std::vector<size_t> local,
                                   double flops) {
  batch_flops_ += flops;
  size_t chunk = gy;
  if (pace_on_ && !profile_) {
    const double budget = std::max(1e6, pacing_.slice_ms * 0.5 * gflops_est_ * 1e6);  // flops one kernel may take
    if (flops > budget) {
      const size_t slices = std::min<size_t>(64, static_cast<size_t>(std::ceil(flops / budget)));
      chunk = (gy + slices - 1) / slices;
      if (!local.empty()) chunk = (chunk + local[1] - 1) / local[1] * local[1];  // keep work-group alignment
      chunk = std::max<size_t>(1, std::min(chunk, gy));
    }
  }
  if (chunk >= gy) { dev_.launch(kernel, args, {gx, gy}, local); return; }
  for (size_t y0 = 0; y0 < gy; y0 += chunk) {
    dev_.launch(kernel, args, {gx, std::min(chunk, gy - y0)}, local, {0, y0});
    maybe_yield();
  }
}

// After a burst of queued kernels: wait for it (sleeping, not spinning), learn how long it took, pause so
// the share target holds, and resize the next burst toward `slice_ms`.
void AdrenoExecutor::maybe_yield() {
  if (!pace_on_ || profile_) return;
  if (dev_.launch_count() - batch_start_ < batch_n_) return;
  dev_.finish();
  const auto now = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(now - batch_t0_).count();
  if (batch_flops_ > 0 && ms > 0.2) {  // rough GEMM speed, only trusted when the burst was mostly GEMM
    const double g = batch_flops_ / (ms * 1e6);
    gflops_est_ = std::min(3000.0, std::max(150.0, 0.7 * gflops_est_ + 0.3 * g));
  }
  if (ms > 1.5 * pacing_.slice_ms) batch_n_ = std::max<size_t>(2, batch_n_ * 2 / 3);
  else if (ms < 0.6 * pacing_.slice_ms) batch_n_ = std::min<size_t>(512, batch_n_ * 3 / 2 + 1);
  const double pause_ms = ms * (1.0 / pacing_.share - 1.0);
  if (pause_ms > 0.05) std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long>(pause_ms * 1000)));
  batch_start_ = dev_.launch_count();
  batch_flops_ = 0;
  batch_t0_ = std::chrono::steady_clock::now();
}

void AdrenoExecutor::run() {
  const Graph& g = prog_.graph;
  batch_start_ = dev_.launch_count(); batch_flops_ = 0; batch_t0_ = std::chrono::steady_clock::now();
  for (auto& t : tslot_) t.node = -1;  // activations are new each run: forget cached transposes
  for (int id = 0; id < static_cast<int>(g.size()); ++id) {
    const Node& n = g.node(id);
    if (n.op == Op::Input || n.op == Op::Param) continue;
    const auto in = [&](int i) { return buf_[n.in[static_cast<size_t>(i)]]; };
    const auto shp = [&](int i) -> const std::vector<int64_t>& { return g.node(n.in[static_cast<size_t>(i)]).shape; };
    const auto t_start = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    cl_mem out = buf_[id];
    const long cnt = static_cast<long>(numel_of(n.shape));
    const std::vector<size_t> g1{up(static_cast<size_t>(cnt), 64)};
    auto ew = [&](const char* k, std::initializer_list<cl::Arg> a) { dev_.launch(k, a, g1, {64}); };
    // conv helper: dims N,C,H,W of x; F,KH,KW from w; OH,OW from y
    auto conv_args = [&](const std::vector<int64_t>& xs, const std::vector<int64_t>& ws, const std::vector<int64_t>& ys) {
      return std::vector<int>{(int)xs[0], (int)xs[1], (int)xs[2], (int)xs[3], (int)ws[0], (int)ws[2], (int)ws[3], n.attr[0], (int)ys[2], (int)ys[3]};
    };
    switch (n.op) {
      case Op::MatMul: launch_matmul(n, id); break;
      case Op::AddBias: ew("add_bias", {(int)n.shape[0], (int)n.shape[1], in(0), in(1), out}); break;
      case Op::Relu: ew("relu", {cnt, in(0), out}); break;
      case Op::Tanh: ew("tanh_fwd", {cnt, in(0), out}); break;
      case Op::Reshape: ew("copy_buf", {cnt, in(0), out}); break;
      case Op::Add: ew("add", {cnt, in(0), in(1), out}); break;
      case Op::SumRows: dev_.launch("sum_rows", {(int)shp(0)[0], (int)shp(0)[1], in(0), out}, {up(shp(0)[1], 64)}, {64}); break;
      case Op::ReluGrad: ew("relu_grad", {cnt, in(0), in(1), out}); break;
      case Op::TanhGrad: ew("tanh_grad", {cnt, in(0), in(1), out}); break;
      case Op::Conv2d: {
        auto d = conv_args(shp(0), shp(1), n.shape);
        ew("conv2d", {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], in(0), in(1), in(2), out}); break;
      }
      case Op::Conv2dGradX: {  // out has x's shape; in(0)=w, in(1)=dy
        auto d = conv_args(n.shape, shp(0), shp(1));
        ew("conv2d_gx", {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], in(0), in(1), out}); break;
      }
      case Op::Conv2dGradW: {  // out has w's shape; in(0)=x, in(1)=dy
        auto d = conv_args(shp(0), n.shape, shp(1));
        ew("conv2d_gw", {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], in(0), in(1), out}); break;
      }
      case Op::Conv2dGradB: {
        const auto& s = shp(0);
        dev_.launch("conv2d_gb", {(int)s[0], (int)s[1], (int)(s[2] * s[3]), in(0), out}, {up(static_cast<size_t>(s[1]), 64)}, {64}); break;
      }
      // ---- conv ----
      case Op::Conv2dEx: case Op::ConvTranspose2d: case Op::Conv2dExGradX: case Op::Conv2dExGradW: case Op::Conv2dExGradB:
        launch_conv_node(dev_, g, id, buf_, node_scratch_[static_cast<size_t>(id)]); break;
      case Op::MaxPool2: { const auto& s = shp(0); ew("maxpool2", {(int)(s[0] * s[1]), (int)s[2], (int)s[3], in(0), out}); break; }
      // ---- vision ----
      case Op::MaxPool2d: case Op::AvgPool2d: case Op::AdaptiveAvgPool2d: case Op::BatchNormInfer: case Op::BatchNormTrain:
      case Op::BatchNormStats: case Op::GroupNorm: case Op::UpsampleNearest2d: case Op::UpsampleBilinear2d:
      case Op::PixelShuffle: case Op::PixelUnshuffle: case Op::Pad2d: case Op::MaxPool2dGrad: case Op::AvgPool2dGrad:
      case Op::AdaptiveAvgPool2dGrad: case Op::ChannelSum: case Op::BatchNormInferGradX: case Op::BatchNormInferGradGamma:
      case Op::BatchNormTrainGradX: case Op::BatchNormTrainGradGamma: case Op::GroupNormGradX: case Op::GroupNormGradGamma:
      case Op::UpsampleNearest2dGrad: case Op::UpsampleBilinear2dGrad: case Op::Pad2dGrad:
        launch_vision(dev_, g, n, id, buf_, scratch_r_);
        break;
      case Op::MaxPool2Grad: {
        const auto& s = shp(0);
        dev_.launch("maxpool2_grad", {(int)(s[0] * s[1]), (int)s[2], (int)s[3], in(0), in(1), out}, {up(static_cast<size_t>(numel_of(s)), 64)}, {64}); break;
      }
      case Op::SoftmaxCE: {
        const int B = (int)shp(0)[0], C = (int)shp(0)[1];
        dev_.launch("ce_rows", {B, C, in(0), in(1), scratch_r_}, {static_cast<size_t>(B) * 256}, {256});
        dev_.launch("reduce_sum_scale", {B, 1.0f, scratch_r_, out}, {256}, {256}); break;  // ce_rows already divided by the valid-row count
      }
      case Op::SoftmaxCEGrad: dev_.launch("ce_grad", {(int)shp(0)[0], (int)shp(0)[1], in(0), in(1), out}, {static_cast<size_t>(shp(0)[0]) * 256}, {256}); break;
      case Op::Mse: {
        const int c = (int)numel_of(shp(0));
        dev_.launch("sqdiff", {c, in(0), in(1), scratch_r_}, {up(static_cast<size_t>(c), 64)}, {64});
        dev_.launch("reduce_sum_scale", {c, 1.0f / static_cast<float>(c), scratch_r_, out}, {256}, {256}); break;
      }
      case Op::MseGrad: ew("mse_grad", {cnt, in(0), in(1), out}); break;
      // ---- loss ----  (kernels: kernels_loss_src.cpp, launches: loss_ops.cpp)
      case Op::L2Normalize: case Op::BceWithLogits: case Op::SoftmaxCELS: case Op::KlDivLogits: case Op::ContrastiveCE:
      case Op::TripletLoss: case Op::HuberLoss: case Op::CosineEmbedLoss: case Op::SeqLogprob: case Op::DpoLoss:
      case Op::L2NormalizeGrad: case Op::BceWithLogitsGrad: case Op::SoftmaxCELSGrad: case Op::KlDivLogitsGrad: case Op::ContrastiveCEGrad:
      case Op::TripletLossGrad: case Op::HuberLossGrad: case Op::CosineEmbedLossGrad: case Op::SeqLogprobGrad: case Op::DpoLossGrad: {
        cl_mem ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        launch_loss_node(dev_, g, n, out, ins, scratch_r_);
        break;
      }
      // ---- ctc ----  (kernels: kernels_ctc_src.cpp, launches: ctc_launch.cpp)
      case Op::CtcLoss: case Op::CtcLossGrad: {
        cl_mem ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        launch_ctc_node(dev_, g, n, out, ins, scratch_r_, node_scratch_[static_cast<size_t>(id)]);
        break;
      }
      // ---- rnn ----  (kernels: kernels_rnn_src.cpp, launches: rnn_launch.cpp)
      case Op::RnnSeq: case Op::RnnSeqGrad: {
        cl_mem ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        launch_rnn_node(dev_, g, n, out, ins);
        break;
      }
      case Op::Mul: ew("mul", {cnt, in(0), in(1), out}); break;
      case Op::Scale: ew("scale_k", {cnt, in(0), n.fattr, out}); break;
      case Op::Silu: ew("silu", {cnt, in(0), out}); break;
      case Op::SiluGrad: ew("silu_grad", {cnt, in(0), in(1), out}); break;
      // ---- tensor ----
      AIC_TENSOR_OP_CASES launch_tensor_op(dev_, g, n, id, buf_); break;
      case Op::RmsNorm: dev_.launch("rmsnorm", {(int)n.shape[0], (int)n.shape[1], n.fattr, in(0), in(1), out}, {up(static_cast<size_t>(n.shape[0]), 64)}, {64}); break;
      case Op::RmsNormGradX: dev_.launch("rmsnorm_gx", {(int)n.shape[0], (int)n.shape[1], n.fattr, in(0), in(1), in(2), out}, {up(static_cast<size_t>(n.shape[0]), 64)}, {64}); break;
      case Op::RmsNormGradW: {
        const int R = (int)shp(0)[0], H = (int)shp(0)[1];
        dev_.launch("rms_rs", {R, H, n.fattr, in(0), scratch_r_}, {up(static_cast<size_t>(R), 64)}, {64});
        dev_.launch("rmsnorm_gw", {R, H, in(0), in(1), scratch_r_, out}, {up(static_cast<size_t>(H), 64)}, {64}); break;
      }
      case Op::Rope: {
        const size_t total = static_cast<size_t>(n.shape[0]) * n.attr[1] * (n.attr[2] / 2);
        const RopeScaling sc = rope_scaling_unpack(n.attr + 4);
        dev_.launch("rope", {(int)n.shape[0], n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.fattr, sc.kind, sc.factor, sc.low_wavelen, sc.high_wavelen, in(0), out}, {up(total, 64)}, {64}); break;
      }
      case Op::RopePos: {
        const RopeScaling sc = rope_scaling_unpack(n.attr + 4);
        dev_.launch("rope_pos", {(int)n.shape[0], n.attr[0], n.attr[1], n.fattr, sc.kind, sc.factor, sc.low_wavelen, sc.high_wavelen, in(1), in(0), out},
                    {up(static_cast<size_t>(n.shape[0]) * n.attr[0] * (n.attr[1] / 2), 64)}, {64}); break;
      }
      case Op::KVWrite: { const int kvd = (int)shp(2)[1]; dev_.launch("kv_write", {kvd, in(2), in(3), in(4), in(0), in(1), out}, {up(static_cast<size_t>(kvd), 64)}, {64}); break; }
      case Op::AttnDecode: {
        const int H = n.attr[1], KV = n.attr[2], D = n.attr[3];
        if (D > 128) throw std::invalid_argument("gpu attention: head_dim must be <= 128");
        if (n.attr[0] > 1024) throw std::invalid_argument("gpu attention: context must be <= 1024");
        dev_.launch("attn_dec", {H, KV, D, in(0), in(1), in(2), in(3), out}, {static_cast<size_t>(H) * 64}, {64}); break;
      }
      case Op::Embedding: ew("embedding", {(int)n.shape[0], (int)n.shape[1], in(0), in(1), out}); break;
      case Op::LayerNorm: dev_.launch("layernorm", {(int)n.shape[0], (int)n.shape[1], n.fattr, in(0), in(1), in(2), out}, {static_cast<size_t>(n.shape[0]) * 256}, {256}); break;  // 256 = LNW
      case Op::Gelu: ew("gelu", {cnt, in(0), out}); break;
      case Op::AttnBidir:  // one 64-lane group per (row, head); T and D limits were checked in the constructor
        dev_.launch("attn_bidir", {(int)n.shape[0], n.attr[0], n.attr[1], n.attr[2], in(0), in(1), in(2), in(3), out}, {static_cast<size_t>(n.shape[0]) * n.attr[1] * 64}, {64}); break;
      // ---- index ----
      case Op::GatherRows: case Op::ScatterAdd: case Op::SegmentSoftmax: case Op::SegmentMax: case Op::MaskedFill: case Op::Where:
      case Op::SegmentSoftmaxGrad: case Op::SegmentMaxGrad: case Op::MaskKeep: index_->run(id, n, buf_); break;
      case Op::Attention: case Op::AttnLse: case Op::AttnRowDot: case Op::AttnGradQ: case Op::AttnGradK: case Op::AttnGradV: {
        const int R = (int)shp(0)[0], T = n.attr[0], H = n.attr[1], KV = n.attr[2], D = n.attr[3];
        if (D > 128) throw std::invalid_argument("gpu attention: head_dim must be <= 128");
        if (T > 1024) throw std::invalid_argument("gpu attention: seq must be <= 1024");
        const size_t per_head = up(static_cast<size_t>(R) * H, 64);                       // one item per (row, head)
        const size_t grp_head = static_cast<size_t>(R) * H * 64, grp_kv = static_cast<size_t>(R) * KV * 64;  // one 64-lane group each
        switch (n.op) {
          case Op::Attention: dev_.launch("attn_fwd", {R, T, H, KV, D, in(0), in(1), in(2), out}, {grp_head}, {64}); break;
          case Op::AttnLse: dev_.launch("attn_lse", {R, T, H, KV, D, in(0), in(1), out}, {grp_head}, {64}); break;
          case Op::AttnRowDot: dev_.launch("attn_rowdot", {R, H, D, in(0), in(1), out}, {per_head}, {64}); break;
          case Op::AttnGradQ: dev_.launch("attn_gq", {R, T, H, KV, D, in(0), in(1), in(2), in(3), in(4), in(5), out}, {grp_head}, {64}); break;
          case Op::AttnGradK: dev_.launch("attn_gk", {R, T, H, KV, D, in(0), in(1), in(2), in(3), in(4), in(5), out}, {grp_kv}, {64}); break;
          default: dev_.launch("attn_gv", {R, T, H, KV, D, in(0), in(1), in(2), in(3), out}, {grp_kv}, {64}); break;
        }
        break;
      }
      AIC_XATTN_OP_CASES {  // ---- xattn ----  (kernels: kernels_xattn_src.cpp, launches: xattn_launch.cpp)
        cl_mem ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        const double flops = xattn_flops(n);  // not added to batch_flops_: attention runs far below GEMM speed and would skew that estimate
        int slices = 1;
        if (pace_on_ && !profile_) slices = std::max(1, std::min(64, static_cast<int>(std::ceil(flops / std::max(1e6, pacing_.slice_ms * 0.5 * gflops_est_ * 1e6 / 8.0)))));
        launch_xattn_node(dev_, n, ins, out, slices, [this] { maybe_yield(); });
        break;
      }
      // ---- encoder backward ----
      case Op::LayerNormGradX: case Op::LayerNormGradGamma: case Op::GeluGrad: case Op::AttnBidirLse: case Op::AttnBidirGradQ:
      case Op::AttnBidirGradK: case Op::AttnBidirGradV:
        launch_encoder_node(dev_, g, n, id, buf_, scratch_r_); break;
      default: throw std::logic_error("gpu: unhandled op");
    }
    maybe_yield();
    if (profile_) {
      dev_.finish();
      node_ms_[static_cast<size_t>(id)] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    }
  }
}

void AdrenoExecutor::use_sgd(GpuSGD cfg) {
  opt_ = Opt::SGD; sgd_ = cfg; step_ = 0;
  for (cl_mem m : state1_) dev_.release(m);
  state1_.clear();
  for (auto& pg : prog_.param_grads) {
    cl_mem v = dev_.alloc(bytes(pg.first));
    std::vector<float> zero(bytes(pg.first) / 4, 0.0f);
    dev_.write(v, zero.data(), bytes(pg.first));
    state1_.push_back(v);
  }
}

void AdrenoExecutor::use_adamw(GpuAdamW cfg) {
  use_sgd({});  // allocates + zeroes the first state set
  opt_ = Opt::AdamW; adamw_ = cfg;
  for (cl_mem m : state2_) dev_.release(m);
  state2_.clear();
  for (auto& pg : prog_.param_grads) {
    cl_mem v = dev_.alloc(bytes(pg.first));
    std::vector<float> zero(bytes(pg.first) / 4, 0.0f);
    dev_.write(v, zero.data(), bytes(pg.first));
    state2_.push_back(v);
  }
}

void AdrenoExecutor::optimizer_update(const std::vector<cl_mem>& grads) {
  ++step_;
  for (size_t i = 0; i < prog_.param_grads.size(); ++i) {
    const int pn = prog_.param_grads[i].first;
    const int n = static_cast<int>(numel_of(prog_.graph.node(pn).shape));
    const std::vector<size_t> glob{up(static_cast<size_t>(n), 64)};
    if (opt_ == Opt::SGD) {
      dev_.launch("sgd_update", {n, buf_[pn], grads[i], state1_[i], sgd_.lr, sgd_.momentum, sgd_.weight_decay}, glob, {64});
    } else {
      const float bc1 = 1.0f - std::pow(adamw_.beta1, static_cast<float>(step_));
      const float bc2 = 1.0f - std::pow(adamw_.beta2, static_cast<float>(step_));
      dev_.launch("adamw_update", {n, buf_[pn], grads[i], state1_[i], state2_[i], adamw_.lr, adamw_.beta1, adamw_.beta2, adamw_.eps, adamw_.weight_decay, bc1, bc2}, glob, {64});
    }
  }
}

float AdrenoExecutor::train_step() {
  if (opt_ == Opt::None) throw std::logic_error("gpu: no optimizer selected");
  run();
  std::vector<cl_mem> grads;
  for (auto& pg : prog_.param_grads) grads.push_back(buf_[pg.second]);
  optimizer_update(grads);
  return loss();
}

void AdrenoExecutor::accumulate_grads(float weight) {
  if (gacc_.empty()) {
    for (auto& pg : prog_.param_grads) gacc_.push_back(dev_.alloc(bytes(pg.first)));
    gnorm_ = dev_.alloc(sizeof(float) * std::max<size_t>(1, prog_.param_grads.size()));
  }
  for (size_t i = 0; i < prog_.param_grads.size(); ++i) {
    const int n = static_cast<int>(numel_of(prog_.graph.node(prog_.param_grads[i].first).shape));
    dev_.launch("grad_acc", {n, weight, gacc_fresh_ ? 1 : 0, buf_[prog_.param_grads[i].second], gacc_[i]}, {up(static_cast<size_t>(n), 64)}, {64});
  }
  gacc_fresh_ = false;
}

double AdrenoExecutor::grad_norm() {
  if (gacc_fresh_) throw std::logic_error("gpu: grad_norm before accumulate_grads");
  for (size_t i = 0; i < gacc_.size(); ++i) {
    const int n = static_cast<int>(numel_of(prog_.graph.node(prog_.param_grads[i].first).shape));
    dev_.launch("sumsq_k", {n, gacc_[i], gnorm_, static_cast<int>(i)}, {256}, {256});
  }
  std::vector<float> part(gacc_.size());
  dev_.read(gnorm_, part.data(), part.size() * sizeof(float));
  double s = 0;
  for (float v : part) s += static_cast<double>(v);
  return std::sqrt(s);
}

void AdrenoExecutor::apply_update(float scale) {
  if (opt_ == Opt::None) throw std::logic_error("gpu: no optimizer selected");
  if (gacc_fresh_) throw std::logic_error("gpu: apply_update before accumulate_grads");
  if (scale != 1.0f)
    for (size_t i = 0; i < gacc_.size(); ++i) {
      const int n = static_cast<int>(numel_of(prog_.graph.node(prog_.param_grads[i].first).shape));
      dev_.launch("scale_k", {n, gacc_[i], scale, gacc_[i]}, {up(static_cast<size_t>(n), 64)}, {64});
    }
  optimizer_update(gacc_);
  gacc_fresh_ = true;
}

}  // namespace aic
