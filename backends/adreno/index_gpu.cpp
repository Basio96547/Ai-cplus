#include "backends/adreno/index_gpu.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace aic {

using cl::cl_mem;

static size_t up(size_t v, size_t m) { return (v + m - 1) / m * m; }
static int I(int64_t v) { return static_cast<int>(v); }

bool IndexGpu::handles(Op op) {
  switch (op) {
    case Op::GatherRows: case Op::ScatterAdd: case Op::SegmentSoftmax: case Op::SegmentMax: case Op::MaskedFill: case Op::Where:
    case Op::SegmentSoftmaxGrad: case Op::SegmentMaxGrad: case Op::MaskKeep: return true;
    default: return false;
  }
}

IndexGpu::IndexGpu(const Graph& g, cl::Device& dev, const std::vector<cl_mem>& buf) : g_(g), dev_(dev) {
  size_t stat = 1, part = 1;  // scratch sizes in floats
  std::vector<char> zeroed(g.size(), 0);
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    if (!handles(n.op)) continue;
    // which input is the id tensor, with which bound, and how wide the per-row data is
    int slot = -1;
    int64_t E = 0, width = 0, rows = 0;
    switch (n.op) {
      case Op::ScatterAdd: slot = 1; E = g.node(n.in[0]).shape[0]; width = n.shape[1]; rows = n.shape[0]; break;
      case Op::SegmentSoftmax: case Op::SegmentSoftmaxGrad: slot = n.op == Op::SegmentSoftmax ? 1 : 2; E = n.shape[0]; width = n.shape[1]; rows = n.attr[0]; break;
      case Op::SegmentMax: case Op::SegmentMaxGrad: slot = 1; E = g.node(n.in[1]).shape[0]; width = n.shape[1]; rows = n.attr[0]; break;
      default: break;
    }
    if (slot >= 0) {
      plan_for(n.in[static_cast<size_t>(slot)], rows);
      stat = std::max(stat, static_cast<size_t>(rows * width));
      part = std::max(part, static_cast<size_t>(index_plan_max_chunks(E) * width));
    }
    // id and mask Inputs are zero-filled so an unbound one behaves like on the CPU (and no kernel ever reads garbage)
    for (size_t s = 0; s < n.in.size(); ++s) {
      const int in = n.in[s];
      if (g.node(in).op != Op::Input || zeroed[static_cast<size_t>(in)]) continue;
      if (index_use(g, n, s).bound < 0 && !is_mask_use(n, s)) continue;
      zeroed[static_cast<size_t>(in)] = 1;
      const std::vector<float> zeros(static_cast<size_t>(numel_of(g.node(in).shape)), 0.0f);
      dev_.write(buf[static_cast<size_t>(in)], zeros.data(), zeros.size() * sizeof(float));
    }
  }
  stat_a_ = dev_.alloc(stat * 4); stat_b_ = dev_.alloc(stat * 4);
  part_a_ = dev_.alloc(part * 4); part_b_ = dev_.alloc(part * 4);
  int last = -1;
  for (auto& [key, p] : plans_)  // keys are ordered by node: one pass per id tensor, plan of all-zero ids (what the CPU sees before set_input)
    if (key.first != last) { last = key.first; on_set_input(key.first, Tensor({numel_of(g.node(key.first).shape)})); }
}

IndexGpu::~IndexGpu() {
  for (auto& [key, p] : plans_)
    for (cl_mem m : {p.offsets, p.perm, p.heavy_row, p.heavy_c0, p.chunk_beg, p.chunk_end}) dev_.release(m);
  for (cl_mem m : {stat_a_, stat_b_, part_a_, part_b_}) dev_.release(m);
}

IndexGpu::Plan& IndexGpu::plan_for(int node, int64_t bound) {
  auto it = plans_.find({node, bound});
  if (it != plans_.end()) return it->second;
  Plan p;
  p.node = node;
  p.bound = bound;
  return plans_.emplace(std::make_pair(node, bound), p).first->second;
}

void IndexGpu::upload(Plan& p, const IndexPlan& h) {
  auto put = [&](cl_mem& m, const std::vector<int32_t>& v, size_t capacity) {
    if (!m) m = dev_.alloc(std::max<size_t>(capacity, 1) * sizeof(int32_t));
    if (!v.empty()) dev_.write(m, v.data(), v.size() * sizeof(int32_t));
  };
  put(p.offsets, h.offsets, static_cast<size_t>(p.bound) + 1);
  put(p.perm, h.perm, static_cast<size_t>(p.entries));
  put(p.heavy_row, h.heavy_row, static_cast<size_t>(index_plan_max_heavy(p.entries)));
  put(p.heavy_c0, h.heavy_c0, static_cast<size_t>(index_plan_max_heavy(p.entries)) + 1);
  put(p.chunk_beg, h.chunk_beg, static_cast<size_t>(index_plan_max_chunks(p.entries)));
  put(p.chunk_end, h.chunk_end, static_cast<size_t>(index_plan_max_chunks(p.entries)));
  p.n_heavy = static_cast<int>(h.heavy_row.size());
  p.n_chunks = static_cast<int>(h.chunk_beg.size());
}

void IndexGpu::on_set_input(int node, const Tensor& t) {
  for (auto& [key, p] : plans_) {
    if (key.first != node) continue;
    p.entries = static_cast<int64_t>(t.numel());
    upload(p, build_index_plan(t.data(), p.entries, p.bound));
  }
}

void IndexGpu::go(const char* kernel, std::initializer_list<cl::Arg> args, size_t count) {
  if (count == 0) return;  // an empty tensor: nothing to do (and a zero-sized NDRange is an error)
  dev_.launch(kernel, args, {up(count, 64)}, {64});
}

void IndexGpu::row_sum(const Plan& p, int F, cl_mem a, cl_mem b, bool mul, cl_mem out) {
  go("ix_sum_light", {F, I(p.bound), kIndexChunk, p.offsets, p.perm, a, b, static_cast<int>(mul), out}, static_cast<size_t>(p.bound) * static_cast<size_t>(F));
  if (p.n_chunks == 0) return;
  go("ix_sum_chunk", {F, p.n_chunks, p.chunk_beg, p.chunk_end, p.perm, a, b, static_cast<int>(mul), part_a_}, static_cast<size_t>(p.n_chunks) * static_cast<size_t>(F));
  go("ix_sum_heavy", {F, p.n_heavy, p.heavy_row, p.heavy_c0, part_a_, out}, static_cast<size_t>(p.n_heavy) * static_cast<size_t>(F));
}

void IndexGpu::row_max(const Plan& p, int F, cl_mem src, cl_mem val, cl_mem cnt) {
  go("ix_max_light", {F, I(p.bound), kIndexChunk, p.offsets, p.perm, src, val, cnt}, static_cast<size_t>(p.bound) * static_cast<size_t>(F));
  if (p.n_chunks == 0) return;
  go("ix_max_chunk", {F, p.n_chunks, p.chunk_beg, p.chunk_end, p.perm, src, part_a_, part_b_}, static_cast<size_t>(p.n_chunks) * static_cast<size_t>(F));
  go("ix_max_heavy", {F, p.n_heavy, p.heavy_row, p.heavy_c0, part_a_, part_b_, val, cnt}, static_cast<size_t>(p.n_heavy) * static_cast<size_t>(F));
}

void IndexGpu::softmax_stats(const Plan& p, int H, cl_mem x, cl_mem m, cl_mem z) {
  go("ix_sm_light", {H, I(p.bound), kIndexChunk, p.offsets, p.perm, x, m, z}, static_cast<size_t>(p.bound) * static_cast<size_t>(H));
  if (p.n_chunks == 0) return;
  go("ix_sm_chunk", {H, p.n_chunks, p.chunk_beg, p.chunk_end, p.perm, x, part_a_, part_b_}, static_cast<size_t>(p.n_chunks) * static_cast<size_t>(H));
  go("ix_sm_heavy", {H, p.n_heavy, p.heavy_row, p.heavy_c0, part_a_, part_b_, m, z}, static_cast<size_t>(p.n_heavy) * static_cast<size_t>(H));
}

void IndexGpu::run(int id, const Node& n, const std::vector<cl_mem>& buf) {
  const auto in = [&](size_t i) { return buf[static_cast<size_t>(n.in[i])]; };
  const auto shp = [&](size_t i) -> const std::vector<int64_t>& { return g_.node(n.in[i]).shape; };
  const cl_mem out = buf[static_cast<size_t>(id)];
  const size_t cnt = static_cast<size_t>(numel_of(n.shape));
  switch (n.op) {
    case Op::GatherRows:  // x[N,F], idx[E]
      go("ix_gather", {I(n.shape[0]), I(n.shape[1]), I(shp(0)[0]), in(0), in(1), out}, cnt);
      break;
    case Op::ScatterAdd: {  // src[E,F], idx[E]
      const Plan& p = plans_.at({n.in[1], n.shape[0]});
      row_sum(p, I(n.shape[1]), in(0), in(0), false, out);
      break;
    }
    case Op::SegmentSoftmax: {  // scores[E,H], seg[E]
      const Plan& p = plans_.at({n.in[1], n.attr[0]});
      softmax_stats(p, I(n.shape[1]), in(0), stat_a_, stat_b_);
      go("ix_sm_apply", {I(n.shape[0]), I(n.shape[1]), n.attr[0], in(1), in(0), stat_a_, stat_b_, out}, cnt);
      break;
    }
    case Op::SegmentSoftmaxGrad: {  // y, dy, seg
      const Plan& p = plans_.at({n.in[2], n.attr[0]});
      row_sum(p, I(n.shape[1]), in(0), in(1), true, stat_a_);  // sum over each segment of y * dy
      go("ix_sm_grad", {I(n.shape[0]), I(n.shape[1]), n.attr[0], in(2), in(0), in(1), stat_a_, out}, cnt);
      break;
    }
    case Op::SegmentMax: {  // src[E,F], seg[E]
      const Plan& p = plans_.at({n.in[1], n.shape[0]});
      row_max(p, I(n.shape[1]), in(0), out, stat_a_);
      break;
    }
    case Op::SegmentMaxGrad: {  // src, seg, dy
      const Plan& p = plans_.at({n.in[1], n.attr[0]});
      row_max(p, I(n.shape[1]), in(0), stat_b_, stat_a_);  // stat_b_ = the maxima, stat_a_ = how many entries attain each
      go("ix_max_grad", {I(n.shape[0]), I(n.shape[1]), n.attr[0], in(1), in(0), stat_b_, stat_a_, in(2), out}, cnt);
      break;
    }
    case Op::MaskedFill: go("ix_masked_fill", {I(cnt), n.attr[0], n.fattr, in(0), in(1), out}, cnt); break;
    case Op::Where: go("ix_where", {I(cnt), n.attr[0], in(0), in(1), in(2), out}, cnt); break;
    case Op::MaskKeep: go("ix_mask_keep", {I(cnt), n.attr[0], n.attr[1], in(0), in(1), out}, cnt); break;
    default: throw std::logic_error("gpu: not an index op");
  }
}

}  // namespace aic
