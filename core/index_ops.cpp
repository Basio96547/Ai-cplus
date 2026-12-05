#include "core/index_ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace aic {

IndexUse index_use(const Graph& g, const Node& n, size_t slot) {
  switch (n.op) {
    case Op::Embedding:  // not part of the family, but its ids get the same host-side validation (no padding: it has no meaning there)
      if (slot == 1) return {g.node(n.in[0]).shape[0], false};
      break;
    case Op::GatherRows: if (slot == 1) return {g.node(n.in[0]).shape[0], true}; break;
    case Op::ScatterAdd: if (slot == 1) return {n.shape[0], true}; break;
    case Op::SegmentSoftmax: case Op::SegmentMax: if (slot == 1) return {n.attr[0], true}; break;
    case Op::SegmentSoftmaxGrad: if (slot == 2) return {n.attr[0], true}; break;
    case Op::SegmentMaxGrad: if (slot == 1) return {n.attr[0], true}; break;
    default: break;
  }
  return {};
}

bool is_mask_use(const Node& n, size_t slot) {
  return (n.op == Op::MaskedFill && slot == 1) || (n.op == Op::Where && slot == 0) || (n.op == Op::MaskKeep && slot == 0);
}

void validate_index_input(const Graph& g, int node, const Tensor& t) {
  const Node& in = g.node(node);
  int64_t bound = -1;
  bool negative_ok = true, mask = false;
  const Node* by = nullptr;
  for (int i = 0; i < static_cast<int>(g.size()); ++i) {
    const Node& n = g.node(i);
    for (size_t s = 0; s < n.in.size(); ++s) {
      if (n.in[s] != node) continue;
      const IndexUse u = index_use(g, n, s);
      if (u.bound >= 0 && (bound < 0 || u.bound < bound)) { bound = u.bound; by = &n; }
      if (u.bound >= 0 && !u.negative_ok) negative_ok = false;
      if (is_mask_use(n, s)) { mask = true; by = &n; }
    }
  }
  if (bound < 0 && !mask) return;
  const std::string who = std::string("input '") + (in.name.empty() ? "#" + std::to_string(node) : in.name) + "' (used by " + op_name(by->op) + ")";
  for (size_t i = 0; i < t.numel(); ++i) {
    const float v = t[i];
    if (mask) {
      if (v != 0.0f && v != 1.0f) throw std::runtime_error(who + ": mask value " + std::to_string(v) + " at position " + std::to_string(i) + " is not 0 or 1");
    }
    if (bound < 0) continue;
    if (std::isnan(v) || std::isinf(v) || v != std::floor(v))
      throw std::runtime_error(who + ": id " + std::to_string(v) + " at position " + std::to_string(i) + " is not an integer");
    if (v >= static_cast<float>(bound))
      throw std::runtime_error(who + ": id " + std::to_string(static_cast<long long>(v)) + " at position " + std::to_string(i) + " is out of range [0, " + std::to_string(bound) + ")");
    if (v < 0.0f && !negative_ok)
      throw std::runtime_error(who + ": id " + std::to_string(static_cast<long long>(v)) + " at position " + std::to_string(i) + " is negative (padding ids are not allowed here)");
  }
}

IndexPlan build_index_plan(const float* idx, int64_t entries, int64_t bound, int chunk) {
  if (entries < 0 || bound < 0 || bound > kMaxIndexExtent || entries > kMaxIndexExtent || chunk < 1) throw std::invalid_argument("build_index_plan: bad sizes");
  IndexPlan p;
  p.bound = bound;
  p.chunk = chunk;
  p.offsets.assign(static_cast<size_t>(bound) + 1, 0);
  // counting sort: stable, so the entries of a row stay in ascending entry order
  for (int64_t e = 0; e < entries; ++e) {
    const int64_t r = index_row(idx[e], bound);
    if (r >= 0) ++p.offsets[static_cast<size_t>(r) + 1];
  }
  for (int64_t r = 0; r < bound; ++r) p.offsets[static_cast<size_t>(r) + 1] += p.offsets[static_cast<size_t>(r)];
  p.perm.assign(static_cast<size_t>(p.offsets[static_cast<size_t>(bound)]), 0);
  std::vector<int32_t> fill(p.offsets.begin(), p.offsets.end() - 1);
  for (int64_t e = 0; e < entries; ++e) {
    const int64_t r = index_row(idx[e], bound);
    if (r >= 0) p.perm[static_cast<size_t>(fill[static_cast<size_t>(r)]++)] = static_cast<int32_t>(e);
  }
  p.heavy_c0.push_back(0);
  for (int64_t r = 0; r < bound; ++r) {
    const int32_t lo = p.offsets[static_cast<size_t>(r)], hi = p.offsets[static_cast<size_t>(r) + 1];
    if (hi - lo <= chunk) continue;
    p.heavy_row.push_back(static_cast<int32_t>(r));
    for (int32_t b = lo; b < hi; b += chunk) {
      p.chunk_beg.push_back(b);
      p.chunk_end.push_back(std::min<int32_t>(b + chunk, hi));
    }
    p.heavy_c0.push_back(static_cast<int32_t>(p.chunk_beg.size()));
  }
  return p;
}

}  // namespace aic
