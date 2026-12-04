#include "compiler/memory_planner.h"

#include <algorithm>
#include <numeric>

#include "core/tensor.h"

namespace aic {

namespace {
constexpr int64_t kAlign = 16;  // floats = 64 bytes (cache line)
int64_t align_up(int64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
}  // namespace

MemoryPlan plan_memory(const Graph& g, const std::vector<int>& keep) {
  const int n = static_cast<int>(g.size());
  std::vector<int> last(static_cast<size_t>(n));
  std::iota(last.begin(), last.end(), 0);  // a value lives at least at its definition
  for (int i = 0; i < n; ++i)
    for (int in : g.node(i).in) last[in] = std::max(last[in], i);
  for (int k : keep) last[k] = n;  // survives past the final op

  MemoryPlan plan;
  plan.offset.assign(static_cast<size_t>(n), -1);
  std::vector<int> ids;
  for (int i = 0; i < n; ++i) {
    const Op op = g.node(i).op;
    if (op == Op::Input || op == Op::Param) continue;
    ids.push_back(i);
    plan.naive_floats += static_cast<size_t>(align_up(numel_of(g.node(i).shape)));
  }
  // Big buffers first: the usual greedy heuristic for offset assignment.
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
    return numel_of(g.node(a).shape) > numel_of(g.node(b).shape);
  });

  std::vector<int> placed;
  int64_t peak = 0;
  for (int id : ids) {
    const int64_t sz = align_up(numel_of(g.node(id).shape));
    std::vector<std::pair<int64_t, int64_t>> busy;  // [begin,end) of overlapping-lifetime buffers
    for (int p : placed) {
      if (last[p] < id || last[id] < p) continue;  // lifetimes disjoint -> may share
      const int64_t b = plan.offset[p];
      busy.emplace_back(b, b + align_up(numel_of(g.node(p).shape)));
    }
    std::sort(busy.begin(), busy.end());
    int64_t cur = 0;
    for (auto& [b, e] : busy) {
      if (b - cur >= sz) break;  // fits in the gap before this block
      cur = std::max(cur, e);
    }
    plan.offset[id] = cur;
    peak = std::max(peak, cur + sz);
    placed.push_back(id);
  }
  plan.arena_floats = static_cast<size_t>(peak);
  return plan;
}

}  // namespace aic
