#include "compiler/memory_planner.h"

#include <algorithm>
#include <numeric>

#include "core/conv_geom.h"  // node_scratch_floats
#include "core/tensor.h"

namespace aic {

MemoryPlan plan_memory(const Graph& g, const std::vector<int>& keep, int64_t kAlign) {
  auto align_up = [kAlign](int64_t v) { return (v + kAlign - 1) / kAlign * kAlign; };
  const int n = static_cast<int>(g.size());
  std::vector<int> last(static_cast<size_t>(n));
  std::iota(last.begin(), last.end(), 0);  // a value lives at least at its definition
  for (int i = 0; i < n; ++i)
    for (int in : g.node(i).in) last[in] = std::max(last[in], i);
  for (int k : keep) last[k] = n;  // survives past the final op

  MemoryPlan plan;
  plan.offset.assign(static_cast<size_t>(n), -1);
  plan.scratch_offset.assign(static_cast<size_t>(n), -1);
  // One placement item per value and per node scratch region; time = node index. A value lives from its
  // definition to its last use, a scratch region only while its node runs (a node's inputs and output are
  // live at that same time, so scratch never overlaps them).
  struct Item { int node; bool scratch; int begin, end; int64_t size; };
  std::vector<Item> items;
  for (int i = 0; i < n; ++i) {
    const Op op = g.node(i).op;
    if (op == Op::Input || op == Op::Param) continue;
    items.push_back({i, false, i, last[i], align_up(numel_of(g.node(i).shape))});
    plan.naive_floats += static_cast<size_t>(items.back().size);
  }
  for (int i = 0; i < n; ++i) {
    const int64_t sc = node_scratch_floats(g, i);
    if (sc <= 0) continue;
    items.push_back({i, true, i, i, align_up(sc)});
    plan.naive_floats += static_cast<size_t>(items.back().size);
  }
  // Big buffers first: the usual greedy heuristic for offset assignment.
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.size > b.size; });

  std::vector<const Item*> placed;
  std::vector<int64_t> where;
  int64_t peak = 0;
  for (const Item& it : items) {
    std::vector<std::pair<int64_t, int64_t>> busy;  // [begin,end) of overlapping-lifetime buffers
    for (size_t k = 0; k < placed.size(); ++k) {
      if (placed[k]->end < it.begin || it.end < placed[k]->begin) continue;  // lifetimes disjoint -> may share
      busy.emplace_back(where[k], where[k] + placed[k]->size);
    }
    std::sort(busy.begin(), busy.end());
    int64_t cur = 0;
    for (auto& [b, e] : busy) {
      if (b - cur >= it.size) break;  // fits in the gap before this block
      cur = std::max(cur, e);
    }
    (it.scratch ? plan.scratch_offset : plan.offset)[static_cast<size_t>(it.node)] = cur;
    peak = std::max(peak, cur + it.size);
    placed.push_back(&it);
    where.push_back(cur);
  }
  plan.arena_floats = static_cast<size_t>(peak);
  return plan;
}

}  // namespace aic
