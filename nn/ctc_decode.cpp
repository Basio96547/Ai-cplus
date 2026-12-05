#include "nn/ctc_decode.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace aic::nn {

namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

double clean(float v) { return std::isnan(v) ? kNegInf : static_cast<double>(v); }

double lse(double a, double b) {
  if (a == kNegInf) return b;
  if (b == kNegInf) return a;
  const double m = std::max(a, b);
  return m + std::log1p(std::exp(-std::fabs(a - b)));
}

struct PrefixState { double pb = kNegInf, pnb = kNegInf; double total() const { return lse(pb, pnb); } };

void check_dims(int T, int C, int blank) {
  if (T < 0) throw std::invalid_argument("ctc decode: T < 0");
  if (C < 1) throw std::invalid_argument("ctc decode: C < 1");
  if (blank < 0 || blank >= C) throw std::invalid_argument("ctc decode: blank outside [0, C)");
}

}  // namespace

std::vector<int> ctc_greedy(const float* lp, int T, int C, int blank) {
  check_dims(T, C, blank);
  std::vector<int> out;
  int prev = -1;
  for (int t = 0; t < T; ++t) {
    const float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(C);
    int best = 0;
    double bv = kNegInf;
    for (int c = 0; c < C; ++c) {
      const double v = clean(row[c]);
      if (v > bv || (c == 0 && bv == kNegInf)) { bv = v; best = c; }
    }
    if (best != prev && best != blank) out.push_back(best);
    prev = best;
  }
  return out;
}

std::vector<BeamHypothesis> ctc_beam_search(const float* lp, int T, int C, int blank, int beam, int top_k, int n_best) {
  check_dims(T, C, blank);
  if (beam < 1) throw std::invalid_argument("ctc decode: beam < 1");
  top_k = std::max(1, std::min(top_k, C));
  using Key = std::vector<int>;
  std::map<Key, PrefixState> cur;
  cur[Key{}].pb = 0.0;  // the empty prefix, probability 1 (before any frame it "ends in a blank")
  std::vector<int> order(static_cast<size_t>(C));
  for (int t = 0; t < T; ++t) {
    const float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(C);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) { return clean(row[a]) > clean(row[b]) || (clean(row[a]) == clean(row[b]) && a < b); });
    std::vector<int> cand(order.begin(), order.begin() + top_k);
    if (std::find(cand.begin(), cand.end(), blank) == cand.end()) cand.push_back(blank);
    std::map<Key, PrefixState> nxt;
    for (const auto& [prefix, st] : cur) {
      const double ptot = st.total();
      for (int c : cand) {
        const double p = clean(row[c]);
        if (p == kNegInf) continue;
        if (c == blank) {
          PrefixState& s = nxt[prefix];
          s.pb = lse(s.pb, ptot + p);
          continue;
        }
        const int last = prefix.empty() ? -1 : prefix.back();
        Key ext = prefix;
        ext.push_back(c);
        PrefixState& e = nxt[ext];
        if (c == last) {
          e.pnb = lse(e.pnb, st.pb + p);                 // a repeat needs a blank in between to be a new symbol
          PrefixState& same = nxt[prefix];
          same.pnb = lse(same.pnb, st.pnb + p);          // otherwise it stays one symbol
        } else {
          e.pnb = lse(e.pnb, ptot + p);
        }
      }
    }
    // keep the `beam` best prefixes (ties: shorter, then lexicographic: deterministic)
    std::vector<std::pair<Key, PrefixState>> items(nxt.begin(), nxt.end());
    const size_t keep = std::min(items.size(), static_cast<size_t>(beam));
    std::partial_sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(keep), items.end(), [](const auto& a, const auto& b) {
      const double ta = a.second.total(), tb = b.second.total();
      if (ta != tb) return ta > tb;
      return a.first < b.first;
    });
    items.resize(keep);
    cur.clear();
    for (auto& it : items) cur.emplace(std::move(it.first), it.second);
    if (cur.empty()) { cur[Key{}].pb = kNegInf; break; }  // every path impossible
  }
  std::vector<BeamHypothesis> out;
  for (const auto& [k, s] : cur) out.push_back({k, s.total()});
  std::sort(out.begin(), out.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) { return a.log_prob != b.log_prob ? a.log_prob > b.log_prob : a.labels < b.labels; });
  if (static_cast<int>(out.size()) > std::max(1, n_best)) out.resize(static_cast<size_t>(std::max(1, n_best)));
  return out;
}

double ctc_log_likelihood(const float* lp, int T, int C, const std::vector<int>& labels, int blank) {
  check_dims(T, C, blank);
  for (int l : labels) if (l < 0 || l >= C || l == blank) return kNegInf;
  const size_t S = 2 * labels.size() + 1;
  std::vector<double> a(S, kNegInf), b(S, kNegInf);
  auto lab = [&](size_t s) { return s % 2 == 0 ? blank : labels[s / 2]; };
  if (T == 0) return labels.empty() ? 0.0 : kNegInf;
  a[0] = clean(lp[blank]);
  if (S > 1) a[1] = clean(lp[labels[0]]);
  for (int t = 1; t < T; ++t) {
    const float* row = lp + static_cast<size_t>(t) * static_cast<size_t>(C);
    for (size_t s = 0; s < S; ++s) {
      double v = a[s];
      if (s >= 1) v = lse(v, a[s - 1]);
      if (s >= 2 && s % 2 == 1 && lab(s) != lab(s - 2)) v = lse(v, a[s - 2]);
      b[s] = v == kNegInf ? kNegInf : v + clean(row[lab(s)]);
    }
    a.swap(b);
  }
  return S > 1 ? lse(a[S - 1], a[S - 2]) : a[0];
}

namespace {
template <class V>
size_t edit_distance(const V& a, const V& b) {
  std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
  std::iota(prev.begin(), prev.end(), size_t{0});
  for (size_t i = 1; i <= a.size(); ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0u : 1u)});
    prev.swap(cur);
  }
  return prev[b.size()];
}
}  // namespace

size_t levenshtein(const std::vector<int>& a, const std::vector<int>& b) { return edit_distance(a, b); }
size_t levenshtein(const std::vector<char32_t>& a, const std::vector<char32_t>& b) { return edit_distance(a, b); }

void ErrorRate::add(const std::vector<char32_t>& ref, const std::vector<char32_t>& hyp) {
  const size_t d = levenshtein(ref, hyp);
  edits += d;
  ref_len += ref.size();
  ++lines;
  if (d == 0) ++exact;
}

}  // namespace aic::nn
