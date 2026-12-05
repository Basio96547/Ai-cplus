#pragma once
// Host-side CTC decoding and the string metrics of text recognition. Nothing here needs a graph or a device.
//
// Input convention: `lp` points to log-probabilities [T, C] (row-major, one row per frame), as produced by the recogniser's
// log_softmax; any monotone transform of them works for the greedy decoder, the beam search needs true log-probabilities
// (it sums path probabilities). NaN entries count as log 0.
//
//   ctc_greedy       best path: arg-max class per frame, collapse repeats, drop blanks. "a a" separated by a blank stays "aa".
//   ctc_beam_search  CTC prefix beam search (Hannun 2014): keeps the `beam` most probable label prefixes and sums over all
//                    alignments of a prefix (separately for paths that end in a blank and in a non-blank), so unlike the best
//                    path it returns the most probable *labelling*. Per frame only the `top_k` most probable classes (plus the
//                    blank) are expanded: cost O(T * beam * top_k log). With beam = 1 it is still not identical to greedy (it
//                    keeps the better of "extend" and "stay"), but its labelling is never less probable than the greedy one for
//                    a wide enough beam; tests/test_ocr.cpp checks the classic counter-example and the CTC likelihood.
//   levenshtein / character_error_rate  edit distance over symbols (code points or class ids), CER = sum of distances / sum of
//                    reference lengths (0 / 0 -> 0).
#include <cstddef>
#include <string>
#include <vector>

namespace aic::nn {

std::vector<int> ctc_greedy(const float* lp, int T, int C, int blank = 0);

struct BeamHypothesis {
  std::vector<int> labels;  // class ids, no blanks
  double log_prob = 0;      // log of the summed probability of every alignment that collapses to `labels`
};
// Best `n_best` hypotheses, most probable first (fewer when the beam holds fewer). Throws std::invalid_argument for T < 0,
// C < 1, blank outside [0, C), beam < 1.
std::vector<BeamHypothesis> ctc_beam_search(const float* lp, int T, int C, int blank = 0, int beam = 10, int top_k = 12, int n_best = 1);

// log probability of the labelling `labels` given the frames (the CTC loss of that target is the negative of this); -inf when impossible.
double ctc_log_likelihood(const float* lp, int T, int C, const std::vector<int>& labels, int blank = 0);

size_t levenshtein(const std::vector<int>& a, const std::vector<int>& b);
size_t levenshtein(const std::vector<char32_t>& a, const std::vector<char32_t>& b);

// Accumulates edit distance and reference length over many (reference, hypothesis) pairs.
struct ErrorRate {
  size_t edits = 0, ref_len = 0, lines = 0, exact = 0;
  void add(const std::vector<char32_t>& ref, const std::vector<char32_t>& hyp);
  double cer() const { return ref_len ? static_cast<double>(edits) / static_cast<double>(ref_len) : 0.0; }
  double exact_match() const { return lines ? static_cast<double>(exact) / static_cast<double>(lines) : 0.0; }
};

}  // namespace aic::nn
