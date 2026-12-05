#include "nn/loss_recipes.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace aic::nn {

namespace {
[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument(what); }
void need(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
const std::vector<int64_t>& shape_of(const Graph& g, int id, const char* fn, const char* arg) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), std::string(fn) + ": " + arg + " is not a node of the graph");
  return g.node(id).shape;
}
// log sigmoid(z) = -softplus(-z), stable for every z
double log_sigmoid(double z) { return -(std::max(-z, 0.0) + std::log1p(std::exp(-std::fabs(z)))); }
}  // namespace

// ---- SFT --------------------------------------------------------------------------------------------------------------------
Tensor sft_labels(const Tensor& ids, int batch, int seq, const std::vector<int>& prompt_len, const std::vector<int>& length) {
  if (batch <= 0 || seq <= 0) bad("sft_labels: batch and seq must be positive");
  if (ids.numel() != static_cast<size_t>(batch) * static_cast<size_t>(seq))
    bad("sft_labels: ids has " + std::to_string(ids.numel()) + " values, expected batch * seq = " + std::to_string(static_cast<int64_t>(batch) * seq));
  if (prompt_len.size() != static_cast<size_t>(batch)) bad("sft_labels: prompt_len needs one entry per sequence (" + std::to_string(batch) + ")");
  if (!length.empty() && length.size() != static_cast<size_t>(batch)) bad("sft_labels: length must be empty or have one entry per sequence (" + std::to_string(batch) + ")");
  Tensor labels({static_cast<int64_t>(batch) * seq}, -1.0f);
  for (int b = 0; b < batch; ++b) {
    const int pl = prompt_len[static_cast<size_t>(b)], len = length.empty() ? seq : length[static_cast<size_t>(b)];
    if (pl < 0 || len < pl || len > seq)
      bad("sft_labels: sequence " + std::to_string(b) + " needs 0 <= prompt_len <= length <= seq, got prompt_len " + std::to_string(pl) +
          ", length " + std::to_string(len) + ", seq " + std::to_string(seq));
    for (int t = 0; t + 1 < len; ++t)
      if (t + 1 >= pl) labels[static_cast<size_t>(b) * seq + t] = ids[static_cast<size_t>(b) * seq + t + 1];
  }
  return labels;
}

int sft_loss(Graph& g, int logits, int labels, float label_smoothing) { return g.softmax_ce_ls(logits, labels, label_smoothing); }

// ---- distillation -----------------------------------------------------------------------------------------------------
Tensor valid_mask(const Tensor& labels, int64_t V) {
  Tensor m(labels.shape());
  for (size_t i = 0; i < labels.numel(); ++i) m[i] = (labels[i] >= 0.0f && labels[i] < static_cast<float>(V)) ? 1.0f : 0.0f;
  return m;
}

int distill_loss(Graph& g, int student_logits, int teacher_logits, int labels, float temperature, float kd_weight, float label_smoothing,
                 int mask) {
  need(kd_weight > 0.0f && kd_weight <= 1.0f, "distill_loss: kd_weight must be in (0, 1], got " + std::to_string(kd_weight));
  (void)shape_of(g, student_logits, "distill_loss", "student_logits");
  if (kd_weight == 1.0f) return g.kl_div_logits(student_logits, teacher_logits, temperature, mask);
  need(labels >= 0, "distill_loss: kd_weight < 1 keeps a cross-entropy share, so the labels input is required");
  const int kl = g.kl_div_logits(student_logits, teacher_logits, temperature, mask);
  const int ce = g.softmax_ce_ls(student_logits, labels, label_smoothing);
  return g.add(g.scale(ce, 1.0f - kd_weight), g.scale(kl, kd_weight));
}

// ---- DPO ----------------------------------------------------------------------------------------------------------------------
DpoBatch pack_dpo_batch(const std::vector<PreferenceExample>& examples, int seq, int pad_id) {
  if (examples.empty()) bad("pack_dpo_batch: no preference pairs");
  if (seq <= 1) bad("pack_dpo_batch: seq must be at least 2");
  if (pad_id < 0) bad("pack_dpo_batch: pad_id must be >= 0");
  const int pairs = static_cast<int>(examples.size());
  DpoBatch b;
  b.pairs = pairs;
  b.seq = seq;
  b.ids = Tensor({static_cast<int64_t>(2) * pairs * seq}, static_cast<float>(pad_id));
  b.labels = Tensor({static_cast<int64_t>(2) * pairs * seq}, -1.0f);
  for (int i = 0; i < pairs; ++i) {
    const PreferenceExample& e = examples[static_cast<size_t>(i)];
    if (e.prompt.empty()) bad("pack_dpo_batch: pair " + std::to_string(i) + " has an empty prompt");
    for (int side = 0; side < 2; ++side) {
      const std::vector<int>& comp = side == 0 ? e.chosen : e.rejected;
      const char* which = side == 0 ? "chosen" : "rejected";
      if (comp.empty()) bad("pack_dpo_batch: pair " + std::to_string(i) + " has an empty " + which + " completion");
      const size_t total = e.prompt.size() + comp.size();
      if (total > static_cast<size_t>(seq))
        bad("pack_dpo_batch: pair " + std::to_string(i) + " " + which + " sequence has " + std::to_string(total) + " tokens, more than seq = " + std::to_string(seq));
      const size_t row = static_cast<size_t>(side) * static_cast<size_t>(pairs) + static_cast<size_t>(i);
      float* ids = b.ids.data() + row * static_cast<size_t>(seq);
      float* lab = b.labels.data() + row * static_cast<size_t>(seq);
      size_t t = 0;
      for (int tok : e.prompt) { if (tok < 0) bad("pack_dpo_batch: negative token id"); ids[t++] = static_cast<float>(tok); }
      for (int tok : comp) { if (tok < 0) bad("pack_dpo_batch: negative token id"); ids[t++] = static_cast<float>(tok); }
      for (size_t p = e.prompt.size() - 1; p + 1 < total; ++p) lab[p] = ids[p + 1];  // predict every completion token
    }
  }
  return b;
}

DpoGraph wire_dpo_packed(Graph& g, int logits, int labels, int pairs, int seq, float beta, float label_smoothing) {
  need(pairs > 0 && seq > 0, "wire_dpo_packed: pairs and seq must be positive");
  const std::vector<int64_t> ls = shape_of(g, logits, "wire_dpo_packed", "logits");
  need(ls.size() == 2 && ls[0] == static_cast<int64_t>(2) * pairs * seq,
       "wire_dpo_packed: logits must have 2 * pairs * seq = " + std::to_string(static_cast<int64_t>(2) * pairs * seq) + " rows, got shape " +
           (ls.size() == 2 ? std::to_string(ls[0]) + "x" + std::to_string(ls[1]) : std::string("of rank ") + std::to_string(ls.size())));
  DpoGraph d;
  d.seq_logprob = g.seq_logprob(logits, labels, seq);
  d.ref = g.input({static_cast<int64_t>(2) * pairs}, "dpo_ref");
  d.loss = g.dpo_loss_packed(d.seq_logprob, d.ref, beta, label_smoothing);
  return d;
}

DpoTwoPass wire_dpo_two_pass(Graph& g, int logits_chosen, int labels_chosen, int logits_rejected, int labels_rejected, int seq, float beta,
                             float label_smoothing) {
  need(seq > 0, "wire_dpo_two_pass: seq must be positive");
  const std::vector<int64_t> lc = shape_of(g, logits_chosen, "wire_dpo_two_pass", "logits_chosen");  // copies: the graph grows below
  const std::vector<int64_t> lr = shape_of(g, logits_rejected, "wire_dpo_two_pass", "logits_rejected");
  need(lc.size() == 2 && lr.size() == 2 && lc[0] > 0 && lc[0] % seq == 0 && lc[0] == lr[0],
       "wire_dpo_two_pass: the chosen and rejected logits must both have the same number of rows, a multiple of seq = " + std::to_string(seq));
  DpoTwoPass d;
  d.seq_chosen = g.seq_logprob(logits_chosen, labels_chosen, seq);
  d.seq_rejected = g.seq_logprob(logits_rejected, labels_rejected, seq);
  const int64_t pairs = lc[0] / seq;
  d.ref_chosen = g.input({pairs}, "dpo_ref_chosen");
  d.ref_rejected = g.input({pairs}, "dpo_ref_rejected");
  d.loss = g.dpo_loss(d.seq_chosen, d.seq_rejected, d.ref_chosen, d.ref_rejected, beta, label_smoothing);
  return d;
}

DpoStats dpo_stats(const float* policy, const float* reference, int pairs, float beta, float label_smoothing) {
  if (pairs <= 0) bad("dpo_stats: pairs must be positive");
  if (!policy || !reference) bad("dpo_stats: null log-prob pointer");
  if (!(beta > 0.0f)) bad("dpo_stats: beta must be positive");
  if (!(label_smoothing >= 0.0f && label_smoothing <= 0.5f)) bad("dpo_stats: label_smoothing must be in [0, 0.5]");
  DpoStats s;
  const double eps = label_smoothing;
  for (int i = 0; i < pairs; ++i) {
    const double dc = static_cast<double>(policy[i]) - reference[i];
    const double dr = static_cast<double>(policy[pairs + i]) - reference[pairs + i];
    const double z = static_cast<double>(beta) * (dc - dr);
    s.loss += -(1.0 - eps) * log_sigmoid(z) - eps * log_sigmoid(-z);
    s.margin += z;
    s.accuracy += z > 0.0 ? 1.0 : 0.0;
    s.chosen_logratio += dc;
    s.rejected_logratio += dr;
  }
  const double n = pairs;
  s.loss /= n; s.margin /= n; s.accuracy /= n; s.chosen_logratio /= n; s.rejected_logratio /= n;
  return s;
}

}  // namespace aic::nn
