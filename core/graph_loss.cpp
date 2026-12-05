// Graph builders of the loss family. Shapes are inferred and validated here; the error messages name the op, the
// argument and the offending shapes (std::runtime_error). The numerical definitions are in backends/cpu/kernels_loss.cpp.
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/graph.h"
#include "core/graph_loss.h"
#include "core/tensor.h"

namespace aic {

namespace {

std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
// The shape of node `id`, naming the op and the argument when the id is not a node of this graph.
const std::vector<int64_t>& shape_of(const Graph& g, int id, const char* op, const char* arg) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), std::string(op) + ": " + arg + " is not a node of this graph (id " + std::to_string(id) + ")");
  return g.node(id).shape;
}
void need_matrix(const std::vector<int64_t>& s, const char* op, const char* arg) {
  need(s.size() == 2 && s[0] > 0 && s[1] > 0, std::string(op) + ": " + arg + " must be a non-empty [rows,cols] matrix, got " + shape_str(s));
}
void need_vector(const std::vector<int64_t>& s, int64_t n, const char* op, const char* arg, const char* what) {
  need(s.size() == 1 && s[0] == n, std::string(op) + ": " + arg + " must be " + shape_str({n}) + " (" + what + "), got " + shape_str(s));
}
void need_positive(float v, const char* op, const char* what) {
  need(std::isfinite(v) && v > 0.0f, std::string(op) + ": " + what + " must be finite and > 0, got " + std::to_string(v));
}

}  // namespace

int Graph::l2_normalize(int x, float eps) {
  const auto& s = shape_of(*this, x, "l2_normalize", "x");
  need_matrix(s, "l2_normalize", "x");
  need_positive(eps, "l2_normalize", "eps");
  return add_node(Op::L2Normalize, {x}, s, {}, eps);
}

int Graph::bce_with_logits(int logits, int targets, int pos_weight) {
  const auto& s = shape_of(*this, logits, "bce_with_logits", "logits");
  const auto& t = shape_of(*this, targets, "bce_with_logits", "targets");
  need(!s.empty() && numel_of(s) > 0, "bce_with_logits: logits must be non-empty, got " + shape_str(s));
  need(t == s, "bce_with_logits: targets must have the shape of logits " + shape_str(s) + ", got " + shape_str(t));
  if (pos_weight < 0) return add_node(Op::BceWithLogits, {logits, targets}, {1});
  need_vector(shape_of(*this, pos_weight, "bce_with_logits", "pos_weight"), s.back(), "bce_with_logits", "pos_weight", "one weight per class = last dim of logits");
  return add_node(Op::BceWithLogits, {logits, targets, pos_weight}, {1}, {1});
}

int Graph::softmax_ce_ls(int logits, int labels, float smoothing) {
  const auto& s = shape_of(*this, logits, "softmax_ce_ls", "logits");
  need_matrix(s, "softmax_ce_ls", "logits");
  need_vector(shape_of(*this, labels, "softmax_ce_ls", "labels"), s[0], "softmax_ce_ls", "labels", "one class id per row of logits; -1 = ignore");
  need(smoothing >= 0.0f && smoothing <= 1.0f, "softmax_ce_ls: smoothing must be in [0,1], got " + std::to_string(smoothing));
  return add_node(Op::SoftmaxCELS, {logits, labels}, {1}, {}, smoothing);
}

int Graph::kl_div_logits(int student, int teacher, float temperature, int mask) {
  const auto& s = shape_of(*this, student, "kl_div_logits", "student");
  const auto& t = shape_of(*this, teacher, "kl_div_logits", "teacher");
  need_matrix(s, "kl_div_logits", "student");
  need(t == s, "kl_div_logits: teacher must have the shape of student " + shape_str(s) + ", got " + shape_str(t));
  need_positive(temperature, "kl_div_logits", "temperature");
  if (mask < 0) return add_node(Op::KlDivLogits, {student, teacher}, {1}, {0}, temperature);
  need_vector(shape_of(*this, mask, "kl_div_logits", "mask"), s[0], "kl_div_logits", "mask", "one value per row; rows with mask <= 0 are ignored");
  return add_node(Op::KlDivLogits, {student, teacher, mask}, {1}, {1}, temperature);
}

// InfoNCE = cross entropy over the rows (and columns) of the cosine-similarity matrix / temperature, the positive of
// row i being column i. Built from the existing l2_normalize / matmul / scale nodes plus the ContrastiveCE loss on the
// similarity matrix, so the gradient to a and b flows through the normalisation and the (tiled) GEMMs.
int Graph::info_nce(int a, int b, float temperature, bool symmetric) {
  const auto& sa = shape_of(*this, a, "info_nce", "a");
  const auto& sb = shape_of(*this, b, "info_nce", "b");
  need_matrix(sa, "info_nce", "a");
  need(sb == sa, "info_nce: b must have the shape of a " + shape_str(sa) + " (row i of b is the positive of row i of a), got " + shape_str(sb));
  need_positive(temperature, "info_nce", "temperature");
  const int na = l2_normalize(a), nb = l2_normalize(b);
  const int sim = scale(matmul(na, nb, false, true), 1.0f / temperature);
  return add_node(Op::ContrastiveCE, {sim}, {1}, {symmetric ? 1 : 0, 0});
}

// One-sided InfoNCE: the candidates of row i are all rows of b (positive = b_i) plus the bank rows, which act as extra
// negatives and get no gradient (a memory bank / queue of embeddings from earlier steps).
int Graph::info_nce_bank(int a, int b, int bank, float temperature) {
  const auto& sa = shape_of(*this, a, "info_nce_bank", "a");
  const auto& sb = shape_of(*this, b, "info_nce_bank", "b");
  const auto& sm = shape_of(*this, bank, "info_nce_bank", "bank");
  need_matrix(sa, "info_nce_bank", "a");
  need(sb == sa, "info_nce_bank: b must have the shape of a " + shape_str(sa) + ", got " + shape_str(sb));
  need(sm.size() == 2 && sm[0] > 0 && sm[1] == sa[1], "info_nce_bank: bank must be [M," + std::to_string(sa[1]) + "] with M > 0, got " + shape_str(sm));
  need_positive(temperature, "info_nce_bank", "temperature");
  const int na = l2_normalize(a), nb = l2_normalize(b), nm = l2_normalize(bank);
  const float inv_t = 1.0f / temperature;
  const int s1 = scale(matmul(na, nb, false, true), inv_t);
  const int s2 = scale(matmul(na, nm, false, true), inv_t);
  return add_node(Op::ContrastiveCE, {s1, s2}, {1}, {0, 1});
}

int Graph::triplet_loss(int anchor, int positive, int negative, float margin, bool cosine) {
  const auto& sa = shape_of(*this, anchor, "triplet_loss", "anchor");
  const auto& sp = shape_of(*this, positive, "triplet_loss", "positive");
  const auto& sn = shape_of(*this, negative, "triplet_loss", "negative");
  need_matrix(sa, "triplet_loss", "anchor");
  need(sp == sa && sn == sa, "triplet_loss: positive and negative must have the shape of anchor " + shape_str(sa) + ", got " + shape_str(sp) + " and " + shape_str(sn));
  need(std::isfinite(margin), "triplet_loss: margin must be finite");
  return add_node(Op::TripletLoss, {anchor, positive, negative}, {1}, {cosine ? 1 : 0}, margin);
}

int Graph::huber_loss(int pred, int target, float delta) {
  const auto& s = shape_of(*this, pred, "huber_loss", "pred");
  const auto& t = shape_of(*this, target, "huber_loss", "target");
  need(numel_of(s) > 0, "huber_loss: pred must be non-empty");
  need(t == s, "huber_loss: target must have the shape of pred " + shape_str(s) + ", got " + shape_str(t));
  need_positive(delta, "huber_loss", "delta");
  return add_node(Op::HuberLoss, {pred, target}, {1}, {0}, delta);
}

int Graph::smooth_l1(int pred, int target, float beta) {
  const auto& s = shape_of(*this, pred, "smooth_l1", "pred");
  const auto& t = shape_of(*this, target, "smooth_l1", "target");
  need(numel_of(s) > 0, "smooth_l1: pred must be non-empty");
  need(t == s, "smooth_l1: target must have the shape of pred " + shape_str(s) + ", got " + shape_str(t));
  need(std::isfinite(beta) && beta >= 0.0f, "smooth_l1: beta must be finite and >= 0 (0 = L1 loss), got " + std::to_string(beta));
  return add_node(Op::HuberLoss, {pred, target}, {1}, {1}, beta);
}

int Graph::cosine_embedding_loss(int x1, int x2, int y, float margin) {
  const auto& s1 = shape_of(*this, x1, "cosine_embedding_loss", "x1");
  const auto& s2 = shape_of(*this, x2, "cosine_embedding_loss", "x2");
  need_matrix(s1, "cosine_embedding_loss", "x1");
  need(s2 == s1, "cosine_embedding_loss: x2 must have the shape of x1 " + shape_str(s1) + ", got " + shape_str(s2));
  need_vector(shape_of(*this, y, "cosine_embedding_loss", "y"), s1[0], "cosine_embedding_loss", "y", "+1 for similar pairs, -1 for dissimilar ones");
  need(std::isfinite(margin), "cosine_embedding_loss: margin must be finite");
  return add_node(Op::CosineEmbedLoss, {x1, x2, y}, {1}, {}, margin);
}

int Graph::seq_logprob(int logits, int labels, int T) {
  const auto& s = shape_of(*this, logits, "seq_logprob", "logits");
  need_matrix(s, "seq_logprob", "logits");
  need_vector(shape_of(*this, labels, "seq_logprob", "labels"), s[0], "seq_logprob", "labels", "one token id per row of logits; -1 = ignore");
  need(T > 0 && s[0] % T == 0, "seq_logprob: logits have " + std::to_string(s[0]) + " rows, not a positive multiple of the sequence length T=" + std::to_string(T));
  return add_node(Op::SeqLogprob, {logits, labels}, {s[0] / T}, {T});
}

// The four [B] vectors of dpo_loss must agree; each is checked after its id was validated.
static void need_same_vector(const Graph& g, int id, const std::vector<int64_t>& want, const char* op, const char* arg) {
  const auto& s = shape_of(g, id, op, arg);
  need(s == want, std::string(op) + ": " + arg + " must be " + shape_str(want) + ", got " + shape_str(s));
}

int Graph::dpo_loss(int pi_c, int pi_r, int ref_c, int ref_r, float beta, float label_smoothing) {
  const auto& sc = shape_of(*this, pi_c, "dpo_loss", "pi_chosen");
  need(sc.size() == 1 && sc[0] > 0, "dpo_loss: pi_chosen must be a non-empty [B] vector, got " + shape_str(sc));
  need_same_vector(*this, pi_r, sc, "dpo_loss", "pi_rejected");
  need_same_vector(*this, ref_c, sc, "dpo_loss", "ref_chosen");
  need_same_vector(*this, ref_r, sc, "dpo_loss", "ref_rejected");
  need_positive(beta, "dpo_loss", "beta");
  need(label_smoothing >= 0.0f && label_smoothing <= 0.5f, "dpo_loss: label_smoothing must be in [0,0.5], got " + std::to_string(label_smoothing));
  return add_node(Op::DpoLoss, {pi_c, pi_r, ref_c, ref_r}, {1}, {0, float_to_attr(label_smoothing)}, beta);
}

// The policy log-probs of the chosen and the rejected sequences come out of ONE batched forward pass: pi = [chosen (B);
// rejected (B)], and the same layout for the reference log-probs.
int Graph::dpo_loss_packed(int pi, int ref, float beta, float label_smoothing) {
  const auto& sp = shape_of(*this, pi, "dpo_loss_packed", "pi");
  need(sp.size() == 1 && sp[0] > 0 && sp[0] % 2 == 0, "dpo_loss_packed: pi must be a [2B] vector (chosen rows, then rejected rows), got " + shape_str(sp));
  need_same_vector(*this, ref, sp, "dpo_loss_packed", "ref");
  need_positive(beta, "dpo_loss_packed", "beta");
  need(label_smoothing >= 0.0f && label_smoothing <= 0.5f, "dpo_loss_packed: label_smoothing must be in [0,0.5], got " + std::to_string(label_smoothing));
  return add_node(Op::DpoLoss, {pi, ref}, {1}, {1, float_to_attr(label_smoothing)}, beta);
}

}  // namespace aic
