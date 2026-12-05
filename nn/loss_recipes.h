#pragma once
// How the loss family (core/graph_loss.h) is wired for the usual training recipes, plus the small host-side helpers that
// every recipe needs (label shifting, preference-pair packing, DPO statistics). Everything here builds ordinary graph nodes
// out of the loss builders, so it runs unchanged on the CPU executor and on the OpenCL backend.
//
// Conventions that matter for every recipe (details: core/graph_loss.h)
//   * A label is a class id when 0 <= label < V. Anything else (-1, V or more, NaN) is IGNORED: it adds nothing to the loss
//     or the gradient and does not count in the mean. -1 is the marker used below for prompt, padding and the last position.
//   * A batch without a single valid row has loss 0 and gradient 0 (PyTorch returns NaN).
//   * A loss is a [1] node. Several losses are combined only with add / scale at the root (a weighted sum), never inside
//     other computations; autodiff multiplies each loss's gradient by its weight.
//   * Teacher logits, reference log-probs, masks and labels are constants: they never receive a gradient.
//
// ---- 1. Supervised fine-tuning (SFT) of a decoder -------------------------------------------------------------------
//   LlamaConfig cfg;  cfg.batch = 4;  cfg.seq = 128;
//   LlamaModel m = build_llama(cfg);                       // m.ids [batch*seq], m.labels [batch*seq], m.logits
//   int loss = sft_loss(m.g, m.logits, m.labels, 0.1f);    // softmax_ce_ls: mean over the completion tokens only
//   Executor ex(compile(m.g, loss));
//   ex.set_input(m.ids, ids);
//   ex.set_input(m.labels, sft_labels(ids, cfg.batch, cfg.seq, prompt_len, length));  // next token, -1 on prompt / padding
// The mean is over valid positions, so a short answer and a long one weigh the same per token. Label smoothing 0 gives
// exactly the old softmax_ce.
//
// ---- 2. Distillation ---------------------------------------------------------------------------------------------------
//   Teacher logits [R, V] come from a frozen model (a second program, or precomputed and fed as an input):
//   int teacher = g.input({R, V}, "teacher");
//   int loss = distill_loss(g, student_logits, teacher, labels, /*T=*/2.0f, /*kd_weight=*/0.5f, /*smoothing=*/0.1f, mask);
//   // = (1 - 0.5) * softmax_ce_ls(student, labels, 0.1) + 0.5 * kl_div_logits(student, teacher, 2, mask)
// kl_div_logits is T^2 * KL(softmax(teacher/T) || softmax(student/T)) averaged over the rows with mask > 0, so its gradient
// has the same scale at every temperature and the two terms can be mixed with plain weights. With kd_weight = 1 no labels
// are needed (pass -1). `mask` is usually valid_mask(labels, V): distil only where the cross-entropy also looks.
//
// ---- 3. DPO (Direct Preference Optimisation) ----------------------------------------------------------------------------
// The loss is -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))) where pi_* are the policy's summed log-probs of the
// chosen / rejected completion and ref_* those of the frozen reference (label smoothing in [0, 0.5] is the conservative
// DPO: with probability eps the pair is assumed flipped). Only pi_* receive gradients.
//   a) ONE batched pass (the way to train a Llama graph, whose parameters belong to one build_llama call):
//        LlamaConfig cfg;  cfg.batch = 2 * pairs;  cfg.seq = T;
//        LlamaModel m = build_llama(cfg);
//        DpoGraph d = wire_dpo_packed(m.g, m.logits, m.labels, pairs, T, /*beta=*/0.1f);
//        Executor ex(compile(m.g, d.loss, {d.seq_logprob}));
//        DpoBatch b = pack_dpo_batch(examples, T);          // rows 0..pairs-1 chosen, pairs..2*pairs-1 rejected
//        ex.set_input(m.ids, b.ids);  ex.set_input(m.labels, b.labels);
//        ex.set_input(d.ref, zeros);  ex.run();             // 1. the reference = the initial policy (LoRA B = 0, or a copy)
//        ref = values of d.seq_logprob;  ex.set_input(d.ref, ref);   // 2. frozen from here on
//        for (...) train_step(ex, *opt);                    // 3. the margin chosen - rejected grows
//        DpoStats s = dpo_stats(ex.value(d.seq_logprob), ref.data(), pairs, beta);   // loss, margin, preference accuracy
//      Everything is one forward and one backward over 2 * pairs sequences.
//   b) TWO passes over the same weights, when the graph builder can apply the same parameter nodes twice:
//        DpoTwoPass d = wire_dpo_two_pass(g, logits_chosen, labels_chosen, logits_rejected, labels_rejected, T, beta);
//      d.ref_chosen / d.ref_rejected are [pairs] inputs. The two logit batches may even have different lengths; the packed
//      form needs one T. Both forms compute the same loss and gradient (test_loss.cpp checks it).
//   Reference log-probs of a SEPARATE reference model: run that model's forward-only program on the same packed batch and
//   feed seq_logprob(its logits, labels, T) values as `ref`.
//
// ---- 4. SimCSE / CLIP (contrastive) --------------------------------------------------------------------------------------
//   Two views a, b [B, D] of the same B items (SimCSE: the sentence encoded twice with different dropout; CLIP: the image
//   tower and the text tower). Row i of a and row i of b are the positive pair, every other row of the batch is a negative.
//   int loss = g.info_nce(a, b, /*temperature=*/0.05f);                        // symmetric (a->b and b->a), mean of the two
//   int loss = g.info_nce(a, b, 0.05f, /*symmetric=*/false);                   // one direction only
//   int loss = g.info_nce_bank(a, b, hard_negatives /*[M,D] input, no gradient*/, 0.05f);   // extra negatives
// The embeddings are L2-normalised inside the op, so a raw encoder output is fine; temperature is a constant of the graph
// (a learnable CLIP temperature is not supported). With supervised SimCSE put the hard negatives in `bank`.
// Related metric-learning losses with the same [B, D] inputs: triplet_loss (euclidean or cosine), cosine_embedding_loss
// (labels +1 / -1), huber_loss / smooth_l1 for regression heads, bce_with_logits for multi-label heads.
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::nn {

// ---- SFT --------------------------------------------------------------------------------------------------------------------
// Next-token labels for a decoder: row b, position t gets ids[b, t + 1] when t + 1 >= prompt_len[b] (the first completion
// token) and t + 1 < length[b]; everything else is -1 (prompt, padding, last position). `length` defaults to `seq` (no
// padding). ids is [batch*seq] float token ids. Throws std::invalid_argument on a size mismatch or a length outside
// [prompt_len, seq].
Tensor sft_labels(const Tensor& ids, int batch, int seq, const std::vector<int>& prompt_len, const std::vector<int>& length = {});

// softmax_ce_ls(logits, labels, smoothing); labels outside [0, V) are ignored.
int sft_loss(Graph& g, int logits, int labels, float label_smoothing = 0.0f);

// ---- distillation -----------------------------------------------------------------------------------------------------
// 1 where labels[i] is a class id in [0, V), else 0: the mask of the rows the cross-entropy looks at.
Tensor valid_mask(const Tensor& labels, int64_t V);

// (1 - kd_weight) * softmax_ce_ls(student, labels, smoothing) + kd_weight * kl_div_logits(student, teacher, T, mask).
// kd_weight in (0, 1]; labels may be -1 only for kd_weight == 1. mask may be -1 (every row). Throws std::runtime_error otherwise.
int distill_loss(Graph& g, int student_logits, int teacher_logits, int labels, float temperature, float kd_weight,
                 float label_smoothing = 0.0f, int mask = -1);

// ---- DPO ----------------------------------------------------------------------------------------------------------------------
struct PreferenceExample {
  std::vector<int> prompt, chosen, rejected;  // token ids; chosen / rejected are the completions (append EOS yourself)
};
struct DpoBatch {
  Tensor ids, labels;  // [2*pairs*seq]: rows 0..pairs-1 are prompt+chosen, rows pairs..2*pairs-1 prompt+rejected
  int pairs = 0, seq = 0;
};
// Packs the pairs for one batched pass. Each row is prompt + completion, right-padded with pad_id to `seq`; its labels are
// the next tokens of the completion and -1 elsewhere, so seq_logprob sums exactly the completion's log-probs. Throws
// std::invalid_argument for an empty list, an empty prompt or completion, or a sequence longer than `seq`.
DpoBatch pack_dpo_batch(const std::vector<PreferenceExample>& examples, int seq, int pad_id = 0);

struct DpoGraph { int seq_logprob = -1, ref = -1, loss = -1; };
// seq_logprob(logits, labels, T) -> [2*pairs]; an input `ref` [2*pairs]; dpo_loss_packed(seq_logprob, ref, beta, smoothing).
// `logits` must have 2*pairs*seq rows (a build_llama graph with batch = 2 * pairs, seq = T); throws std::runtime_error otherwise.
DpoGraph wire_dpo_packed(Graph& g, int logits, int labels, int pairs, int seq, float beta, float label_smoothing = 0.0f);

struct DpoTwoPass { int seq_chosen = -1, seq_rejected = -1, ref_chosen = -1, ref_rejected = -1, loss = -1; };
// Two seq_logprob nodes (one per logits batch, each [rows / T]), two [pairs] reference inputs, dpo_loss over them. Throws
// std::runtime_error when the two logits batches differ in size or are not a multiple of seq rows.
DpoTwoPass wire_dpo_two_pass(Graph& g, int logits_chosen, int labels_chosen, int logits_rejected, int labels_rejected, int seq,
                             float beta, float label_smoothing = 0.0f);

struct DpoStats {
  double loss = 0.0;      // mean over pairs of the DPO loss
  double margin = 0.0;    // mean over pairs of beta * ((pi_c - ref_c) - (pi_r - ref_r)): the implicit reward margin
  double accuracy = 0.0;  // fraction of pairs with a positive margin
  double chosen_logratio = 0.0, rejected_logratio = 0.0;  // mean of pi - ref for the chosen / rejected sequences
};
// Statistics of a packed batch from the policy and reference sequence log-probs ([2*pairs] each, chosen first).
DpoStats dpo_stats(const float* policy, const float* reference, int pairs, float beta, float label_smoothing = 0.0f);

}  // namespace aic::nn
