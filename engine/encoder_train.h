#pragma once
// Fine-tuning of BERT-family encoders (multilingual-e5-small, MiniLM, MARBERT, ...) on the phone: sequence classification, token
// classification (NER) and contrastive sentence embeddings. UI-free like engine/engine.h: progress goes to an EventSink, pause /
// cancel come from a Control, failures are std::runtime_error with a readable message (also for settings the lower layers reject with
// std::invalid_argument: a LoRA rank above the hidden size, a contrastive run with nothing to train).
//
//   train_encoder(session, spec, sink, control)    GPU (OpenCL) executor, or the CPU executor when spec.cpu
//   train_encoder_on(factory, spec, sink, control) any executor (the CPU one is make_cpu_exec_factory(); tests use it)
//   predict_encoder(...)                           classify / tag / embed with a saved result
//
// What trains: the encoder tensors of a subset (all, last N layers, head only, LayerNorm + biases) and/or LoRA adapters on query /
// value, plus the task head. The word-embedding table is NOT trained (it stays on disk; see nn/bert_train.h), and there is no
// dropout anywhere in the engine, so the contrastive task is the supervised one: positive pairs (and optional hard negatives) come
// from the data, in-batch negatives from the other rows; there is no SimCSE-style unsupervised mode. The encoder is deterministic, so
// two texts that tokenize to the same ids embed identically: a batch never holds such a text twice, in any role (anchor, positive, hard
// negative; see engine/encoder_batch.h), and the held-out metrics do not count a candidate that is the query itself or a copy of the
// right answer as a wrong one.
// Training is deterministic per seed (a private generator for shuffles, splits and initialisation; the CPU executor and the OpenCL
// kernels have no atomics). It needs no Python. Behaviour with real pretrained weights has not been verified.
//
// A result folder holds only what changed (nn/bert_train.h): encoder_delta.safetensors, the PEFT adapter, head.safetensors, and
// encoder_train.json (task, labels, pooling, seq, batch, subset, LoRA settings) which is all predict_encoder needs besides the base
// model folder. For one seed all of these are the same bytes on every run; encoder_metrics.json (losses, timings, peak memory of the
// run) is not part of that promise and nothing reads it back. engine/embed.h loads such a folder through EmbedOptions::delta_dir.
// The CPU and the OpenCL executor agree to float rounding (the GPU keeps frozen matmul weights in fp16); a folder trained on one runs
// on the other, and the CPU executor reproduces its own training predictions exactly, the GPU one to about 1e-3.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "nn/bert_train.h"
#include "runtime/executor.h"

namespace aic::engine {

enum class EncoderTask { Cls, Ner, Embed };
const char* encoder_task_name(EncoderTask t);   // "cls" | "ner" | "embed"
EncoderTask parse_encoder_task(const std::string& name);  // throws std::runtime_error for anything else

struct EncoderTrainSpec {
  std::string model_dir;              // config.json, model.safetensors (one file), tokenizer.json (Unigram or WordPiece) or vocab.txt
  std::string out_dir = "encoder_out";
  std::string data_file;              // see engine/encoder_data.h for the three formats
  std::string init_from;              // continue from an earlier result folder (same task, labels and LoRA rank)
  EncoderTask task = EncoderTask::Cls;
  nn::BertSubset subset = nn::BertSubset::LastN;  // which encoder tensors train (the head always does)
  int last_layers = 2;                // subset == LastN
  int lora_rank = 0;                  // > 0: LoRA on query / value
  double lora_alpha = 0;              // 0: 2 * rank
  nn::BertPool pool = nn::BertPool::Mean;
  int steps = 100;
  int batch = 16;                     // examples per step, at most 4096; contrastive: pairs (the encoder sees 2x, with hard negatives 3x, sequences)
  int seq = 128;                      // padded length; cut to what the model's position table allows
  int accum = 1;                      // micro-batches per optimizer step
  int log_every = 0;                  // 0: steps / 20
  int eval_max = 512;                 // held-out examples evaluated at most
  double lr = 0;                      // 0: by subset (head only 2e-3, LoRA / norm+bias 5e-4, last N / all 1e-4)
  double weight_decay = 0.01;
  double clip = 1.0;                  // max global gradient norm, 0 = off
  double label_smoothing = 0;         // cls / ner
  double temperature = 0.05;          // embed
  bool symmetric = true;              // embed without hard negatives: also positive -> anchor
  uint64_t seed = 1;
  bool cpu = false;                   // CLI: use the CPU executor (no OpenCL device needed)
  int keep_predictions = 0;           // fill EncoderTrainResult::predictions for the first N held-out examples (tests, demos)
  // thermal / power policy of engine/engine.h
  std::string thermal = "auto";       // auto | off | log
  bool plugged_only = false;
  double pause_above_c = 0;
  int min_battery_pct = 0;
};

struct EncoderPrediction {
  std::string text;                   // the input line (ner: the words joined by one space)
  std::vector<ClassScore> scores;     // cls: every class, best first
  std::vector<std::string> words, tags;  // ner: a tag per word ("O" for a word the encoder could not see: cut off or removed)
  std::vector<float> embedding;       // embed: L2-normalised pooled vector
};

struct EncoderTrainResult {
  bool cancelled = false;
  EncoderTask task = EncoderTask::Cls;
  std::string metric_name;            // cls "accuracy", ner "entity F1", embed "retrieval@1"
  double loss_before = kNaN, loss_after = kNaN, metric_before = kNaN, metric_after = kNaN;
  double token_accuracy_before = kNaN, token_accuracy_after = kNaN;  // ner: over labelled first sub-words
  double mean_positive_cosine_before = kNaN, mean_positive_cosine_after = kNaN;  // embed: cosine of anchor and its positive, mean over the held-out pairs
  double mean_negative_cosine_before = kNaN, mean_negative_cosine_after = kNaN;  // embed: cosine of an anchor and the other pairs' positives (the gap is what training widens)
  bool held_out = false;              // the "after" numbers are on held-out data
  size_t train_examples = 0, eval_examples = 0;
  int steps_done = 0;
  double seconds = 0, ms_per_step = 0, peak_mb = 0;
  size_t trainable_tensors = 0, trainable_params = 0;
  std::string out_dir, backend;
  std::vector<std::string> labels;    // cls / ner: class names (tag names)
  std::vector<std::string> changed_tensors;  // base tensors written to encoder_delta.safetensors
  std::vector<EncoderPrediction> predictions;  // spec.keep_predictions first held-out examples, from the training executor
  std::vector<double> step_losses;    // loss of every optimizer step (determinism checks, plots)
};

// ---- executors ----------------------------------------------------------------------------------------------------------------
// One compiled program on some backend. The factory compiles the graph itself (the OpenCL plan needs the device's alignment).
class EncoderExec {
 public:
  virtual ~EncoderExec() = default;
  virtual std::string name() const = 0;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;                 // forward (+ backward when the program has one)
  virtual Tensor read(int node) = 0;      // a kept value
  virtual float loss() = 0;
  virtual void use_adamw(float lr, float weight_decay) = 0;
  virtual void set_lr(float lr) = 0;
  virtual float train_step() = 0;         // run + optimizer update + loss
  virtual void accumulate_grads(float weight) = 0;  // after run(): add weight * gradients
  virtual double grad_norm() = 0;         // of the accumulated gradients
  virtual void apply_update(float scale) = 0;       // scale the accumulated gradients and take an optimizer step
  virtual size_t arena_floats() const = 0;          // activation arena the planner chose (floats)
  virtual size_t naive_floats() const = 0;          // the same values without any buffer sharing
};
// root: the node whose value is the loss (or, for a forward-only graph, the output); keep: values to read back.
using ExecFactory = std::function<std::unique_ptr<EncoderExec>(Graph g, int root, const std::vector<int>& keep, bool with_backward)>;
ExecFactory make_cpu_exec_factory();             // engine/encoder_train.cpp
ExecFactory make_gpu_exec_factory(Session& s);   // engine/encoder_train_gpu.cpp

EncoderTrainResult train_encoder_on(const ExecFactory& factory, const EncoderTrainSpec& spec, const EventSink& sink, Control& control);
EncoderTrainResult train_encoder(Session& session, const EncoderTrainSpec& spec, const EventSink& sink, Control& control);  // GPU

// ---- prediction ---------------------------------------------------------------------------------------------------------------------
struct EncoderPredictSpec {
  std::string model_dir;              // the untouched base model folder
  std::string result_dir;             // an out_dir of train_encoder
  std::vector<std::string> texts;     // cls / embed: one text each; ner: whitespace-separated words
  int batch = 0;                      // 0: the batch the result was trained with (then predictions match training bit for bit)
  bool cpu = false;
};
std::vector<EncoderPrediction> predict_encoder_on(const ExecFactory& factory, const EncoderPredictSpec& spec);
std::vector<EncoderPrediction> predict_encoder(Session& session, const EncoderPredictSpec& spec);

// What encoder_train.json of a result folder says (read by predict and by the embedder).
struct EncoderResultInfo {
  EncoderTask task = EncoderTask::Cls;
  nn::BertPool pool = nn::BertPool::Mean;
  nn::BertSubset subset = nn::BertSubset::LastN;  // decides which layers carry LoRA adapters
  int last_layers = 2;
  int lora_first_layer = -1;                      // adapters on layers >= this (-1: derive from subset, as results of older runs did)
  int seq = 128, batch = 16, lora_rank = 0;
  float lora_alpha = 0;
  std::vector<std::string> labels;
  std::string tokenizer;
};
EncoderResultInfo read_encoder_result_info(const std::string& result_dir);

// What a result folder is worth as an embedder (engine/embed.h, EmbedOptions::delta_dir), as one short string for the embedder's tag: a
// fingerprint of every weight the folder changes plus the pooling it was trained with ("3fa94c0b2e1d77aa:mean"). It depends on the
// content only, not on the folder's name, place or size: two trainings that ended in different weights never share it, and the same
// weights copied elsewhere do.
std::string encoder_delta_id(const nn::BertDelta& delta, nn::BertPool pool);

}  // namespace aic::engine
