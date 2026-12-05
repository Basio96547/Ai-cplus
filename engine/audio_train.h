#pragma once
// Audio classification and speaker embeddings on the engine: MatchboxNet (keyword spotting / VAD / language ID), ECAPA-TDNN
// (speaker embeddings, verification) and PANNs-style CNNs (environmental sounds), trained on log-mel / MFCC features from
// io/audio. UI-free like engine/train.cpp: structured events through an EventSink, pause / cancel through a Control.
//
// Data: a TSV with lines  path<TAB>label  ('#' starts a comment; relative paths are relative to the TSV's folder). Multi-label
// models take several labels separated by ','. WAV files are decoded with io::read_wav, mixed down to mono, resampled to the
// feature preset's rate, cropped / padded to a fixed length (random crop while training, centre crop when evaluating), turned
// into features by io::MelSpectrogram, normalised, and augmented on the host with seeded SpecAugment masks and optional mixup.
//
// Everything here is deterministic for a given seed (own PRNG, no std distributions) and needs no Python. The compute backend is
// pluggable: the CPU reference executor (this file's translation unit links without OpenCL) or an OpenCL device through
// engine/audio_gpu.cpp.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "io/audio.h"
#include "nn/audionets.h"
#include "runtime/executor.h"

namespace aic::engine {

// ---- backends -----------------------------------------------------------------------------------------------------------------
// Runs one compiled Program: the same calls the CPU Executor and the OpenCL AdrenoExecutor offer, plus the optimiser.
class AudioExec {
 public:
  virtual ~AudioExec() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;               // forward (+ backward when the program has gradients)
  virtual double loss() = 0;
  virtual Tensor read(int node) = 0;    // a kept value (loss, logits, embedding, stats, gradients)
  virtual void use_adamw(float lr, float weight_decay) = 0;
  virtual void set_lr(float lr) = 0;
  // run() + optimiser step; clip > 0 rescales the gradient to at most that global L2 norm. Returns the loss; *grad_norm (optional) gets the pre-clip norm when clip > 0.
  virtual double train_step(double clip, double* grad_norm) = 0;
};
struct AudioBackend {
  std::string name;
  int64_t align_floats = 16;  // memory-plan alignment the executor needs (AdrenoExecutor::program_alignment_floats for the device)
  std::function<std::unique_ptr<AudioExec>(Program)> make;
};
AudioBackend cpu_audio_backend();                // the reference executor
AudioBackend gpu_audio_backend(Session& session);  // OpenCL (engine/audio_gpu.cpp); `session` must outlive every executor made from it
// Opens a device of its own (the backend keeps the Session alive for as long as a copy of it exists); throws std::runtime_error without a device.
AudioBackend open_gpu_audio_backend(double gpu_share = 0.75, double slice_ms = 6.0);

// ---- model description (audio_model.json next to model.safetensors) ------------------------------------------------------------
struct AudioModelSpec {
  std::string arch = "matchboxnet";   // matchboxnet | ecapa | cnn6 | mobilenet
  std::string features;               // "" = the architecture's preset: kws40 | fbank80 | panns64 (or whisper80 for any architecture)
  double seconds = 0;                 // fixed clip length; 0 = 1 s (matchboxnet), 3 s (ecapa), 10 s (cnn6, mobilenet)
  std::string pad;                    // clips shorter than `seconds`: "zero" or "wrap" (repeat); "" = wrap for ecapa, zero otherwise
  bool multilabel = false;            // classes are independent (BCE, mean average precision); otherwise one class per clip (CE, accuracy)
  int width = 0;                      // matchboxnet: block channels C (64); ecapa: C (512); cnn6: first stage (64). 0 = the default
  double mobile_width = 1.0;          // mobilenet: channel multiplier
  int blocks = 3, repeat = 1;         // matchboxnet B x R
  int embedding = 192;                // ecapa: embedding size
  bool cosine_head = false;           // ecapa classifier: scaled cosine instead of a linear layer
  bool final_bn = false;              // ecapa: BatchNorm after the embedding layer
  int classes = 0;                    // output size; ecapa 0 = embedding only
  std::vector<std::string> labels;

  std::string to_json() const;
  static AudioModelSpec from_json(const std::string& text);  // validates ranges, throws std::runtime_error
};

// The feature pipeline a model needs, derived from its spec.
struct AudioFeatureSpec {
  std::string name;        // kws40 | fbank80 | panns64 | whisper80
  io::MelConfig mel;
  int sample_rate = 16000;
  size_t samples = 0;      // clip length in samples at sample_rate
  int rows = 0, frames = 0;
  enum class Norm { None, Mean, MeanStd } norm = Norm::None;  // per utterance, per feature row
  bool transpose = false;  // network input is [frames, rows] (PANNs CNNs) instead of [rows, frames]
  bool wrap_pad = false;
};
AudioFeatureSpec audio_feature_spec(const AudioModelSpec& m);
io::MelConfig fbank80_config();  // SpeechBrain-style 80-mel log filterbank (25 ms / 10 ms, HTK mel, 10 log10 power, top_db 80)

// The graph of a model: batch examples at a time, batch statistics (train) or frozen statistics (eval).
nn::AudioNet build_audio_net(const AudioModelSpec& m, int batch, bool train, nn::AudioLoss loss);
nn::AudioLoss audio_loss_kind(const AudioModelSpec& m, bool mixup);
std::vector<std::string> audio_head_prefixes(const AudioModelSpec& m);  // parameters that depend on the class count

// ---- data ---------------------------------------------------------------------------------------------------------------------
struct AudioItem { std::string path; std::vector<int> labels; };
struct AudioDataset {
  std::vector<AudioItem> items;
  std::vector<std::string> classes;  // sorted label names (or the fixed list given to the loader)
};
// Throws std::runtime_error with the line number for malformed lines; labels not in `fixed_classes` (when given) are an error.
AudioDataset parse_audio_tsv(const std::string& text, const std::string& base_dir, bool multilabel, const std::vector<std::string>& fixed_classes = {});
AudioDataset load_audio_tsv(const std::string& file, bool multilabel, const std::vector<std::string>& fixed_classes = {});

// Train / held-out split: per class (stratified) for single-label data, random for multi-label; at least one example of every
// class with two or more examples stays in training and one goes to the held-out part. Deterministic per seed.
void split_dataset(const AudioDataset& d, double val_fraction, uint64_t seed, std::vector<size_t>& train, std::vector<size_t>& val);

// ---- augmentation (host, seeded) -------------------------------------------------------------------------------------------------
struct SpecAugment {
  int time_masks = 2, freq_masks = 2;
  double time_frac = 0.15, freq_frac = 0.15;  // each mask is as wide as uniform[0, frac * size]; masked cells take the clip's mean value
};
// Same (features, seed) always gives the same masks. Returns the number of masked cells.
size_t spec_augment(io::AudioFeatures& f, const SpecAugment& cfg, uint64_t seed);
// Mixup coefficient lambda ~ Beta(alpha, alpha) (own sampler, identical on every platform); alpha <= 0 gives 1.
double mixup_lambda(double alpha, uint64_t seed);

// ---- metrics ------------------------------------------------------------------------------------------------------------------
// sklearn.metrics.average_precision_score: sum over thresholds of (recall step) * precision; 0 without a positive.
double average_precision(const std::vector<float>& scores, const std::vector<uint8_t>& truth);
// Mean of the per-class AP over the classes that have a positive; scores / truth are [n, classes] row-major.
double mean_average_precision(const std::vector<float>& scores, const std::vector<uint8_t>& truth, size_t n, size_t classes);
struct EqualErrorRate {
  double eer = 0.5;        // false-accept rate = false-reject rate (mean of the two at the crossing)
  double threshold = 0;    // accept when score >= threshold
  double min_dcf = 1.0;    // normalised detection cost at p_target 0.01, c_miss = c_fa = 1 (VoxCeleb's official operating point)
};
// target[i] = 1 for a same-speaker trial. Needs at least one target and one non-target trial (throws otherwise).
EqualErrorRate equal_error_rate(const std::vector<float>& scores, const std::vector<uint8_t>& target);
double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);

struct Trial { int target = 0; std::string enrol, test; };
// Lines: <1|0|target|nontarget> <enrol wav> <test wav>, separated by tabs or spaces (VoxCeleb's veri_test.txt layout); '#' comments.
std::vector<Trial> parse_trials(const std::string& text, const std::string& base_dir);
std::vector<Trial> load_trials(const std::string& file);

// ---- training -----------------------------------------------------------------------------------------------------------------
struct AudioTrainSpec {
  AudioModelSpec model;
  std::string data_file;        // TSV path<TAB>label
  std::string val_file;         // held-out TSV (empty: val_fraction of the data)
  std::string out_dir = "audio_model";
  std::string init_dir;         // continue from a saved model folder (same architecture), or
  std::string init_weights;     // start from a safetensors file with the reference checkpoint's tensor names (the head is re-initialised)
  double val_fraction = 0.2;
  int epochs = 20, max_steps = 0, batch = 32;  // max_steps > 0 caps the total number of steps
  double lr = 3e-3, weight_decay = 1e-4, warmup = 0.05, clip = 0;  // linear warm-up (fraction of the steps) then cosine decay; clip: max global gradient norm
  float bn_momentum = 0.1f;
  bool freeze_bn = false;       // BatchNorm uses the stored running statistics (fine-tuning with tiny batches)
  uint64_t seed = 1;
  bool specaugment = true;
  SpecAugment aug;
  double mixup = 0;             // Beta(alpha, alpha) mixup of features and targets, 0 = off
  int log_every = 0;            // 0: about 20 lines per run
  int eval_every = 1;           // epochs between held-out evaluations
  int cache_mb = 512;           // decoded waveforms / held-out features kept in memory up to this size
  int threads = 0;              // feature extraction threads (0 = up to 4)
  std::string trials_file;      // speaker verification: report the EER of these trials after training
};

struct AudioTrainResult {
  bool cancelled = false;
  int epochs_done = 0, steps_done = 0;
  double train_loss = kNaN, val_loss = kNaN, val_accuracy = kNaN, val_map = kNaN, val_eer = kNaN, trials_eer = kNaN;
  double seconds = 0, peak_mb = kNaN;
  double ms_per_step = kNaN;          // mean wall time of a training step: batch preparation (decoding, features, augmentation) + compute
  double compute_ms_per_step = kNaN;  // the forward / backward / optimiser part of it (device time when the backend is a GPU)
  int64_t parameters = 0;
  size_t train_examples = 0, val_examples = 0;
  std::string out_dir, backend;
  std::vector<std::string> labels;
};

// Blocks until done, cancelled or failed (throws std::runtime_error with a readable message). Nothing is saved when cancelled.
AudioTrainResult train_audio_classifier(const AudioBackend& backend, const AudioTrainSpec& spec, const EventSink& sink, Control& control);
AudioTrainResult train_audio_classifier(Session& session, const AudioTrainSpec& spec, const EventSink& sink, Control& control);  // OpenCL

// ---- inference ----------------------------------------------------------------------------------------------------------------
struct AudioPrediction { std::vector<ClassScore> top; };  // best first; probabilities are softmax (single-label) or sigmoid (multi-label)

class AudioModel {
 public:
  // Loads dir/audio_model.json + dir/model.safetensors.
  AudioModel(const std::string& dir, const AudioBackend& backend, int batch = 8);
  // A network described by `spec` with weights from a safetensors file in the reference checkpoint layout (e.g. a converted
  // SpeechBrain ECAPA); weights_file empty: random weights.
  AudioModel(const AudioModelSpec& spec, const std::string& weights_file, const AudioBackend& backend, int batch = 8);
  ~AudioModel();
  AudioModel(const AudioModel&) = delete;
  AudioModel& operator=(const AudioModel&) = delete;
  const AudioModelSpec& spec() const;
  const AudioFeatureSpec& features() const;
  // Class probabilities of the centre `seconds` of every file.
  std::vector<AudioPrediction> predict(const std::vector<std::string>& wavs, int top_k = 5);
  // Embeddings (speaker vector for ECAPA, pooled features otherwise): files longer than `seconds` are cut into up to `max_windows`
  // evenly spaced windows whose unit-length embeddings are averaged; the result is unit length when normalize is set.
  // `errors` (optional) makes it lenient: a file that cannot be read gives an empty vector and a message in *errors instead of an exception.
  std::vector<std::vector<float>> embed(const std::vector<std::string>& wavs, bool normalize = true, int max_windows = 4, std::vector<std::string>* errors = nullptr);
  // Same on waveforms already at the feature preset's sample rate.
  std::vector<std::vector<float>> embed_waveforms(const std::vector<std::vector<float>>& waves, bool normalize = true, int max_windows = 4);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};
AudioModel open_audio_model(Session& session, const std::string& dir, int batch = 8);  // OpenCL (engine/audio_gpu.cpp)

struct VerificationReport {
  size_t trials = 0, targets = 0, nontargets = 0, skipped = 0;  // skipped: trials whose files could not be read
  EqualErrorRate eer;
  std::vector<float> scores;  // cosine score of every scored trial, in file order
  double seconds = 0;
};
// Embeds every distinct file once, scores each trial with the cosine of the two embeddings and reports the EER.
VerificationReport verify_trials(AudioModel& model, const std::vector<Trial>& trials);

}  // namespace aic::engine
