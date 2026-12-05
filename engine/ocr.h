#pragma once
// Text-line OCR on the device: train a CRNN (nn/crnn.h) with the CTC loss on synthetic lines (io/synth_text.h) or on a folder
// of images + labels.tsv (io/ocr_dataset.h), measure the held-out character error rate, save and use the model.
//
//   train_ocr(session, spec, sink, control)   OpenCL (Adreno) when spec.device == "gpu", the CPU executor when "cpu"
//   train_ocr_cpu(spec, sink, control)        the same without any OpenCL object (also what the CPU test suite runs)
//   predict_ocr(...)                          greedy or beam-search decoding of images with a saved model
//
// UI-free like engine/train.cpp: progress goes through an EventSink (Event::Kind::Log lines + Progress / Stage / Result), the
// run can be paused or cancelled from another thread through a Control. Training is deterministic for a given spec and device
// (seeded splitmix64 for data and initial weights; the CPU path is bit-reproducible, the GPU path up to float summation order).
//
// Saved model (a folder): model.safetensors (every parameter and BatchNorm running statistic, float32, names as in
// nn/crnn.h), config.json (format "aic-ocr-1": input size, conv blocks, recurrent sizes, class count), charset.txt (one symbol
// per line, io/charset.h). A model folder is untrusted input to predict_ocr: config.json is range-checked, the tensors must
// exist with exactly the expected shapes, nothing is allocated from an unchecked number.
//
// No pretrained OCR weights are used or available here: every number this component reports comes from models trained from
// scratch on the synthetic font or on the user's own folder.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "io/charset.h"
#include "io/image.h"
#include "nn/crnn.h"
#include "runtime/executor.h"

namespace aic::engine {

struct OcrSpec {
  // data: synthetic lines (default) or a folder with labels.tsv and the images
  std::string data_dir;                    // empty: synthetic
  std::string charset_file;                // UTF-8 charset (io/charset.h); empty: `alphabet` below
  std::string alphabet = "0123456789";     // synthetic data: the characters drawn (must be in the built-in font: space, 0-9, A-Z, a-z)
  int min_len = 3, max_len = 6;            // synthetic line length (characters)
  double noise = 0.08, jitter = 1.0;       // synthetic rendering (io::SynthStyle)
  double heldout = 0.1;                    // folder data: fraction of the lines kept for evaluation (at least 1, never all)
  // model
  std::string preset = "small";            // small | standard (nn/crnn.h)
  int img_h = 0, img_w = 0, hidden = 0;    // 0: the preset's value
  bool fused_rnn = false;                  // fused LSTM kernels (nn/recurrent.h RnnConfig::fused)
  // training
  std::string device = "gpu";              // gpu | cpu (train_ocr_cpu ignores it)
  int steps = 300, batch = 16, log_every = 0;  // log_every 0: steps / 20
  int eval_lines = 200;                    // synthetic: size of the held-out set
  int beam = 8;                            // beam width of the reported beam-search CER (0: greedy only)
  double lr = 2e-3, weight_decay = 0.01, clip = 5.0;  // AdamW; clip = max global gradient norm (0 = off)
  int warmup = 0;                          // 0: min(50, steps / 10)
  uint64_t seed = 1;
  std::string out_dir = "ocr_out";         // model folder written at the end ("" = do not save)
};

struct OcrResult {
  bool cancelled = false;
  int steps_done = 0;
  double loss_first = kNaN, loss_last = kNaN;     // mean training loss of the first / last logging window
  double cer = kNaN, exact = kNaN;                // held-out, greedy decoding: character error rate and exact-match accuracy
  double beam_cer = kNaN, beam_exact = kNaN;      // held-out, beam search (NaN when spec.beam == 0)
  int heldout_lines = 0, train_lines = 0;         // train_lines: 0 for synthetic data (generated on the fly)
  double ms_per_step = kNaN, seconds = 0, peak_mb = kNaN;
  int64_t parameters = 0;
  int frames = 0;                                 // T of the network
  std::string device, out_dir;
};

// ---- device abstraction (CPU executor here, OpenCL in engine/ocr_train.cpp) -----------------------------------------------
struct OcrOptimizer { float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, weight_decay = 0.01f; };

class OcrRunner {
 public:
  virtual ~OcrRunner() = default;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual Tensor read(int node) = 0;  // a value the program kept (loss, extra_keep nodes) after run() / step()
  virtual void run() = 0;             // forward only (inference programs)
  // Training programs: forward + backward + AdamW update with learning rate `lr`, the global gradient norm clipped to `clip`
  // (<= 0: off). Returns the loss; *grad_norm (optional) receives the norm before clipping.
  virtual float step(float lr, double clip, double* grad_norm) = 0;
  virtual size_t launches() const { return 0; }  // device kernel launches so far (OpenCL runner), 0 on the CPU
};

class OcrDevice {
 public:
  virtual ~OcrDevice() = default;
  virtual std::string name() const = 0;
  virtual int64_t align_floats() const = 0;  // plan alignment to compile() with
  virtual std::unique_ptr<OcrRunner> make_runner(Program program, const OcrOptimizer& opt) = 0;
};
std::unique_ptr<OcrDevice> make_cpu_ocr_device();                // engine/ocr_core.cpp
std::unique_ptr<OcrDevice> make_gpu_ocr_device(Session& session);  // engine/ocr_train.cpp

OcrResult train_ocr_on(OcrDevice& device, const OcrSpec& spec, const EventSink& sink, Control& control);
OcrResult train_ocr_cpu(const OcrSpec& spec, const EventSink& sink, Control& control);
OcrResult train_ocr(Session& session, const OcrSpec& spec, const EventSink& sink, Control& control);

// ---- saved models and prediction -----------------------------------------------------------------------------------------
struct OcrModel {
  nn::CrnnConfig cfg;
  io::Charset charset;
  std::map<std::string, Tensor> weights;
};
void save_ocr_model(const std::string& dir, const OcrModel& model);
OcrModel load_ocr_model(const std::string& dir);  // throws std::runtime_error with a readable reason

struct OcrPrediction {
  std::string text;      // best hypothesis (beam search when beam > 1, else greedy)
  std::string greedy;
  double log_prob = 0;   // log probability of `text` under the CTC model (beam search only; 0 for greedy)
  int frames = 0;        // frames the image covers
};
std::vector<OcrPrediction> predict_ocr_on(OcrDevice& device, const OcrModel& model, const std::vector<io::Image>& images, int beam);
std::vector<OcrPrediction> predict_ocr(Session& session, const OcrModel& model, const std::vector<io::Image>& images, int beam, const std::string& device = "gpu");

// Peak resident memory of the process (VmHWM, MB; 0 when unknown).
double ocr_peak_rss_mb();

}  // namespace aic::engine
