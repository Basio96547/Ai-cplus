#pragma once
// High-level, UI-independent operations of the on-device training engine. Every operation reports through an
// event sink (structured values for apps, plus ready-made log lines for the command line) and can be paused or
// cancelled from another thread through a Control. The C ABI in engine/capi.h wraps exactly this.
#include <atomic>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "engine/runner.h"

namespace aic::engine {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---- control ----------------------------------------------------------------------------------
// Thread-safe pause / resume / cancel of a running operation (checked between steps).
class Control {
 public:
  void pause() { paused_ = true; }
  void resume() { paused_ = false; }
  void cancel() { cancelled_ = true; }       // sticky: pause / resume never undo it
  bool paused() const { return paused_ && !cancelled_; }
  bool cancelled() const { return cancelled_; }
  void reset() { paused_ = false; cancelled_ = false; }
 private:
  std::atomic<bool> paused_{false}, cancelled_{false};
};

// ---- events -----------------------------------------------------------------------------------
struct Event {
  enum class Kind {
    Log,       // text: one human-readable line (what the command line prints)
    Stage,     // text: prepare | load | baseline | train | evaluate | save | done
    Progress,  // step/steps and the metrics below (every log_every steps)
    Waiting,   // text: why the run is waiting (paused | charger | hot | battery)
    Token,     // text: newly generated text (chat)
    Result,    // final numbers (see TrainResult)
  } kind = Kind::Log;
  std::string text;
  int step = 0, steps = 0;
  double loss = kNaN, lr = kNaN, ms_per_step = kNaN, compute_ms = kNaN, tokens_per_s = kNaN, grad_norm = kNaN, duty = kNaN, host_cpu = kNaN;
  double peak_mb = kNaN;  // peak memory of the process
  double gpu_c = kNaN, cpu_c = kNaN, skin_c = kNaN;
  int battery_pct = -1;
  std::string battery_status;
  double battery_ma = kNaN;
};
using EventSink = std::function<void(const Event&)>;

// ---- training ---------------------------------------------------------------------------------
struct TrainSpec {
  std::string model_dir;
  std::string out_dir = "adapter_out";
  std::string adapter_dir;          // continue from an earlier adapter (empty: start a new one)
  std::string text_file;            // language-model training on plain text, or
  std::string data_file;            // classification: lines "label<TAB>text"
  std::string sft_file;             // instruction tuning: lines "prompt<TAB>response" (loss on the response only)
  bool freeze_base = false;         // classification only: no adapter; features are computed once, then the small head is fit on them
  double head_lr = 0.05, head_l2 = 1e-3;  // head fitting (full-batch Adam on scaled features); `steps` = fitting iterations
  int steps = 100, rank = 8, batch = 2, seq = 128, accum = 1, eval_batches = 4, log_every = 0;  // log_every 0: steps / 20
  double alpha = 0;                 // 0: 2 * rank
  double lr = 5e-4, clip = 0;       // clip: max global gradient norm (0 = off)
  uint64_t seed = 1;
  bool mean_pool = false;           // classification pooling: last token (default) or mean
  // thermal / power policy
  std::string thermal = "auto";     // auto | off | log
  double temp_soft = kNaN, temp_hard = kNaN, cpu_soft = kNaN, cpu_hard = kNaN, min_duty = kNaN;  // NaN: defaults
  bool plugged_only = false;        // wait for a charger before every step
  double pause_above_c = 0;         // pause while the phone's surface (skin/battery) sensor is above this (0 = off)
  int min_battery_pct = 0;          // pause while unplugged and the battery is below this (0 = off)
};

struct TrainResult {
  bool cancelled = false;
  bool classification = false, sft = false, head_only = false;
  double loss_before = kNaN, loss_after = kNaN, accuracy_before = kNaN, accuracy_after = kNaN;  // accuracy: classification only
  bool held_out = false;            // the "after" numbers are on held-out data
  double seconds = 0;
  int steps_done = 0;
  std::string out_dir;
  std::vector<std::string> labels;  // classification: class names
};

// Blocks until done, cancelled or failed (throws std::runtime_error with a readable message).
TrainResult train(Session& session, const TrainSpec& spec, const EventSink& sink, Control& control);

// ---- chat / generation ------------------------------------------------------------------------
struct GenSpec {
  std::string model_dir, adapter_dir, prompt;
  int max_new = 40, context = 0;    // context 0: sized to prompt + max_new (multiple of 16, at most 1024)
  double temperature = 0;           // 0 = greedy
  uint64_t seed = 1;
  bool kv_cache = true;
};
struct GenResult {
  std::string text;                 // prompt + continuation
  int new_tokens = 0, prompt_tokens = 0;
  double prefill_s = 0, seconds = 0, tokens_per_s = 0;
  bool cancelled = false;
};
// Streams Token events as text is produced.
GenResult generate(Session& session, const GenSpec& spec, const EventSink& sink, Control& control);

// ---- classification ---------------------------------------------------------------------------
struct ClassScore { std::string label; double probability = 0; };
struct Classification { std::string text; std::vector<ClassScore> scores; };  // scores sorted, best first
std::vector<Classification> classify(Session& session, const std::string& model_dir, const std::string& adapter_dir,
                                     const std::vector<std::string>& texts);

// ---- device state -----------------------------------------------------------------------------
struct DeviceStatus {
  bool battery_known = false, plugged = false;
  int battery_pct = -1;
  std::string battery_status;
  double battery_ma = kNaN, gpu_c = kNaN, cpu_c = kNaN, skin_c = kNaN;
};
DeviceStatus device_status();

}  // namespace aic::engine
