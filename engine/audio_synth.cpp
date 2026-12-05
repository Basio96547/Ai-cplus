// aic:cpu-only (no OpenCL: linked into the CPU test suite)
// Synthetic audio data sets (see engine/audio_synth.h).
#include "engine/audio_synth.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

#include "engine/audio_rng.h"
#include "io/audio.h"

namespace aic::engine {

namespace {

namespace fs = std::filesystem;
using audio::Rng;
constexpr double kPi = 3.14159265358979323846;

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

const char* kKinds[] = {"tone", "chirp_up", "chirp_down", "burst", "pulse", "chord"};
constexpr int kKindCount = 6;

// 10 ms raised-cosine edges inside [a, b) samples.
double edge(size_t i, size_t a, size_t b, size_t ramp) {
  if (i < a || i >= b) return 0.0;
  const size_t d = std::min(i - a, b - 1 - i);
  return d >= ramp ? 1.0 : 0.5 - 0.5 * std::cos(kPi * static_cast<double>(d) / static_cast<double>(ramp));
}

// One sound of kind `cls` added into x at level `level`.
void add_event(std::vector<float>& x, int cls, int sr, double level, Rng& rng) {
  const size_t n = x.size();
  const int kind = cls % kKindCount, tier = cls / kKindCount;
  const double nyq_cap = 0.42 * sr;
  const double base = std::min(500.0 * std::pow(1.8, tier), nyq_cap / 3.0) * rng.uniform(0.93, 1.07);
  const size_t a = static_cast<size_t>(rng.uniform(0.0, 0.2) * static_cast<double>(n));
  const size_t b = n - static_cast<size_t>(rng.uniform(0.0, 0.2) * static_cast<double>(n));
  const size_t ramp = std::max<size_t>(1, static_cast<size_t>(0.01 * sr));
  const double phase0 = rng.uniform(0.0, 2 * kPi);
  const double dur = static_cast<double>(n) / sr;
  double phase = phase0, lp = 0;
  // burst: 2-3 noise bursts of 60 ms at random places
  std::vector<std::pair<size_t, size_t>> bursts;
  if (kind == 3) {
    const int k = 2 + static_cast<int>(rng.below(2));
    const size_t len = std::max<size_t>(1, static_cast<size_t>(0.06 * sr));
    for (int i = 0; i < k && n > len; ++i) { const size_t s = rng.below(static_cast<uint32_t>(n - len)); bursts.push_back({s, s + len}); }
  }
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;
    const double env = edge(i, a, b, ramp);
    double v = 0;
    switch (kind) {
      case 0: phase += 2 * kPi * base / sr; v = std::sin(phase); break;
      case 1: case 2: {
        const double u = t / dur, f = kind == 1 ? base * (1.0 + 1.5 * u) : base * 2.5 * (1.0 - 0.6 * u);
        phase += 2 * kPi * f / sr; v = std::sin(phase); break;
      }
      case 3: {  // first difference of white noise: bright, unlike the background
        const double w = rng.normal();
        double burst = 0;
        for (const auto& bb : bursts) burst = std::max(burst, edge(i, bb.first, bb.second, ramp));
        v = 0.5 * (w - lp) * burst;
        lp = w;
        break;
      }
      case 4: {
        phase += 2 * kPi * base / sr;
        const double am = std::fmod(t * 8.0, 1.0) < 0.5 ? 1.0 : 0.0;
        v = std::sin(phase) * am;
        break;
      }
      default: {
        phase += 2 * kPi * base / sr;
        v = 0.6 * std::sin(phase) + 0.6 * std::sin(1.5 * phase + 0.7);
        break;
      }
    }
    x[i] += static_cast<float>(level * (kind == 3 ? v : env * v));
  }
}

void add_noise(std::vector<float>& x, double level, Rng& rng) {
  if (level <= 0) return;
  for (float& v : x) v += static_cast<float>(level * rng.normal());
}

void clip_peak(std::vector<float>& x) {
  float peak = 0;
  for (float v : x) peak = std::max(peak, std::fabs(v));
  if (peak > 0.95f) for (float& v : x) v *= 0.95f / peak;
}

struct Speaker {
  double f0 = 120, tilt = 1.2;
  double fc[3] = {500, 1500, 2500}, bw[3] = {150, 250, 300}, gain[3] = {3, 3, 3};
};

Speaker speaker_params(uint64_t seed, int id) {
  Rng r(audio::mix(seed, 0x5eed, static_cast<uint64_t>(id) + 1));
  Speaker s;
  s.f0 = r.uniform(85.0, 255.0);
  s.tilt = r.uniform(0.8, 1.8);
  for (int k = 0; k < 3; ++k) {
    s.fc[k] = r.uniform(250.0 + 700.0 * k, 700.0 + 1100.0 * k);
    s.bw[k] = r.uniform(80.0, 400.0);
    s.gain[k] = r.uniform(2.0, 7.0);
  }
  return s;
}

void check(bool ok, const std::string& what) { if (!ok) fail("make-synthetic-audio: " + what); }

std::string wav_name(const char* dir, const char* prefix, size_t i) {
  char b[96];
  std::snprintf(b, sizeof b, "%s/%s%06zu.wav", dir, prefix, i);
  return b;
}

}  // namespace

std::string synth_event_label(int cls) {
  const int kind = cls % kKindCount, tier = cls / kKindCount;
  return tier == 0 ? std::string(kKinds[kind]) : std::string(kKinds[kind]) + "_" + std::to_string(tier + 1);
}

std::vector<float> synth_event(int cls, int sr, double seconds, double noise, uint64_t seed) {
  check(cls >= 0 && cls < 4 * kKindCount, "class out of range");
  check(sr >= 4000 && sr <= 192000, "sample rate must be 4000..192000");
  check(seconds > 0.05 && seconds <= 120, "seconds must be 0.05..120");
  Rng r(seed);
  std::vector<float> x(static_cast<size_t>(std::llround(seconds * sr)), 0.0f);
  add_event(x, cls, sr, r.uniform(0.35, 0.6), r);
  add_noise(x, noise * r.uniform(0.5, 1.5), r);
  clip_peak(x);
  return x;
}

std::vector<float> synth_speaker_utterance(uint64_t seed, int speaker, int utterance, int sr, double seconds, double noise) {
  check(sr >= 4000 && sr <= 192000, "sample rate must be 4000..192000");
  check(seconds > 0.05 && seconds <= 120, "seconds must be 0.05..120");
  const Speaker sp = speaker_params(seed, speaker);
  Rng r(audio::mix(seed, static_cast<uint64_t>(speaker) + 1, static_cast<uint64_t>(utterance) + 0x10000));
  const size_t n = static_cast<size_t>(std::llround(seconds * sr));
  const double f0u = sp.f0 * (1.0 + 0.04 * r.normal());
  const double contour = r.uniform(-0.08, 0.08), vib_depth = r.uniform(0.005, 0.02), vib_rate = r.uniform(4.5, 6.5), vib_ph = r.uniform(0, 2 * kPi);
  const int H = std::max(1, std::min(40, static_cast<int>(0.45 * sr / (f0u * 1.1))));
  std::vector<double> amp(static_cast<size_t>(H));
  for (int h = 1; h <= H; ++h) {
    const double f = h * sp.f0;
    double bump = 1.0;
    for (int k = 0; k < 3; ++k) bump += sp.gain[k] * std::exp(-0.5 * (f - sp.fc[k]) * (f - sp.fc[k]) / (sp.bw[k] * sp.bw[k]));
    amp[static_cast<size_t>(h - 1)] = std::pow(h, -sp.tilt) * bump;
  }
  // syllable pulses: 80-200 ms on, 30-100 ms off, from a random start
  std::vector<float> gate(n, 0.0f);
  {
    size_t i = static_cast<size_t>(r.uniform(0.0, 0.08) * sr);
    const size_t ramp = std::max<size_t>(1, static_cast<size_t>(0.01 * sr));
    while (i < n) {
      const size_t on = static_cast<size_t>(r.uniform(0.08, 0.2) * sr), off = static_cast<size_t>(r.uniform(0.03, 0.1) * sr);
      for (size_t k = 0; k < on && i + k < n; ++k) gate[i + k] = static_cast<float>(edge(k, 0, on, ramp));
      i += on + off;
    }
  }
  const double level = r.uniform(0.3, 0.6);
  std::vector<float> x(n, 0.0f);
  double phi = r.uniform(0, 2 * kPi);
  double peak = 1e-9;
  std::vector<double> y(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr, u = t / seconds;
    const double f = f0u * (1.0 + contour * (u - 0.5)) * (1.0 + vib_depth * std::sin(2 * kPi * vib_rate * t + vib_ph));
    phi += 2 * kPi * f / sr;
    // sum_h amp_h sin(h phi) by the Chebyshev recurrence s_{h+1} = 2 cos(phi) s_h - s_{h-1}
    const double c2 = 2 * std::cos(phi);
    double s0 = 0, s1 = std::sin(phi), acc = 0;
    for (int h = 1; h <= H; ++h) {
      acc += amp[static_cast<size_t>(h - 1)] * s1;
      const double s2 = c2 * s1 - s0;
      s0 = s1; s1 = s2;
    }
    y[i] = acc * gate[i];
    peak = std::max(peak, std::fabs(y[i]));
  }
  for (size_t i = 0; i < n; ++i) x[i] = static_cast<float>(level * y[i] / peak);
  add_noise(x, noise * r.uniform(0.5, 1.5), r);
  clip_peak(x);
  return x;
}

SynthResult make_synthetic_audio(const SynthSpec& sp) {
  const bool events = sp.kind == "events", multi = sp.kind == "multilabel", speakers = sp.kind == "speakers";
  check(events || multi || speakers, "kind must be events, multilabel or speakers (got \"" + sp.kind + "\")");
  check(!sp.out_dir.empty(), "an output folder is needed (--out)");
  check(sp.classes >= 2 && sp.classes <= (speakers ? 512 : 4 * kKindCount), std::string("classes must be 2..") + (speakers ? "512" : "24"));
  check(sp.per_class >= 1 && sp.per_class <= 100000 && sp.test_per_class >= 0 && sp.test_per_class <= 100000, "per-class counts must be 0..100000 (train at least 1)");
  check(sp.seconds >= 0.1 && sp.seconds <= 60, "seconds must be 0.1..60");
  check(sp.sample_rate >= 8000 && sp.sample_rate <= 48000, "sample rate must be 8000..48000");
  check(sp.noise >= 0 && sp.noise <= 1, "noise must be 0..1");
  if (speakers) {
    check(sp.eval_speakers >= 2 && sp.eval_speakers <= 512 && sp.eval_utterances >= 2 && sp.eval_utterances <= 1000, "eval speakers 2..512 with 2..1000 utterances each");
    check(sp.trials >= 2 && sp.trials <= 1000000, "trials must be 2..1000000");
  }
  const size_t train_n = static_cast<size_t>(sp.classes) * static_cast<size_t>(sp.per_class), test_n = static_cast<size_t>(sp.classes) * static_cast<size_t>(sp.test_per_class);
  const size_t eval_n = speakers ? static_cast<size_t>(sp.eval_speakers) * static_cast<size_t>(sp.eval_utterances) : 0;
  check(train_n + test_n + eval_n <= 200000, "more than 200000 files requested");

  SynthResult R;
  fs::create_directories(sp.out_dir + "/wav/train");
  fs::create_directories(sp.out_dir + "/wav/test");
  if (speakers) fs::create_directories(sp.out_dir + "/wav/eval");
  auto save = [&](const std::string& rel, const std::vector<float>& x) { io::write_wav16(sp.out_dir + "/" + rel, x, sp.sample_rate); };
  auto open = [&](const std::string& name) {
    std::ofstream f(sp.out_dir + "/" + name, std::ios::binary);
    if (!f) fail("make-synthetic-audio: cannot write " + sp.out_dir + "/" + name);
    return f;
  };
  for (int c = 0; c < sp.classes; ++c) R.labels.push_back(speakers ? "spk" + std::to_string(1000 + c).substr(1) : synth_event_label(c));

  // one clip of the chosen kind: returns the waveform and the label text
  auto make_clip = [&](int cls, uint64_t clip_seed, std::string& label) {
    if (speakers) { label = R.labels[static_cast<size_t>(cls)]; return synth_speaker_utterance(sp.seed, cls, static_cast<int>(clip_seed), sp.sample_rate, sp.seconds, sp.noise); }
    if (events) { label = R.labels[static_cast<size_t>(cls)]; return synth_event(cls, sp.sample_rate, sp.seconds, sp.noise, audio::mix(sp.seed, clip_seed, static_cast<uint64_t>(cls))); }
    Rng r(audio::mix(sp.seed, clip_seed, 0xabc));  // multilabel: 1-3 distinct kinds mixed
    const int k = 1 + static_cast<int>(r.below(3));
    std::set<int> pick;
    pick.insert(cls);
    while (static_cast<int>(pick.size()) < std::min(k, sp.classes)) pick.insert(static_cast<int>(r.below(static_cast<uint32_t>(sp.classes))));
    std::vector<float> x(static_cast<size_t>(std::llround(sp.seconds * sp.sample_rate)), 0.0f);
    label.clear();
    for (int c : pick) {
      add_event(x, c, sp.sample_rate, r.uniform(0.25, 0.4), r);
      label += (label.empty() ? "" : ",") + R.labels[static_cast<size_t>(c)];
    }
    add_noise(x, sp.noise * r.uniform(0.5, 1.5), r);
    clip_peak(x);
    return x;
  };

  for (int split = 0; split < 2; ++split) {
    const int per = split == 0 ? sp.per_class : sp.test_per_class;
    if (per == 0) { auto f = open(split == 0 ? "train.tsv" : "test.tsv"); continue; }
    auto tsv = open(split == 0 ? "train.tsv" : "test.tsv");
    tsv << "# synthetic " << sp.kind << " data (seed " << sp.seed << "): path<TAB>label\n";
    size_t idx = 0;
    for (int i = 0; i < per; ++i) {
      for (int c = 0; c < sp.classes; ++c, ++idx) {
        std::string label;
        // multilabel clips are indexed per (split, i, c); speakers: utterance index = split * 1000000 + i
        const uint64_t clip_id = (static_cast<uint64_t>(split) << 40) + static_cast<uint64_t>(i) * 1000 + static_cast<uint64_t>(speakers ? 0 : c);
        const std::vector<float> x = make_clip(c, speakers ? static_cast<uint64_t>(split) * 1000000u + static_cast<uint64_t>(i) : clip_id, label);
        const std::string rel = wav_name(split == 0 ? "wav/train" : "wav/test", "", idx);
        save(rel, x);
        tsv << rel << '\t' << label << '\n';
      }
    }
    (split == 0 ? R.train_files : R.test_files) = idx;
  }
  R.train_tsv = sp.out_dir + "/train.tsv";
  R.test_tsv = sp.out_dir + "/test.tsv";

  if (speakers) {
    // unseen speakers: ids after the training speakers; trials balanced between same / different speaker
    std::vector<std::string> files;
    for (int s = 0; s < sp.eval_speakers; ++s)
      for (int u = 0; u < sp.eval_utterances; ++u) {
        const std::string rel = wav_name("wav/eval", "", files.size());
        save(rel, synth_speaker_utterance(sp.seed, sp.classes + s, 2000000 + u, sp.sample_rate, sp.seconds, sp.noise));
        files.push_back(rel);
      }
    R.eval_files = files.size();
    Rng r(audio::mix(sp.seed, 0x7121a15));
    auto at = [&](int s, int u) -> const std::string& { return files[static_cast<size_t>(s) * static_cast<size_t>(sp.eval_utterances) + static_cast<size_t>(u)]; };
    auto tsv = open("trials.tsv");
    tsv << "# 1 = same speaker, 0 = different; enrol and test files relative to this folder\n";
    for (int t = 0; t < sp.trials; ++t) {
      const bool target = (t % 2) == 0;
      const int s1 = static_cast<int>(r.below(static_cast<uint32_t>(sp.eval_speakers)));
      int s2 = s1;
      const int u1 = static_cast<int>(r.below(static_cast<uint32_t>(sp.eval_utterances)));
      int u2 = static_cast<int>(r.below(static_cast<uint32_t>(sp.eval_utterances)));
      if (target) { if (u2 == u1) u2 = (u1 + 1) % sp.eval_utterances; }
      else { s2 = (s1 + 1 + static_cast<int>(r.below(static_cast<uint32_t>(sp.eval_speakers - 1)))) % sp.eval_speakers; }
      tsv << (target ? 1 : 0) << ' ' << at(s1, u1) << ' ' << at(s2, u2) << '\n';
    }
    R.trials_tsv = sp.out_dir + "/trials.tsv";
    R.trial_count = static_cast<size_t>(sp.trials);
  }
  return R;
}

}  // namespace aic::engine
