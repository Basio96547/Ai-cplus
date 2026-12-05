#pragma once
// Synthetic audio data sets for the audio classifiers (no recordings needed): WAV files plus the TSVs that train-audio reads.
//   events      one sound per clip from `classes` kinds (tone, rising / falling chirp, noise bursts, pulsed tone, chord, then the
//               same kinds shifted up in frequency), random level / onset / pitch jitter, background noise
//   multilabel  1-3 of those sounds mixed in one clip, labels "a,b"
//   speakers    `classes` synthetic speakers: a harmonic stack with a speaker-specific pitch, spectral tilt and formant bumps,
//               syllable-like amplitude pulses; utterances differ in pitch contour, level, phases and noise. Extra unseen
//               speakers feed a verification trial list (trials.tsv: "1|0 enrol test"), for the EER report.
// Deterministic for a seed (own PRNG). Not speech: a stand-in that exercises the whole pipeline and has a known answer.
#include <cstdint>
#include <string>
#include <vector>

namespace aic::engine {

struct SynthSpec {
  std::string kind = "events";  // events | multilabel | speakers
  std::string out_dir;
  int classes = 6;              // sound kinds (events / multilabel, 2..24) or training speakers (2..512)
  int per_class = 40;           // training clips per class / per speaker
  int test_per_class = 10;      // held-out clips per class (never in train.tsv)
  double seconds = 1.0;
  int sample_rate = 16000;
  uint64_t seed = 1;
  double noise = 0.03;          // background noise level (peak signal is about 0.5)
  int eval_speakers = 12;       // speakers: unseen speakers used only for trials.tsv
  int eval_utterances = 5;      // speakers: utterances per unseen speaker
  int trials = 600;             // speakers: trials in trials.tsv (half targets, half non-targets)
};

struct SynthResult {
  std::string train_tsv, test_tsv, trials_tsv;  // trials_tsv empty unless kind == speakers
  size_t train_files = 0, test_files = 0, eval_files = 0, trial_count = 0;
  std::vector<std::string> labels;
};

// Writes out_dir/{train.tsv, test.tsv, trials.tsv, wav/...}. Throws std::runtime_error for out-of-range settings or unwritable paths.
SynthResult make_synthetic_audio(const SynthSpec& spec);

// The generators themselves (mono float, peak below 1), exposed for tests.
std::string synth_event_label(int cls);                                   // "tone", "chirp_up", ..., "tone_2", ...
std::vector<float> synth_event(int cls, int sample_rate, double seconds, double noise, uint64_t seed);
std::vector<float> synth_speaker_utterance(uint64_t seed, int speaker, int utterance, int sample_rate, double seconds, double noise);

}  // namespace aic::engine
