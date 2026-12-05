#pragma once
// Audio front end for speech and sound models (Whisper, wav2vec-like, keyword spotting, sound-event
// classifiers): WAV decoding, resampling, FFT of any length and log-mel / MFCC features. No third-party code.
//
// Everything that reads files is written for untrusted input: a corrupt or hostile file makes the readers
// throw std::runtime_error with a readable message (or decode what is really there) and never read out of
// bounds, loop forever or allocate more than a small multiple of the input size.
//
// Verified against real libraries on random-init inputs (scripts/make_audio_fixture.py, tests/test_audio.cpp):
//   read_wav       soundfile / libsndfile (all supported encodings)
//   resample       scipy.signal.resample_poly (same filter design)
//   RealFft        numpy.fft.rfft
//   mel filters    librosa.filters.mel, transformers audio_utils.mel_filter_bank
//   whisper80/128  transformers WhisperFeatureExtractor
//   kws40          librosa.feature.mfcc;  panns64: librosa melspectrogram + power_to_db;  delta: librosa.feature.delta
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aic::io {

// ---------------------------------------------------------------------------------------------------------
// WAV
// ---------------------------------------------------------------------------------------------------------

enum class WavEncoding { Pcm, Float, ALaw, MuLaw };

struct Wav {
  int sample_rate = 0;
  int channels = 0;
  std::vector<float> samples;  // interleaved, scaled to [-1, 1); NaN / Inf in float files are replaced by 0
  WavEncoding encoding = WavEncoding::Pcm;
  int bits_per_sample = 0;  // storage width of one sample in the file (8/16/24/32, float 32/64)
  // The file ends before the data the header promises (killed recorder, partial download): the samples that
  // exist were decoded, and a trailing partial frame was dropped. Streamed files whose header says
  // "size unknown" (0 or 0xFFFFFFFF) are not truncated, they simply run to the end of the file.
  bool truncated = false;

  size_t frames() const { return channels > 0 ? samples.size() / static_cast<size_t>(channels) : 0; }
  double seconds() const { return sample_rate > 0 ? static_cast<double>(frames()) / sample_rate : 0.0; }
};

// Decodes RIFF/RF64 WAVE: PCM 8 (unsigned) / 16 / 24 / 32 bit, IEEE float 32 / 64, G.711 A-law / mu-law,
// WAVE_FORMAT_EXTENSIBLE with any of these, any channel count, unknown chunks (skipped), odd chunk padding,
// LIST (or any chunk) before or after "data", data size 0 / 0xFFFFFFFF = "to the end of the file". A trailing
// partial frame is dropped.
// Throws for anything that is not a decodable WAV (bad magic, missing / short fmt, zero channels or sample
// rate, unsupported encoding, no data chunk, files above max_bytes, not a regular file). Memory use is the file
// plus at most 4x its size of float samples.
Wav read_wav_bytes(const uint8_t* data, size_t size);
Wav read_wav(const std::string& path, size_t max_bytes = size_t(1) << 30);

// Average of all channels (what librosa.to_mono does); a mono input is copied.
std::vector<float> mixdown_mono(const Wav& w);
std::vector<float> mixdown_mono(const float* interleaved, size_t frames, int channels);

// 16-bit PCM writer (for tests and tools). Samples are rounded to the nearest step and clipped, so a value
// decoded from a 16-bit file is written back bit-exactly.
std::vector<uint8_t> wav16_bytes(const float* interleaved, size_t n_samples, int sample_rate, int channels = 1);
void write_wav16(const std::string& path, const std::vector<float>& interleaved, int sample_rate, int channels = 1);

// ---------------------------------------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------------------------------------

struct ResampleOptions {
  // scipy.signal.resample_poly defaults: Kaiser window (beta 5), 10 zero crossings of the low-pass per side
  // measured at the lower of the two rates (about 50 dB stop band). A larger half_width makes the transition band
  // narrower, a larger beta raises the stop-band attenuation at the price of a wider transition.
  double kaiser_beta = 5.0;
  int half_width = 10;
};

// Windowed-sinc polyphase resampler, same filter and same output alignment / length (ceil(n*out/in)) as
// scipy.signal.resample_poly(x, out/g, in/g). Cost is O(output * taps_per_phase), memory O(filter length).
// Throws for non-positive rates or a rate ratio whose reduced fraction exceeds 2^20.
std::vector<float> resample(const float* x, size_t n, int sr_in, int sr_out, const ResampleOptions& opt = {});
std::vector<float> resample(const std::vector<float>& x, int sr_in, int sr_out, const ResampleOptions& opt = {});
std::vector<float> resample_poly(const float* x, size_t n, int64_t up, int64_t down, const ResampleOptions& opt = {});

// ---------------------------------------------------------------------------------------------------------
// FFT
// ---------------------------------------------------------------------------------------------------------

// Real-to-complex FFT of ANY length n >= 1 (mixed radix 2/3/4/5/... for lengths with small prime factors,
// Bluestein otherwise). Computed in double; output is bins() = n/2+1 complex values, X[k] = sum x[j] e^{-2 pi i jk/n}.
// An instance keeps scratch buffers: use one per thread.
class RealFft {
 public:
  explicit RealFft(size_t n);
  ~RealFft();
  RealFft(RealFft&&) noexcept;
  RealFft& operator=(RealFft&&) noexcept;
  size_t size() const { return n_; }
  size_t bins() const { return n_ / 2 + 1; }
  void forward(const double* x, double* re, double* im);
  void forward(const float* x, float* re, float* im);

 private:
  struct Impl;
  size_t n_ = 0;
  std::unique_ptr<Impl> impl_;
};

// Convenience: interleaved (re, im) float pairs, 2 * (n/2+1) values.
std::vector<float> rfft(const float* x, size_t n);

// ---------------------------------------------------------------------------------------------------------
// Log-mel spectrograms
// ---------------------------------------------------------------------------------------------------------

enum class MelScale { Slaney, Htk };
enum class MelNorm { Slaney, None };           // Slaney: each triangle is scaled to unit area (2 / (f_hi - f_lo))
enum class PadMode { Reflect, Constant, None };  // centering of the STFT frames; None = frames start at sample 0
enum class WindowType { HannPeriodic, HannSymmetric, HammingPeriodic, Rect };
enum class LogStyle {
  None,       // linear mel power (or magnitude)
  Whisper,    // log10(max(mel, log_floor)), clamp to (max - 8), then (x + 4) / 4
  Log,        // ln(max(mel, log_floor))
  PowerToDb,  // librosa.power_to_db(ref_value, amin, top_db); for power == 1 it is amplitude_to_db (20 log10)
};

struct MelConfig {
  int sample_rate = 16000;
  int n_fft = 400;
  int win_length = 400;   // <= n_fft; a shorter window is centred in the FFT frame (librosa pad_center)
  int hop_length = 160;
  int n_mels = 80;
  double f_min = 0;
  double f_max = 0;  // 0 = sample_rate / 2
  MelScale mel_scale = MelScale::Slaney;
  MelNorm mel_norm = MelNorm::Slaney;
  int power = 2;  // 2 = |X|^2, 1 = |X|
  WindowType window = WindowType::HannPeriodic;
  PadMode pad_mode = PadMode::Reflect;
  LogStyle log_style = LogStyle::Whisper;
  double log_floor = 1e-10;   // Whisper and Log styles
  double ref_value = 1.0;     // PowerToDb
  double amin = 1e-10;        // PowerToDb
  double top_db = 80.0;       // PowerToDb: keep values >= max - top_db; <= 0 disables (PANNs inference does)
  bool drop_last_frame = false;  // Whisper: the STFT frame that only sees the right reflection padding is dropped
  int n_mfcc = 0;             // > 0: DCT-II (ortho) of the log-mel columns, keeping n_mfcc coefficients (MFCC)
  double lifter = 0;          // MFCC liftering (librosa), 0 = off

  // Whisper tiny..large-v2 (80 mels) and large-v3 (128 mels): 16 kHz, n_fft 400, hop 160, Slaney filters, log10.
  static MelConfig whisper80();
  static MelConfig whisper128();
  // Keyword spotting MFCC as librosa.feature.mfcc(sr=16000, n_mfcc=40, n_mels=40, n_fft=640, hop_length=320):
  // 40 ms window, 20 ms hop, power-to-dB (top_db 80), DCT-II ortho, zero padding at the edges (librosa >= 0.10).
  static MelConfig kws40();
  // PANNs (Cnn14 & co): 32 kHz, n_fft 1024, hop 320, 64 mels 50..14000 Hz, reflect padding, 10*log10(max(x, 1e-10)).
  // The PANNs code passes top_db=None, so top_db is disabled here; set top_db = 80 for librosa's default.
  static MelConfig panns64();
};

struct AudioFeatures {
  int rows = 0;    // n_mels (or n_mfcc)
  int frames = 0;  // time steps
  std::vector<float> data;  // [rows, frames], row-major
  float& at(int r, int t) { return data[static_cast<size_t>(r) * frames + t]; }
  float at(int r, int t) const { return data[static_cast<size_t>(r) * frames + t]; }
};

class MelSpectrogram {
 public:
  explicit MelSpectrogram(const MelConfig& cfg);  // validates the config (throws std::runtime_error)
  const MelConfig& config() const { return cfg_; }
  // Dense [n_mels, n_fft/2+1] filter bank (what librosa.filters.mel returns).
  std::vector<float> filter_bank() const;
  int rows() const { return cfg_.n_mfcc > 0 ? cfg_.n_mfcc : cfg_.n_mels; }
  // Number of frames compute() returns for n samples.
  int frame_count(size_t n_samples) const;
  // x: mono samples at cfg.sample_rate. Empty input gives 0 frames. Thread-safe (const).
  AudioFeatures compute(const float* x, size_t n) const;
  AudioFeatures compute(const std::vector<float>& x) const { return compute(x.data(), x.size()); }

 private:
  struct Row { int first = 0; std::vector<double> w; };  // non-zero part of one mel filter
  MelConfig cfg_;
  std::vector<double> window_;  // n_fft
  std::vector<Row> rows_;
  std::vector<double> dct_;     // [n_mfcc, n_mels] when n_mfcc > 0
};

// librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax, htk, norm) as a dense [n_mels, n_fft/2+1] float matrix.
std::vector<float> mel_filter_bank(int sample_rate, int n_fft, int n_mels, double f_min, double f_max, MelScale scale, MelNorm norm);
double hz_to_mel(double hz, MelScale scale);
double mel_to_hz(double mel, MelScale scale);

constexpr int kWhisperSampleRate = 16000;
constexpr size_t kWhisperSamples = 480000;  // 30 s window
// whisper.audio.pad_or_trim: cut or zero-pad (at the end) to exactly `length` samples.
std::vector<float> pad_or_trim(const std::vector<float>& samples, size_t length = kWhisperSamples);

// wav2vec2 / HuBERT input normalisation: (x - mean) / sqrt(var + 1e-7), in place.
void normalize_zero_mean_unit_var(float* x, size_t n);

// Delta (derivative) features along time of a [rows, frames] matrix.
enum class DeltaMode {
  Regression,  // HTK / Kaldi: d[t] = sum_n n (c[t+n] - c[t-n]) / (2 sum n^2), edges replicated; width = N (default 2)
  SavGol,      // librosa.feature.delta: Savitzky-Golay, odd width (default 9), polyorder = order, edges by polynomial fit
};
// order 1 = delta, 2 = delta-delta (Regression applies the filter `order` times; SavGol takes the derivative of that order).
AudioFeatures delta_features(const AudioFeatures& f, int order = 1, DeltaMode mode = DeltaMode::Regression, int width = 0);
// [features; delta; delta-delta] stacked along rows.
AudioFeatures stack_deltas(const AudioFeatures& f, DeltaMode mode = DeltaMode::Regression, int width = 0);

}  // namespace aic::io
