#include "io/audio.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace aic::io {

namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.14159265358979323846264338327950288;

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("audio: " + msg); }

// ---------------------------------------------------------------------------------------------------------
// WAV
// ---------------------------------------------------------------------------------------------------------

uint32_t rd16(const uint8_t* p) { return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8); }
uint32_t rd32(const uint8_t* p) { return rd16(p) | (rd16(p + 2) << 16); }
uint64_t rd64(const uint8_t* p) { return static_cast<uint64_t>(rd32(p)) | (static_cast<uint64_t>(rd32(p + 4)) << 32); }

// G.711, the same tables libsndfile uses (16-bit linear output).
int ulaw_to_pcm(uint8_t u) {
  u = static_cast<uint8_t>(~u);
  int t = ((u & 0x0F) << 3) + 0x84;
  t <<= (u & 0x70) >> 4;
  return (u & 0x80) ? (0x84 - t) : (t - 0x84);
}
int alaw_to_pcm(uint8_t a) {
  a ^= 0x55;
  int t = (a & 0x0F) << 4;
  const int seg = (a & 0x70) >> 4;
  if (seg == 0) t += 8;
  else if (seg == 1) t += 0x108;
  else { t += 0x108; t <<= seg - 1; }
  return (a & 0x80) ? t : -t;
}

bool is_fourcc_text(const uint8_t* p) {
  for (int i = 0; i < 4; ++i) if (p[i] < 0x20 || p[i] > 0x7E) return false;
  return true;
}

float finite_or_zero(double v) { return std::isfinite(v) && std::fabs(v) < 3.0e38 ? static_cast<float>(v) : 0.f; }

}  // namespace

Wav read_wav_bytes(const uint8_t* d, size_t n) {
  if (n < 12) fail("not a WAV file (" + std::to_string(n) + " bytes)");
  const bool rf64 = std::memcmp(d, "RF64", 4) == 0 || std::memcmp(d, "BW64", 4) == 0;
  if (std::memcmp(d, "RIFX", 4) == 0) fail("big-endian RIFX WAV files are not supported");
  if (!rf64 && std::memcmp(d, "RIFF", 4) != 0) fail("not a WAV file (no RIFF header)");
  if (std::memcmp(d + 8, "WAVE", 4) != 0) fail("RIFF file is not WAVE");

  struct Fmt { uint32_t tag = 0, channels = 0, rate = 0, bits = 0; } fmt;
  bool have_fmt = false, have_data = false, size_unknown = false;
  uint64_t data_off = 0, data_declared = 0;
  uint64_t ds64_data = std::numeric_limits<uint64_t>::max();

  uint64_t pos = 12;
  while (pos + 8 <= n) {
    const uint8_t* ck = d + pos;
    const uint64_t sz = rd32(ck + 4);
    const uint64_t body = pos + 8;
    const uint64_t avail = n - body;
    if (std::memcmp(ck, "fmt ", 4) == 0 && !have_fmt) {
      if (sz < 16 || avail < 16) fail("fmt chunk is too short");
      const uint8_t* f = d + body;
      fmt.tag = rd16(f);
      fmt.channels = rd16(f + 2);
      fmt.rate = rd32(f + 4);
      fmt.bits = rd16(f + 14);
      if (fmt.tag == 0xFFFE) {  // WAVE_FORMAT_EXTENSIBLE: the real format code is the first word of the sub-format GUID
        if (sz < 40 || avail < 40) fail("WAVE_FORMAT_EXTENSIBLE fmt chunk is too short");
        if (rd16(f + 16) < 22) fail("WAVE_FORMAT_EXTENSIBLE with a short extension");
        if (rd16(f + 26) != 0) fail("unsupported WAVE_FORMAT_EXTENSIBLE sub-format");
        fmt.tag = rd16(f + 24);
      }
      have_fmt = true;
    } else if (std::memcmp(ck, "ds64", 4) == 0 && rf64 && sz >= 24 && avail >= 24) {
      ds64_data = rd64(d + body + 8);
    } else if (std::memcmp(ck, "data", 4) == 0 && !have_data) {
      have_data = true;
      data_off = body;
      data_declared = sz;
      if (rf64 && sz == 0xFFFFFFFFu && ds64_data != std::numeric_limits<uint64_t>::max()) data_declared = ds64_data;
      else if (sz == 0xFFFFFFFFu) size_unknown = true;  // streamed recorder (or RF64 without ds64)
      // Without a fmt chunk yet the only way on is to skip a data chunk whose size is trustworthy.
      if (have_fmt) break;
      if (sz == 0 || sz == 0xFFFFFFFFu || body + sz > n) break;
    }
    pos = body + sz + (sz & 1);  // chunks are padded to an even size
  }
  if (!have_fmt) fail("no fmt chunk");
  if (!have_data) fail("no data chunk");

  if (fmt.channels < 1) fail("WAV declares zero channels");
  if (fmt.rate < 1 || fmt.rate > 0x7FFFFFFFu) fail("WAV declares an invalid sample rate");
  Wav w;
  w.sample_rate = static_cast<int>(fmt.rate);
  w.channels = static_cast<int>(fmt.channels);
  w.bits_per_sample = static_cast<int>(fmt.bits);
  switch (fmt.tag) {
    case 1:
      w.encoding = WavEncoding::Pcm;
      if (fmt.bits != 8 && fmt.bits != 16 && fmt.bits != 24 && fmt.bits != 32) fail("unsupported PCM bit depth " + std::to_string(fmt.bits));
      break;
    case 3:
      w.encoding = WavEncoding::Float;
      if (fmt.bits != 32 && fmt.bits != 64) fail("unsupported float bit depth " + std::to_string(fmt.bits));
      break;
    case 6:
    case 7:
      w.encoding = fmt.tag == 6 ? WavEncoding::ALaw : WavEncoding::MuLaw;
      if (fmt.bits != 8) fail("G.711 audio must be 8 bit");
      break;
    default: fail("unsupported WAV format code " + std::to_string(fmt.tag) + " (only PCM, IEEE float, A-law and mu-law are decoded)");
  }

  // How many bytes of sample data really exist.
  const uint64_t file_left = n - std::min<uint64_t>(data_off, n);
  uint64_t bytes;
  if (size_unknown) {
    bytes = file_left;
  } else if (data_declared == 0) {
    // 0 is either an unknown size (streamed) or really empty. A recognisable chunk header right behind an empty
    // data chunk (LIST ...) means empty; random sample bytes practically never form one that also fits the file.
    const bool next_chunk = file_left >= 8 && is_fourcc_text(d + data_off) && rd32(d + data_off + 4) <= file_left - 8;
    bytes = (file_left == 0 || next_chunk) ? 0 : file_left;
  } else if (data_declared > file_left) {
    bytes = file_left;
    w.truncated = true;
  } else {
    bytes = data_declared;
  }

  const size_t bps = static_cast<size_t>(fmt.bits) / 8;
  const uint64_t frame_bytes = static_cast<uint64_t>(bps) * fmt.channels;
  const uint64_t frames = bytes / frame_bytes;
  if (bytes % frame_bytes != 0 && bytes == file_left) w.truncated = true;  // the file ends in the middle of a frame
  const uint64_t total = frames * fmt.channels;
  if (total > (uint64_t(1) << 33)) fail("WAV too large");
  w.samples.resize(static_cast<size_t>(total));
  const uint8_t* s = d + data_off;
  float* o = w.samples.data();
  const size_t cnt = static_cast<size_t>(total);
  if (w.encoding == WavEncoding::Pcm) {
    if (bps == 1) {
      for (size_t i = 0; i < cnt; ++i) o[i] = (static_cast<int>(s[i]) - 128) * (1.f / 128.f);
    } else if (bps == 2) {
      for (size_t i = 0; i < cnt; ++i) o[i] = static_cast<int16_t>(rd16(s + 2 * i)) * (1.f / 32768.f);
    } else if (bps == 3) {
      for (size_t i = 0; i < cnt; ++i) {
        const int32_t v = static_cast<int32_t>((rd16(s + 3 * i) | (static_cast<uint32_t>(s[3 * i + 2]) << 16)) << 8) >> 8;
        o[i] = static_cast<float>(v * (1.0 / 8388608.0));
      }
    } else {
      for (size_t i = 0; i < cnt; ++i) o[i] = static_cast<float>(static_cast<int32_t>(rd32(s + 4 * i)) * (1.0 / 2147483648.0));
    }
  } else if (w.encoding == WavEncoding::Float) {
    if (bps == 4) {
      for (size_t i = 0; i < cnt; ++i) {
        const uint32_t u = rd32(s + 4 * i);
        float v;
        std::memcpy(&v, &u, 4);
        o[i] = finite_or_zero(v);
      }
    } else {
      for (size_t i = 0; i < cnt; ++i) {
        const uint64_t u = rd64(s + 8 * i);
        double v;
        std::memcpy(&v, &u, 8);
        o[i] = finite_or_zero(v);
      }
    }
  } else if (w.encoding == WavEncoding::MuLaw) {
    for (size_t i = 0; i < cnt; ++i) o[i] = ulaw_to_pcm(s[i]) * (1.f / 32768.f);
  } else {
    for (size_t i = 0; i < cnt; ++i) o[i] = alaw_to_pcm(s[i]) * (1.f / 32768.f);
  }
  return w;
}

Wav read_wav(const std::string& path, size_t max_bytes) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) fail(path + " is not a regular file");
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail("cannot open " + path);
  const std::streamoff size = f.tellg();
  if (size < 0) fail("cannot read " + path);
  if (static_cast<uint64_t>(size) > max_bytes) fail(path + " is larger than " + std::to_string(max_bytes) + " bytes");
  std::vector<uint8_t> buf(static_cast<size_t>(size));
  f.seekg(0);
  if (!buf.empty() && !f.read(reinterpret_cast<char*>(buf.data()), size)) fail("cannot read " + path);
  return read_wav_bytes(buf.data(), buf.size());
}

std::vector<float> mixdown_mono(const float* x, size_t frames, int channels) {
  if (channels < 1) fail("mixdown_mono: channels must be >= 1");
  std::vector<float> out(frames);
  if (channels == 1) { std::copy(x, x + frames, out.begin()); return out; }
  const double inv = 1.0 / channels;
  for (size_t i = 0; i < frames; ++i) {
    double acc = 0;
    for (int c = 0; c < channels; ++c) acc += x[i * channels + c];
    out[i] = static_cast<float>(acc * inv);
  }
  return out;
}
std::vector<float> mixdown_mono(const Wav& w) { return mixdown_mono(w.samples.data(), w.frames(), std::max(1, w.channels)); }

std::vector<uint8_t> wav16_bytes(const float* x, size_t n, int sample_rate, int channels) {
  if (channels < 1 || channels > 65535) fail("write_wav16: bad channel count");
  if (sample_rate < 1) fail("write_wav16: bad sample rate");
  if (n % static_cast<size_t>(channels) != 0) fail("write_wav16: sample count is not a multiple of the channel count");
  if (n > (size_t(1) << 30) - 64) fail("write_wav16: too many samples for a 32-bit RIFF size");
  const uint32_t data_bytes = static_cast<uint32_t>(n * 2);
  std::vector<uint8_t> b(44 + n * 2);
  auto put32 = [&](size_t at, uint32_t v) { for (int i = 0; i < 4; ++i) b[at + i] = static_cast<uint8_t>(v >> (8 * i)); };
  auto put16 = [&](size_t at, uint32_t v) { b[at] = static_cast<uint8_t>(v); b[at + 1] = static_cast<uint8_t>(v >> 8); };
  std::memcpy(&b[0], "RIFF", 4);
  put32(4, 36 + data_bytes);
  std::memcpy(&b[8], "WAVEfmt ", 8);
  put32(16, 16);
  put16(20, 1);
  put16(22, static_cast<uint32_t>(channels));
  put32(24, static_cast<uint32_t>(sample_rate));
  put32(28, static_cast<uint32_t>(sample_rate) * static_cast<uint32_t>(channels) * 2);
  put16(32, static_cast<uint32_t>(channels) * 2);
  put16(34, 16);
  std::memcpy(&b[36], "data", 4);
  put32(40, data_bytes);
  for (size_t i = 0; i < n; ++i) {
    double v = std::isnan(x[i]) ? 0.0 : std::nearbyint(static_cast<double>(x[i]) * 32768.0);
    if (v < -32768.0) v = -32768.0;
    if (v > 32767.0) v = 32767.0;
    put16(44 + 2 * i, static_cast<uint32_t>(static_cast<int16_t>(v)) & 0xFFFFu);
  }
  return b;
}

void write_wav16(const std::string& path, const std::vector<float>& x, int sample_rate, int channels) {
  const std::vector<uint8_t> b = wav16_bytes(x.data(), x.size(), sample_rate, channels);
  std::ofstream f(path, std::ios::binary);
  if (!f) fail("cannot create " + path);
  f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  if (!f) fail("cannot write " + path);
}

// ---------------------------------------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------------------------------------

namespace {

double bessel_i0(double x) {  // power series, converges quickly for the beta values used here
  double sum = 1, term = 1;
  const double q = x * x / 4;
  for (int k = 1; k < 500; ++k) {
    term *= q / (static_cast<double>(k) * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

int64_t gcd64(int64_t a, int64_t b) { while (b) { const int64_t t = a % b; a = b; b = t; } return a; }

}  // namespace

std::vector<float> resample_poly(const float* x, size_t n, int64_t up, int64_t down, const ResampleOptions& opt) {
  if (up < 1 || down < 1) fail("resample: up and down must be positive");
  const int64_t g = gcd64(up, down);
  up /= g;
  down /= g;
  if (up == down) return std::vector<float>(x, x + n);
  const int64_t max_rate = std::max(up, down);
  if (max_rate > (int64_t(1) << 20)) fail("resample: rate ratio " + std::to_string(up) + "/" + std::to_string(down) + " is too complex");
  if (opt.half_width < 1 || opt.half_width > 64) fail("resample: half_width must be in 1..64");
  if (!(opt.kaiser_beta >= 0 && opt.kaiser_beta < 40)) fail("resample: kaiser_beta must be in [0, 40)");
  if (n == 0) return {};

  // firwin(2*half_len+1, 1/max_rate, window=('kaiser', beta)) * up, exactly like scipy.signal.resample_poly.
  const int64_t half_len = static_cast<int64_t>(opt.half_width) * max_rate;
  const int64_t len = 2 * half_len + 1;
  const double cutoff = 1.0 / static_cast<double>(max_rate);
  const double i0b = bessel_i0(opt.kaiser_beta);
  std::vector<float> h(static_cast<size_t>(len));
  double sum = 0;
  for (int64_t i = 0; i < len; ++i) {
    const double m = static_cast<double>(i - half_len);
    const double arg = kPi * cutoff * m;
    const double sinc = m == 0 ? 1.0 : std::sin(arg) / arg;
    const double r = static_cast<double>(i - half_len) / static_cast<double>(half_len);
    const double win = bessel_i0(opt.kaiser_beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
    const double v = cutoff * sinc * win;
    h[static_cast<size_t>(i)] = static_cast<float>(v);
    sum += v;
  }
  const float scale = static_cast<float>(static_cast<double>(up) / sum);
  for (float& v : h) v *= scale;

  // Polyphase table: phase p holds h[p], h[p+up], ...; stored reversed so the dot product walks x forwards.
  const int64_t ntaps = (len + up - 1) / up;
  std::vector<float> tab(static_cast<size_t>(up * ntaps), 0.f);
  for (int64_t i = 0; i < len; ++i) tab[static_cast<size_t>((i % up) * ntaps + (ntaps - 1 - i / up))] = h[static_cast<size_t>(i)];

  const uint64_t n_out = (static_cast<uint64_t>(n) * static_cast<uint64_t>(up) + static_cast<uint64_t>(down) - 1) / static_cast<uint64_t>(down);
  if (n_out > (uint64_t(1) << 40)) fail("resample: output too large");
  std::vector<float> y(static_cast<size_t>(n_out));
  const int64_t nn = static_cast<int64_t>(n);
  for (uint64_t m = 0; m < n_out; ++m) {
    // Output m sits at input position m*down/up; the filter centre is tap `half_len` of the upsampled grid.
    const int64_t s = half_len + static_cast<int64_t>(m) * down;
    const int64_t kmax = s / up;
    const int64_t phase = s % up;
    const int64_t kstart = kmax - (ntaps - 1);
    const int64_t lo = std::max<int64_t>(0, -kstart);
    const int64_t hi = std::min<int64_t>(ntaps - 1, nn - 1 - kstart);
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    if (hi >= lo) {
      const float* t = tab.data() + phase * ntaps;
      const float* xs = x + kstart;
      int64_t r = lo;
      for (; r + 3 <= hi; r += 4) {
        acc0 += t[r] * xs[r];
        acc1 += t[r + 1] * xs[r + 1];
        acc2 += t[r + 2] * xs[r + 2];
        acc3 += t[r + 3] * xs[r + 3];
      }
      for (; r <= hi; ++r) acc0 += t[r] * xs[r];
    }
    y[static_cast<size_t>(m)] = (acc0 + acc1) + (acc2 + acc3);
  }
  return y;
}

std::vector<float> resample(const float* x, size_t n, int sr_in, int sr_out, const ResampleOptions& opt) {
  if (sr_in < 1 || sr_out < 1) fail("resample: sample rates must be positive");
  return resample_poly(x, n, sr_out, sr_in, opt);
}
std::vector<float> resample(const std::vector<float>& x, int sr_in, int sr_out, const ResampleOptions& opt) {
  return resample(x.data(), x.size(), sr_in, sr_out, opt);
}

// ---------------------------------------------------------------------------------------------------------
// FFT
// ---------------------------------------------------------------------------------------------------------

namespace {

// Complex FFT (forward, e^{-i}) for any n that is a product of small primes; mixed radix, decimation in time.
class SmoothFft {
 public:
  explicit SmoothFft(size_t n) : n_(n), tw_(n) {
    for (size_t k = 0; k < n; ++k) {
      const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
      tw_[k] = cd(std::cos(a), std::sin(a));
    }
    size_t m = n;
    while (m > 1) {
      size_t p = 4;
      if (m % 4 != 0) {
        p = 2;
        while (m % p != 0) p += (p == 2 ? 1 : 2);
      }
      m /= p;
      f_.push_back(p);
      f_.push_back(m);
    }
  }
  size_t size() const { return n_; }
  void forward(const cd* in, cd* out) const { if (n_ == 1) out[0] = in[0]; else work(out, in, 1, f_.data()); }

  // Largest prime factor of n (1 for n = 1).
  static size_t largest_prime(size_t n) {
    size_t big = 1;
    for (size_t p = 2; p * p <= n; ++p)
      while (n % p == 0) { big = p; n /= p; }
    return n > 1 ? std::max(big, n) : big;
  }

 private:
  void work(cd* out, const cd* in, size_t fstride, const size_t* f) const {
    const size_t p = f[0], m = f[1];
    cd* const beg = out;
    cd* const end = out + p * m;
    if (m == 1) {
      for (; out != end; ++out, in += fstride) *out = *in;
    } else {
      for (; out != end; out += m, in += fstride) work(out, in, fstride * p, f + 2);
    }
    out = beg;
    switch (p) {
      case 2: bfly2(out, fstride, m); break;
      case 4: bfly4(out, fstride, m); break;
      default: bfly_generic(out, fstride, m, p); break;
    }
  }
  void bfly2(cd* o, size_t fs, size_t m) const {
    for (size_t u = 0; u < m; ++u) {
      const cd t = o[m + u] * tw_[u * fs];
      o[m + u] = o[u] - t;
      o[u] += t;
    }
  }
  void bfly4(cd* o, size_t fs, size_t m) const {
    for (size_t u = 0; u < m; ++u) {
      const cd s0 = o[m + u] * tw_[u * fs];
      const cd s1 = o[2 * m + u] * tw_[2 * u * fs];
      const cd s2 = o[3 * m + u] * tw_[3 * u * fs];
      const cd s5 = o[u] - s1;
      o[u] += s1;
      const cd s3 = s0 + s2;
      const cd s4 = s0 - s2;
      o[2 * m + u] = o[u] - s3;
      o[u] += s3;
      o[m + u] = cd(s5.real() + s4.imag(), s5.imag() - s4.real());
      o[3 * m + u] = cd(s5.real() - s4.imag(), s5.imag() + s4.real());
    }
  }
  void bfly_generic(cd* o, size_t fs, size_t m, size_t p) const {
    cd tmp[64];  // radix is capped below 64 by the caller
    for (size_t u = 0; u < m; ++u) {
      size_t k = u;
      for (size_t q = 0; q < p; ++q, k += m) tmp[q] = o[k];
      k = u;
      for (size_t q1 = 0; q1 < p; ++q1, k += m) {
        size_t tw = 0;
        cd acc = tmp[0];
        for (size_t q = 1; q < p; ++q) {
          tw += fs * k;
          if (tw >= n_) tw -= n_;
          acc += tmp[q] * tw_[tw];
        }
        o[k] = acc;
      }
    }
  }
  size_t n_;
  std::vector<cd> tw_;
  std::vector<size_t> f_;
};

constexpr size_t kMaxDirectPrime = 43;  // above this a generic O(p^2) butterfly loses to Bluestein

// Complex FFT of any length: SmoothFft when the length factors into small primes, otherwise Bluestein
// (chirp-z through a power-of-two convolution).
class ComplexFft {
 public:
  explicit ComplexFft(size_t n) : n_(n) {
    if (n < 1) fail("FFT length must be >= 1");
    if (n > (size_t(1) << 24)) fail("FFT length too large (limit 16777216)");
    if (SmoothFft::largest_prime(n) <= kMaxDirectPrime) {
      direct_ = std::make_unique<SmoothFft>(n);
      return;
    }
    size_t m = 1;
    while (m < 2 * n - 1) m <<= 1;
    pad_ = std::make_unique<SmoothFft>(m);
    chirp_.resize(n);
    for (size_t k = 0; k < n; ++k) {
      const size_t k2 = static_cast<size_t>((static_cast<uint64_t>(k) * k) % (2 * static_cast<uint64_t>(n)));  // exact (n <= 2^24), keeps the angle small
      const double a = -kPi * static_cast<double>(k2) / static_cast<double>(n);
      chirp_[k] = cd(std::cos(a), std::sin(a));
    }
    std::vector<cd> b(m, cd(0, 0));
    b[0] = std::conj(chirp_[0]);
    for (size_t k = 1; k < n; ++k) b[k] = b[m - k] = std::conj(chirp_[k]);
    fb_.resize(m);
    pad_->forward(b.data(), fb_.data());
    a_.resize(m);
    t_.resize(m);
  }
  size_t size() const { return n_; }
  // out-of-place; `in` and `out` must not overlap
  void forward(const cd* in, cd* out) {
    if (direct_) { direct_->forward(in, out); return; }
    const size_t m = pad_->size();
    for (size_t k = 0; k < n_; ++k) a_[k] = in[k] * chirp_[k];
    std::fill(a_.begin() + static_cast<std::ptrdiff_t>(n_), a_.end(), cd(0, 0));
    pad_->forward(a_.data(), t_.data());
    for (size_t k = 0; k < m; ++k) a_[k] = std::conj(t_[k] * fb_[k]);  // inverse FFT via conj(FFT(conj(.)))
    pad_->forward(a_.data(), t_.data());
    const double inv = 1.0 / static_cast<double>(m);
    for (size_t k = 0; k < n_; ++k) out[k] = std::conj(t_[k]) * inv * chirp_[k];
  }

 private:
  size_t n_;
  std::unique_ptr<SmoothFft> direct_, pad_;
  std::vector<cd> chirp_, fb_, a_, t_;
};

}  // namespace

struct RealFft::Impl {
  explicit Impl(size_t n) : n(n), half(n / 2), cplx(n % 2 == 0 ? n / 2 : n) {
    if (n % 2 == 0) {
      tw.resize(half + 1);
      for (size_t k = 0; k <= half; ++k) {
        const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
        tw[k] = cd(std::cos(a), std::sin(a));
      }
    }
    in.resize(cplx.size());
    out.resize(cplx.size());
  }
  size_t n, half;
  ComplexFft cplx;
  std::vector<cd> tw, in, out;
};

RealFft::RealFft(size_t n) : n_(n) {
  if (n < 1) fail("FFT length must be >= 1");
  impl_ = std::make_unique<Impl>(n);
}
RealFft::~RealFft() = default;
RealFft::RealFft(RealFft&&) noexcept = default;
RealFft& RealFft::operator=(RealFft&&) noexcept = default;

void RealFft::forward(const double* x, double* re, double* im) {
  Impl& s = *impl_;
  if (n_ % 2 == 1) {  // odd length: plain complex transform of the real signal
    for (size_t j = 0; j < n_; ++j) s.in[j] = cd(x[j], 0);
    s.cplx.forward(s.in.data(), s.out.data());
    for (size_t k = 0; k < bins(); ++k) { re[k] = s.out[k].real(); im[k] = s.out[k].imag(); }
    return;
  }
  // Even length: one complex FFT of half the size on z[k] = x[2k] + i x[2k+1], then split into the two spectra.
  const size_t h = s.half;
  for (size_t k = 0; k < h; ++k) s.in[k] = cd(x[2 * k], x[2 * k + 1]);
  s.cplx.forward(s.in.data(), s.out.data());
  for (size_t k = 0; k <= h; ++k) {
    const cd zk = s.out[k % h];
    const cd zn = std::conj(s.out[(h - k) % h]);
    const cd fe = (zk + zn) * 0.5;
    const cd fo = (zk - zn) * cd(0, -0.5);
    const cd v = fe + s.tw[k] * fo;
    re[k] = v.real();
    im[k] = v.imag();
  }
}

void RealFft::forward(const float* x, float* re, float* im) {
  std::vector<double> xd(x, x + n_), r(bins()), i(bins());
  forward(xd.data(), r.data(), i.data());
  for (size_t k = 0; k < bins(); ++k) { re[k] = static_cast<float>(r[k]); im[k] = static_cast<float>(i[k]); }
}

std::vector<float> rfft(const float* x, size_t n) {
  RealFft f(n);
  std::vector<float> re(f.bins()), im(f.bins()), out(2 * f.bins());
  f.forward(x, re.data(), im.data());
  for (size_t k = 0; k < f.bins(); ++k) { out[2 * k] = re[k]; out[2 * k + 1] = im[k]; }
  return out;
}

// ---------------------------------------------------------------------------------------------------------
// Mel spectrograms
// ---------------------------------------------------------------------------------------------------------

double hz_to_mel(double f, MelScale s) {
  if (s == MelScale::Htk) return 2595.0 * std::log10(1.0 + f / 700.0);
  const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27.0;
  return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : f / f_sp;
}

double mel_to_hz(double m, MelScale s) {
  if (s == MelScale::Htk) return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
  const double f_sp = 200.0 / 3.0, min_log_hz = 1000.0, min_log_mel = min_log_hz / f_sp, logstep = std::log(6.4) / 27.0;
  return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : f_sp * m;
}

namespace {

struct FilterRow { int first = 0; std::vector<double> w; };

// librosa.filters.mel in double precision, kept sparse (every triangle touches a few bins).
std::vector<FilterRow> build_filters(int sr, int n_fft, int n_mels, double fmin, double fmax, MelScale scale, MelNorm norm) {
  const int bins = n_fft / 2 + 1;
  std::vector<double> mel_f(static_cast<size_t>(n_mels) + 2);
  const double lo = hz_to_mel(fmin, scale), hi = hz_to_mel(fmax, scale);
  const double step = (hi - lo) / (n_mels + 1);
  for (int i = 0; i < n_mels + 2; ++i) mel_f[static_cast<size_t>(i)] = mel_to_hz(i == n_mels + 1 ? hi : lo + i * step, scale);
  std::vector<double> freq(static_cast<size_t>(bins));  // np.fft.rfftfreq(n_fft, 1/sr): the true bin centres, also for odd n_fft
  const double bin_hz = 1.0 / (n_fft * (1.0 / sr));
  for (int j = 0; j < bins; ++j) freq[static_cast<size_t>(j)] = j * bin_hz;
  std::vector<FilterRow> rows(static_cast<size_t>(n_mels));
  for (int i = 0; i < n_mels; ++i) {
    const double f0 = mel_f[static_cast<size_t>(i)], f1 = mel_f[static_cast<size_t>(i) + 1], f2 = mel_f[static_cast<size_t>(i) + 2];
    const double enorm = norm == MelNorm::Slaney ? 2.0 / (f2 - f0) : 1.0;
    FilterRow& r = rows[static_cast<size_t>(i)];
    int first = -1, last = -1;
    std::vector<double> w(static_cast<size_t>(bins), 0.0);
    for (int j = 0; j < bins; ++j) {
      const double lower = (freq[static_cast<size_t>(j)] - f0) / (f1 - f0);
      const double upper = (f2 - freq[static_cast<size_t>(j)]) / (f2 - f1);
      const double v = std::max(0.0, std::min(lower, upper)) * enorm;
      w[static_cast<size_t>(j)] = v;
      if (v > 0) { if (first < 0) first = j; last = j; }
    }
    if (first >= 0) {
      r.first = first;
      r.w.assign(w.begin() + first, w.begin() + last + 1);
    }
  }
  return rows;
}

std::vector<float> dense(const std::vector<FilterRow>& rows, int bins) {
  std::vector<float> out(rows.size() * static_cast<size_t>(bins), 0.f);
  for (size_t i = 0; i < rows.size(); ++i)
    for (size_t k = 0; k < rows[i].w.size(); ++k) out[i * static_cast<size_t>(bins) + static_cast<size_t>(rows[i].first) + k] = static_cast<float>(rows[i].w[k]);
  return out;
}

}  // namespace

std::vector<float> mel_filter_bank(int sr, int n_fft, int n_mels, double f_min, double f_max, MelScale scale, MelNorm norm) {
  if (sr < 1 || n_fft < 2 || n_mels < 1) fail("mel_filter_bank: bad sizes");
  if (f_max <= 0) f_max = sr / 2.0;
  if (!(f_min >= 0 && f_min < f_max)) fail("mel_filter_bank: need 0 <= f_min < f_max");
  return dense(build_filters(sr, n_fft, n_mels, f_min, f_max, scale, norm), n_fft / 2 + 1);
}

MelConfig MelConfig::whisper80() {
  MelConfig c;
  c.sample_rate = 16000; c.n_fft = 400; c.win_length = 400; c.hop_length = 160; c.n_mels = 80;
  c.f_min = 0; c.f_max = 8000; c.pad_mode = PadMode::Reflect; c.log_style = LogStyle::Whisper; c.drop_last_frame = true;
  return c;
}
MelConfig MelConfig::whisper128() { MelConfig c = whisper80(); c.n_mels = 128; return c; }
MelConfig MelConfig::kws40() {
  MelConfig c;
  c.sample_rate = 16000; c.n_fft = 640; c.win_length = 640; c.hop_length = 320; c.n_mels = 40;
  c.f_min = 0; c.f_max = 8000; c.pad_mode = PadMode::Constant; c.log_style = LogStyle::PowerToDb; c.top_db = 80; c.n_mfcc = 40;
  return c;
}
MelConfig MelConfig::panns64() {
  MelConfig c;
  c.sample_rate = 32000; c.n_fft = 1024; c.win_length = 1024; c.hop_length = 320; c.n_mels = 64;
  c.f_min = 50; c.f_max = 14000; c.pad_mode = PadMode::Reflect; c.log_style = LogStyle::PowerToDb; c.top_db = 0;
  return c;
}

namespace {

std::vector<double> make_window(WindowType t, int win, int n_fft) {
  std::vector<double> w(static_cast<size_t>(win), 1.0);
  for (int i = 0; i < win; ++i) {
    const double d = t == WindowType::HannSymmetric ? std::max(1, win - 1) : win;
    switch (t) {
      case WindowType::HannPeriodic:
      case WindowType::HannSymmetric: w[static_cast<size_t>(i)] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / d); break;
      case WindowType::HammingPeriodic: w[static_cast<size_t>(i)] = 0.54 - 0.46 * std::cos(2.0 * kPi * i / win); break;
      case WindowType::Rect: break;
    }
  }
  if (win == 1) w[0] = 1.0;
  std::vector<double> full(static_cast<size_t>(n_fft), 0.0);  // librosa pad_center
  const int left = (n_fft - win) / 2;
  std::copy(w.begin(), w.end(), full.begin() + left);
  return full;
}

// numpy.pad(mode='reflect') index, including the repeated reflection numpy applies to pads longer than the signal.
int64_t reflect_index(int64_t i, int64_t n) {
  if (n == 1) return 0;
  const int64_t period = 2 * (n - 1);
  i %= period;
  if (i < 0) i += period;
  return i < n ? i : period - i;
}

}  // namespace

MelSpectrogram::MelSpectrogram(const MelConfig& c) : cfg_(c) {
  if (cfg_.f_max <= 0) cfg_.f_max = cfg_.sample_rate / 2.0;
  if (cfg_.sample_rate < 1 || cfg_.sample_rate > 10000000) fail("MelConfig: bad sample_rate");
  if (cfg_.n_fft < 2 || cfg_.n_fft > (1 << 22)) fail("MelConfig: n_fft must be in 2..4194304");
  if (cfg_.win_length < 1 || cfg_.win_length > cfg_.n_fft) fail("MelConfig: win_length must be in 1..n_fft");
  if (cfg_.hop_length < 1) fail("MelConfig: hop_length must be >= 1");
  if (cfg_.n_mels < 1 || cfg_.n_mels > 4096) fail("MelConfig: n_mels must be in 1..4096");
  if (cfg_.power != 1 && cfg_.power != 2) fail("MelConfig: power must be 1 or 2");
  if (!(cfg_.f_min >= 0 && cfg_.f_min < cfg_.f_max && cfg_.f_max <= cfg_.sample_rate / 2.0 + 1e-9)) fail("MelConfig: need 0 <= f_min < f_max <= sample_rate / 2");
  if (cfg_.n_mfcc < 0 || cfg_.n_mfcc > cfg_.n_mels) fail("MelConfig: n_mfcc must be in 0..n_mels");
  if (cfg_.n_mfcc > 0 && cfg_.log_style == LogStyle::None) fail("MelConfig: MFCC needs a logarithmic log_style");
  if ((cfg_.log_style == LogStyle::Whisper || cfg_.log_style == LogStyle::Log) && !(cfg_.log_floor > 0)) fail("MelConfig: log_floor must be > 0");
  if (cfg_.log_style == LogStyle::PowerToDb && !(cfg_.amin > 0 && cfg_.ref_value > 0)) fail("MelConfig: amin and ref_value must be > 0");
  window_ = make_window(cfg_.window, cfg_.win_length, cfg_.n_fft);
  for (FilterRow& r : build_filters(cfg_.sample_rate, cfg_.n_fft, cfg_.n_mels, cfg_.f_min, cfg_.f_max, cfg_.mel_scale, cfg_.mel_norm))
    rows_.push_back({r.first, std::move(r.w)});
  if (cfg_.n_mfcc > 0) {  // scipy.fft.dct(type=2, norm='ortho')
    const int N = cfg_.n_mels;
    dct_.resize(static_cast<size_t>(cfg_.n_mfcc) * N);
    for (int k = 0; k < cfg_.n_mfcc; ++k) {
      const double s = k == 0 ? std::sqrt(1.0 / N) : std::sqrt(2.0 / N);
      double lif = 1.0;
      if (cfg_.lifter > 0) lif = 1.0 + cfg_.lifter / 2.0 * std::sin(kPi * (k + 1) / cfg_.lifter);
      for (int n = 0; n < N; ++n) dct_[static_cast<size_t>(k) * N + n] = s * lif * std::cos(kPi * k * (2 * n + 1) / (2.0 * N));
    }
  }
}

std::vector<float> MelSpectrogram::filter_bank() const {
  std::vector<FilterRow> fr(rows_.size());
  for (size_t i = 0; i < rows_.size(); ++i) { fr[i].first = rows_[i].first; fr[i].w = rows_[i].w; }
  return dense(fr, cfg_.n_fft / 2 + 1);
}

int MelSpectrogram::frame_count(size_t n) const {
  if (n == 0) return 0;
  const int64_t pad = cfg_.pad_mode == PadMode::None ? 0 : cfg_.n_fft / 2;
  const int64_t total = static_cast<int64_t>(n) + 2 * pad;
  int64_t frames = total >= cfg_.n_fft ? (total - cfg_.n_fft) / cfg_.hop_length + 1 : 0;
  if (cfg_.drop_last_frame && frames > 0) --frames;
  if (frames > std::numeric_limits<int>::max()) fail("signal too long");
  return static_cast<int>(frames);
}

AudioFeatures MelSpectrogram::compute(const float* x, size_t n) const {
  AudioFeatures out;
  const int frames = frame_count(n);
  out.rows = rows();
  out.frames = frames;
  if (frames == 0) return out;
  const size_t F = static_cast<size_t>(frames), M = static_cast<size_t>(cfg_.n_mels);
  if (F * M > (size_t(1) << 34)) fail("signal too long for this configuration");

  // Padded copy so every frame is a plain slice.
  const int64_t pad = cfg_.pad_mode == PadMode::None ? 0 : cfg_.n_fft / 2;
  std::vector<float> xp(static_cast<size_t>(static_cast<int64_t>(n) + 2 * pad), 0.f);
  std::copy(x, x + n, xp.begin() + pad);
  if (cfg_.pad_mode == PadMode::Reflect)
    for (int64_t i = 0; i < pad; ++i) {
      xp[static_cast<size_t>(pad - 1 - i)] = x[reflect_index(-(i + 1), static_cast<int64_t>(n))];
      xp[static_cast<size_t>(pad + static_cast<int64_t>(n) + i)] = x[reflect_index(static_cast<int64_t>(n) + i, static_cast<int64_t>(n))];
    }

  RealFft fft(static_cast<size_t>(cfg_.n_fft));
  const size_t bins = fft.bins();
  std::vector<double> frame(static_cast<size_t>(cfg_.n_fft)), re(bins), im(bins), p(bins);
  std::vector<double> mel(F * M);  // [frames, n_mels] while computing, double so the log sees exact powers
  for (size_t t = 0; t < F; ++t) {
    const float* src = xp.data() + t * static_cast<size_t>(cfg_.hop_length);
    for (size_t i = 0; i < frame.size(); ++i) frame[i] = static_cast<double>(src[i]) * window_[i];
    fft.forward(frame.data(), re.data(), im.data());
    if (cfg_.power == 2) for (size_t k = 0; k < bins; ++k) p[k] = re[k] * re[k] + im[k] * im[k];
    else for (size_t k = 0; k < bins; ++k) p[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
    for (size_t m = 0; m < M; ++m) {
      const Row& r = rows_[m];
      double acc = 0;
      for (size_t k = 0; k < r.w.size(); ++k) acc += r.w[k] * p[static_cast<size_t>(r.first) + k];
      mel[t * M + m] = acc;
    }
  }

  // Log / scaling on the whole matrix (the Whisper and top_db rules need its global maximum).
  switch (cfg_.log_style) {
    case LogStyle::None: break;
    case LogStyle::Whisper: {
      double mx = -std::numeric_limits<double>::infinity();
      for (double& v : mel) { v = std::log10(std::max(v, cfg_.log_floor)); mx = std::max(mx, v); }
      for (double& v : mel) v = (std::max(v, mx - 8.0) + 4.0) / 4.0;
      break;
    }
    case LogStyle::Log:
      for (double& v : mel) v = std::log(std::max(v, cfg_.log_floor));
      break;
    case LogStyle::PowerToDb: {
      const double k = cfg_.power == 2 ? 10.0 : 20.0;
      const double ref = k * std::log10(std::max(cfg_.amin, cfg_.ref_value));
      double mx = -std::numeric_limits<double>::infinity();
      for (double& v : mel) { v = k * std::log10(std::max(cfg_.amin, v)) - ref; mx = std::max(mx, v); }
      if (cfg_.top_db > 0) for (double& v : mel) v = std::max(v, mx - cfg_.top_db);
      break;
    }
  }

  const size_t R = static_cast<size_t>(out.rows);
  out.data.resize(R * F);
  if (cfg_.n_mfcc > 0) {
    for (size_t t = 0; t < F; ++t)
      for (size_t k = 0; k < R; ++k) {
        double acc = 0;
        for (size_t m = 0; m < M; ++m) acc += dct_[k * M + m] * mel[t * M + m];
        out.data[k * F + t] = static_cast<float>(acc);
      }
  } else {
    for (size_t t = 0; t < F; ++t)
      for (size_t m = 0; m < M; ++m) out.data[m * F + t] = static_cast<float>(mel[t * M + m]);
  }
  return out;
}

std::vector<float> pad_or_trim(const std::vector<float>& samples, size_t length) {
  std::vector<float> out(length, 0.f);
  std::copy(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(std::min(length, samples.size())), out.begin());
  return out;
}

void normalize_zero_mean_unit_var(float* x, size_t n) {
  if (n == 0) return;
  double mean = 0;
  for (size_t i = 0; i < n; ++i) mean += x[i];
  mean /= static_cast<double>(n);
  double var = 0;
  for (size_t i = 0; i < n; ++i) { const double d = x[i] - mean; var += d * d; }
  var /= static_cast<double>(n);
  const double inv = 1.0 / std::sqrt(var + 1e-7);
  for (size_t i = 0; i < n; ++i) x[i] = static_cast<float>((x[i] - mean) * inv);
}

// ---------------------------------------------------------------------------------------------------------
// Delta features
// ---------------------------------------------------------------------------------------------------------

namespace {

// Weights w_j (j = 0..width-1) such that sum_j w_j * y_j is the `deriv`-th derivative, at window position `at`
// (0..width-1), of the least-squares polynomial of degree `poly` fitted to y_0..y_{width-1}.
std::vector<double> savgol_weights(int width, int poly, int deriv, int at) {
  const int P = poly + 1;
  const double mid = (width - 1) / 2.0;
  // Normal equations (V^T V) a = V^T y with a centred, scaled abscissa for conditioning.
  std::vector<double> ata(static_cast<size_t>(P) * P, 0.0), aty(static_cast<size_t>(P) * width, 0.0);
  std::vector<double> u(static_cast<size_t>(width));
  for (int j = 0; j < width; ++j) u[static_cast<size_t>(j)] = (j - mid) / mid;
  for (int a = 0; a < P; ++a)
    for (int b = 0; b < P; ++b) {
      double s = 0;
      for (int j = 0; j < width; ++j) s += std::pow(u[static_cast<size_t>(j)], a + b);
      ata[static_cast<size_t>(a) * P + b] = s;
    }
  for (int a = 0; a < P; ++a)
    for (int j = 0; j < width; ++j) aty[static_cast<size_t>(a) * width + j] = std::pow(u[static_cast<size_t>(j)], a);
  // Gauss-Jordan on [ata | aty]
  for (int c = 0; c < P; ++c) {
    int piv = c;
    for (int r = c + 1; r < P; ++r) if (std::fabs(ata[static_cast<size_t>(r) * P + c]) > std::fabs(ata[static_cast<size_t>(piv) * P + c])) piv = r;
    if (std::fabs(ata[static_cast<size_t>(piv) * P + c]) < 1e-300) fail("delta: degenerate Savitzky-Golay window");
    if (piv != c) {
      for (int k = 0; k < P; ++k) std::swap(ata[static_cast<size_t>(c) * P + k], ata[static_cast<size_t>(piv) * P + k]);
      for (int k = 0; k < width; ++k) std::swap(aty[static_cast<size_t>(c) * width + k], aty[static_cast<size_t>(piv) * width + k]);
    }
    const double d = ata[static_cast<size_t>(c) * P + c];
    for (int k = 0; k < P; ++k) ata[static_cast<size_t>(c) * P + k] /= d;
    for (int k = 0; k < width; ++k) aty[static_cast<size_t>(c) * width + k] /= d;
    for (int r = 0; r < P; ++r) {
      if (r == c) continue;
      const double f = ata[static_cast<size_t>(r) * P + c];
      if (f == 0) continue;
      for (int k = 0; k < P; ++k) ata[static_cast<size_t>(r) * P + k] -= f * ata[static_cast<size_t>(c) * P + k];
      for (int k = 0; k < width; ++k) aty[static_cast<size_t>(r) * width + k] -= f * aty[static_cast<size_t>(c) * width + k];
    }
  }
  // derivative of sum_k a_k u^k w.r.t. position (u = (j - mid)/mid  =>  d/dj = (1/mid) d/du)
  std::vector<double> w(static_cast<size_t>(width), 0.0);
  const double ue = (at - mid) / mid;
  for (int k = deriv; k < P; ++k) {
    double ff = 1;
    for (int i = 0; i < deriv; ++i) ff *= (k - i);
    const double coef = ff * std::pow(ue, k - deriv) / std::pow(mid, deriv);
    for (int j = 0; j < width; ++j) w[static_cast<size_t>(j)] += coef * aty[static_cast<size_t>(k) * width + j];
  }
  return w;
}

}  // namespace

AudioFeatures delta_features(const AudioFeatures& f, int order, DeltaMode mode, int width) {
  if (order < 1 || order > 4) fail("delta: order must be in 1..4");
  AudioFeatures out;
  out.rows = f.rows;
  out.frames = f.frames;
  out.data.assign(f.data.size(), 0.f);
  const int T = f.frames;
  if (T == 0 || f.rows == 0) return out;
  if (mode == DeltaMode::Regression) {
    const int N = width > 0 ? width : 2;
    if (N > 64) fail("delta: regression window too large");
    double denom = 0;
    for (int k = 1; k <= N; ++k) denom += 2.0 * k * k;
    std::vector<float> cur = f.data, nxt(f.data.size());
    for (int pass = 0; pass < order; ++pass) {
      for (int r = 0; r < f.rows; ++r) {
        const float* in = cur.data() + static_cast<size_t>(r) * T;
        float* o = nxt.data() + static_cast<size_t>(r) * T;
        for (int t = 0; t < T; ++t) {
          double acc = 0;
          for (int k = 1; k <= N; ++k) acc += k * (static_cast<double>(in[std::min(T - 1, t + k)]) - in[std::max(0, t - k)]);
          o[t] = static_cast<float>(acc / denom);
        }
      }
      cur.swap(nxt);
    }
    out.data = std::move(cur);
    return out;
  }
  const int W = width > 0 ? width : 9;
  if (W < 3 || W % 2 == 0) fail("delta: width must be an odd integer >= 3");
  if (W > T) fail("delta: width " + std::to_string(W) + " exceeds the number of frames " + std::to_string(T));
  if (order >= W) fail("delta: order must be smaller than the width");
  const int half = W / 2;
  std::vector<std::vector<double>> wt(static_cast<size_t>(W));  // weights for window position `at`
  for (int at = 0; at < W; ++at) if (at < half || at > half) wt[static_cast<size_t>(at)] = savgol_weights(W, order, order, at);
  const std::vector<double> centre = savgol_weights(W, order, order, half);
  for (int r = 0; r < f.rows; ++r) {
    const float* in = f.data.data() + static_cast<size_t>(r) * T;
    float* o = out.data.data() + static_cast<size_t>(r) * T;
    for (int t = half; t < T - half; ++t) {
      double acc = 0;
      for (int j = 0; j < W; ++j) acc += centre[static_cast<size_t>(j)] * in[t - half + j];
      o[t] = static_cast<float>(acc);
    }
    for (int t = 0; t < half; ++t) {  // polynomial fit of the first / last window evaluated at the edge positions
      double a0 = 0, a1 = 0;
      for (int j = 0; j < W; ++j) {
        a0 += wt[static_cast<size_t>(t)][static_cast<size_t>(j)] * in[j];
        a1 += wt[static_cast<size_t>(W - 1 - t)][static_cast<size_t>(j)] * in[T - W + j];
      }
      o[t] = static_cast<float>(a0);
      o[T - 1 - t] = static_cast<float>(a1);
    }
  }
  return out;
}

AudioFeatures stack_deltas(const AudioFeatures& f, DeltaMode mode, int width) {
  const AudioFeatures d1 = delta_features(f, 1, mode, width), d2 = delta_features(f, 2, mode, width);
  AudioFeatures out;
  out.rows = 3 * f.rows;
  out.frames = f.frames;
  out.data.reserve(f.data.size() * 3);
  out.data.insert(out.data.end(), f.data.begin(), f.data.end());
  out.data.insert(out.data.end(), d1.data.begin(), d1.data.end());
  out.data.insert(out.data.end(), d2.data.begin(), d2.data.end());
  return out;
}

}  // namespace aic::io
