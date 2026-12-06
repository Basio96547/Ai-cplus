#pragma once
// Synthetic text-line images for the OCR demo and the tests: a tiny built-in 5x7 bitmap font (digits, upper and lower case
// Latin letters, space) rendered with random glyph width, spacing, vertical / horizontal offset, ink contrast and noise.
// No file, no Python, no third-party code; the output is a pure function of (text, SynthStyle, seed).
//
// What "5x7" means here: every glyph is 5 columns wide and at most 7 rows tall inside a 9-row cell (digits, capitals and
// ascenders fill rows 0..6, x-height letters rows 2..6, descenders rows 2..8), so a text line is 9 font pixels high. A font
// pixel is drawn k x k image pixels big (k = floor((height - 2) / 9), at least 1) with an independent per-glyph width
// jitter of +-1 column, so the same letter is not pixel-identical twice; this is what makes a recogniser learn the shapes
// instead of memorising one bitmap.
//
// Rendering is deterministic: SynthRng is a splitmix64 generator (identical on every platform and compiler).
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "io/image.h"

namespace aic::io {

// splitmix64: tiny, fast, platform independent (the engine's shared RNG is deliberately not used: the synthetic data of
// a run must not depend on how many other random numbers the process drew).
class SynthRng {
 public:
  explicit SynthRng(uint64_t seed = 1) : s_(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }          // [0,1)
  int range(int lo, int hi) { return hi <= lo ? lo : lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1)); }  // [lo,hi]
  double gauss() {                                                                                       // Box-Muller
    double u = uniform(), v = uniform();
    if (u < 1e-12) u = 1e-12;
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
 private:
  uint64_t s_;
};

struct SynthStyle {
  int height = 32;          // output rows (>= 11)
  int width = 0;            // 0: the natural width of the text plus margins; otherwise the line is padded / cropped to exactly this
  double jitter = 1.0;      // 0..1: how much glyph width, spacing and offsets vary (0 = identical rendering every time)
  double noise = 0.08;      // amplitude of uniform pixel noise (0..1 of full scale)
  double contrast = 0.25;   // random loss of ink contrast: ink level in [1 - contrast, 1], paper level in [0, contrast / 2]
  bool invert = false;      // light text on a dark background
  int max_margin = 4;       // random left margin in pixels (right margin only when `width` pads)
};

// The characters the font can draw: space, 0-9, A-Z, a-z (63 characters, in this order).
const std::string& synth_alphabet();
bool synth_has_glyph(char c);

// Renders one text line to an 8-bit gray image (1 channel, `style.height` rows). Throws std::invalid_argument for a character
// the font does not have or a style out of range. `width` > 0 pads with paper and clips an overlong line at the right edge;
// *content_w (optional) receives the number of columns that carry text (margin + glyphs), at most the image width.
Image render_text_line(const std::string& text, const SynthStyle& style, SynthRng& rng, int* content_w = nullptr);

// A random string of `len` characters from `alphabet` (no leading / trailing space, no double space when the alphabet has one).
std::string random_text(SynthRng& rng, const std::string& alphabet, int len);

}  // namespace aic::io
