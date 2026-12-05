#include "io/synth_text.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace aic::io {

namespace {

// A glyph is 5 columns x (len/5) rows of '.' / '#', placed `dy` rows below the top of the 9-row cell.
struct Glyph { char c; int dy; const char* bits; };

#define R(a, b, c, d, e, f, g) a b c d e f g  // seven 5-character rows
#define X(a, b, c, d, e) a b c d e            // five rows (x-height letters)

const Glyph kFont[] = {
    // digits
    {'0', 0, R(".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###.")},
    {'1', 0, R("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###.")},
    {'2', 0, R(".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####")},
    {'3', 0, R(".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###.")},
    {'4', 0, R("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#.")},
    {'5', 0, R("#####", "#....", "####.", "....#", "....#", "#...#", ".###.")},
    {'6', 0, R("..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###.")},
    {'7', 0, R("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#...")},
    {'8', 0, R(".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###.")},
    {'9', 0, R(".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##..")},
    // capitals
    {'A', 0, R(".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#")},
    {'B', 0, R("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####.")},
    {'C', 0, R(".###.", "#...#", "#....", "#....", "#....", "#...#", ".###.")},
    {'D', 0, R("###..", "#..#.", "#...#", "#...#", "#...#", "#..#.", "###..")},
    {'E', 0, R("#####", "#....", "#....", "####.", "#....", "#....", "#####")},
    {'F', 0, R("#####", "#....", "#....", "####.", "#....", "#....", "#....")},
    {'G', 0, R(".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".####")},
    {'H', 0, R("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#")},
    {'I', 0, R(".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###.")},
    {'J', 0, R("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##..")},
    {'K', 0, R("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#")},
    {'L', 0, R("#....", "#....", "#....", "#....", "#....", "#....", "#####")},
    {'M', 0, R("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#")},
    {'N', 0, R("#...#", "#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#")},
    {'O', 0, R(".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###.")},
    {'P', 0, R("####.", "#...#", "#...#", "####.", "#....", "#....", "#....")},
    {'Q', 0, R(".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#")},
    {'R', 0, R("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#")},
    {'S', 0, R(".####", "#....", "#....", ".###.", "....#", "....#", "####.")},
    {'T', 0, R("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#..")},
    {'U', 0, R("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###.")},
    {'V', 0, R("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#..")},
    {'W', 0, R("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#")},
    {'X', 0, R("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#")},
    {'Y', 0, R("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#..")},
    {'Z', 0, R("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####")},
    // lower case: ascenders and the dotted i fill the whole cell height, x-height letters sit on rows 2..6,
    // descenders (g j p q y) reach row 8
    {'a', 2, X(".###.", "....#", ".####", "#...#", ".####")},
    {'b', 0, R("#....", "#....", "####.", "#...#", "#...#", "#...#", "####.")},
    {'c', 2, X(".###.", "#...#", "#....", "#...#", ".###.")},
    {'d', 0, R("....#", "....#", ".####", "#...#", "#...#", "#...#", ".####")},
    {'e', 2, X(".###.", "#...#", "#####", "#....", ".###.")},
    {'f', 0, R("..##.", ".#..#", ".#...", "###..", ".#...", ".#...", ".#...")},
    {'g', 2, R(".####", "#...#", "#...#", "#...#", ".####", "....#", ".###.")},
    {'h', 0, R("#....", "#....", "#.##.", "##..#", "#...#", "#...#", "#...#")},
    {'i', 0, R("..#..", ".....", ".##..", "..#..", "..#..", "..#..", ".###.")},
    {'j', 2, R("...#.", ".....", "...#.", "...#.", "...#.", "#..#.", ".##..")},
    {'k', 0, R("#....", "#....", "#..#.", "#.#..", "##...", "#.#..", "#..#.")},
    {'l', 0, R(".##..", "..#..", "..#..", "..#..", "..#..", "..#..", ".###.")},
    {'m', 2, X("##.#.", "#.#.#", "#.#.#", "#...#", "#...#")},
    {'n', 2, X("#.##.", "##..#", "#...#", "#...#", "#...#")},
    {'o', 2, X(".###.", "#...#", "#...#", "#...#", ".###.")},
    {'p', 2, R("####.", "#...#", "#...#", "#...#", "####.", "#....", "#....")},
    {'q', 2, R(".####", "#...#", "#...#", "#...#", ".####", "....#", "....#")},
    {'r', 2, X("#.##.", "##..#", "#....", "#....", "#....")},
    {'s', 2, X(".####", "#....", ".###.", "....#", "####.")},
    {'t', 0, R(".#...", ".#...", "###..", ".#...", ".#...", ".#..#", "..##.")},
    {'u', 2, X("#...#", "#...#", "#...#", "#..##", ".##.#")},
    {'v', 2, X("#...#", "#...#", "#...#", ".#.#.", "..#..")},
    {'w', 2, X("#...#", "#...#", "#.#.#", "#.#.#", ".#.#.")},
    {'x', 2, X("#...#", ".#.#.", "..#..", ".#.#.", "#...#")},
    {'y', 2, R("#...#", "#...#", "#...#", ".####", "....#", "#...#", ".###.")},
    {'z', 2, X("#####", "...#.", "..#..", ".#...", "#####")},
};
#undef R
#undef X

constexpr int kCellRows = 9, kGlyphCols = 5;

const Glyph* find_glyph(char c) {
  for (const Glyph& g : kFont) if (g.c == c) return &g;
  return nullptr;
}

}  // namespace

const std::string& synth_alphabet() {
  static const std::string a = [] {
    std::string s = " 0123456789";
    for (char c = 'A'; c <= 'Z'; ++c) s += c;
    for (char c = 'a'; c <= 'z'; ++c) s += c;
    return s;
  }();
  return a;
}

bool synth_has_glyph(char c) { return c == ' ' || find_glyph(c) != nullptr; }

Image render_text_line(const std::string& text, const SynthStyle& st, SynthRng& rng, int* content_w) {
  if (st.height < 11 || st.height > 512) throw std::invalid_argument("synth: height must be in [11, 512]");
  if (st.width < 0 || st.width > 8192) throw std::invalid_argument("synth: width must be in [0, 8192]");
  if (!(st.jitter >= 0.0 && st.jitter <= 1.0) || !(st.noise >= 0.0 && st.noise <= 1.0) || !(st.contrast >= 0.0 && st.contrast <= 1.0))
    throw std::invalid_argument("synth: jitter, noise and contrast must be in [0, 1]");
  if (text.size() > 4096) throw std::invalid_argument("synth: text too long");
  if (st.max_margin < 0 || st.max_margin > 256) throw std::invalid_argument("synth: max_margin must be in [0, 256]");
  for (char c : text) if (!synth_has_glyph(c)) throw std::invalid_argument(std::string("synth: no glyph for character '") + c + "'");

  const int k = std::max(1, (st.height - 2) / kCellRows);
  const bool jit = st.jitter > 0.0;
  auto chance = [&](double p) { return jit && rng.uniform() < p * st.jitter; };

  // Layout pass: x position and column width of every glyph.
  struct Placed { const Glyph* g; int x, kx, wob; };
  std::vector<Placed> placed;
  int x = jit ? rng.range(1, std::max(1, static_cast<int>(1 + st.jitter * (st.max_margin - 1)))) : std::min(2, st.max_margin);
  if (st.max_margin == 0) x = 0;
  for (char c : text) {
    if (c == ' ') { x += 3 * k + (chance(0.7) ? rng.range(0, k) : 0); continue; }
    int kx = k;
    if (chance(0.8)) kx = std::max(1, k + (k == 1 ? rng.range(0, 1) : rng.range(-1, 1)));
    const int wob = (k >= 2 && chance(0.5)) ? rng.range(-1, 1) : 0;  // baseline wobble
    placed.push_back({find_glyph(c), x, kx, wob});
    x += kGlyphCols * kx + std::max(1, k + (chance(0.9) ? rng.range(-(k / 2), k) : 0));
  }
  const int natural = x + 2;
  const int W = st.width > 0 ? st.width : std::max(natural, 1);
  if (content_w) *content_w = std::min(natural, W);

  // Ink mask (1 = stroke), vertical offset of the whole line.
  const int spare = std::max(0, st.height - kCellRows * k);
  const int oy = jit ? std::clamp(spare / 2 + static_cast<int>(std::lround((rng.uniform() * 2 - 1) * st.jitter * spare / 2.0)), 0, spare) : spare / 2;
  std::vector<uint8_t> ink(static_cast<size_t>(W) * static_cast<size_t>(st.height), 0);
  for (const Placed& p : placed) {
    const int rows = static_cast<int>(std::strlen(p.g->bits)) / kGlyphCols;
    for (int r = 0; r < rows; ++r)
      for (int cidx = 0; cidx < kGlyphCols; ++cidx) {
        if (p.g->bits[r * kGlyphCols + cidx] != '#') continue;
        const int y0 = oy + (p.g->dy + r) * k + p.wob, x0 = p.x + cidx * p.kx;
        for (int yy = 0; yy < k; ++yy)
          for (int xx = 0; xx < p.kx; ++xx) {
            const int py = y0 + yy, px = x0 + xx;
            if (py >= 0 && py < st.height && px >= 0 && px < W) ink[static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px)] = 1;
          }
      }
  }

  // Photometrics: ink / paper level, noise.
  const double paper = jit || st.contrast > 0 ? rng.uniform() * st.contrast * 0.5 : 0.0;
  const double inkv = 1.0 - (st.contrast > 0 ? rng.uniform() * st.contrast : 0.0);
  Image img;
  img.width = W; img.height = st.height; img.channels = 1;
  img.pixels.resize(ink.size());
  for (size_t i = 0; i < ink.size(); ++i) {
    double v = ink[i] ? inkv : paper;
    if (st.noise > 0) v += (rng.uniform() * 2.0 - 1.0) * st.noise;
    v = std::clamp(v, 0.0, 1.0);
    if (st.invert) v = 1.0 - v;
    img.pixels[i] = static_cast<uint8_t>(std::lround(v * 255.0));
  }
  return img;
}

std::string random_text(SynthRng& rng, const std::string& alphabet, int len) {
  if (alphabet.empty() || len < 0) throw std::invalid_argument("synth: empty alphabet or negative length");
  std::string s;
  for (int i = 0; i < len; ++i) {
    for (int tries = 0; tries < 64; ++tries) {
      const char c = alphabet[static_cast<size_t>(rng.range(0, static_cast<int>(alphabet.size()) - 1))];
      if (c == ' ' && (i == 0 || i == len - 1 || s.back() == ' ')) continue;  // a space inside the line only
      s += c;
      break;
    }
    if (static_cast<int>(s.size()) <= i) s += alphabet.find_first_not_of(' ') == std::string::npos ? ' ' : alphabet[alphabet.find_first_not_of(' ')];
  }
  return s;
}

}  // namespace aic::io
