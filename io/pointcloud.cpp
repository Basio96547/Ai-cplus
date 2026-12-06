#include "io/pointcloud.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace aic::io {

namespace {

[[noreturn]] void fail(const std::string& name, const std::string& what) { throw std::runtime_error(name + ": " + what); }

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }

std::string_view trim(std::string_view s) {
  while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
  return s;
}

// Line reader: '\n', '\r\n' and a lone '\r' all end a line; `line` is 1-based and counts every physical line.
struct Lines {
  std::string_view text;
  size_t pos = 0, line = 0;
  explicit Lines(std::string_view t) : text(t) {}
  bool next(std::string_view& out) {
    if (pos >= text.size()) return false;
    size_t e = pos;
    while (e < text.size() && text[e] != '\n' && text[e] != '\r') ++e;
    out = text.substr(pos, e - pos);
    if (e < text.size()) {
      if (text[e] == '\r' && e + 1 < text.size() && text[e + 1] == '\n') ++e;
      ++e;
    }
    pos = e;
    ++line;
    return true;
  }
  size_t remaining() const { return text.size() - pos; }
};

// Splits at whitespace (and, with `csv`, ',' and ';'); stops after `cap` tokens and returns cap + 1 when there are more.
size_t split_tokens(std::string_view s, bool csv, std::string_view* out, size_t cap) {
  size_t n = 0, i = 0;
  auto sep = [&](char c) { return is_ws(c) || (csv && (c == ',' || c == ';')); };
  while (i < s.size()) {
    while (i < s.size() && sep(s[i])) ++i;
    if (i >= s.size()) break;
    size_t b = i;
    while (i < s.size() && !sep(s[i])) ++i;
    if (n == cap) return cap + 1;
    out[n++] = s.substr(b, i - b);
  }
  return n;
}

bool parse_double(std::string_view t, double& v) {
  if (t.empty() || t.size() > 63) return false;
  char buf[64];
  std::memcpy(buf, t.data(), t.size());
  buf[t.size()] = 0;
  char* end = nullptr;
  v = std::strtod(buf, &end);
  return end == buf + t.size();
}

// An integer given as "7", "7.0" or "-1" (ShapeNet text files store labels as floats).
bool parse_int(std::string_view t, int64_t& v) {
  double d;
  if (!parse_double(t, d) || !std::isfinite(d) || std::fabs(d) > 2147483647.0 || d != std::floor(d)) return false;
  v = static_cast<int64_t>(d);
  return true;
}

bool looks_like_name(std::string_view t) {
  if (t.empty() || !std::isalpha(static_cast<unsigned char>(t[0]))) return false;
  for (char c : t) if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.')) return false;
  double d;
  return !parse_double(t, d);  // "nan" / "inf" are numbers, "x" / "nx" are column names
}

// Text files from Excel / Notepad often start with a UTF-8 byte-order mark (EF BB BF): it is not part of the first line. UTF-16 / UTF-32 text
// (Excel's "Unicode text", byte-order mark FF FE / FE FF) cannot be read as bytes: a clear error instead of a "not a number" on garbage.
std::string_view text_body(const std::string& text, const std::string& name) {
  std::string_view s(text);
  if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF && static_cast<unsigned char>(s[1]) == 0xBB && static_cast<unsigned char>(s[2]) == 0xBF) return s.substr(3);
  if (s.size() >= 2 && ((static_cast<unsigned char>(s[0]) == 0xFF && static_cast<unsigned char>(s[1]) == 0xFE) || (static_cast<unsigned char>(s[0]) == 0xFE && static_cast<unsigned char>(s[1]) == 0xFF)))
    fail(name, "the file is UTF-16 / UTF-32 text (it starts with a byte-order mark FF FE or FE FF): save it as UTF-8");
  return s;
}

// A token such as "0,5" or "-1,25e3": digits, ONE comma, digits, no dot. Written by programs in a decimal-comma locale (Excel in most of
// Europe); read with ',' as a separator it would silently turn three coordinates into six numbers.
bool is_decimal_comma_number(std::string_view t) {
  size_t i = 0;
  if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
  size_t before = 0, after = 0;
  while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) { ++i; ++before; }
  if (i >= t.size() || t[i] != ',') return false;
  ++i;
  while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) { ++i; ++after; }
  if (before == 0 || after == 0) return false;
  if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
    ++i;
    if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
    size_t exp = 0;
    while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) { ++i; ++exp; }
    if (exp == 0) return false;
  }
  return i == t.size();
}

// The first decimal-comma token of a line whose columns are separated by blanks or ';' ("0,5 1,25 3,0" / "0,5;1,25;3,0"), or an empty view.
// A line that is one single token ("1,5") is an ordinary comma-separated row, and so are "0.5, 1.25, 3.0" (the commas touch a blank).
std::string_view find_decimal_comma(std::string_view line) {
  if (line.find(',') == std::string_view::npos) return {};  // the common case (blank-separated, dots): nothing to look at
  size_t tokens = 0;
  std::string_view found;
  size_t i = 0;
  auto sep = [](char c) { return is_ws(c) || c == ';'; };
  while (i < line.size()) {
    while (i < line.size() && sep(line[i])) ++i;
    if (i >= line.size()) break;
    const size_t b = i;
    while (i < line.size() && !sep(line[i])) ++i;
    ++tokens;
    const std::string_view t = line.substr(b, i - b);
    if (found.empty() && is_decimal_comma_number(t)) found = t;
  }
  return tokens >= 2 ? found : std::string_view();
}

// `where` is a callable returning the location text; it only runs on failure (no string building per point)
template <class W>
float checked_float(double v, const std::string& name, W&& where) {
  const float f = static_cast<float>(v);
  if (!std::isfinite(v) || !std::isfinite(f)) fail(name, where() + ": coordinate is not a finite number");
  return f;
}

void require_points(const PointCloud& pc, const std::string& name) {
  if (pc.size() == 0) fail(name, "contains no points");
}

// ---- mesh sampling ---------------------------------------------------------------------------------------------------------

struct Mesh {
  std::vector<float> v;          // 3 per vertex
  std::vector<int32_t> vlabel;   // empty or one per vertex
  std::vector<uint32_t> tri;     // 3 per triangle
  size_t nv() const { return v.size() / 3; }
};

PointCloud mesh_vertices(const Mesh& m) {
  PointCloud pc;
  pc.xyz = m.v;
  pc.labels = m.vlabel;
  return pc;
}

// `count` points uniformly on the surface (triangle chosen proportionally to its area, uniform barycentric coordinates); the
// normal is the unit normal of the triangle, a label follows the nearest triangle corner.
PointCloud sample_mesh(const Mesh& m, size_t count, uint64_t seed) {
  const size_t nt = m.tri.size() / 3;
  if (count == 0 || nt == 0) return mesh_vertices(m);
  std::vector<double> cum(nt);
  double total = 0;
  auto P = [&](uint32_t i, int c) { return static_cast<double>(m.v[static_cast<size_t>(i) * 3 + static_cast<size_t>(c)]); };
  std::vector<float> nrm(nt * 3, 0.0f);
  for (size_t t = 0; t < nt; ++t) {
    const uint32_t a = m.tri[t * 3], b = m.tri[t * 3 + 1], c = m.tri[t * 3 + 2];
    double u[3], w[3], n[3];
    for (int k = 0; k < 3; ++k) { u[k] = P(b, k) - P(a, k); w[k] = P(c, k) - P(a, k); }
    n[0] = u[1] * w[2] - u[2] * w[1]; n[1] = u[2] * w[0] - u[0] * w[2]; n[2] = u[0] * w[1] - u[1] * w[0];
    const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    const double area = std::isfinite(len) ? 0.5 * len : 0.0;
    if (len > 0 && std::isfinite(len)) for (int k = 0; k < 3; ++k) nrm[t * 3 + static_cast<size_t>(k)] = static_cast<float>(n[k] / len);
    total += area;
    cum[t] = total;
  }
  if (!(total > 0) || !std::isfinite(total)) return mesh_vertices(m);  // every triangle degenerate: the vertices are all there is
  PointCloud pc;
  pc.xyz.resize(count * 3);
  pc.normals.resize(count * 3);
  if (!m.vlabel.empty()) pc.labels.resize(count);
  Rng rng(seed);
  for (size_t i = 0; i < count; ++i) {
    const double u = rng.uniform() * total;
    size_t t = static_cast<size_t>(std::upper_bound(cum.begin(), cum.end(), u) - cum.begin());
    if (t >= nt) t = nt - 1;
    const double r1 = std::sqrt(rng.uniform()), r2 = rng.uniform();
    const double wa = 1.0 - r1, wb = r1 * (1.0 - r2), wc = r1 * r2;
    const uint32_t a = m.tri[t * 3], b = m.tri[t * 3 + 1], c = m.tri[t * 3 + 2];
    for (int k = 0; k < 3; ++k) {
      pc.xyz[i * 3 + static_cast<size_t>(k)] = static_cast<float>(wa * P(a, k) + wb * P(b, k) + wc * P(c, k));
      pc.normals[i * 3 + static_cast<size_t>(k)] = nrm[t * 3 + static_cast<size_t>(k)];
    }
    if (!m.vlabel.empty()) pc.labels[i] = m.vlabel[wa >= wb && wa >= wc ? a : wb >= wc ? b : c];
  }
  return pc;
}

// ---- text ------------------------------------------------------------------------------------------------------------------

constexpr size_t kMaxColumns = 16;

}  // namespace

double Rng::normal() {
  const double u1 = 1.0 - uniform();  // (0, 1]
  const double u2 = uniform();
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

PointCloud parse_xyz_text(const std::string& text, const PointLoadOptions& opt, const std::string& name) {
  Lines lines(text_body(text, name));
  std::string_view line, tok[kMaxColumns + 1];
  PointCloud pc;
  size_t cols = 0, n = 0;
  bool first = true;
  const size_t want_a = opt.label_column ? 4 : 3, want_b = opt.label_column ? 7 : 6;
  while (lines.next(line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#' || line.substr(0, 2) == "//") continue;
    const size_t k = split_tokens(line, true, tok, kMaxColumns);
    auto where = [&] { return "line " + std::to_string(lines.line); };
    if (k > kMaxColumns) fail(name, where() + ": more than " + std::to_string(kMaxColumns) + " columns (is this a text point cloud?)");
    if (first) {
      first = false;
      int64_t iv;
      if (k == 1 && parse_int(tok[0], iv)) continue;  // .pts files start with the number of points
      bool names = true;
      for (size_t i = 0; i < k; ++i) names = names && looks_like_name(tok[i]);
      if (names) continue;  // a CSV header such as "x,y,z"
    }
    if (const std::string_view dc = find_decimal_comma(line); !dc.empty())
      fail(name, where() + ": \"" + std::string(dc.substr(0, 20)) + "\" has a decimal comma, which would be read as two numbers: this reader takes '.' as the decimal point (convert the file, e.g. with sed 's/,/./g' when the columns are separated by blanks or ';')");
    if (cols == 0) {
      if (k != want_a && k != want_b)
        fail(name, where() + ": " + std::to_string(k) + " columns, expected " + std::to_string(want_a) + " or " + std::to_string(want_b) +
                       (opt.label_column ? " (x y z [nx ny nz] label)" : " (x y z [nx ny nz]; pass label_column for a trailing label)"));
      cols = k;
    } else if (k != cols) {
      fail(name, where() + ": " + std::to_string(k) + " columns but the first point has " + std::to_string(cols));
    }
    if (n >= opt.max_points) fail(name, where() + ": more than " + std::to_string(opt.max_points) + " points (limit max_points)");
    const size_t geo = opt.label_column ? cols - 1 : cols;
    double v[6];
    for (size_t i = 0; i < geo; ++i)
      if (!parse_double(tok[i], v[i])) fail(name, where() + ": \"" + std::string(tok[i].substr(0, 20)) + "\" is not a number");
    for (size_t i = 0; i < 3; ++i) pc.xyz.push_back(checked_float(v[i], name, where));
    if (geo == 6) for (size_t i = 3; i < 6; ++i) pc.normals.push_back(checked_float(v[i], name, where));
    if (opt.label_column) {
      int64_t lab;
      if (!parse_int(tok[cols - 1], lab)) fail(name, where() + ": the label \"" + std::string(tok[cols - 1].substr(0, 20)) + "\" is not an integer");
      pc.labels.push_back(static_cast<int32_t>(lab));
    }
    ++n;
  }
  require_points(pc, name);
  return pc;
}

std::vector<int32_t> parse_labels(const std::string& text, size_t expected, const std::string& name) {
  Lines lines(text_body(text, name));
  std::string_view line;
  std::vector<int32_t> out;
  while (lines.next(line)) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    std::string_view tok[2];
    const size_t k = split_tokens(line, true, tok, 1);
    int64_t v;
    if (k != 1 || !parse_int(tok[0], v)) fail(name, "line " + std::to_string(lines.line) + ": expected one integer label per line");
    if (expected && out.size() >= expected) fail(name, "more than the expected " + std::to_string(expected) + " labels");
    out.push_back(static_cast<int32_t>(v));
  }
  if (expected && out.size() != expected) fail(name, std::to_string(out.size()) + " labels but the point cloud has " + std::to_string(expected) + " points");
  return out;
}

// ---- npy -------------------------------------------------------------------------------------------------------------------

namespace {

float half_to_float(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023;
  double v;
  if (e == 0) v = std::ldexp(static_cast<double>(f), -24);
  else if (e == 31) v = f ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
  else v = std::ldexp(static_cast<double>(f + 1024), static_cast<int>(e) - 25);
  return static_cast<float>(s ? -v : v);
}

// the text after `'key':` in a numpy header dictionary, or npos
size_t header_value(const std::string& h, const char* key) {
  const std::string k1 = std::string("'") + key + "'", k2 = std::string("\"") + key + "\"";
  size_t p = h.find(k1);
  if (p == std::string::npos) p = h.find(k2);
  if (p == std::string::npos) return p;
  p += k1.size();
  while (p < h.size() && (is_ws(h[p]) || h[p] == ':')) ++p;
  return p;
}

uint32_t rd32(const unsigned char* p) { return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24; }

}  // namespace

PointCloud parse_npy(const std::string& bytes, const PointLoadOptions& opt, const std::string& name) {
  const auto* b = reinterpret_cast<const unsigned char*>(bytes.data());
  if (bytes.size() < 10 || std::memcmp(b, "\x93NUMPY", 6) != 0) fail(name, "not a NumPy .npy file (magic bytes missing)");
  const int major = b[6];
  size_t hoff, hlen;
  if (major == 1) { hlen = static_cast<size_t>(b[8]) | static_cast<size_t>(b[9]) << 8; hoff = 10; }
  else if (major == 2 || major == 3) {
    if (bytes.size() < 12) fail(name, "truncated header");
    hlen = rd32(b + 8);
    hoff = 12;
  } else fail(name, "unsupported .npy format version " + std::to_string(major) + " (1, 2 and 3 are read)");
  if (hlen > (1u << 20) || hoff + hlen > bytes.size()) fail(name, "truncated or oversized header");
  const std::string h(bytes, hoff, hlen);
  // descr
  size_t p = header_value(h, "descr");
  if (p == std::string::npos || p >= h.size() || (h[p] != '\'' && h[p] != '"')) fail(name, "unsupported dtype (only plain numeric arrays are read, no structured arrays)");
  const char q = h[p++];
  const size_t pe = h.find(q, p);
  if (pe == std::string::npos) fail(name, "malformed header (descr)");
  const std::string descr = h.substr(p, pe - p);
  if (descr.size() < 3) fail(name, "unsupported dtype \"" + descr + "\"");
  const char order = descr[0], kind = descr[1];
  const int isz = std::atoi(descr.c_str() + 2);
  if (order == '>' && isz > 1) fail(name, "big-endian arrays are not supported (dtype " + descr + "); save with dtype '<f4'");
  if (order != '<' && order != '|' && order != '=') fail(name, "unsupported dtype \"" + descr + "\"");
  const bool ok_dtype = (kind == 'f' && (isz == 2 || isz == 4 || isz == 8)) || ((kind == 'i' || kind == 'u') && (isz == 1 || isz == 2 || isz == 4 || isz == 8));
  if (!ok_dtype) fail(name, "unsupported dtype \"" + descr + "\" (float16/32/64 and 8..64 bit integers are read)");
  // fortran_order
  p = header_value(h, "fortran_order");
  if (p == std::string::npos) fail(name, "malformed header (fortran_order)");
  const bool fortran = h.compare(p, 4, "True") == 0;
  // shape
  p = header_value(h, "shape");
  if (p == std::string::npos || p >= h.size() || h[p] != '(') fail(name, "malformed header (shape)");
  ++p;
  std::vector<uint64_t> shape;
  while (p < h.size() && h[p] != ')') {
    if (is_ws(h[p]) || h[p] == ',') { ++p; continue; }
    if (!std::isdigit(static_cast<unsigned char>(h[p]))) fail(name, "malformed header (shape)");
    uint64_t v = 0;
    while (p < h.size() && std::isdigit(static_cast<unsigned char>(h[p]))) {
      v = v * 10 + static_cast<uint64_t>(h[p++] - '0');
      if (v > (1ull << 40)) fail(name, "implausible array shape");
    }
    if (shape.size() >= 8) fail(name, "too many dimensions");
    shape.push_back(v);
  }
  if (shape.size() != 2) fail(name, "expected a 2-D array [points, columns], found " + std::to_string(shape.size()) + " dimensions");
  const uint64_t n = shape[0], c = shape[1];
  const bool ok_cols = opt.label_column ? (c == 4 || c == 7) : (c == 3 || c == 6);
  if (!ok_cols)
    fail(name, "array has " + std::to_string(c) + " columns, expected " + (opt.label_column ? "4 or 7 (x y z [nx ny nz] label)" : "3 or 6 (x y z [nx ny nz]; pass label_column for a trailing label)"));
  if (n > opt.max_points) fail(name, std::to_string(n) + " points exceed the limit max_points = " + std::to_string(opt.max_points));
  const size_t data_off = hoff + hlen;
  const uint64_t need = n * c * static_cast<uint64_t>(isz), have = bytes.size() - data_off;
  if (have < need) fail(name, "truncated: the header promises " + std::to_string(need) + " data bytes, the file has " + std::to_string(have));
  if (have > need) fail(name, "the file has " + std::to_string(have - need) + " bytes more than the header's shape accounts for");
  const unsigned char* d = b + data_off;
  auto elem = [&](uint64_t i) -> double {
    const unsigned char* e = d + i * static_cast<uint64_t>(isz);
    if (kind == 'f') {
      if (isz == 4) { float f; std::memcpy(&f, e, 4); return f; }
      if (isz == 8) { double f; std::memcpy(&f, e, 8); return f; }
      uint16_t hh; std::memcpy(&hh, e, 2); return half_to_float(hh);
    }
    uint64_t u = 0;
    std::memcpy(&u, e, static_cast<size_t>(isz));  // little endian host assumed (true for every target); sign-extend below
    if (kind == 'u') return static_cast<double>(u);
    const int bits = isz * 8;
    if (bits < 64 && (u >> (bits - 1)) & 1) u |= ~0ull << bits;
    return static_cast<double>(static_cast<int64_t>(u));
  };
  const uint64_t geo = opt.label_column ? c - 1 : c;
  PointCloud pc;
  pc.xyz.resize(static_cast<size_t>(n) * 3);
  if (geo == 6) pc.normals.resize(static_cast<size_t>(n) * 3);
  if (opt.label_column) pc.labels.resize(static_cast<size_t>(n));
  for (uint64_t i = 0; i < n; ++i) {
    auto where = [&] { return "row " + std::to_string(i); };
    auto at = [&](uint64_t j) { return elem(fortran ? j * n + i : i * c + j); };
    for (uint64_t j = 0; j < 3; ++j) pc.xyz[static_cast<size_t>(i * 3 + j)] = checked_float(at(j), name, where);
    if (geo == 6) for (uint64_t j = 0; j < 3; ++j) pc.normals[static_cast<size_t>(i * 3 + j)] = checked_float(at(3 + j), name, where);
    if (opt.label_column) {
      const double lv = at(c - 1);
      if (!std::isfinite(lv) || lv != std::floor(lv) || std::fabs(lv) > 2147483647.0) fail(name, where() + ": the label is not an integer");
      pc.labels[static_cast<size_t>(i)] = static_cast<int32_t>(lv);
    }
  }
  require_points(pc, name);
  return pc;
}

// ---- OFF -------------------------------------------------------------------------------------------------------------------

PointCloud parse_off(const std::string& text, const PointLoadOptions& opt, const std::string& name) {
  Lines lines(text_body(text, name));
  std::string_view line, tok[kMaxColumns + 1];
  auto next_line = [&]() -> bool {
    while (lines.next(line)) {
      const size_t hash = line.find('#');
      if (hash != std::string_view::npos) line = line.substr(0, hash);
      line = trim(line);
      if (!line.empty()) return true;
    }
    return false;
  };
  if (!next_line()) fail(name, "empty file");
  // header: [ST][C][N][4][n]OFF, optionally followed on the same line by the counts ("OFF12 10 0" as in many ModelNet40 files)
  std::string head(line.substr(0, std::min<size_t>(line.size(), 12)));
  for (char& c : head) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  const size_t off = head.find("OFF");
  if (off == std::string::npos || off > 6) fail(name, "not an OFF file (the first line must contain OFF)");
  const std::string prefix = head.substr(0, off);
  for (char c : prefix) if (std::string("STCN4").find(c) == std::string::npos) fail(name, "not an OFF file (unknown header \"" + head + "\")");
  const bool has_n = prefix.find('N') != std::string::npos, has_c = prefix.find('C') != std::string::npos;
  if (prefix.find('4') != std::string::npos) fail(name, "4-D OFF files are not supported");
  const size_t extra = (has_n ? 3u : 0u) + (has_c ? 4u : 0u);
  std::string_view counts = line.substr(off + 3);
  if (trim(counts).empty()) {
    if (!next_line()) fail(name, "no vertex / face counts after the OFF header");
    counts = line;
  }
  const size_t kc = split_tokens(counts, false, tok, 3);
  int64_t nv = 0, nf = 0;
  if (kc < 2 || !parse_int(tok[0], nv) || !parse_int(tok[1], nf) || nv < 0 || nf < 0) fail(name, "line " + std::to_string(lines.line) + ": expected the vertex and face counts");
  if (static_cast<uint64_t>(nv) > opt.max_points) fail(name, std::to_string(nv) + " vertices exceed the limit max_points = " + std::to_string(opt.max_points));
  if (static_cast<uint64_t>(nf) > opt.max_faces) fail(name, std::to_string(nf) + " faces exceed the limit max_faces = " + std::to_string(opt.max_faces));
  // every vertex line holds at least "0 0 0" (5 bytes with its newline) and every face one digit and a newline (2): reject counts the file cannot honour before allocating
  if (static_cast<uint64_t>(nv) * 5 + static_cast<uint64_t>(nf) * 2 > lines.remaining() + 16)
    fail(name, "the header claims " + std::to_string(nv) + " vertices and " + std::to_string(nf) + " faces, more than the file's size can hold");
  Mesh m;
  m.v.reserve(static_cast<size_t>(nv) * 3);
  for (int64_t i = 0; i < nv; ++i) {
    if (!next_line()) fail(name, "truncated: " + std::to_string(i) + " of " + std::to_string(nv) + " vertices");
    const size_t k = split_tokens(line, false, tok, kMaxColumns);
    auto where = [&] { return "vertex " + std::to_string(i) + " (line " + std::to_string(lines.line) + ")"; };
    if (k < 3 + extra || k > kMaxColumns) fail(name, where() + ": expected at least " + std::to_string(3 + extra) + " numbers");
    for (size_t c = 0; c < 3; ++c) {
      double v;
      if (!parse_double(tok[c], v)) fail(name, where() + ": \"" + std::string(tok[c].substr(0, 20)) + "\" is not a number");
      m.v.push_back(checked_float(v, name, where));
    }
  }
  std::vector<std::string_view> face(1 + 4096);
  std::vector<uint32_t> idx(4096);
  for (int64_t i = 0; i < nf; ++i) {
    if (!next_line()) fail(name, "truncated: " + std::to_string(i) + " of " + std::to_string(nf) + " faces");
    // first token = corner count, then that many indices; the rest of the line (colours) is ignored
    const size_t k = split_tokens(line, false, face.data(), 4096 + 1);
    auto where = [&] { return "face " + std::to_string(i) + " (line " + std::to_string(lines.line) + ")"; };
    int64_t corners;
    if (k == 0 || !parse_int(face[0], corners) || corners < 0 || corners > 4096) fail(name, where() + ": invalid corner count");
    if (static_cast<size_t>(corners) + 1 > k) fail(name, where() + ": " + std::to_string(corners) + " corners announced, " + std::to_string(k - 1) + " given");
    if (corners < 3) continue;  // an edge or a point: no surface
    for (int64_t c = 0; c < corners; ++c) {
      int64_t v;
      if (!parse_int(face[1 + static_cast<size_t>(c)], v) || v < 0 || v >= nv) fail(name, where() + ": vertex index out of range (0.." + std::to_string(nv - 1) + ")");
      idx[static_cast<size_t>(c)] = static_cast<uint32_t>(v);
    }
    for (int64_t c = 1; c + 1 < corners; ++c) {  // fan
      if (m.tri.size() / 3 >= opt.max_faces) fail(name, "more than max_faces = " + std::to_string(opt.max_faces) + " triangles");
      m.tri.insert(m.tri.end(), {idx[0], idx[static_cast<size_t>(c)], idx[static_cast<size_t>(c) + 1]});
    }
  }
  if (m.nv() == 0) fail(name, "contains no vertices");
  PointCloud pc = sample_mesh(m, std::min(opt.mesh_points, opt.max_points), opt.seed);
  require_points(pc, name);
  return pc;
}

// ---- PLY -------------------------------------------------------------------------------------------------------------------

namespace {

enum PlyType { kI8, kU8, kI16, kU16, kI32, kU32, kF32, kF64, kBadType };
const size_t kPlySize[] = {1, 1, 2, 2, 4, 4, 4, 8};

PlyType ply_type(const std::string& t) {
  if (t == "char" || t == "int8") return kI8;
  if (t == "uchar" || t == "uint8") return kU8;
  if (t == "short" || t == "int16") return kI16;
  if (t == "ushort" || t == "uint16") return kU16;
  if (t == "int" || t == "int32") return kI32;
  if (t == "uint" || t == "uint32") return kU32;
  if (t == "float" || t == "float32") return kF32;
  if (t == "double" || t == "float64") return kF64;
  return kBadType;
}

double ply_read(const unsigned char* p, PlyType t) {
  switch (t) {
    case kI8: return static_cast<int8_t>(p[0]);
    case kU8: return p[0];
    case kI16: { int16_t v; std::memcpy(&v, p, 2); return v; }
    case kU16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
    case kI32: { int32_t v; std::memcpy(&v, p, 4); return v; }
    case kU32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
    case kF32: { float v; std::memcpy(&v, p, 4); return v; }
    case kF64: { double v; std::memcpy(&v, p, 8); return v; }
    default: return 0;
  }
}

struct PlyProp {
  std::string name;
  PlyType type = kF32, count_type = kU8;
  bool list = false;
};
struct PlyElem {
  std::string name;
  uint64_t count = 0;
  std::vector<PlyProp> props;
};

}  // namespace

PointCloud parse_ply(const std::string& bytes, const PointLoadOptions& opt, const std::string& name) {
  // header
  const size_t scan = std::min<size_t>(bytes.size(), 1u << 20);
  const size_t eh = bytes.substr(0, scan).find("end_header");
  if (bytes.compare(0, 3, "ply") != 0 || eh == std::string::npos) fail(name, "not a PLY file (no \"ply\" magic or no end_header within the first MB)");
  size_t data = eh + 10;
  while (data < bytes.size() && bytes[data] != '\n') ++data;  // up to the end of the end_header line
  if (data >= bytes.size()) fail(name, "no data after end_header");
  ++data;
  Lines hl(std::string_view(bytes).substr(0, eh + 10));
  std::string_view line, tok[16];
  bool binary = false, got_format = false;
  std::vector<PlyElem> elems;
  while (hl.next(line)) {
    line = trim(line);
    const size_t k = split_tokens(line, false, tok, 15);
    if (k == 0 || tok[0] == "ply" || tok[0] == "comment" || tok[0] == "obj_info" || tok[0] == "end_header") continue;
    const std::string where = "header line " + std::to_string(hl.line);
    if (tok[0] == "format") {
      if (k < 2) fail(name, where + ": malformed format line");
      if (tok[1] == "ascii") binary = false;
      else if (tok[1] == "binary_little_endian") binary = true;
      else if (tok[1] == "binary_big_endian") fail(name, "binary big-endian PLY files are not supported; convert with e.g. meshlab or `plyfile` to binary_little_endian or ascii");
      else fail(name, where + ": unknown format \"" + std::string(tok[1]) + "\"");
      got_format = true;
    } else if (tok[0] == "element") {
      int64_t c;
      if (k != 3 || !parse_int(tok[2], c) || c < 0) fail(name, where + ": malformed element line");
      PlyElem e;
      e.name = std::string(tok[1]);
      e.count = static_cast<uint64_t>(c);
      elems.push_back(std::move(e));
    } else if (tok[0] == "property") {
      if (elems.empty()) fail(name, where + ": property before any element");
      PlyProp p;
      if (k >= 2 && tok[1] == "list") {
        if (k != 5) fail(name, where + ": malformed list property");
        p.list = true;
        p.count_type = ply_type(std::string(tok[2]));
        p.type = ply_type(std::string(tok[3]));
        p.name = std::string(tok[4]);
        if (p.count_type == kBadType || p.type == kBadType || p.count_type == kF32 || p.count_type == kF64) fail(name, where + ": unknown list type");
      } else {
        if (k != 3) fail(name, where + ": malformed property");
        p.type = ply_type(std::string(tok[1]));
        p.name = std::string(tok[2]);
        if (p.type == kBadType) fail(name, where + ": unknown type \"" + std::string(tok[1]) + "\"");
      }
      elems.back().props.push_back(std::move(p));
    } else {
      fail(name, where + ": unknown keyword \"" + std::string(tok[0]) + "\"");
    }
  }
  if (!got_format) fail(name, "no format line");
  // locate the vertex / face elements
  const PlyElem* vel = nullptr;
  for (const PlyElem& e : elems) if (e.name == "vertex") vel = &e;
  if (!vel || vel->count == 0) fail(name, "no vertex element with points");
  if (vel->count > opt.max_points) fail(name, std::to_string(vel->count) + " vertices exceed the limit max_points = " + std::to_string(opt.max_points));
  int ix = -1, iy = -1, iz = -1, inx = -1, iny = -1, inz = -1, ilab = -1;
  for (size_t i = 0; i < vel->props.size(); ++i) {
    const PlyProp& p = vel->props[i];
    if (p.list) continue;
    const int id = static_cast<int>(i);
    if (p.name == "x") ix = id; else if (p.name == "y") iy = id; else if (p.name == "z") iz = id;
    else if (p.name == "nx") inx = id; else if (p.name == "ny") iny = id; else if (p.name == "nz") inz = id;
    else if (ilab < 0 && (p.name == "label" || p.name == "scalar_label" || p.name == "class" || p.name == "part" || p.name == "seg" || p.name == "segment")) ilab = id;
  }
  if (ix < 0 || iy < 0 || iz < 0) fail(name, "the vertex element has no x / y / z properties");
  const bool normals = inx >= 0 && iny >= 0 && inz >= 0;
  if (opt.label_column && ilab < 0) fail(name, "label_column is set but the vertex element has no label / scalar_label / class / part property");

  Mesh mesh;
  PointCloud pts;  // vertices with normals (kept when there are no faces)
  pts.xyz.reserve(static_cast<size_t>(std::min<uint64_t>(vel->count, 1u << 22)) * 3);
  const bool want_labels = opt.label_column;
  uint64_t total_faces = 0;

  const unsigned char* base = reinterpret_cast<const unsigned char*>(bytes.data());
  size_t bp = data;                               // binary cursor
  Lines al(std::string_view(bytes).substr(data));  // ascii cursor
  auto remaining = [&]() -> uint64_t { return binary ? bytes.size() - bp : al.remaining(); };

  for (const PlyElem& e : elems) {
    if (e.props.empty()) continue;
    uint64_t min_row = 0;
    for (const PlyProp& p : e.props) min_row += p.list ? kPlySize[p.count_type] : kPlySize[p.type];
    if (!binary) min_row = 2;  // a line holds at least one character and a newline
    if (min_row && e.count > remaining() / min_row) fail(name, "element \"" + e.name + "\" claims " + std::to_string(e.count) + " entries, more than the file's size can hold");
    const bool is_vertex = &e == vel;
    const bool is_face = e.name == "face";
    if (is_face && e.count > opt.max_faces) fail(name, std::to_string(e.count) + " faces exceed the limit max_faces = " + std::to_string(opt.max_faces));
    std::vector<double> row(e.props.size());
    std::vector<uint32_t> idx;
    int face_prop = -1;
    if (is_face) {
      for (size_t i = 0; i < e.props.size(); ++i) if (e.props[i].list && (e.props[i].name == "vertex_indices" || e.props[i].name == "vertex_index")) { face_prop = static_cast<int>(i); break; }
      if (face_prop < 0) for (size_t i = 0; i < e.props.size(); ++i) if (e.props[i].list) { face_prop = static_cast<int>(i); break; }
    }
    for (uint64_t r = 0; r < e.count; ++r) {
      auto where = [&] { return "element " + e.name + " #" + std::to_string(r); };
      std::string_view atok[64];
      size_t atn = 0, atp = 0;
      if (!binary) {
        std::string_view l;
        do { if (!al.next(l)) fail(name, "truncated in " + where()); l = trim(l); } while (l.empty());
        atn = split_tokens(l, false, atok, 63);
        if (atn > 63) {
          // a long polygon: tokens beyond 63 are only legal in a list property we ignore, so a vertex line this wide is an error
          if (is_vertex) fail(name, where() + ": too many values on a line");
        }
      }
      idx.clear();
      for (size_t pi = 0; pi < e.props.size(); ++pi) {
        const PlyProp& p = e.props[pi];
        auto scalar = [&](PlyType t) -> double {
          if (binary) {
            if (bytes.size() - bp < kPlySize[t]) fail(name, "truncated in " + where());
            const double v = ply_read(base + bp, t);
            bp += kPlySize[t];
            return v;
          }
          double v;
          if (atp >= atn || atp >= 63 || !parse_double(atok[atp], v)) fail(name, where() + ": missing or malformed value");
          ++atp;
          return v;
        };
        if (!p.list) { row[pi] = scalar(p.type); continue; }
        const double cnt = scalar(p.count_type);
        if (!(cnt >= 0) || cnt > 1e6 || cnt != std::floor(cnt)) fail(name, where() + ": invalid list length");
        const uint64_t cn = static_cast<uint64_t>(cnt);
        if (binary && cn * kPlySize[p.type] > bytes.size() - bp) fail(name, "truncated in " + where());
        const bool keep = static_cast<int>(pi) == face_prop;
        for (uint64_t c = 0; c < cn; ++c) {
          double v;
          if (!binary && atp >= 63) {  // very long polygon in an ascii line: read the remaining tokens directly
            fail(name, where() + ": polygon with more than 60 corners is not supported in ASCII PLY");
          }
          v = scalar(p.type);
          if (keep) {
            if (!(v >= 0) || v != std::floor(v) || v >= static_cast<double>(vel->count)) fail(name, where() + ": vertex index out of range (0.." + std::to_string(vel->count - 1) + ")");
            idx.push_back(static_cast<uint32_t>(v));
          }
        }
      }
      if (is_vertex) {
        auto vw = [&] { return "vertex " + std::to_string(r); };
        pts.xyz.push_back(checked_float(row[static_cast<size_t>(ix)], name, vw));
        pts.xyz.push_back(checked_float(row[static_cast<size_t>(iy)], name, vw));
        pts.xyz.push_back(checked_float(row[static_cast<size_t>(iz)], name, vw));
        if (normals) {
          pts.normals.push_back(checked_float(row[static_cast<size_t>(inx)], name, vw));
          pts.normals.push_back(checked_float(row[static_cast<size_t>(iny)], name, vw));
          pts.normals.push_back(checked_float(row[static_cast<size_t>(inz)], name, vw));
        }
        if (want_labels) {
          const double lv = row[static_cast<size_t>(ilab)];
          if (!std::isfinite(lv) || lv != std::floor(lv) || std::fabs(lv) > 2147483647.0) fail(name, vw() + ": the label is not an integer");
          pts.labels.push_back(static_cast<int32_t>(lv));
        }
      } else if (is_face && idx.size() >= 3) {
        for (size_t c = 1; c + 1 < idx.size(); ++c) {
          if (++total_faces > opt.max_faces) fail(name, "more than max_faces = " + std::to_string(opt.max_faces) + " triangles");
          mesh.tri.insert(mesh.tri.end(), {idx[0], idx[c], idx[c + 1]});
        }
      }
    }
  }
  if (pts.size() != vel->count) fail(name, "the vertex element is missing (declared after the data it needs?)");
  PointCloud out;
  if (!mesh.tri.empty() && opt.mesh_points > 0) {
    mesh.v = pts.xyz;
    mesh.vlabel = pts.labels;
    out = sample_mesh(mesh, std::min(opt.mesh_points, opt.max_points), opt.seed);
  } else {
    out = std::move(pts);
  }
  require_points(out, name);
  return out;
}

// ---- files -----------------------------------------------------------------------------------------------------------------

namespace {

std::string read_whole(const std::string& path, uint64_t max_bytes) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail(path, "cannot open the file");
  const std::streamoff sz = f.tellg();
  if (sz < 0) fail(path, "cannot determine the file size");
  if (static_cast<uint64_t>(sz) > max_bytes) fail(path, "the file is " + std::to_string(sz) + " bytes, above the limit max_file_bytes = " + std::to_string(max_bytes));
  std::string s(static_cast<size_t>(sz), '\0');
  f.seekg(0);
  if (sz > 0 && !f.read(s.data(), sz)) fail(path, "read error");
  return s;
}

std::string extension(const std::string& path) {
  const size_t dot = path.find_last_of('.'), slash = path.find_last_of("/\\");
  if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) return "";
  return lower(path.substr(dot));
}

}  // namespace

PointCloud load_point_cloud(const std::string& path, const PointLoadOptions& opt) {
  const std::string ext = extension(path);
  if (ext == ".seg" || ext == ".labels")
    fail(path, "this is a label file, not a point cloud (load_labels reads it; per-point labels belong next to the cloud in the list file)");
  const bool text = ext == ".xyz" || ext == ".txt" || ext == ".pts" || ext == ".csv";
  if (!text && ext != ".npy" && ext != ".off" && ext != ".ply")
    fail(path, "unsupported point cloud format \"" + ext + "\" (.xyz .txt .pts .csv .npy .off .ply are read)");
  const std::string data = read_whole(path, opt.max_file_bytes);
  if (text) return parse_xyz_text(data, opt, path);
  if (ext == ".npy") return parse_npy(data, opt, path);
  if (ext == ".off") return parse_off(data, opt, path);
  return parse_ply(data, opt, path);
}

std::vector<int32_t> load_labels(const std::string& path, size_t expected, uint64_t max_file_bytes) {
  return parse_labels(read_whole(path, max_file_bytes), expected, path);
}

// ---- writers ---------------------------------------------------------------------------------------------------------------

namespace {
std::FILE* open_out(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error(path + ": cannot write the file");
  return f;
}
struct Closer {
  std::FILE* f;
  ~Closer() { if (f) std::fclose(f); }
};
}  // namespace

void write_xyz(const std::string& path, const PointCloud& pc) {
  Closer c{open_out(path)};
  const bool nrm = pc.normals.size() == pc.xyz.size(), lab = pc.labels.size() == pc.size();
  for (size_t i = 0; i < pc.size(); ++i) {
    std::fprintf(c.f, "%.7g %.7g %.7g", pc.xyz[i * 3], pc.xyz[i * 3 + 1], pc.xyz[i * 3 + 2]);
    if (nrm) std::fprintf(c.f, " %.7g %.7g %.7g", pc.normals[i * 3], pc.normals[i * 3 + 1], pc.normals[i * 3 + 2]);
    if (lab) std::fprintf(c.f, " %d", pc.labels[i]);
    std::fputc('\n', c.f);
  }
}

void write_npy(const std::string& path, const PointCloud& pc, bool with_labels) {
  const size_t n = pc.size(), cols = with_labels ? 4 : 3;
  if (with_labels && pc.labels.size() != n) throw std::runtime_error(path + ": the cloud has no per-point labels to write");
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(n) + ", " + std::to_string(cols) + "), }";
  while ((10 + header.size() + 1) % 64 != 0) header += ' ';
  header += '\n';
  Closer c{open_out(path)};
  const unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, static_cast<unsigned char>(header.size() & 255), static_cast<unsigned char>(header.size() >> 8)};
  std::fwrite(pre, 1, 10, c.f);
  std::fwrite(header.data(), 1, header.size(), c.f);
  for (size_t i = 0; i < n; ++i) {
    float row[4] = {pc.xyz[i * 3], pc.xyz[i * 3 + 1], pc.xyz[i * 3 + 2], with_labels ? static_cast<float>(pc.labels[i]) : 0.0f};
    std::fwrite(row, 4, cols, c.f);
  }
}

void write_off(const std::string& path, const std::vector<float>& v, const std::vector<int32_t>& tri) {
  Closer c{open_out(path)};
  std::fprintf(c.f, "OFF\n%zu %zu 0\n", v.size() / 3, tri.size() / 3);
  for (size_t i = 0; i + 2 < v.size(); i += 3) std::fprintf(c.f, "%.7g %.7g %.7g\n", v[i], v[i + 1], v[i + 2]);
  for (size_t i = 0; i + 2 < tri.size(); i += 3) std::fprintf(c.f, "3 %d %d %d\n", tri[i], tri[i + 1], tri[i + 2]);
}

void write_ply(const std::string& path, const PointCloud& pc, bool binary) {
  Closer c{open_out(path)};
  const bool nrm = pc.normals.size() == pc.xyz.size(), lab = pc.labels.size() == pc.size();
  std::fprintf(c.f, "ply\nformat %s 1.0\nelement vertex %zu\nproperty float x\nproperty float y\nproperty float z\n", binary ? "binary_little_endian" : "ascii", pc.size());
  if (nrm) std::fprintf(c.f, "property float nx\nproperty float ny\nproperty float nz\n");
  if (lab) std::fprintf(c.f, "property int label\n");
  std::fprintf(c.f, "end_header\n");
  for (size_t i = 0; i < pc.size(); ++i) {
    if (binary) {
      std::fwrite(&pc.xyz[i * 3], 4, 3, c.f);
      if (nrm) std::fwrite(&pc.normals[i * 3], 4, 3, c.f);
      if (lab) std::fwrite(&pc.labels[i], 4, 1, c.f);
    } else {
      std::fprintf(c.f, "%.7g %.7g %.7g", pc.xyz[i * 3], pc.xyz[i * 3 + 1], pc.xyz[i * 3 + 2]);
      if (nrm) std::fprintf(c.f, " %.7g %.7g %.7g", pc.normals[i * 3], pc.normals[i * 3 + 1], pc.normals[i * 3 + 2]);
      if (lab) std::fprintf(c.f, " %d", pc.labels[i]);
      std::fputc('\n', c.f);
    }
  }
}

void write_labels(const std::string& path, const std::vector<int32_t>& labels) {
  Closer c{open_out(path)};
  for (int32_t l : labels) std::fprintf(c.f, "%d\n", l);
}

// ---- preprocessing ---------------------------------------------------------------------------------------------------------

namespace {

PointCloud take(const PointCloud& pc, const std::vector<size_t>& idx) {
  PointCloud o;
  o.xyz.resize(idx.size() * 3);
  if (!pc.normals.empty()) o.normals.resize(idx.size() * 3);
  if (!pc.labels.empty()) o.labels.resize(idx.size());
  for (size_t i = 0; i < idx.size(); ++i) {
    const size_t s = idx[i];
    for (size_t k = 0; k < 3; ++k) o.xyz[i * 3 + k] = pc.xyz[s * 3 + k];
    if (!pc.normals.empty()) for (size_t k = 0; k < 3; ++k) o.normals[i * 3 + k] = pc.normals[s * 3 + k];
    if (!pc.labels.empty()) o.labels[i] = pc.labels[s];
  }
  return o;
}

// n distinct indices out of [0, m) in random order (partial Fisher-Yates over a sparse map: O(n) memory)
std::vector<size_t> sample_without_replacement(size_t m, size_t n, Rng& rng) {
  std::vector<size_t> out(n);
  if (n * 4 >= m) {  // dense: shuffle a full index array
    std::vector<size_t> all(m);
    for (size_t i = 0; i < m; ++i) all[i] = i;
    for (size_t i = 0; i < n; ++i) { std::swap(all[i], all[i + rng.below(m - i)]); out[i] = all[i]; }
    return out;
  }
  std::unordered_map<size_t, size_t> swapped;  // position -> value currently there (sparse Fisher-Yates)
  auto lookup = [&](size_t pos) {
    const auto it = swapped.find(pos);
    return it != swapped.end() ? it->second : pos;
  };
  for (size_t i = 0; i < n; ++i) {
    const size_t j = i + rng.below(m - i);
    const size_t vi = lookup(i), vj = lookup(j);
    out[i] = vj;
    swapped[j] = vi;
    swapped[i] = vj;
  }
  return out;
}

std::vector<size_t> farthest_points(const PointCloud& pc, size_t n, Rng& rng) {
  const size_t m = pc.size();
  std::vector<size_t> out(n);
  std::vector<float> d(m, std::numeric_limits<float>::max());
  size_t cur = rng.below(m);
  for (size_t i = 0; i < n; ++i) {
    out[i] = cur;
    const float cx = pc.xyz[cur * 3], cy = pc.xyz[cur * 3 + 1], cz = pc.xyz[cur * 3 + 2];
    size_t best = 0;
    float bd = -1.0f;
    for (size_t j = 0; j < m; ++j) {
      const float dx = pc.xyz[j * 3] - cx, dy = pc.xyz[j * 3 + 1] - cy, dz = pc.xyz[j * 3 + 2] - cz;
      const float dd = dx * dx + dy * dy + dz * dz;
      if (dd < d[j]) d[j] = dd;
      if (d[j] > bd) { bd = d[j]; best = j; }
    }
    cur = best;
  }
  return out;
}

}  // namespace

PointCloud resample(const PointCloud& pc, size_t n, Resample method, uint64_t seed) {
  if (n == 0 || n > (1u << 22)) throw std::runtime_error("resample: the target point count must be in [1, 4194304]");
  const size_t m = pc.size();
  if (m == 0) throw std::runtime_error("resample: the point cloud is empty");
  Rng rng(seed);
  if (m == n) return pc;
  if (m < n) {  // keep every point once, top up with random repeats
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < m; ++i) idx[i] = i;
    for (size_t i = m; i < n; ++i) idx[i] = rng.below(m);
    return take(pc, idx);
  }
  if (method == Resample::Random) return take(pc, sample_without_replacement(m, n, rng));
  const size_t cap = std::max<size_t>(8 * n, 20000);
  if (m > cap) {
    const PointCloud thin = take(pc, sample_without_replacement(m, cap, rng));
    return take(thin, farthest_points(thin, n, rng));
  }
  return take(pc, farthest_points(pc, n, rng));
}

void normalize_unit_sphere(PointCloud& pc) {
  const size_t n = pc.size();
  if (n == 0) return;
  double c[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < 3; ++k) c[k] += pc.xyz[i * 3 + k];
  for (double& v : c) v /= static_cast<double>(n);
  double r2 = 0;
  for (size_t i = 0; i < n; ++i) {
    double d2 = 0;
    for (size_t k = 0; k < 3; ++k) { const double d = pc.xyz[i * 3 + k] - c[k]; d2 += d * d; }
    r2 = std::max(r2, d2);
  }
  const double r = std::sqrt(r2), s = r > 1e-12 ? 1.0 / r : 1.0;
  for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < 3; ++k) pc.xyz[i * 3 + k] = static_cast<float>((pc.xyz[i * 3 + k] - c[k]) * s);
}

void augment(PointCloud& pc, const Augment& a, uint64_t seed) {
  Rng rng(seed);
  const size_t n = pc.size();
  const size_t u = static_cast<size_t>(std::clamp(a.up_axis, 0, 2)), p = (u + 1) % 3, q = (u + 2) % 3;
  if (a.rotate_max_deg > 0) {
    const double ang = rng.uniform(-a.rotate_max_deg, a.rotate_max_deg) * 3.14159265358979323846 / 180.0;
    const float cs = static_cast<float>(std::cos(ang)), sn = static_cast<float>(std::sin(ang));
    auto rot = [&](std::vector<float>& v) {
      for (size_t i = 0; i < v.size() / 3; ++i) {
        const float x = v[i * 3 + p], y = v[i * 3 + q];
        v[i * 3 + p] = cs * x - sn * y;
        v[i * 3 + q] = sn * x + cs * y;
      }
    };
    rot(pc.xyz);
    if (pc.normals.size() == pc.xyz.size()) rot(pc.normals);
  }
  if (a.scale_lo != 1.0f || a.scale_hi != 1.0f) {
    const float s = static_cast<float>(rng.uniform(a.scale_lo, a.scale_hi));
    for (float& v : pc.xyz) v *= s;
  }
  if (a.shift > 0) {
    float t[3];
    for (float& v : t) v = static_cast<float>(rng.uniform(-a.shift, a.shift));
    for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < 3; ++k) pc.xyz[i * 3 + k] += t[k];
  }
  if (a.jitter_sigma > 0) {
    const double clip = a.jitter_clip > 0 ? a.jitter_clip : 1e30;
    for (float& v : pc.xyz) v += static_cast<float>(std::clamp(rng.normal() * a.jitter_sigma, -clip, clip));
  }
}

// ---- nearest neighbours ----------------------------------------------------------------------------------------------------

namespace {

// Static k-d tree over the reference points: the median of each index range (split along the axis of widest extent) is the node, the
// halves are its subtrees; no pointers, the tree is the permutation `idx` of the reference indices plus the axis of every node.
struct KdTree {
  const float* p;
  std::vector<uint32_t> idx;
  std::vector<uint8_t> axis;

  KdTree(const float* pts, size_t n) : p(pts), idx(n), axis(n, 0) {
    for (size_t i = 0; i < n; ++i) idx[i] = static_cast<uint32_t>(i);
    build(0, n);
  }
  void build(size_t lo, size_t hi) {
    while (hi - lo > 1) {
      float mn[3], mx[3];
      for (int c = 0; c < 3; ++c) mn[c] = mx[c] = p[static_cast<size_t>(idx[lo]) * 3 + static_cast<size_t>(c)];
      for (size_t i = lo + 1; i < hi; ++i)
        for (int c = 0; c < 3; ++c) {
          const float v = p[static_cast<size_t>(idx[i]) * 3 + static_cast<size_t>(c)];
          mn[c] = std::min(mn[c], v);
          mx[c] = std::max(mx[c], v);
        }
      int ax = 0;
      for (int c = 1; c < 3; ++c) if (mx[c] - mn[c] > mx[ax] - mn[ax]) ax = c;
      const size_t mid = lo + (hi - lo) / 2;
      std::nth_element(idx.begin() + static_cast<std::ptrdiff_t>(lo), idx.begin() + static_cast<std::ptrdiff_t>(mid), idx.begin() + static_cast<std::ptrdiff_t>(hi),
                       [&](uint32_t a, uint32_t b) {
                         const float va = p[static_cast<size_t>(a) * 3 + static_cast<size_t>(ax)], vb = p[static_cast<size_t>(b) * 3 + static_cast<size_t>(ax)];
                         return va < vb || (va == vb && a < b);
                       });
      axis[mid] = static_cast<uint8_t>(ax);
      build(lo, mid);  // recurse on the left half, loop on the right: depth stays logarithmic
      lo = mid + 1;
    }
  }
  // The nearest reference point to q in [lo, hi): updates (best, best_d2); an exact distance tie goes to the lower index.
  void nearest(size_t lo, size_t hi, const double* q, uint32_t& best, double& best_d2) const {
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const uint32_t i = idx[mid];
      const float* c = p + static_cast<size_t>(i) * 3;
      double d2 = 0;
      for (int k = 0; k < 3; ++k) { const double d = q[k] - static_cast<double>(c[k]); d2 += d * d; }
      if (d2 < best_d2 || (d2 == best_d2 && i < best)) { best_d2 = d2; best = i; }
      const double diff = q[axis[mid]] - static_cast<double>(c[axis[mid]]);
      const bool left_first = diff < 0;
      const size_t near_lo = left_first ? lo : mid + 1, near_hi = left_first ? mid : hi;
      const size_t far_lo = left_first ? mid + 1 : lo, far_hi = left_first ? hi : mid;
      nearest(near_lo, near_hi, q, best, best_d2);
      if (diff * diff > best_d2) return;  // the splitting plane is farther than the best point so far: the far side cannot win
      lo = far_lo;
      hi = far_hi;
    }
  }
};

}  // namespace

std::vector<uint32_t> nearest_points(const std::vector<float>& ref_xyz, const std::vector<float>& query_xyz) {
  if (ref_xyz.size() % 3 != 0 || query_xyz.size() % 3 != 0) throw std::invalid_argument("nearest_points: coordinates must come in triples");
  const size_t nr = ref_xyz.size() / 3, nq = query_xyz.size() / 3;
  if (nr == 0 && nq > 0) throw std::invalid_argument("nearest_points: no reference points");
  if (nr > 0xFFFFFFFFull) throw std::invalid_argument("nearest_points: more than 2^32 reference points");
  std::vector<uint32_t> out(nq, 0);
  if (nq == 0) return out;
  const KdTree tree(ref_xyz.data(), nr);
  for (size_t i = 0; i < nq; ++i) {
    const double q[3] = {query_xyz[i * 3], query_xyz[i * 3 + 1], query_xyz[i * 3 + 2]};
    uint32_t best = 0xFFFFFFFFu;
    double best_d2 = std::numeric_limits<double>::infinity();
    tree.nearest(0, nr, q, best, best_d2);
    out[i] = best;
  }
  return out;
}


}  // namespace aic::io
