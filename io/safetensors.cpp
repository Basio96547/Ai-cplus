#include "io/safetensors.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "io/json.h"

namespace aic::io {

float bf16_to_float(uint16_t v) {
  const uint32_t x = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &x, 4);
  return f;
}

float f16_to_float(uint16_t h) {
  const int e = (h >> 10) & 31;
  const float m = static_cast<float>(h & 1023);
  const float v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m == 0 ? INFINITY : NAN) : std::ldexp(1024.0f + m, e - 25);
  return (h & 0x8000) ? -v : v;
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff file_size = f.tellg();
  f.seekg(0, std::ios::beg);
  unsigned char len8[8];
  f.read(reinterpret_cast<char*>(len8), 8);
  if (!f) throw std::runtime_error("safetensors: file too short: " + path);
  uint64_t hlen = 0;
  for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len8[i];
  if (hlen == 0 || hlen > (1ull << 30)) throw std::runtime_error("safetensors: implausible header size");
  // the header must lie inside the file before a buffer of that size is allocated (a 16-byte file may claim 1 GB)
  if (file_size < 8 || hlen > static_cast<uint64_t>(file_size) - 8) throw std::runtime_error("safetensors: truncated header");
  std::string header(hlen, '\0');
  f.read(header.data(), static_cast<std::streamsize>(hlen));
  if (!f) throw std::runtime_error("safetensors: truncated header");
  data_start_ = 8 + hlen;
  const uint64_t data_size = static_cast<uint64_t>(file_size) - data_start_;
  const Json j = parse_json(header);
  if (j.type != Json::Type::Obj) throw std::runtime_error("safetensors: the header is not a JSON object");
  // A whole number in [0, limit] (the double -> integer conversions below are undefined outside the range of the integer).
  auto whole = [](const Json& v, double limit, uint64_t* out) {
    if (v.type != Json::Type::Num || !(v.n >= 0.0) || v.n > limit || v.n != std::floor(v.n)) return false;
    *out = static_cast<uint64_t>(v.n);
    return true;
  };
  for (const auto& [name, v] : j.o) {
    if (name == "__metadata__") continue;
    TensorInfo t;
    const Json* dt = v.get("dtype");
    const Json* sh = v.get("shape");
    const Json* off = v.get("data_offsets");
    if (!dt || !sh || !off || dt->type != Json::Type::Str || sh->type != Json::Type::Arr || off->type != Json::Type::Arr || off->a.size() != 2)
      throw std::runtime_error("safetensors: malformed entry " + name);
    t.dtype = dt->s;
    uint64_t elems = 1;
    for (const Json& d : sh->a) {
      uint64_t dim = 0;
      if (!whole(d, 1099511627776.0, &dim) || (dim != 0 && elems > (1ull << 50) / dim)) throw std::runtime_error("safetensors: bad shape for " + name);
      elems *= dim;
      t.shape.push_back(static_cast<int64_t>(dim));
    }
    if (!whole(off->a[0], 4611686018427387904.0, &t.begin) || !whole(off->a[1], 4611686018427387904.0, &t.end) || t.begin > t.end)
      throw std::runtime_error("safetensors: bad data_offsets for " + name);
    // the bytes must exist: load() allocates what the shape says, so an entry pointing past the end of the file is refused here
    if (t.end > data_size) throw std::runtime_error("safetensors: " + name + " lies beyond the end of the file (truncated download?)");
    tensors_[name] = std::move(t);
  }
}

Tensor SafetensorsFile::load(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("safetensors: no tensor named " + name);
  const TensorInfo& ti = it->second;
  const size_t n = static_cast<size_t>(numel_of(ti.shape));
  const size_t elt = ti.dtype == "F32" ? 4 : (ti.dtype == "BF16" || ti.dtype == "F16") ? 2 : 0;
  if (!elt) throw std::runtime_error("safetensors: unsupported dtype " + ti.dtype + " for " + name);
  if (ti.end - ti.begin != n * elt) throw std::runtime_error("safetensors: size mismatch for " + name);
  std::ifstream f(path_, std::ios::binary);
  f.seekg(static_cast<std::streamoff>(data_start_ + ti.begin));
  Tensor t(ti.shape);
  if (elt == 4) {
    f.read(reinterpret_cast<char*>(t.data()), static_cast<std::streamsize>(n * 4));
  } else {
    std::vector<uint16_t> raw(n);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
    for (size_t i = 0; i < n; ++i) t[i] = ti.dtype == "BF16" ? bf16_to_float(raw[i]) : f16_to_float(raw[i]);
  }
  if (!f) throw std::runtime_error("safetensors: read failed for " + name);
  return t;
}

Tensor SafetensorsFile::load_rows(const std::string& name, const std::vector<int>& rows) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("safetensors: no tensor named " + name);
  const TensorInfo& ti = it->second;
  if (ti.shape.size() != 2) throw std::runtime_error("safetensors: " + name + " is not a 2-D tensor");
  const size_t elt = ti.dtype == "F32" ? 4 : (ti.dtype == "BF16" || ti.dtype == "F16") ? 2 : 0;
  if (!elt) throw std::runtime_error("safetensors: unsupported dtype " + ti.dtype + " for " + name);
  const size_t nrows = static_cast<size_t>(ti.shape[0]), cols = static_cast<size_t>(ti.shape[1]);
  if (ti.end - ti.begin != nrows * cols * elt) throw std::runtime_error("safetensors: size mismatch for " + name);
  std::ifstream f(path_, std::ios::binary);
  Tensor out({static_cast<int64_t>(rows.size()), ti.shape[1]});
  std::vector<uint16_t> raw(elt == 2 ? cols : 0);
  for (size_t r = 0; r < rows.size(); ++r) {
    if (rows[r] < 0 || static_cast<size_t>(rows[r]) >= nrows) throw std::runtime_error("safetensors: row " + std::to_string(rows[r]) + " is outside " + name + " (" + std::to_string(nrows) + " rows)");
    f.seekg(static_cast<std::streamoff>(data_start_ + ti.begin + static_cast<uint64_t>(rows[r]) * cols * elt));
    float* dst = out.data() + r * cols;
    if (elt == 4) {
      f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(cols * 4));
    } else {
      f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(cols * 2));
      for (size_t i = 0; i < cols; ++i) dst[i] = ti.dtype == "BF16" ? bf16_to_float(raw[i]) : f16_to_float(raw[i]);
    }
    if (!f) throw std::runtime_error("safetensors: read failed for " + name);
  }
  return out;
}

namespace {
constexpr uint64_t kFnvOffset = 1469598103934665603ull, kFnvPrime = 1099511628211ull;
void fnv_bytes(uint64_t& h, const void* p, size_t n) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * kFnvPrime;
}
void fnv_u64(uint64_t& h, uint64_t v) {
  unsigned char b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<unsigned char>(v >> (8 * i));
  fnv_bytes(h, b, 8);
}
}  // namespace

uint64_t SafetensorsFile::fingerprint() const {
  constexpr uint64_t kWindow = 128, kWindows = 8;
  std::ifstream f(path_, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path_);
  uint64_t h = kFnvOffset;
  std::vector<char> buf(kWindow);
  for (const auto& [name, ti] : tensors_) {  // std::map: name order
    fnv_bytes(h, name.data(), name.size());
    fnv_u64(h, 0);
    fnv_bytes(h, ti.dtype.data(), ti.dtype.size());
    fnv_u64(h, ti.shape.size());
    for (int64_t d : ti.shape) fnv_u64(h, static_cast<uint64_t>(d));
    const uint64_t n = ti.end - ti.begin;
    fnv_u64(h, n);
    const uint64_t windows = n <= kWindow * kWindows ? 1 : kWindows;
    for (uint64_t w = 0; w < windows; ++w) {
      const uint64_t len = windows == 1 ? n : kWindow;
      const uint64_t at = windows == 1 ? 0 : (n - kWindow) / (kWindows - 1) * w + (n - kWindow) % (kWindows - 1) * w / (kWindows - 1);  // first window at 0, last ends at n
      if (len == 0) continue;
      buf.resize(static_cast<size_t>(len));
      f.seekg(static_cast<std::streamoff>(data_start_ + ti.begin + at));
      f.read(buf.data(), static_cast<std::streamsize>(len));
      if (!f) throw std::runtime_error("safetensors: read failed for " + name + " (the file changed while it was read?)");
      fnv_bytes(h, buf.data(), buf.size());
    }
  }
  return h;
}

void write_safetensors(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors) {
  std::string header = "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t off = 0;
  for (const auto& [name, t] : tensors) {
    const uint64_t bytes = t.numel() * 4;
    header += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (size_t i = 0; i < t.shape().size(); ++i) header += (i ? "," : "") + std::to_string(t.shape()[i]);
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  header += "}";
  while (header.size() % 8) header += ' ';
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("cannot write " + path);
  unsigned char len8[8];
  for (int i = 0; i < 8; ++i) len8[i] = static_cast<unsigned char>((header.size() >> (8 * i)) & 0xFF);
  f.write(reinterpret_cast<const char*>(len8), 8);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& [name, t] : tensors) f.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.numel() * 4));
  if (!f) throw std::runtime_error("write failed: " + path);
}

}  // namespace aic::io
