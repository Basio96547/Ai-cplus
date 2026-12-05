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
  unsigned char len8[8];
  f.read(reinterpret_cast<char*>(len8), 8);
  if (!f) throw std::runtime_error("safetensors: file too short: " + path);
  uint64_t hlen = 0;
  for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | len8[i];
  if (hlen == 0 || hlen > (1ull << 30)) throw std::runtime_error("safetensors: implausible header size");
  std::string header(hlen, '\0');
  f.read(header.data(), static_cast<std::streamsize>(hlen));
  if (!f) throw std::runtime_error("safetensors: truncated header");
  data_start_ = 8 + hlen;
  const Json j = parse_json(header);
  for (const auto& [name, v] : j.o) {
    if (name == "__metadata__") continue;
    TensorInfo t;
    const Json* dt = v.get("dtype");
    const Json* sh = v.get("shape");
    const Json* off = v.get("data_offsets");
    if (!dt || !sh || !off || off->a.size() != 2) throw std::runtime_error("safetensors: malformed entry " + name);
    t.dtype = dt->s;
    for (const Json& d : sh->a) t.shape.push_back(static_cast<int64_t>(d.n));
    t.begin = static_cast<uint64_t>(off->a[0].n);
    t.end = static_cast<uint64_t>(off->a[1].n);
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
