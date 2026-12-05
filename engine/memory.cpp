// aic:cpu-only (no OpenCL: linked into the CPU test suite)
#include "engine/memory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace aic::engine {

namespace {
constexpr char kMagic[] = "AICMEM2\n";
constexpr size_t kMagicLen = 8;
constexpr uint32_t kMaxString = 64u << 20;  // a single id or text above 64 MB is a corrupt file, not a memory

void put_u32(std::string& out, uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF)); }
void put_u64(std::string& out, uint64_t v) { for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFF)); }
void put_f32(std::string& out, float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  put_u32(out, u);
}

// Bounds-checked reader over the whole file: every read states how many bytes it needs.
struct Reader {
  const std::string& buf;
  size_t pos = 0;
  const std::string& path;
  void need(size_t n) const {
    if (n > buf.size() - pos) throw std::runtime_error(path + ": memory file is truncated or corrupt");
  }
  uint32_t u32() {
    need(4);
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(static_cast<unsigned char>(buf[pos + static_cast<size_t>(i)])) << (8 * i);
    pos += 4;
    return v;
  }
  uint64_t u64() {
    need(8);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(static_cast<unsigned char>(buf[pos + static_cast<size_t>(i)])) << (8 * i);
    pos += 8;
    return v;
  }
  std::string str() {
    const uint32_t n = u32();
    if (n > kMaxString) throw std::runtime_error(path + ": memory file is corrupt (string length)");
    need(n);
    std::string s = buf.substr(pos, n);
    pos += n;
    return s;
  }
  float f32() {
    const uint32_t u = u32();
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
};
}  // namespace

MemoryIndex::MemoryIndex(int dim) : dim_(dim) {
  if (dim < 1 || dim > 65536) throw std::invalid_argument("memory: dimension must be in [1, 65536]");
}

size_t MemoryIndex::find(const std::string& id) const {
  const auto it = pos_.find(id);
  return it == pos_.end() ? kNone : it->second;
}

std::vector<float> MemoryIndex::normalised(const std::vector<float>& v, int dim) {
  if (v.size() != static_cast<size_t>(dim)) throw std::invalid_argument("memory: vector has " + std::to_string(v.size()) + " values, the index holds " + std::to_string(dim));
  double ss = 0;
  for (float x : v) {
    if (!std::isfinite(x)) throw std::invalid_argument("memory: vector contains a non-finite value");
    ss += static_cast<double>(x) * x;
  }
  if (ss <= 0) throw std::invalid_argument("memory: vector is all zeros");
  const double inv = 1.0 / std::sqrt(ss);
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i] * inv);
  return out;
}

void MemoryIndex::add(const std::string& id, const std::string& text, const std::vector<float>& vec) {
  const std::vector<float> n = normalised(vec, dim_);  // validate before touching anything
  const size_t at = find(id);
  if (at == kNone) {
    pos_[id] = ids_.size();
    ids_.push_back(id);
    texts_.push_back(text);
    vecs_.insert(vecs_.end(), n.begin(), n.end());
  } else {
    texts_[at] = text;
    std::copy(n.begin(), n.end(), vecs_.begin() + static_cast<std::ptrdiff_t>(at * static_cast<size_t>(dim_)));
  }
}

bool MemoryIndex::remove(const std::string& id) {
  const size_t at = find(id);
  if (at == kNone) return false;
  pos_.erase(id);
  for (size_t i = at + 1; i < ids_.size(); ++i) --pos_[ids_[i]];  // rows after the removed one move up
  ids_.erase(ids_.begin() + static_cast<std::ptrdiff_t>(at));
  texts_.erase(texts_.begin() + static_cast<std::ptrdiff_t>(at));
  const auto first = vecs_.begin() + static_cast<std::ptrdiff_t>(at * static_cast<size_t>(dim_));
  vecs_.erase(first, first + dim_);
  return true;
}

void MemoryIndex::clear() {
  pos_.clear();
  ids_.clear();
  texts_.clear();
  vecs_.clear();
}

std::vector<MemoryHit> MemoryIndex::search(const std::vector<float>& query, size_t k, float min_score) const {
  const std::vector<float> q = normalised(query, dim_);
  const size_t n = size(), d = static_cast<size_t>(dim_);
  std::vector<std::pair<float, size_t>> scored;
  scored.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const float* row = vecs_.data() + i * d;
    double dot = 0;
    for (size_t j = 0; j < d; ++j) dot += static_cast<double>(row[j]) * q[j];
    if (static_cast<float>(dot) >= min_score) scored.emplace_back(static_cast<float>(dot), i);
  }
  k = std::min(k, scored.size());
  // best score first; equal scores keep insertion order, so results are deterministic
  std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k), scored.end(),
                    [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  std::vector<MemoryHit> hits;
  hits.reserve(k);
  for (size_t i = 0; i < k; ++i) hits.push_back({ids_[scored[i].second], texts_[scored[i].second], scored[i].first});
  return hits;
}

void MemoryIndex::save(const std::string& path) const {
  std::string out(kMagic, kMagicLen);
  put_u32(out, static_cast<uint32_t>(dim_));
  put_u32(out, static_cast<uint32_t>(tag_.size()));
  out += tag_;
  put_u64(out, size());
  for (size_t i = 0; i < size(); ++i) {
    put_u32(out, static_cast<uint32_t>(ids_[i].size()));
    out += ids_[i];
    put_u32(out, static_cast<uint32_t>(texts_[i].size()));
    out += texts_[i];
    for (int j = 0; j < dim_; ++j) put_f32(out, vecs_[i * static_cast<size_t>(dim_) + static_cast<size_t>(j)]);
  }
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + tmp);
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
    f.flush();
    if (!f) {
      std::remove(tmp.c_str());
      throw std::runtime_error("failed writing " + tmp + " (disk full?)");
    }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    throw std::runtime_error("cannot replace " + path);
  }
}

MemoryIndex MemoryIndex::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open memory file " + path);
  const std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (buf.size() < kMagicLen || std::memcmp(buf.data(), kMagic, kMagicLen) != 0) throw std::runtime_error(path + " is not a memory file (bad header)");
  Reader r{buf, kMagicLen, path};
  const uint32_t dim = r.u32();
  if (dim < 1 || dim > 65536) throw std::runtime_error(path + ": memory file is corrupt (dimension)");
  const std::string tag = r.str();
  const uint64_t count = r.u64();
  // each item needs at least 8 bytes of lengths plus its vector: a larger count cannot be real
  const uint64_t min_item = 8 + static_cast<uint64_t>(dim) * 4;
  if (count > (buf.size() - r.pos) / min_item) throw std::runtime_error(path + ": memory file is truncated or corrupt");
  MemoryIndex idx(static_cast<int>(dim));
  idx.tag_ = tag;
  for (uint64_t i = 0; i < count; ++i) {
    std::string id = r.str(), text = r.str();
    std::vector<float> v(dim);
    for (uint32_t j = 0; j < dim; ++j) v[j] = r.f32();
    if (idx.find(id) != kNone) throw std::runtime_error(path + ": memory file is corrupt (duplicate id)");
    idx.add(id, text, v);  // re-validates: a stored vector with NaN or zeros is rejected here
  }
  if (r.pos != buf.size()) throw std::runtime_error(path + ": memory file has trailing bytes");
  return idx;
}

}  // namespace aic::engine
