// CPU-only tests for the pieces of the embedding stack that need no GPU: reading selected rows of a big
// safetensors table (F32 / BF16 / F16), which keeps a 250k-word embedding table on disk.
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "io/safetensors.h"

using namespace aic;
static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

// Minimal safetensors writer for non-F32 dtypes: header + raw little-endian payload.
static void write_raw(const std::string& path, const std::string& name, const std::string& dtype, int64_t rows, int64_t cols, const std::string& data) {
  std::string header = "{\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) + "],\"data_offsets\":[0," + std::to_string(data.size()) + "]}}";
  while (header.size() % 8) header += ' ';
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  unsigned char len8[8];
  for (int i = 0; i < 8; ++i) len8[i] = static_cast<unsigned char>((header.size() >> (8 * i)) & 0xFF);
  f.write(reinterpret_cast<const char*>(len8), 8);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

int main() {
  std::cout << "[safetensors rows]\n";
  const auto dir = std::filesystem::temp_directory_path() / "aic_test_embed";
  std::filesystem::create_directories(dir);
  const std::string d = dir.string();

  Tensor table({50, 6});
  for (int64_t r = 0; r < 50; ++r)
    for (int64_t c = 0; c < 6; ++c) table[static_cast<size_t>(r * 6 + c)] = static_cast<float>(r) + 0.125f * static_cast<float>(c);
  io::write_safetensors(d + "/t.safetensors", {{"embed", table}, {"vec", Tensor({4})}});
  io::SafetensorsFile f(d + "/t.safetensors");
  Tensor rows = f.load_rows("embed", {7, 0, 49, 7});
  bool ok = rows.shape() == std::vector<int64_t>({4, 6});
  const int want[4] = {7, 0, 49, 7};
  for (int i = 0; ok && i < 4; ++i)
    for (int c = 0; c < 6; ++c) ok = ok && rows[static_cast<size_t>(i * 6 + c)] == static_cast<float>(want[i]) + 0.125f * static_cast<float>(c);
  check(ok, "F32: rows come back in the requested order, repeats allowed");
  check(f.load_rows("embed", {}).shape() == std::vector<int64_t>({0, 6}), "no rows -> an empty [0, cols] tensor");
  check(throws([&] { f.load_rows("embed", {50}); }) && throws([&] { f.load_rows("embed", {-1}); }), "a row outside the table is rejected");
  check(throws([&] { f.load_rows("vec", {0}); }) && throws([&] { f.load_rows("nope", {0}); }), "1-D or missing tensor is rejected");

  // BF16: values 1.5, -2.0, 0.5 ... as the top 16 bits of the float
  std::string bf;
  const float vals[6] = {1.5f, -2.0f, 0.5f, 3.0f, -0.25f, 8.0f};  // 3 rows x 2 cols
  for (float v : vals) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    bf.push_back(static_cast<char>((u >> 16) & 0xFF));
    bf.push_back(static_cast<char>((u >> 24) & 0xFF));
  }
  write_raw(d + "/bf.safetensors", "w", "BF16", 3, 2, bf);
  Tensor b = io::SafetensorsFile(d + "/bf.safetensors").load_rows("w", {2, 0});
  check(b[0] == -0.25f && b[1] == 8.0f && b[2] == 1.5f && b[3] == -2.0f, "BF16 rows are widened to float");
  // F16: 1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800, 65504 = 0x7BFF
  const unsigned char h16[8] = {0x00, 0x3C, 0x00, 0xC0, 0x00, 0x38, 0xFF, 0x7B};
  write_raw(d + "/h.safetensors", "w", "F16", 2, 2, std::string(reinterpret_cast<const char*>(h16), 8));
  Tensor h = io::SafetensorsFile(d + "/h.safetensors").load_rows("w", {1, 0});
  check(h[0] == 0.5f && h[1] == 65504.0f && h[2] == 1.0f && h[3] == -2.0f, "F16 rows are widened to float");
  write_raw(d + "/short.safetensors", "w", "F32", 4, 4, std::string(8, '\0'));  // header claims 4x4 floats, payload is 8 bytes
  check(throws([&] { io::SafetensorsFile(d + "/short.safetensors").load_rows("w", {0}); }), "a size that does not match the shape is rejected");

  std::cout << (g_fail ? "\nSOME EMBED TESTS FAILED\n" : "\nALL EMBED TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
