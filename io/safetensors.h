#pragma once
// Reader/writer for the safetensors format (https://huggingface.co/docs/safetensors).
// Reading converts F32 / BF16 / F16 to float on load, one tensor at a time, so a 270 MB checkpoint
// never has to be resident twice. Writing is always F32.
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/tensor.h"

namespace aic::io {

struct TensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // byte range inside the data section
};

class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::string& path);
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }
  Tensor load(const std::string& name) const;  // throws if missing or dtype unsupported
  // Only the given rows of a 2-D tensor, as [rows.size(), cols]: lets a 250k-word embedding table (hundreds of MB)
  // stay on disk while a sentence needs a few dozen of its rows. Throws for a row outside the table.
  Tensor load_rows(const std::string& name, const std::vector<int>& rows) const;
  // A 64-bit fingerprint of the content, to tell checkpoints apart without reading all of one (a 600 MB read at every start would
  // defeat keeping the big tables on disk): the tensor names, dtypes, shapes and sizes in name order, plus 8 windows of 128 bytes
  // spread evenly over every tensor (a small tensor is hashed whole). Another checkpoint of the same architecture and file size (a
  // fine-tune, other weights saved to the same folder) differs in practically every window; the same file always gives the same value,
  // whatever its folder, name or header spacing. Not a proof of equality (a change confined to unsampled bytes is not seen).
  uint64_t fingerprint() const;

 private:
  std::string path_;
  uint64_t data_start_ = 0;
  std::map<std::string, TensorInfo> tensors_;
};

void write_safetensors(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors);

float bf16_to_float(uint16_t v);
float f16_to_float(uint16_t v);

}  // namespace aic::io
