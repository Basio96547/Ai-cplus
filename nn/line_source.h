#pragma once
// Line-by-line text input of the graph loaders (nn/graph_data.cpp, nn/gnn_data.cpp). A data file is never read into one string:
// FileLines reads it in 1 MiB blocks and hands out one line at a time, so parsing a multi-gigabyte file costs the memory of the
// parsed data and nothing on top (a whole-file string plus the copy that a stringstream makes would be twice the file size, which
// is more than the features themselves for a sparse bag-of-words graph). StringLines serves text that is already in memory (the
// parse_graph / parse_graphset entry points and the tests).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace aic::nn {

// A line may not be longer than this (a '#' comment counts): a hostile file without a single newline must not make the loader
// grow a string as large as the file. The longest legitimate line, a node line of 2^16 features of 30 bytes each, is 2 MB.
constexpr size_t kMaxLineBytes = size_t{16} << 20;

class LineSource {
 public:
  virtual ~LineSource() = default;
  // The next line without its '\n' ('\r' is left to the tokenizer) in `line`, a view that stays valid until the next call.
  // Returns 1 for a line, 0 at the end of the input, -1 for a line longer than `max_bytes` (nothing is returned then).
  virtual int next(std::string_view& line, size_t max_bytes) = 0;
  // Size of the whole input in bytes; 0 when it is not known (a pipe).
  virtual uint64_t total_bytes() const = 0;
  // Bytes handed out so far (including the newlines).
  virtual uint64_t consumed_bytes() const = 0;
};

class StringLines final : public LineSource {
 public:
  explicit StringLines(const std::string& text) : text_(text) {}
  int next(std::string_view& line, size_t max_bytes) override {
    if (pos_ >= text_.size()) return 0;
    size_t eol = text_.find('\n', pos_);
    if (eol == std::string::npos) eol = text_.size();
    if (eol - pos_ > max_bytes) return -1;
    line = std::string_view(text_.data() + pos_, eol - pos_);
    pos_ = eol + 1;
    return 1;
  }
  uint64_t total_bytes() const override { return text_.size(); }
  uint64_t consumed_bytes() const override { return std::min<uint64_t>(pos_, text_.size()); }

 private:
  const std::string& text_;
  size_t pos_ = 0;
};

class FileLines final : public LineSource {
 public:
  // `what` names the loader in the messages ("graph", "graphset"). Throws "cannot open ..." for a missing file and "... is not a
  // readable file" for a directory.
  FileLines(const std::string& path, const char* what) : path_(path), what_(what), buf_(size_t{1} << 20) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) throw std::runtime_error(std::string(what) + ": " + path + " is a directory, not a data file");
    f_.open(path, std::ios::binary);
    if (!f_) throw std::runtime_error("cannot open " + std::string(what) + " file " + path);
    if (std::filesystem::is_regular_file(path, ec) && !ec) {
      const auto sz = std::filesystem::file_size(path, ec);
      if (!ec) total_ = static_cast<uint64_t>(sz);
    }
  }
  int next(std::string_view& line, size_t max_bytes) override {
    carry_.clear();
    bool have_carry = false;
    for (;;) {
      if (pos_ == end_ && !refill()) {  // end of the input
        if (!have_carry) return 0;
        line = carry_;
        return 1;
      }
      const char* start = buf_.data() + pos_;
      const size_t avail = end_ - pos_;
      const char* nl = static_cast<const char*>(std::memchr(start, '\n', avail));
      const size_t piece = nl ? static_cast<size_t>(nl - start) : avail;
      if ((have_carry ? carry_.size() : 0) + piece > max_bytes) return -1;
      if (nl) {
        pos_ += piece + 1;
        consumed_ += piece + 1;
        if (have_carry) { carry_.append(start, piece); line = carry_; } else line = std::string_view(start, piece);
        return 1;
      }
      carry_.append(start, piece);  // the line goes on in the next block
      have_carry = true;
      pos_ = end_;
      consumed_ += piece;
    }
  }
  uint64_t total_bytes() const override { return total_; }
  uint64_t consumed_bytes() const override { return consumed_; }

 private:
  bool refill() {
    pos_ = end_ = 0;
    if (!f_) return false;
    f_.read(buf_.data(), static_cast<std::streamsize>(buf_.size()));
    end_ = static_cast<size_t>(f_.gcount());
    if (f_.bad()) throw std::runtime_error(std::string(what_) + ": cannot read " + path_);
    return end_ > 0;
  }

  std::string path_;
  const char* what_;
  std::ifstream f_;
  std::vector<char> buf_;
  std::string carry_;
  size_t pos_ = 0, end_ = 0;
  uint64_t total_ = 0, consumed_ = 0;
};

}  // namespace aic::nn
