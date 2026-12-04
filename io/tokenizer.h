#pragma once
// Byte-level BPE tokenizer compatible with the SmolLM2 / GPT-2 family: digits are split one by one,
// then the GPT-2 pre-tokenisation pattern is applied, then BPE merges by rank. Works from vocab.json
// and merges.txt. Non-ASCII characters are classified approximately (see classify()): text is always
// encoded losslessly, but the split points can differ from Hugging Face for exotic punctuation.
#include <string>
#include <unordered_map>
#include <vector>

namespace aic::io {

class Tokenizer {
 public:
  Tokenizer(const std::string& vocab_json, const std::string& merges_txt);
  static Tokenizer from_dir(const std::string& dir);  // reads vocab.json + merges.txt
  // vocab.json text of a merge-free byte-level vocabulary: <|endoftext|> = 0, then the 256 byte symbols.
  // Used to build small self-contained test models.
  static std::string byte_level_vocab_json();

  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;
  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
  int eos_id() const { return eos_; }

  // Exposed for tests: the pre-tokenisation split (digits, then the GPT-2 pattern).
  static std::vector<std::string> pretokenize(const std::string& text);

 private:
  std::vector<int> encode_piece(const std::string& piece) const;
  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
  std::vector<std::string> specials_;                // literal special tokens such as <|endoftext|>
  std::vector<char> is_special_;
  int eos_ = 0;
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

}  // namespace aic::io
