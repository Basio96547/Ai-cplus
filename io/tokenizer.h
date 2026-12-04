#pragma once
// Byte-level BPE tokenizer for two families, chosen from tokenizer.json when present:
//   * SmolLM2 / GPT-2 style: digits split one by one, then the GPT-2 pre-tokenisation pattern;
//   * Qwen2 / Qwen2.5 style: the Qwen2 regex (case-insensitive contractions, one optional non-letter prefix per word,
//     single digits, newline-aware punctuation and whitespace runs).
// then BPE merges by rank. Works from vocab.json + merges.txt; tokenizer.json (first part only) supplies the added
// tokens (<|endoftext|>, <|im_start|>, ...: matched literally in text, ids outside vocab.json) and the style.
// Not implemented: the NFC normalisation Qwen declares (text is assumed to be NFC already, which typed Arabic and
// Latin text normally is).
#include <string>
#include <unordered_map>
#include <vector>

namespace aic::io {

class Tokenizer {
 public:
  enum class Style { Gpt2, Qwen2 };
  // tokenizer_json_head: the beginning of tokenizer.json (added_tokens and pre_tokenizer come first); may be empty.
  Tokenizer(const std::string& vocab_json, const std::string& merges_txt, const std::string& tokenizer_json_head = "");
  static Tokenizer from_dir(const std::string& dir);  // reads vocab.json + merges.txt
  // vocab.json text of a merge-free byte-level vocabulary: <|endoftext|> = 0, then the 256 byte symbols.
  // Used to build small self-contained test models.
  static std::string byte_level_vocab_json();

  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;
  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
  int eos_id() const { return eos_; }

  // Exposed for tests: the pre-tokenisation split (digits, then the GPT-2 pattern).
  static std::vector<std::string> pretokenize(const std::string& text, Style style = Style::Gpt2);
  Style style() const { return style_; }
  bool declares_nfc() const { return nfc_; }  // tokenizer.json asks for NFC normalisation (not applied here)

 private:
  std::vector<int> encode_piece(const std::string& piece) const;
  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
  std::vector<std::string> specials_;                // literal special tokens such as <|endoftext|>
  std::vector<char> is_special_;
  int eos_ = 0;
  Style style_ = Style::Gpt2;
  bool nfc_ = false;
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

}  // namespace aic::io
