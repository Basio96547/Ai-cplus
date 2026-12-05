#pragma once
// Whisper's tokenizer: GPT-2 byte-level BPE with the Whisper added tokens (<|endoftext|>, <|startoftranscript|>, <|en|> ... <|yue|>,
// <|translate|>, <|transcribe|>, <|startoflm|>, <|startofprev|>, <|nocaptions|>, <|notimestamps|>, <|0.00|> ... <|30.00|>).
// Behaves like transformers' WhisperTokenizer (tokenizers backend, v5) and is checked against it on more than 2000 strings
// (scripts/make_whisper_tokenizer_fixture.py, tests/test_whisper_tokenizer.cpp):
//   encode  added tokens in the text are matched literally first (leftmost, longest; special or not, so "<|0.00|>" typed in a text is one
//           token); the pieces between them are split with the plain GPT-2 pattern  's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
//           ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+  (digits are NOT split one by one, unlike io/tokenizer.h's SmolLM2 style), then merged by rank.
//           No normalisation. Invalid UTF-8 in the text is replaced by U+FFFD first, like Python's errors="replace".
//   decode  the bytes of all tokens are joined and decoded as UTF-8 ONCE (an invalid or cut sequence becomes U+FFFD, the maximal-subpart
//           rule of the WHATWG decoder that Rust's from_utf8_lossy and Python use), so a character split over two tokens decodes
//           properly; ids that are not in the vocabulary are dropped; "<|d+.dd|>" in the resulting text is removed (also without
//           skip_special_tokens, as transformers does); with skip_special_tokens the special added tokens are dropped, and a
//           prompt (text that starts with <|startofprev|>) is cut: everything before the first <|startoftranscript|>, or all of it
//           when there is none.
// Not implemented (a tokenizer.json that needs them is refused with a readable error): normalizers, add_prefix_space, other models
// than BPE, added tokens with lstrip / rstrip / single_word. The English spelling normalizer of the checkpoint (normalizer.json)
// is an evaluation helper and is not used. clean_up_tokenization_spaces is not applied: transformers v5 ignores it for BPE
// tokenizers too, and openai/whisper never did.
//
// Everything that reads files is written for untrusted input: errors are std::runtime_error with the file and the reason; sizes
// are bounded (ids below 4M), nothing is read out of bounds and the BPE is O(n log n) in the length of a word.
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aic::io {

class WhisperTokenizer {
 public:
  // dir: tokenizer.json when present (vocab, merges, added tokens and their special flags), else vocab.json + merges.txt, with
  // added_tokens.json (+ tokenizer_config.json "added_tokens_decoder" for the special flags) when present.
  static WhisperTokenizer from_dir(const std::string& dir);
  static WhisperTokenizer from_tokenizer_json(const std::string& tokenizer_json);
  // added_tokens_json: {"<|endoftext|>": 50257, ...} or empty; tokenizer_config_json: for "added_tokens_decoder" or empty
  // (without flags every added token is special except the timestamps "<|d+.dd|>").
  static WhisperTokenizer from_files(const std::string& vocab_json, const std::string& merges_txt, const std::string& added_tokens_json = "",
                                     const std::string& tokenizer_config_json = "");

  std::vector<int> encode(const std::string& text) const;  // tokenizer.encode(text, add_special_tokens=False)
  std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const;
  // The joined bytes of the tokens (after skip / prompt stripping), before the UTF-8 repair and the timestamp removal: what a
  // streaming reader needs to cut at a character boundary.
  std::string decode_bytes(const std::vector<int>& ids, bool skip_special_tokens = false) const;

  int token_id(const std::string& token) const;  // -1 if the token is unknown (added tokens included)
  const std::string& token_text(int id) const;   // the token as written in the vocabulary ("" if unknown)
  bool is_special(int id) const;                 // a special added token
  bool known(int id) const { return id >= 0 && static_cast<size_t>(id) < present_.size() && present_[static_cast<size_t>(id)]; }
  int vocab_size() const { return static_cast<int>(present_.size()); }  // highest id + 1 (added tokens included)
  size_t merge_count() const { return merges_.size(); }

  // Pieces of the GPT-2 pre-tokenizer (byte ranges of valid UTF-8 text); exposed for tests.
  static std::vector<std::pair<size_t, size_t>> pretokenize(const std::string& valid_utf8);
  static std::string utf8_lossy(const std::string& bytes);        // invalid sequences -> U+FFFD (maximal subparts)
  // vocab.json text of a merge-free byte-level vocabulary: the 256 byte symbols with id = byte value. Used to build self-contained
  // test models (a real Whisper vocabulary has 50257 such tokens; the added tokens follow them).
  static std::string byte_level_vocab_json();
  static std::string strip_timestamps(const std::string& text);   // removes every "<|d+.d+|>" (d: Unicode decimal digit)

 private:
  struct Added { std::string content; int id = -1; bool special = false; };
  struct Merge { int rank = 0, merged = 0; };
  struct TrieNode { int child[256]; int token = -1; TrieNode() { for (int& c : child) c = -1; } };
  static WhisperTokenizer build(const std::vector<std::pair<std::string, int>>& vocab, const std::vector<std::pair<std::string, std::string>>& merges,
                                std::vector<Added> added);
  void bpe_word(const unsigned char* p, size_t n, std::vector<int>& out) const;
  size_t match_added(const std::string& s, size_t at, int& id) const;  // length of the longest added token at `at` (0: none)

  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;   // as written
  std::vector<std::string> bytes_;         // per id: the bytes the token stands for
  std::vector<char> present_, special_;
  std::unordered_map<unsigned long long, Merge> merges_;  // (left << 32 | right) -> rank, merged id
  int byte_id_[256];
  std::vector<TrieNode> trie_;
  int prompt_id_ = -1, sot_id_ = -1;
};

}  // namespace aic::io
