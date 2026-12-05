#pragma once
// Tokenizer of the ESM family: ESM-2 / ESM-1b protein models (one token per amino acid) and InstaDeep's Nucleotide
// Transformer (6-mer DNA tokens). Both ship a plain `vocab.txt` (one token per line, the line number is the id) that
// transformers' `EsmTokenizer` reads; this class reproduces that tokenizer exactly:
//
//   * every vocabulary entry is a "no split" token. The text is cut along the entries by transformers' `Trie.split`
//     (greedy, longest match first, left to right): "ACGTACGTAC" with a 6-mer vocabulary becomes ACGTAC + G + T + A + C,
//     so the DNA models need no special code, only their vocabulary,
//   * what lies between matches is split on whitespace and every word is looked up (a word that is not in the
//     vocabulary, even a run of several unknown letters, becomes ONE <unk>; lower case letters are not folded),
//   * `<cls>` is put in front and `<eos>` behind (add_special_tokens),
//   * truncation (`truncation=True, max_length=M`) cuts residues from the end so that the row, specials included, has
//     at most M tokens; the specials stay.
//
// The matching loop is a line-by-line port of transformers' Trie (quirks of its partial-match bookkeeping included) so the
// result is identical even for odd vocabularies; tests/test_esm_tokenizer.cpp compares against the real EsmTokenizer.
#include <string>
#include <unordered_map>
#include <vector>

namespace aic::io {

class EsmTokenizer {
 public:
  // vocab.txt: one token per line. Lines are stripped like Python's str.strip(); at most 1<<20 tokens of at most 64
  // characters. <cls>, <pad>, <eos>, <unk> and <mask> must be present. Throws std::runtime_error otherwise.
  static EsmTokenizer from_file(const std::string& vocab_path);
  static EsmTokenizer from_dir(const std::string& dir);  // dir/vocab.txt
  static EsmTokenizer from_text(const std::string& vocab_text);
  static EsmTokenizer from_tokens(const std::vector<std::string>& tokens);

  int vocab_size() const { return static_cast<int>(tokens_.size()); }
  int cls_id() const { return cls_; }
  int pad_id() const { return pad_; }
  int eos_id() const { return eos_; }
  int unk_id() const { return unk_; }
  int mask_id() const { return mask_; }
  const std::string& token(int id) const;  // throws for an id outside the vocabulary
  int id_of(const std::string& token) const;  // unk_id() if absent (like HF)

  // Surface tokens (HF `tokenize`).
  std::vector<std::string> tokenize(const std::string& text) const;
  // Ids (HF `encode`): with add_special_tokens <cls> ... <eos>; max_length > 0 truncates the row to at most max_length
  // tokens (specials included); 0 = no limit.
  std::vector<int> encode(const std::string& text, int max_length = 0, bool add_special_tokens = true) const;
  // Per vocabulary id: 1 for <cls>, <pad> and <eos>, the ids that are not part of the sequence itself (pooling skips them).
  std::vector<char> structural_ids() const;

 private:
  struct Node { std::unordered_map<char32_t, int> next; bool term = false; };
  void build(std::vector<std::string> tokens);
  std::vector<std::pair<size_t, size_t>> trie_split(const std::u32string& text) const;

  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int> id_;  // later duplicates win, like the Python dict
  std::vector<Node> trie_;                   // node 0 = root
  int cls_ = -1, pad_ = -1, eos_ = -1, unk_ = -1, mask_ = -1;
};

}  // namespace aic::io
