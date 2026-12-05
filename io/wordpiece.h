#pragma once
// BERT WordPiece tokenizer (bert-base-uncased, all-MiniLM-L6, DistilBERT, BERT-tiny, MARBERT, CAMeLBERT, ...).
// Built to give exactly the ids Hugging Face's Rust `tokenizers` / BertTokenizerFast give.
//
// Loads tokenizer.json (preferred) or, when there is none, vocab.txt + tokenizer_config.json (do_lower_case,
// strip_accents, tokenize_chinese_chars, the special-token names), the way transformers builds a BertTokenizerFast.
// Pipeline, per tokenizer.json:
//   1. added/special tokens ([MASK], [CLS], ...) are cut out of the raw text literally (those with "normalized": false
//      before normalisation, the others after it), leftmost-longest, with lstrip / rstrip;
//   2. normalizer: BertNormalizer (clean_text, handle_chinese_chars, strip_accents, lowercase) or a null / Sequence of
//      BertNormalizer, NFD, NFC, Lowercase, StripAccents, Strip. Unicode data is in wordpiece_tables.inc, measured on
//      the Rust tokenizers by scripts/gen_wordpiece_tables.py (it is older than Python's unicodedata in places);
//   3. pre-tokenizer BertPreTokenizer: split on White_Space, isolate ASCII punctuation and Unicode P*;
//   4. WordPiece: greedy longest-match-first with the "##" prefix; a word with an unmatched piece, or longer than
//      max_input_chars_per_word characters, becomes one [UNK].
// Invalid UTF-8 in the input is read as U+FFFD (one per maximal bad subpart, like Python's errors="replace").
//
// Not supported, and reported with a readable error that names it: normalizers other than the ones above (NFKC, NFKD,
// Replace, Prepend, ...), pre-tokenizers other than BertPreTokenizer, added tokens with "single_word": true, models other
// than WordPiece. "truncation" / "padding" of tokenizer.json are not applied (callers pass max_len explicitly;
// declared_max_len() returns what the file declares). A post_processor other than TemplateProcessing / BertProcessing
// makes only encode_for_model fail.
// With real pretrained weights nothing here was checked: tests use tokenizers trained on small corpora.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aic::io {

class WordPieceTokenizer {
 public:
  // dir holds tokenizer.json (model type WordPiece) or vocab.txt [+ tokenizer_config.json]. Throws std::runtime_error.
  static WordPieceTokenizer from_dir(const std::string& dir);
  // tokenizer_config_json (optional) only supplies the names of the special tokens (cls_token, sep_token, pad_token, mask_token).
  static WordPieceTokenizer from_tokenizer_json(const std::string& json_text, const std::string& tokenizer_config_json = "");
  // tokenizer_config_json may be empty (then: do_lower_case true, standard BERT special tokens).
  static WordPieceTokenizer from_vocab_txt(const std::string& vocab_txt, const std::string& tokenizer_config_json = "");

  // Ids of `text` without [CLS]/[SEP] (a literal "[MASK]" in the text is still its id, as in Hugging Face).
  std::vector<int> encode(const std::string& text) const;
  // [CLS] ids [SEP] (the post_processor template), ids cut from the right so the total is <= max_len and the closing
  // [SEP] stays. When max_len is smaller than the special tokens alone, only the special tokens are returned.
  std::vector<int> encode_for_model(const std::string& text, int max_len) const;
  // Sentence pair: [CLS] a [SEP] b [SEP] with longest-first truncation; type_ids (optional) are the segment ids 0 / 1.
  std::vector<int> encode_pair_for_model(const std::string& a, const std::string& b, int max_len, std::vector<int>* type_ids = nullptr) const;
  // Text from ids like the WordPiece decoder of tokenizers ("##" pieces glued, clean-up of " ." " ," ...). Unknown ids
  // are skipped; special tokens too unless skip_special is false.
  std::string decode(const std::vector<int>& ids, bool skip_special = true) const;

  int vocab_size() const;  // largest id + 1 (what an embedding table must hold)
  int cls_id() const;      // -1 when absent
  int sep_id() const;
  int pad_id() const;
  int unk_id() const;
  int mask_id() const;
  int declared_max_len() const;  // "truncation": {"max_length"} of tokenizer.json, 0 when none
  std::string id_to_token(int id) const;  // "" for an unknown id

 struct Impl;  // opaque; public only so that the loader's helpers can name it

 private:
  explicit WordPieceTokenizer(std::shared_ptr<const Impl> p) : impl_(std::move(p)) {}
  std::shared_ptr<const Impl> impl_;
};

// True when `dir` is a WordPiece model folder: tokenizer.json whose model is WordPiece, or vocab.txt without tokenizer.json.
// Never throws (an unreadable file is "no").
bool is_wordpiece_dir(const std::string& dir);

// Building blocks, exposed for tests. Code points are char32_t, text is UTF-8 unless stated.
namespace wp {
std::u32string utf8_to_u32(const std::string& s);   // invalid bytes -> U+FFFD (WHATWG maximal-subpart rule)
std::string u32_to_utf8(const std::u32string& s);   // code points above U+10FFFF or surrogates are written as U+FFFD
void append_utf8(std::string& out, char32_t c);
bool valid_utf8(const std::string& s);              // strict: no overlong forms, surrogates or code points above U+10FFFF
bool is_whitespace(char32_t c);   // White_Space, exactly Rust's char::is_whitespace
bool is_bert_punct(char32_t c);   // ASCII punctuation (all printable non-alphanumeric) or Unicode P* (Rust tables)
bool is_removed_control(char32_t c);  // clean_text deletes it (U+0000, U+FFFD, controls/format/private use; not \t \n \r)
bool is_cjk(char32_t c);          // handle_chinese_chars ranges
bool is_strip_mark(char32_t c);   // removed by BertNormalizer's strip_accents after NFD (nonspacing marks)
bool is_mark(char32_t c);         // removed by the stand-alone StripAccents normalizer (nonspacing, spacing and enclosing marks)
std::u32string nfd(const std::u32string& s);
std::u32string nfc(const std::u32string& s);
std::u32string lowercase(const std::u32string& s);  // per code point, no final-sigma rule (like Rust)
}  // namespace wp

}  // namespace aic::io
