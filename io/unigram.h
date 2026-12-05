#pragma once
// SentencePiece-Unigram tokenizer of the XLM-R family (paraphrase-multilingual-MiniLM-L12-v2, multilingual-e5-small, ...),
// built from nothing but the model's tokenizer.json, and written to give exactly the ids Hugging Face's Rust `tokenizers`
// gives for the same file:
//   added tokens (<s>, </s>, <mask>, ... matched literally in the text) -> normalizer (sentencepiece "Precompiled" charsmap,
//   applied per extended grapheme cluster like the Rust crate, optionally followed by Replace(" {2,}" -> " "))
//   -> Metaspace (spaces become U+2581, optional prefix, split before every U+2581) -> Unigram best path (Viterbi, unknown
//   characters fused) -> post-processor template (<s> $A </s>).
// Supported tokenizer.json shapes: normalizer Precompiled | Sequence[Precompiled, Replace(" {2,}")] | null;
// pre_tokenizer Metaspace (add_prefix_space or prepend_scheme + split) | null; post_processor TemplateProcessing |
// RobertaProcessing | BertProcessing | null; decoder Metaspace | null; model Unigram (with unk_id, byte_fallback).
// Anything else throws std::runtime_error naming the unsupported part.
// The vocabulary (about 250k pieces) is never parsed into a JSON tree: the file is scanned and the pieces go straight into
// one byte blob with a sorted index (see from_dir). Measured on a synthetic 250,002 piece file: about 0.1 s to load and about
// 7 MB beyond the file text (which is held only while parsing), for the 9 MB compact and the 17 MB pretty-printed shape alike.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace aic::io {

// True when dir/tokenizer.json exists and its model.type is "Unigram". Reads only the part of the file that precedes the
// model object (a few hundred KB for XLM-R), never the whole vocabulary.
bool is_unigram_dir(const std::string& dir);

// Standard base64 (RFC 4648, padding optional). Throws std::runtime_error on any other character.
std::string base64_decode(std::string_view in);

// sentencepiece's precompiled_charsmap: u32 trie size (little endian), darts-clone double-array units, then NUL-separated
// replacement strings. Behaves like the Rust crate spm_precompiled that Hugging Face uses.
class CharsMap {
 public:
  explicit CharsMap(std::string_view blob);  // throws std::runtime_error when the blob is truncated or the pool is not UTF-8
  // Value stored for the SHORTEST key that is a prefix of `key` (the Rust crate uses results[0], not the longest match).
  bool first_prefix_value(std::string_view key, uint32_t* value) const;
  // Replacement text of that rule (a view into the pool; may be empty = delete); false when no rule matches.
  bool transform(std::string_view chunk, std::string_view* replacement) const;
  // Applies transform per extended grapheme cluster (clusters under 6 bytes whole, longer ones per character).
  std::string normalize(std::string_view utf8) const;
  size_t trie_units() const { return units_.size(); }

 private:
  std::vector<uint32_t> units_;
  std::string pool_;
};

// Byte ends of the extended grapheme clusters (UAX #29 with GB9c) of valid UTF-8 text, as unicode-segmentation 1.13 cuts them.
std::vector<size_t> grapheme_cluster_ends(std::string_view utf8);

class UnigramTokenizer {
 public:
  // Reads dir/tokenizer.json only. Throws std::runtime_error when it is missing, malformed or uses an unsupported part.
  static UnigramTokenizer from_dir(const std::string& dir);
  static UnigramTokenizer from_json(std::string_view tokenizer_json);

  // Ids without special tokens: exactly Hugging Face encode(text, add_special_tokens=False) with truncation disabled.
  // Invalid UTF-8 in `text` is read as U+FFFD (Python str cannot hold it, so HF never sees it).
  std::vector<int> encode(const std::string& text) const;
  // <s> ids </s> (the post-processor template), the ids cut so that the total is <= max_len and </s> is kept; like HF with
  // truncation max_length=max_len and add_special_tokens=True. max_len must leave room for the template's special tokens.
  std::vector<int> encode_for_model(const std::string& text, int max_len) const;
  // Metaspace decode like HF decode(ids, skip_special_tokens): ids outside the vocabulary are dropped, special tokens
  // (<s>, </s>, <pad>, <unk>, <mask>) are skipped unless skip_special_tokens is false.
  std::string decode(const std::vector<int>& ids, bool skip_special_tokens = true) const;
  // The normalizer alone (added tokens are not looked for), for tests and debugging.
  std::string normalize(const std::string& text) const;

  int vocab_size() const;   // number of ids: vocabulary entries, or past the last added token when that is larger
  int cls_id() const;       // <s>, -1 when the file has none
  int sep_id() const;       // </s>
  int pad_id() const;       // <pad>
  int unk_id() const;       // model.unk_id, -1 when null
  int truncation_max_length() const;  // truncation.max_length of the file (128 in the XLM-R files), 0 when null

  struct Impl;

 private:
  explicit UnigramTokenizer(std::shared_ptr<const Impl> p) : p_(std::move(p)) {}
  std::shared_ptr<const Impl> p_;
};

}  // namespace aic::io
