#pragma once
// CLIP's byte-level BPE tokenizer (openai/clip-vit-*, laion/CLIP-*, and every CLIPModel checkpoint of the hub), built to
// give exactly the ids of Hugging Face's CLIPTokenizer / the Rust `tokenizers` pipeline of its tokenizer.json:
//   1. added tokens (<|startoftext|>, <|endoftext|>) are cut out of the text literally: those with "normalized": false from
//      the raw text, the others from the normalised text, leftmost-longest, honouring lstrip / rstrip;
//   2. normalizer: NFC, every run of white space becomes one space, lower-casing (Rust's per-code-point rule, no final sigma);
//   3. pre-tokenizer: the regex <|startoftext|> | <|endoftext|> | 's 't 're 've 'm 'll 'd | \p{L}+ | \p{N} | [^\s\p{L}\p{N}]+
//      (the pieces between the matches, i.e. the spaces, are dropped; \p{L}, \p{N}, \s are measured on Rust's Oniguruma,
//      io/clip_tables.inc, scripts/gen_clip_tables.py);
//   4. every piece is mapped byte by byte to GPT-2's printable symbols, the last symbol gets the "</w>" end-of-word suffix,
//      and BPE merges (lowest rank first, leftmost on ties, as Rust's Word::merge_all) turn the symbols into ids. A symbol
//      that is not in the vocabulary becomes <|endoftext|> (the unk token), one id per symbol (fuse_unk = false).
// encode_for_model adds the post-processor's <|startoftext|> ... <|endoftext|> and truncates to max_len on the right
// keeping the closing <|endoftext|> (what tokenizer(text, truncation=True, max_length=77) does).
//
// Files: vocab.json + merges.txt (always on the hub) and, when present, tokenizer.json, which only supplies the added-token
// flags (and the vocabulary itself when vocab.json is missing). A tokenizer.json whose normalizer, pre-tokenizer or model is
// not the CLIP one is refused with a readable error instead of being tokenized differently.
// Invalid UTF-8 in the input is read as U+FFFD, as Python's errors="replace" would.
// Everything that parses a file treats it as untrusted: sizes and ids are bounded, errors throw std::runtime_error.
// With real pretrained vocabularies nothing here was checked (huggingface.co is not reachable from the build machine): the
// differential tests use tokenizers trained on small corpora with the real library as the reference.
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace aic::io {

class ClipTokenizer {
 public:
  // dir holds vocab.json + merges.txt, or tokenizer.json alone; tokenizer.json (when present) adds the token flags.
  static ClipTokenizer from_dir(const std::string& dir);
  // tokenizer_json may be empty. Without it the two special tokens are matched before normalisation (the flags of the
  // CLIPTokenizer class of transformers 5; the hub's tokenizer.json files say "normalized": true instead).
  static ClipTokenizer from_texts(const std::string& vocab_json, const std::string& merges_txt, const std::string& tokenizer_json = "");

  // Ids of `text` without the surrounding <|startoftext|> / <|endoftext|> (literal special tokens in the text keep their id).
  std::vector<int> encode(const std::string& text) const;
  // <|startoftext|> ids <|endoftext|>, cut from the right to at most max_len ids (the closing token stays). max_len < 2
  // returns just the two special tokens' prefix that fits (max_len 1: [bos]; 0: nothing).
  std::vector<int> encode_for_model(const std::string& text, int max_len) const;
  // Text of the ids as CLIPTokenizer.decode: byte symbols mapped back, "</w>" -> space, trimmed. Special tokens are
  // dropped when skip_special is true; unknown ids are skipped.
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;

  int vocab_size() const;  // largest id + 1 (what the token embedding table must hold)
  int bos_id() const;      // <|startoftext|>, -1 when absent
  int eos_id() const;      // <|endoftext|>, -1 when absent
  int unk_id() const;      // the model's unk token, -1 when absent
  std::string id_to_token(int id) const;  // "" for an unknown id

  struct Impl;  // opaque; public so that the loader's helpers can name it

 private:
  explicit ClipTokenizer(std::shared_ptr<const Impl> p) : impl_(std::move(p)) {}
  std::shared_ptr<const Impl> impl_;
};

// True when `dir` looks like a CLIP tokenizer folder (vocab.json + merges.txt whose merges are "</w>" style, or a tokenizer.json
// with a BPE model whose end_of_word_suffix is "</w>"). Never throws.
bool is_clip_tokenizer_dir(const std::string& dir);

}  // namespace aic::io
