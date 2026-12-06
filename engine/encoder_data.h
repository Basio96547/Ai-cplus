#pragma once
// Data side of encoder fine-tuning (engine/encoder_train.h): the file formats, the tokenizer for both BERT families, the alignment
// of word-level NER tags to sub-word tokens, and the metrics. UI-free, no OpenCL, no model needed: everything here is plain C++ so
// the parsers can be fuzzed and unit-tested on any machine.
//
// File formats (UTF-8, LF or CRLF, an optional BOM on the first line):
//   classification   label<TAB>text                          one example per line; lines without a TAB or with an empty label are skipped
//   NER (CoNLL)      token<TAB>tag                           one token per line, a blank line ends a sentence; "-DOCSTART-" lines are
//                                                            skipped; a space instead of the TAB is accepted when the line has no TAB.
//                                                            A non-blank line without a tag throws (silently dropping it would shift
//                                                            every following tag).
//   contrastive      anchor<TAB>positive[<TAB>hard negative] the third column is either on every usable row or on none
// A hostile file can only make a parser throw std::runtime_error (with the line number) or yield fewer rows: no parser reads past its
// input, none loops, and every line is bounded by kMaxLineBytes.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "io/unigram.h"
#include "io/wordpiece.h"

namespace aic::engine {

constexpr size_t kMaxLineBytes = 1 << 20;        // a longer line is a malformed file, not text
constexpr size_t kMaxFileBytes = size_t{1} << 30;  // read_text_file refuses larger files

std::string read_text_file(const std::string& path);  // throws std::runtime_error (cannot open / too large)

struct ParseStats {
  size_t lines = 0;    // physical lines seen
  size_t skipped = 0;  // lines ignored (no TAB, empty label, DOCSTART, ...)
};

struct ClsRow { std::string label, text; };
std::vector<ClsRow> parse_cls_tsv(std::string_view data, ParseStats* stats = nullptr);

struct NerSentence { std::vector<std::string> words, tags; };
std::vector<NerSentence> parse_ner_conll(std::string_view data, ParseStats* stats = nullptr);

struct PairRow { std::string anchor, positive, negative; };
// has_negatives: true when every row has a hard negative. Throws when only some rows do.
std::vector<PairRow> parse_pair_tsv(std::string_view data, bool* has_negatives, ParseStats* stats = nullptr);

// ---- tokenizer ---------------------------------------------------------------------------------------------------------------
// The tokenizer of a model folder: SentencePiece-Unigram (XLM-R: multilingual-e5-small, multilingual MiniLM) or WordPiece (BERT,
// MARBERT, MiniLM-L6, ...), chosen by what the folder holds.
class TextTokenizer {
 public:
  static TextTokenizer from_dir(const std::string& dir);  // throws std::runtime_error when neither is present
  std::vector<int> encode(const std::string& text) const;                      // no special tokens
  std::vector<int> encode_for_model(const std::string& text, int max_len) const;  // <s>/[CLS] ... </s>/[SEP], at most max_len
  int cls_id() const { return cls_; }
  int sep_id() const { return sep_; }
  int vocab_size() const;
  bool unigram() const { return std::holds_alternative<io::UnigramTokenizer>(t_); }

 private:
  explicit TextTokenizer(std::variant<io::UnigramTokenizer, io::WordPieceTokenizer> t);
  std::variant<io::UnigramTokenizer, io::WordPieceTokenizer> t_;
  int cls_ = -1, sep_ = -1;
};

// Splits on ASCII / Unicode-agnostic whitespace (space, tab, CR, LF, VT, FF) only: the words of a sentence given as plain text.
std::vector<std::string> split_words(std::string_view text);

// ---- NER alignment -------------------------------------------------------------------------------------------------------------
// One sentence as the encoder sees it: [CLS] pieces of word 1, pieces of word 2, ... [SEP]. Only the FIRST piece of a word carries
// the word's tag; continuation pieces, [CLS], [SEP] and padding get -1, which the loss ignores. A word that produces no piece (the
// normaliser removed all of it) has first_tok -1. When the sentence is longer than seq the ids are cut like HF truncation: the word
// that does not fit completely keeps the pieces that do, later words get first_tok -1.
struct EncodedNer {
  std::vector<int> ids;       // tokens, <= seq
  std::vector<int> labels;    // per token: tag id of a first piece, else -1 (same length as ids)
  std::vector<int> first_tok; // per word: index of its first piece in ids, or -1 (dropped / truncated)
};
// tag_ids: one id per word (>= 0), or nullptr when predicting. seq >= 3.
EncodedNer encode_ner(const TextTokenizer& tok, const std::vector<std::string>& words, const std::vector<int>* tag_ids, int seq);

// ---- metrics ---------------------------------------------------------------------------------------------------------------------
struct SpanScore { double precision = 0, recall = 0, f1 = 0; size_t gold = 0, predicted = 0, correct = 0; };
// Entity-level micro precision / recall / F1 over sentences of tags (BIO / BIOES or plain class names: "B-PER" "I-PER" "O"). A span is
// a maximal run of one type, started by B-/S-/U- or a type change; exact match of start, end and type counts.
SpanScore span_f1(const std::vector<std::vector<std::string>>& gold, const std::vector<std::vector<std::string>>& pred);

// Softmax of one row of logits in double (stable).
std::vector<double> softmax_row(const float* logits, size_t n);

// In-batch InfoNCE of L2-normalised vectors on the host, the same value as Graph::info_nce / info_nce_bank:
// a, p: [n][d]; neg: [m][d] or empty. One-sided (anchor -> positives + negatives) when neg is non-empty or symmetric is false.
double info_nce_host(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& p, const std::vector<std::vector<float>>& neg, double temperature, bool symmetric);

double current_peak_mb();  // peak resident memory of this process (VmHWM), 0 when unknown

// Small deterministic generator (SplitMix64): shuffles and splits depend on the seed only, never on global state.
struct Rng {
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next();
  size_t below(size_t n) { return n ? static_cast<size_t>(next() % n) : 0; }
  void shuffle(std::vector<size_t>& v) { for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(i)]); }
  uint64_t s;
};

}  // namespace aic::engine
