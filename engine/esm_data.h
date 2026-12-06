#pragma once
// Reading of the sequence files of the esm-* commands (FASTA or one record per line) and of their labels. Input comes from
// users and downloads, so every limit is explicit and every error names the file and line. CPU only.
//
//   FASTA   ">name" or, for labelled data, ">name label"; the sequence may span several lines
//   lines   "sequence"  |  "name<TAB>sequence"  |  (labelled) "label<TAB>sequence"; empty lines and lines starting with '#' are skipped
// White space inside a sequence is dropped. Empty sequences, sequences longer than kEsmMaxSeqChars letters and more than
// kEsmMaxRecords records are refused.
#include <string>
#include <vector>

#include "engine/esm_head.h"

namespace aic::engine {

constexpr size_t kEsmMaxSeqChars = size_t(1) << 24;
constexpr size_t kEsmMaxRecords = size_t(1) << 24;

struct EsmRecord { std::string name, label, seq; };

// `where` names the source in error messages (a path). Throws std::runtime_error.
std::vector<EsmRecord> parse_esm_records(const std::string& text, const std::string& where, bool labelled);
std::vector<EsmRecord> read_esm_records(const std::string& path, bool labelled);
std::string read_esm_text_file(const std::string& path);   // whole file; throws when it cannot be opened

// Labels -> set.y (class indices into the sorted class names, or numbers) and set.classes. Throws for a non-numeric
// regression label.
void encode_esm_labels(const std::vector<EsmRecord>& records, HeadTask task, const std::string& where, EsmEmbeddingSet& set);

// FNV-1a 64 of a sequence as 16 hex digits: names the rows of cached embeddings.
std::string esm_sequence_digest(const std::string& seq);

}  // namespace aic::engine
