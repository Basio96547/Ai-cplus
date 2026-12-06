// aic:cpu-only  (input parsing of the esm-* commands: no OpenCL, linked into the CPU test suite)
#include "engine/esm_data.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace aic::engine {

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

std::string squeeze(const std::string& s) {  // drops white space
  std::string out;
  for (char c : s) if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
  return out;
}

double parse_value(const std::string& s, const std::string& where) {
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(v)) fail(where + ": \"" + s + "\" is not a finite number");
  return v;
}

}  // namespace

std::string read_esm_text_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<EsmRecord> parse_esm_records(const std::string& text, const std::string& where, bool labelled) {
  std::vector<EsmRecord> recs;
  std::vector<std::string> lines;
  {
    size_t i = 0;
    while (i <= text.size()) {
      size_t j = text.find('\n', i);
      if (j == std::string::npos) j = text.size();
      std::string l = text.substr(i, j - i);
      if (!l.empty() && l.back() == '\r') l.pop_back();
      lines.push_back(std::move(l));
      i = j + 1;
    }
  }
  auto at_line = [&](size_t n) { return where + ":" + std::to_string(n); };
  size_t first = 0;
  while (first < lines.size() && squeeze(lines[first]).empty()) ++first;
  const bool fasta = first < lines.size() && !lines[first].empty() && lines[first][0] == '>';
  auto push = [&](EsmRecord r, size_t at) {
    if (r.seq.empty()) fail(at_line(at) + ": empty sequence");
    if (recs.size() >= kEsmMaxRecords) fail(where + ": more than " + std::to_string(kEsmMaxRecords) + " sequences");
    if (r.name.empty()) r.name = "seq" + std::to_string(recs.size() + 1);
    recs.push_back(std::move(r));
  };
  size_t line_no = 0;
  if (fasta) {
    EsmRecord cur;
    size_t cur_line = 0;
    bool open = false;
    for (const std::string& l : lines) {
      ++line_no;
      if (!l.empty() && l[0] == '>') {
        if (open) push(std::move(cur), cur_line);
        cur = EsmRecord();
        open = true;
        cur_line = line_no;
        std::istringstream h(l.substr(1));
        h >> cur.name;
        if (labelled) {
          h >> cur.label;
          if (cur.label.empty()) fail(at_line(line_no) + ": the header needs a label after the name (\">name label\")");
        }
      } else if (open) {
        cur.seq += squeeze(l);
        if (cur.seq.size() > kEsmMaxSeqChars) fail(at_line(cur_line) + ": sequence longer than " + std::to_string(kEsmMaxSeqChars) + " letters");
      } else if (!squeeze(l).empty()) {
        fail(at_line(line_no) + ": sequence text before the first \">\" header");
      }
    }
    if (open) push(std::move(cur), cur_line);
  } else {
    for (const std::string& l : lines) {
      ++line_no;
      if (squeeze(l).empty() || l[0] == '#') continue;
      EsmRecord r;
      const size_t tab = l.rfind('\t');
      if (tab == std::string::npos) {
        if (labelled) fail(at_line(line_no) + ": expected \"label<TAB>sequence\"");
        r.seq = squeeze(l);
      } else {
        (labelled ? r.label : r.name) = l.substr(0, tab);
        r.seq = squeeze(l.substr(tab + 1));
        if (labelled && r.label.empty()) fail(at_line(line_no) + ": empty label");
      }
      if (r.seq.size() > kEsmMaxSeqChars) fail(at_line(line_no) + ": sequence longer than " + std::to_string(kEsmMaxSeqChars) + " letters");
      push(std::move(r), line_no);
    }
  }
  if (recs.empty()) fail(where + ": no sequences found");
  return recs;
}

std::vector<EsmRecord> read_esm_records(const std::string& path, bool labelled) { return parse_esm_records(read_esm_text_file(path), path, labelled); }

void encode_esm_labels(const std::vector<EsmRecord>& recs, HeadTask task, const std::string& where, EsmEmbeddingSet& set) {
  set.y.assign(recs.size(), 0.0f);
  if (task == HeadTask::Regress) {
    for (size_t i = 0; i < recs.size(); ++i) set.y[i] = static_cast<float>(parse_value(recs[i].label, where + " row " + std::to_string(i + 1)));
    set.classes.clear();
    return;
  }
  std::set<std::string> names;
  for (const EsmRecord& r : recs) names.insert(r.label);
  set.classes.assign(names.begin(), names.end());
  for (size_t i = 0; i < recs.size(); ++i) set.y[i] = static_cast<float>(std::lower_bound(set.classes.begin(), set.classes.end(), recs[i].label) - set.classes.begin());
}

std::string esm_sequence_digest(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  char buf[20];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

}  // namespace aic::engine
