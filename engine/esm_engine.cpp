// aic:cpu-only  (device-independent ESM core: linked into the CPU test suite; the OpenCL backend is engine/esm_embed.cpp)
#include "engine/esm_engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <unordered_map>

#include "io/json.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("esm: " + what); }

class CpuDevice : public EsmDevice {
 public:
  explicit CpuDevice(Program p) : ex_(std::move(p)) {}
  void set_param(int node, const Tensor& t) override { ex_.param(node) = t; }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::memcpy(t.data(), ex_.value(node), t.numel() * sizeof(float));
    return t;
  }
  Tensor read_rows(int node, int64_t row0, int64_t rows) override {
    const auto& s = ex_.program().graph.node(node).shape;
    if (s.size() != 2 || row0 < 0 || rows < 0 || row0 + rows > s[0]) fail("read_rows outside the tensor");
    Tensor t({std::max<int64_t>(rows, 1), s[1]});
    std::memcpy(t.data(), ex_.value(node) + static_cast<size_t>(row0 * s[1]), static_cast<size_t>(rows * s[1]) * sizeof(float));
    return t;
  }
 private:
  Executor ex_;
};

// Upper-cases ASCII letters except inside <...> tokens such as <mask>.
std::string fold_case(const std::string& s) {
  std::string out = s;
  for (size_t i = 0; i < s.size();) {
    if (s[i] == '<') {
      const size_t j = s.find('>', i);
      if (j != std::string::npos && j - i <= 16) {
        bool token = j > i + 1;
        for (size_t k = i + 1; k < j; ++k) token = token && ((s[k] >= 'a' && s[k] <= 'z') || (s[k] >= '0' && s[k] <= '9') || s[k] == '_');
        if (token) { i = j + 1; continue; }
      }
    }
    if (s[i] >= 'a' && s[i] <= 'z') out[i] = static_cast<char>(s[i] - 'a' + 'A');
    ++i;
  }
  return out;
}

}  // namespace

EsmBackend esm_cpu_backend() {
  EsmBackend b;
  b.name = "cpu";
  b.align_floats = 16;
  b.make = [](Program p) { return std::unique_ptr<EsmDevice>(new CpuDevice(std::move(p))); };
  return b;
}

std::vector<EsmMutation> parse_esm_mutations(const std::string& spec) {
  std::vector<EsmMutation> out;
  size_t i = 0;
  while (i <= spec.size()) {
    size_t j = spec.find_first_of(":,; ", i);
    if (j == std::string::npos) j = spec.size();
    const std::string one = spec.substr(i, j - i);
    i = j + 1;
    if (one.empty()) continue;
    if (one.size() < 3) fail("mutation \"" + one + "\" is not of the form A123G");
    EsmMutation m;
    m.wt = one.front();
    m.mut = one.back();
    const std::string digits = one.substr(1, one.size() - 2);
    if (digits.empty() || digits.size() > 7 || digits.find_first_not_of("0123456789") != std::string::npos) fail("mutation \"" + one + "\": the position must be a number (1-based)");
    m.pos = std::stoi(digits);
    if (m.pos < 1) fail("mutation \"" + one + "\": positions start at 1");
    if (!std::isalpha(static_cast<unsigned char>(m.wt)) || !std::isalpha(static_cast<unsigned char>(m.mut))) fail("mutation \"" + one + "\": residues must be letters");
    m.wt = static_cast<char>(std::toupper(static_cast<unsigned char>(m.wt)));
    m.mut = static_cast<char>(std::toupper(static_cast<unsigned char>(m.mut)));
    out.push_back(m);
  }
  if (out.empty()) fail("empty mutation list");
  return out;
}

// ---- engine -------------------------------------------------------------------------------------------------------

struct EsmEngine::Impl {
  std::string dir;
  nn::EsmConfig cfg;
  io::EsmTokenizer tok;
  std::unique_ptr<nn::EsmWeights> weights;
  EsmBackend backend;
  EsmOptions opt;
  std::vector<char> structural;
  int max_tokens = 0;
  std::vector<int> bucket_lens;
  Stats stats;

  struct Slot {
    int seq = 0, batch = 0;
    bool lm = false;
    nn::EsmConfig cfg;
    nn::EsmModel model;
    std::unique_ptr<EsmDevice> dev;
    size_t bytes = 0;
    uint64_t used = 0;
  };
  std::map<int, std::unique_ptr<Slot>> slots;  // key: seq * 2 + lm
  uint64_t clock = 0;

  Impl(const std::string& d, EsmBackend b, EsmOptions o)
      : dir(d), cfg(nn::read_esm_config(d)), tok(io::EsmTokenizer::from_dir(d)), backend(std::move(b)), opt(std::move(o)) {
    if (!backend.make) fail("no backend");
    check_vocabulary();
    if (cfg.token_dropout && tok.mask_id() != cfg.mask_id) fail("config.json mask_token_id " + std::to_string(cfg.mask_id) + " is not the id of <mask> in vocab.txt (" + std::to_string(tok.mask_id()) + ")");
    if (!cfg.rotary && tok.pad_id() != cfg.pad_id) fail("config.json pad_token_id " + std::to_string(cfg.pad_id) + " is not the id of <pad> in vocab.txt (" + std::to_string(tok.pad_id()) + ")");
    weights = std::make_unique<nn::EsmWeights>(d + "/model.safetensors", cfg);
    {  // every tensor the configuration asks for must exist with the right shape BEFORE a graph / device buffers are sized from it
      nn::EsmConfig probe = cfg;
      probe.batch = 1;
      probe.seq = 4;
      probe.lm_rows = weights->has_lm_head() ? 1 : 0;
      const nn::EsmModel m = nn::build_esm(probe);
      for (const auto& [name, id] : m.params) weights->check(name, m.g.node(id).shape);
    }
    structural = tok.structural_ids();
    structural.resize(static_cast<size_t>(cfg.vocab), 0);
    if (opt.rows < 3) fail("rows must be at least 3");
    const int hard = cfg.hard_max_tokens();
    if (opt.max_tokens > hard)
      fail("max_tokens " + std::to_string(opt.max_tokens) + " exceeds the " + std::to_string(hard) +
           (cfg.rotary ? " positions one attention kernel handles per row" : " absolute positions of the model (max_position_embeddings " + std::to_string(cfg.max_pos) + " minus the padding offset)"));
    max_tokens = opt.max_tokens > 0 ? opt.max_tokens : cfg.max_tokens();
    if (max_tokens < tok.num_specials() + 1) fail("max_tokens must be at least " + std::to_string(tok.num_specials() + 1) + " (" + (tok.has_eos() ? "<cls>, one residue, <eos>" : "<cls> and one residue") + ")");
    if (opt.window_stride < 0) fail("window_stride must not be negative");
    if (opt.single_bucket) bucket_lens = {max_tokens};
    else {
      if (!opt.buckets.empty()) bucket_lens = opt.buckets;
      else { for (int l = 16; l < max_tokens; l *= 2) bucket_lens.push_back(l); }
      bucket_lens.erase(std::remove_if(bucket_lens.begin(), bucket_lens.end(), [&](int l) { return l < 3 || l > max_tokens; }), bucket_lens.end());
      bucket_lens.push_back(max_tokens);
      std::sort(bucket_lens.begin(), bucket_lens.end());
      bucket_lens.erase(std::unique(bucket_lens.begin(), bucket_lens.end()), bucket_lens.end());
    }
  }

  // The vocabulary and the embedding table must agree on every id the engine can feed. The NT v1 vocabulary lists <eos> and <bos>
  // behind the end of its 4105-row table (its tokenizer never emits them); control tokens like that are tolerated, any other token
  // without a row means vocab.txt belongs to another model. A text that spells such a token out is refused when it is encoded.
  void check_vocabulary() const {
    const int rows = cfg.vocab;
    for (int i = rows; i < tok.vocab_size(); ++i) {
      const std::string& t = tok.token(i);
      const bool control = t.size() >= 3 && t.front() == '<' && t.back() == '>';
      if (!control) fail("vocab.txt has " + std::to_string(tok.vocab_size()) + " tokens but the model's embedding table has " + std::to_string(rows) + " rows (token " + std::to_string(i) + " \"" + t + "\" has no row)");
    }
    const std::pair<const char*, int> needed[] = {{"<cls>", tok.cls_id()}, {"<pad>", tok.pad_id()}, {"<mask>", tok.mask_id()}, {"<unk>", tok.unk_id()}, {"the end token", tok.eos_id()}};
    for (const auto& [name, id] : needed)
      if (id >= rows) fail(std::string(name) + " is id " + std::to_string(id) + " in vocab.txt but the model's embedding table has only " + std::to_string(rows) + " rows");
  }

  // Token ids of a text without specials; a token that has no embedding row (see check_vocabulary) is refused by name.
  std::vector<int> encode_checked(const std::string& text) const {
    std::vector<int> t = tok.encode(prepare(text), 0, false);
    for (int id : t)
      if (id >= cfg.vocab) fail("the text contains the token " + tok.token(id) + " (id " + std::to_string(id) + "), which has no row in the model's embedding table of " + std::to_string(cfg.vocab) + " rows");
    return t;
  }

  // The row around residues [a, b): <cls> residues and, if the tokenizer uses one, the end token.
  std::vector<int> make_row(const std::vector<int>& t, int a, int b) const {
    std::vector<int> row;
    row.reserve(static_cast<size_t>(b - a) + 2);
    row.push_back(tok.cls_id());
    row.insert(row.end(), t.begin() + a, t.begin() + b);
    if (tok.has_eos()) row.push_back(tok.eos_id());
    return row;
  }

  int window_stride() const {
    const int W = max_tokens - tok.num_specials();
    return opt.window_stride > 0 ? std::min(opt.window_stride, W) : std::max(1, W / 2);
  }

  int bucket_for(size_t tokens) const {
    for (int l : bucket_lens) if (static_cast<size_t>(l) >= tokens) return l;
    fail("a row of " + std::to_string(tokens) + " tokens does not fit the longest bucket (" + std::to_string(bucket_lens.back()) + ")");
  }

  Slot& slot(int seq, bool lm) {
    const int key = seq * 2 + (lm ? 1 : 0);
    auto it = slots.find(key);
    if (it != slots.end()) { it->second->used = ++clock; return *it->second; }
    if (lm && !weights->has_lm_head()) fail("the checkpoint has no masked-LM head (lm_head.*): variant scoring needs an EsmForMaskedLM checkpoint");
    auto s = std::make_unique<Slot>();
    s->seq = seq;
    s->lm = lm;
    s->cfg = cfg;
    s->cfg.seq = seq;
    s->cfg.batch = std::max(1, opt.rows / seq);
    s->batch = s->cfg.batch;
    s->cfg.lm_rows = lm ? s->batch : 0;
    s->model = nn::build_esm(s->cfg);
    std::vector<int> keep = {s->model.pooled, s->model.hidden_out};
    if (s->model.logits >= 0) keep.push_back(s->model.logits);
    Program prog = compile(s->model.g, s->model.pooled, keep, backend.align_floats, false);
    // What the graph will hold on the device: a private copy of every weight (the programs cannot share parameter buffers) and
    // the planned activation arena. Older graphs are dropped BEFORE the device allocates, so the peak is the budget, not the
    // budget plus one graph.
    for (const auto& [name, id] : s->model.params) s->bytes += static_cast<size_t>(numel_of(s->model.g.node(id).shape)) * sizeof(float);
    s->bytes += prog.plan.arena_floats * sizeof(float);
    const size_t budget = opt.weight_budget_mb * (static_cast<size_t>(1) << 20);
    while (!slots.empty() && resident_bytes() + s->bytes > budget) {
      auto victim = slots.begin();
      for (auto i2 = slots.begin(); i2 != slots.end(); ++i2) if (i2->second->used < victim->second->used) victim = i2;
      slots.erase(victim);
    }
    s->dev = backend.make(std::move(prog));
    for (const auto& [name, id] : s->model.params) s->dev->set_param(id, weights->param(name, s->model.g.node(id).shape));
    s->used = ++clock;
    ++stats.graphs_built;
    Slot& ref = *slots.emplace(key, std::move(s)).first->second;
    stats.graphs_resident = slots.size();
    stats.resident_bytes = resident_bytes();
    stats.peak_resident_bytes = std::max(stats.peak_resident_bytes, stats.resident_bytes);
    return ref;
  }

  size_t resident_bytes() const {
    size_t total = 0;
    for (const auto& kv : slots) total += kv.second->bytes;
    return total;
  }

  struct RowOut { Tensor pooled, hidden, logits; };
  // Runs one batch (rows.size() <= slot.batch) and reads what is asked for.
  RowOut run_batch(Slot& s, const std::vector<std::vector<int>>& rows, nn::EsmPool pooling, const std::vector<int>& lm_sel, bool want_logits) {
    const nn::EsmInputs in = nn::esm_fill_inputs(s.cfg, weights->tables(), structural, rows, pooling, lm_sel);
    const auto t0 = std::chrono::steady_clock::now();
    s.dev->set_input(s.model.emb, in.emb);
    s.dev->set_input(s.model.lens, in.lens);
    s.dev->set_input(s.model.pool, in.pool);
    if (s.model.sel >= 0) s.dev->set_input(s.model.sel, in.sel);
    s.dev->run();
    RowOut out;
    out.pooled = s.dev->read(s.model.pooled);
    if (want_logits) out.logits = s.dev->read(s.model.logits);
    stats.device_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++stats.runs;
    stats.rows += rows.size();
    return out;
  }

  std::string prepare(const std::string& text) const { return opt.uppercase ? fold_case(text) : text; }

  bool one_letter_vocab() const {
    for (int i = 0; i < tok.vocab_size(); ++i) {
      const std::string& t = tok.token(i);
      if (t.size() > 1 && t.front() != '<') return false;
    }
    return true;
  }

  // log-softmax over the vocabulary of the logits of position `pos` (residue index) masked in `ids`, for several positions at once
  std::vector<std::vector<float>> marginals_at(const std::vector<int>& ids, const std::vector<int>& positions) {
    if (!weights->has_lm_head()) fail("the checkpoint has no masked-LM head (lm_head.*): variant scoring needs an EsmForMaskedLM checkpoint");
    if (!one_letter_vocab()) fail("masked-marginal scoring needs a one-token-per-residue vocabulary (protein models); this vocabulary uses multi-letter tokens (DNA k-mers)");
    if (cfg.mask_id < 0 && tok.mask_id() < 0) fail("no <mask> token");
    const int mask = tok.mask_id();
    const int L = static_cast<int>(ids.size()), W = max_tokens - tok.num_specials();
    struct Row { std::vector<int> row; int tok_idx; };
    std::vector<Row> rows;
    for (int p : positions) {
      if (p < 0 || p >= L) fail("position outside the sequence");
      const int start = L <= W ? 0 : std::clamp(p - W / 2, 0, L - W);
      const int end = std::min(L, start + W);
      Row r;
      r.row.push_back(tok.cls_id());
      for (int i = start; i < end; ++i) r.row.push_back(i == p ? mask : ids[static_cast<size_t>(i)]);
      if (tok.has_eos()) r.row.push_back(tok.eos_id());
      r.tok_idx = 1 + p - start;
      rows.push_back(std::move(r));
    }
    std::vector<size_t> order(rows.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a].row.size() < rows[b].row.size(); });
    std::vector<std::vector<float>> out(rows.size());
    const size_t V = static_cast<size_t>(cfg.vocab);
    size_t at = 0;
    while (at < order.size()) {
      const int seq = bucket_for(rows[order[at]].row.size());
      Slot& s = slot(seq, true);
      std::vector<std::vector<int>> batch;
      std::vector<size_t> who;
      std::vector<int> sel;
      while (at < order.size() && batch.size() < static_cast<size_t>(s.batch) && bucket_for(rows[order[at]].row.size()) == seq) {
        const Row& r = rows[order[at]];
        sel.push_back(static_cast<int>(batch.size()) * seq + r.tok_idx);
        batch.push_back(r.row);
        who.push_back(order[at]);
        ++at;
      }
      const RowOut res = run_batch(s, batch, nn::EsmPool::MeanResidues, sel, true);
      for (size_t k = 0; k < who.size(); ++k) {
        const float* lg = res.logits.data() + k * V;
        double mx = -1e300;
        for (size_t v = 0; v < V; ++v) mx = std::max(mx, static_cast<double>(lg[v]));
        double z = 0;
        for (size_t v = 0; v < V; ++v) z += std::exp(static_cast<double>(lg[v]) - mx);
        const double lz = std::log(z) + mx;
        std::vector<float> lp(V);
        for (size_t v = 0; v < V; ++v) lp[v] = static_cast<float>(lg[v] - lz);
        out[who[k]] = std::move(lp);
      }
    }
    return out;
  }
};

EsmEngine::EsmEngine(const std::string& model_dir, EsmBackend backend, EsmOptions options) : p_(std::make_unique<Impl>(model_dir, std::move(backend), std::move(options))) {}
EsmEngine::~EsmEngine() = default;
const nn::EsmConfig& EsmEngine::config() const { return p_->cfg; }
const io::EsmTokenizer& EsmEngine::tokenizer() const { return p_->tok; }
const EsmOptions& EsmEngine::options() const { return p_->opt; }
int EsmEngine::dim() const { return p_->cfg.hidden; }
double EsmEngine::rotary_stored_deviation() const { return p_->weights->rotary_stored_deviation(); }
int EsmEngine::max_tokens() const { return p_->max_tokens; }
bool EsmEngine::has_lm_head() const { return p_->weights->has_lm_head(); }
const EsmEngine::Stats& EsmEngine::stats() const { return p_->stats; }

// Fingerprint of the weights file: its size plus FNV-1a over the first and last 64 KB and 6 samples in between. A cached embedding set
// must not be reused after the folder was refilled with another checkpoint of the same name and size (cheap: ~0.5 MB read, never the whole file).
static std::string weights_fingerprint(const std::string& path, uintmax_t size) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return "0";
  uint64_t h = 1469598103934665603ull;
  std::vector<char> buf(65536);
  for (int i = 0; i < 8; ++i) {
    const uintmax_t off = size > buf.size() ? (size - buf.size()) * i / 7 : 0;
    f.clear();
    f.seekg(static_cast<std::streamoff>(off));
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    for (std::streamsize j = 0; j < f.gcount(); ++j) h = (h ^ static_cast<unsigned char>(buf[static_cast<size_t>(j)])) * 1099511628211ull;
  }
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
  return hex;
}

// Hash of everything besides the weights that decides the numbers: the fields of config.json the encoder reads (parsed, so
// irrelevant keys like _name_or_path or transformers_version do not matter), the vocabulary and the end-token policy.
static std::string structure_fingerprint(const nn::EsmConfig& c, const io::EsmTokenizer& tok) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  };
  auto mix_int = [&](long long v) { mix(&v, sizeof v); };
  auto mix_float = [&](float v) { mix(&v, sizeof v); };
  for (int v : {c.vocab, c.hidden, c.layers, c.heads, c.inter, c.max_pos, c.pad_id, c.mask_id, static_cast<int>(c.rotary), static_cast<int>(c.emb_ln_before), static_cast<int>(c.token_dropout), tok.eos_id()}) mix_int(v);
  mix_float(c.ln_eps);
  mix_float(c.rope_theta);
  mix_float(c.mask_ratio_train);
  for (int i = 0; i < tok.vocab_size(); ++i) {
    const std::string& t = tok.token(i);
    mix(t.data(), t.size());
    const char sep = '\n';
    mix(&sep, 1);
  }
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
  return hex;
}

std::string EsmEngine::tag() const {
  std::error_code ec;
  const auto size = fs::file_size(p_->dir + "/model.safetensors", ec);
  const std::string fp = ec ? "0" : weights_fingerprint(p_->dir + "/model.safetensors", size);
  const Impl& m = *p_;
  // No folder name: the identity of a model is its content (weights fingerprint + configuration + vocabulary), so a renamed or
  // moved folder, or "--model dir/" with a trailing slash, still finds its caches and heads.
  std::string mode = "truncate";
  if (m.opt.long_mode == EsmOptions::Long::Window) mode = "window" + std::to_string(m.window_stride());  // the stride in effect: 0 and "half a window" are the same run
  return "esm|" + std::to_string(m.cfg.hidden) + "x" + std::to_string(m.cfg.layers) + "|len" + std::to_string(m.max_tokens) + "|" + mode + (m.opt.uppercase ? "|upper" : "|asis") +
         (m.opt.normalize ? "|unit" : "|raw") + (m.tok.has_eos() ? "|eos" : "|noeos") + "|" + std::to_string(ec ? 0 : size) + "|" + fp + "-" + structure_fingerprint(m.cfg, m.tok);
}

std::vector<int> EsmEngine::encode_residues(const std::string& text) const { return p_->encode_checked(text); }

std::vector<EsmEmbedding> EsmEngine::embed(const std::vector<std::string>& texts, nn::EsmPool pooling, bool per_residue) {
  Impl& m = *p_;
  const size_t N = texts.size(), H = static_cast<size_t>(m.cfg.hidden);
  std::vector<EsmEmbedding> out(N);
  const int specials = m.tok.num_specials(), W = m.max_tokens - specials;
  struct Job { size_t item; int begin; std::vector<int> ids; };
  std::vector<Job> jobs;
  std::vector<int> windows(N, 0);
  for (size_t i = 0; i < N; ++i) {
    const std::vector<int> t = m.encode_checked(texts[i]);
    out[i].original_tokens = static_cast<int>(t.size());
    auto add = [&](int begin, int end) {
      jobs.push_back(Job{i, begin, m.make_row(t, begin, end)});
      ++windows[i];
    };
    if (static_cast<int>(t.size()) <= W) { add(0, static_cast<int>(t.size())); out[i].tokens = static_cast<int>(t.size()); }
    else if (m.opt.long_mode == EsmOptions::Long::Truncate) { add(0, W); out[i].tokens = W; out[i].truncated = true; }
    else {
      const int stride = m.window_stride();
      const int n = static_cast<int>(t.size());
      for (int s = 0;; s += stride) {
        const int begin = std::min(s, n - W);
        add(begin, begin + W);
        if (begin + W >= n) break;
      }
      out[i].tokens = n;
    }
    out[i].windows = windows[i];
    out[i].pool_all_is_residue_mean = windows[i] > 1 && pooling == nn::EsmPool::MeanAll;
  }
  // merged per-residue state of windowed items
  std::unordered_map<size_t, Tensor> acc;
  std::unordered_map<size_t, std::vector<float>> cls_of, count_of;
  std::vector<size_t> order(jobs.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return jobs[a].ids.size() < jobs[b].ids.size(); });
  size_t at = 0;
  while (at < order.size()) {
    const int seq = m.bucket_for(jobs[order[at]].ids.size());
    Impl::Slot& s = m.slot(seq, false);
    std::vector<std::vector<int>> batch;
    std::vector<size_t> who;
    while (at < order.size() && batch.size() < static_cast<size_t>(s.batch) && m.bucket_for(jobs[order[at]].ids.size()) == seq) {
      batch.push_back(jobs[order[at]].ids);
      who.push_back(order[at]);
      ++at;
    }
    const Impl::RowOut res = m.run_batch(s, batch, pooling, {}, false);
    for (size_t b = 0; b < who.size(); ++b) {
      const Job& job = jobs[who[b]];
      const size_t item = job.item;
      const int nres = static_cast<int>(job.ids.size()) - specials;
      const bool windowed = windows[item] > 1;
      Tensor rows_t;
      if ((per_residue || windowed) && nres > 0) rows_t = s.dev->read_rows(s.model.hidden_out, static_cast<int64_t>(b) * seq + 1, nres);
      if (!windowed) {
        out[item].pooled.assign(res.pooled.data() + b * H, res.pooled.data() + (b + 1) * H);
        if (per_residue && nres > 0) { out[item].residues = Tensor({nres, static_cast<int64_t>(H)}); std::memcpy(out[item].residues.data(), rows_t.data(), static_cast<size_t>(nres) * H * sizeof(float)); }
        continue;
      }
      auto& a = acc[item];
      if (a.numel() == 0) {
        a = Tensor({out[item].tokens, static_cast<int64_t>(H)}, 0.0f);
        count_of[item].assign(static_cast<size_t>(out[item].tokens), 0.0f);
      }
      auto& cnt = count_of[item];
      for (int r = 0; r < nres; ++r) {
        float* dst = a.data() + static_cast<size_t>(job.begin + r) * H;
        const float* src = rows_t.data() + static_cast<size_t>(r) * H;
        for (size_t h = 0; h < H; ++h) dst[h] += src[h];
        cnt[static_cast<size_t>(job.begin + r)] += 1.0f;
      }
      if (job.begin == 0 && pooling == nn::EsmPool::Cls) cls_of[item].assign(res.pooled.data() + b * H, res.pooled.data() + (b + 1) * H);
    }
  }
  for (auto& [item, a] : acc) {
    const auto& cnt = count_of[item];
    const size_t rows = cnt.size();
    for (size_t r = 0; r < rows; ++r) for (size_t h = 0; h < H; ++h) a[r * H + h] /= std::max(cnt[r], 1.0f);
    std::vector<float> pooled(H, 0.0f);
    if (pooling == nn::EsmPool::Cls) pooled = cls_of[item];
    else {
      for (size_t r = 0; r < rows; ++r) for (size_t h = 0; h < H; ++h) pooled[h] += a[r * H + h];
      for (float& v : pooled) v /= static_cast<float>(std::max<size_t>(rows, 1));
    }
    out[item].pooled = std::move(pooled);
    if (per_residue) out[item].residues = std::move(a);
  }
  for (size_t i = 0; i < N; ++i) {
    if (out[i].pooled.empty()) out[i].pooled.assign(H, 0.0f);
    if (m.opt.normalize) {
      double ss = 0;
      for (float v : out[i].pooled) ss += static_cast<double>(v) * v;
      if (ss > 0) for (float& v : out[i].pooled) v = static_cast<float>(v / std::sqrt(ss));
    }
  }
  return out;
}

Tensor EsmEngine::masked_marginals(const std::string& sequence) {
  Impl& m = *p_;
  const std::vector<int> ids = m.encode_checked(sequence);
  const int L = static_cast<int>(ids.size());
  if (L == 0) return Tensor();
  std::vector<int> pos(static_cast<size_t>(L));
  for (int i = 0; i < L; ++i) pos[static_cast<size_t>(i)] = i;
  const auto lp = m.marginals_at(ids, pos);
  Tensor t({L, m.cfg.vocab});
  for (int i = 0; i < L; ++i) std::memcpy(t.data() + static_cast<size_t>(i) * static_cast<size_t>(m.cfg.vocab), lp[static_cast<size_t>(i)].data(), static_cast<size_t>(m.cfg.vocab) * sizeof(float));
  return t;
}

std::vector<double> EsmEngine::score_variants(const std::string& wild_type, const std::vector<std::string>& variants) {
  Impl& m = *p_;
  const std::vector<int> ids = m.encode_checked(wild_type);
  std::vector<std::vector<EsmMutation>> parsed;
  std::vector<int> need;
  for (const std::string& v : variants) {
    parsed.push_back(parse_esm_mutations(v));
    for (const EsmMutation& mu : parsed.back()) {
      if (mu.pos > static_cast<int>(ids.size())) fail("variant " + v + ": position " + std::to_string(mu.pos) + " is beyond the sequence (" + std::to_string(ids.size()) + " residues)");
      const std::string have = m.tok.token(ids[static_cast<size_t>(mu.pos - 1)]);
      if (have != std::string(1, mu.wt)) fail("variant " + v + ": the sequence has " + have + " at position " + std::to_string(mu.pos) + ", not " + std::string(1, mu.wt));
      need.push_back(mu.pos - 1);
    }
  }
  std::sort(need.begin(), need.end());
  need.erase(std::unique(need.begin(), need.end()), need.end());
  const auto lp = m.marginals_at(ids, need);
  std::map<int, size_t> at;
  for (size_t i = 0; i < need.size(); ++i) at[need[i]] = i;
  std::vector<double> out;
  for (const auto& vs : parsed) {
    double s = 0;
    for (const EsmMutation& mu : vs) {
      const int to = m.tok.id_of(std::string(1, mu.mut)), from = m.tok.id_of(std::string(1, mu.wt));
      if (to == m.tok.unk_id() && mu.mut != 'X') fail(std::string("residue ") + mu.mut + " is not in the vocabulary");
      const auto& row = lp[at.at(mu.pos - 1)];
      s += static_cast<double>(row[static_cast<size_t>(to)]) - row[static_cast<size_t>(from)];
    }
    out.push_back(s);
  }
  return out;
}

// ---- random model writer ---------------------------------------------------------------------------------------------

std::vector<std::string> esm2_alphabet() {
  std::vector<std::string> v = {"<cls>", "<pad>", "<eos>", "<unk>"};
  for (char c : std::string("LAGVSERTIDPKQNFYMHWCXBUZO.-")) v.emplace_back(1, c);
  v.push_back("<null_1>");
  v.push_back("<mask>");
  return v;
}

std::vector<std::string> nt_v1_vocabulary() {
  std::vector<std::string> v = {"<unk>", "<pad>", "<mask>", "<cls>"};
  const std::string acgt = "ATCG";  // the order of the real vocab.txt
  for (char a : acgt) for (char b : acgt) for (char c : acgt) for (char d : acgt) for (char e : acgt) for (char f : acgt) v.push_back(std::string{a, b, c, d, e, f});
  for (const char* t : {"A", "T", "C", "G", "N", "<eos>", "<bos>"}) v.emplace_back(t);
  return v;
}

void write_random_esm_model(const std::string& dir, const EsmRandomSpec& sp) {
  fs::create_directories(dir);
  std::vector<std::string> vocab = !sp.vocab.empty() ? sp.vocab : sp.nt_v1 ? nt_v1_vocabulary() : esm2_alphabet();
  // NT v1: the table has no rows for the last two vocabulary lines (<eos>, <bos>)
  const int V = static_cast<int>(vocab.size()) - (sp.nt_v1 ? 2 : 0), H = sp.hidden;
  if (V < 2) throw std::invalid_argument("write_random_esm_model: the vocabulary is too small");
  if (sp.heads < 1 || H % sp.heads || (sp.rotary && (H / sp.heads) % 2)) throw std::invalid_argument("write_random_esm_model: hidden must be a multiple of heads (even head size for rotary)");
  int mask_id = -1;
  for (int i = 0; i < V; ++i) if (vocab[static_cast<size_t>(i)] == "<mask>") mask_id = i;
  {
    std::ofstream f(dir + "/vocab.txt");
    for (size_t i = 0; i < vocab.size(); ++i) f << vocab[i] << (sp.nt_v1 && i + 1 == vocab.size() ? "" : "\n");  // the real file has no final newline
  }
  if (sp.nt_v1) {  // as in InstaDeepAI/nucleotide-transformer-*: no end token
    std::ofstream t(dir + "/tokenizer_config.json");
    t << "{\n  \"clean_up_tokenization_spaces\": true,\n  \"eos_token\": null,\n  \"model_max_length\": 1000,\n  \"tokenizer_class\": \"EsmTokenizer\"\n}\n";
    std::ofstream m(dir + "/special_tokens_map.json");
    m << "{\n  \"cls_token\": \"<cls>\",\n  \"mask_token\": \"<mask>\",\n  \"pad_token\": \"<pad>\",\n  \"unk_token\": \"<unk>\"\n}\n";
  }
  {
    std::ofstream f(dir + "/config.json");
    f << "{\n  \"architectures\": [\"EsmForMaskedLM\"],\n  \"model_type\": \"esm\",\n  \"vocab_size\": " << V << ",\n  \"hidden_size\": " << H << ",\n  \"num_hidden_layers\": " << sp.layers
      << ",\n  \"num_attention_heads\": " << sp.heads << ",\n  \"intermediate_size\": " << sp.inter << ",\n  \"max_position_embeddings\": " << sp.max_pos
      << ",\n  \"position_embedding_type\": \"" << (sp.rotary ? "rotary" : "absolute") << "\",\n  \"token_dropout\": " << (sp.token_dropout ? "true" : "false")
      << ",\n  \"emb_layer_norm_before\": " << (sp.emb_ln_before ? "true" : "false") << ",\n  \"mask_token_id\": " << mask_id << ",\n  \"pad_token_id\": 1,\n  \"layer_norm_eps\": " << sp.ln_eps
      << ",\n  \"hidden_act\": \"gelu\"\n}\n";
  }
  uint64_t seed = sp.seed * 7919u;
  std::vector<std::pair<std::string, Tensor>> t;
  auto mat = [&](const std::string& name, int64_t out, int64_t in) { t.emplace_back(name, Tensor::randn({out, in}, ++seed, 1.0f / std::sqrt(static_cast<float>(in)))); };
  auto vec = [&](const std::string& name, int64_t n, float center, float spread) {
    Tensor x = Tensor::randn({n}, ++seed, spread);
    for (size_t i = 0; i < x.numel(); ++i) x[i] += center;
    t.emplace_back(name, std::move(x));
  };
  auto lin = [&](const std::string& name, int64_t out, int64_t in) { mat(name + ".weight", out, in); vec(name + ".bias", out, 0.0f, 0.05f); };
  auto ln = [&](const std::string& name, int64_t n) { vec(name + ".weight", n, 1.0f, 0.1f); vec(name + ".bias", n, 0.0f, 0.1f); };
  t.emplace_back("esm.embeddings.word_embeddings.weight", Tensor::randn({V, H}, ++seed, 0.8f));
  if (!sp.rotary) t.emplace_back("esm.embeddings.position_embeddings.weight", Tensor::randn({sp.max_pos, H}, ++seed, 0.2f));
  if (sp.emb_ln_before) ln("esm.embeddings.layer_norm", H);
  for (int l = 0; l < sp.layers; ++l) {
    const std::string p = "esm.encoder.layer." + std::to_string(l) + ".";
    ln(p + "attention.LayerNorm", H);
    lin(p + "attention.self.query", H, H);
    lin(p + "attention.self.key", H, H);
    lin(p + "attention.self.value", H, H);
    lin(p + "attention.output.dense", H, H);
    ln(p + "LayerNorm", H);
    lin(p + "intermediate.dense", sp.inter, H);
    lin(p + "output.dense", H, sp.inter);
  }
  ln("esm.encoder.emb_layer_norm_after", H);
  if (sp.lm_head) {
    lin("lm_head.dense", H, H);
    ln("lm_head.layer_norm", H);
    vec("lm_head.bias", V, 0.0f, 0.1f);
  }
  io::write_safetensors(dir + "/model.safetensors", t);
}

}  // namespace aic::engine
