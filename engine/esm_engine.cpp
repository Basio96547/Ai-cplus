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
    if (tok.vocab_size() > cfg.vocab) fail("vocab.txt has " + std::to_string(tok.vocab_size()) + " tokens but the model's embedding table has " + std::to_string(cfg.vocab) + " rows");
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
    const int limit = cfg.max_tokens();
    max_tokens = opt.max_tokens > 0 ? std::min(opt.max_tokens, limit) : limit;
    if (!cfg.rotary && opt.max_tokens > limit) fail("max_tokens " + std::to_string(opt.max_tokens) + " exceeds the model's " + std::to_string(limit) + " absolute positions");
    if (max_tokens < 3) fail("max_tokens must be at least 3 (<cls>, one residue, <eos>)");
    if (opt.window_stride < 0) fail("window_stride must not be negative");
    if (!opt.buckets.empty()) bucket_lens = opt.buckets;
    else { for (int l = 16; l < max_tokens; l *= 2) bucket_lens.push_back(l); }
    bucket_lens.erase(std::remove_if(bucket_lens.begin(), bucket_lens.end(), [&](int l) { return l < 3 || l > max_tokens; }), bucket_lens.end());
    bucket_lens.push_back(max_tokens);
    std::sort(bucket_lens.begin(), bucket_lens.end());
    bucket_lens.erase(std::unique(bucket_lens.begin(), bucket_lens.end()), bucket_lens.end());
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
    s->dev = backend.make(std::move(prog));
    for (const auto& [name, id] : s->model.params) {
      const auto& shape = s->model.g.node(id).shape;
      s->dev->set_param(id, weights->param(name, shape));
      s->bytes += static_cast<size_t>(numel_of(shape)) * sizeof(float);
    }
    s->used = ++clock;
    ++stats.graphs_built;
    // keep what fits the budget: drop the least recently used graphs first (never the one just built)
    size_t total = s->bytes;
    for (const auto& kv : slots) total += kv.second->bytes;
    while (total > opt.weight_budget_mb * (1u << 20) && !slots.empty()) {
      auto victim = slots.begin();
      for (auto i2 = slots.begin(); i2 != slots.end(); ++i2) if (i2->second->used < victim->second->used) victim = i2;
      total -= victim->second->bytes;
      slots.erase(victim);
    }
    return *slots.emplace(key, std::move(s)).first->second;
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
    const int L = static_cast<int>(ids.size()), W = max_tokens - 2;
    struct Row { std::vector<int> row; int tok_idx; };
    std::vector<Row> rows;
    for (int p : positions) {
      if (p < 0 || p >= L) fail("position outside the sequence");
      const int start = L <= W ? 0 : std::clamp(p - W / 2, 0, L - W);
      const int end = std::min(L, start + W);
      Row r;
      r.row.push_back(tok.cls_id());
      for (int i = start; i < end; ++i) r.row.push_back(i == p ? mask : ids[static_cast<size_t>(i)]);
      r.row.push_back(tok.eos_id());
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

std::string EsmEngine::tag() const {
  std::error_code ec;
  const auto size = fs::file_size(p_->dir + "/model.safetensors", ec);
  const std::string fp = ec ? "0" : weights_fingerprint(p_->dir + "/model.safetensors", size);
  return "esm|" + fs::path(p_->dir).filename().string() + "|" + std::to_string(p_->cfg.hidden) + "x" + std::to_string(p_->cfg.layers) + "|len" + std::to_string(p_->max_tokens) + "|" +
         (p_->opt.long_mode == EsmOptions::Long::Window ? "window" : "truncate") + (p_->opt.uppercase ? "|upper" : "|asis") + (p_->opt.normalize ? "|unit" : "|raw") + "|" + std::to_string(ec ? 0 : size) + "|" + fp;
}

std::vector<int> EsmEngine::encode_residues(const std::string& text) const { return p_->tok.encode(p_->prepare(text), 0, false); }

std::vector<EsmEmbedding> EsmEngine::embed(const std::vector<std::string>& texts, nn::EsmPool pooling, bool per_residue) {
  Impl& m = *p_;
  const size_t N = texts.size(), H = static_cast<size_t>(m.cfg.hidden);
  std::vector<EsmEmbedding> out(N);
  const int W = m.max_tokens - 2;
  struct Job { size_t item; int begin; std::vector<int> ids; };
  std::vector<Job> jobs;
  std::vector<int> windows(N, 0);
  std::vector<std::vector<int>> all_tokens(N);
  for (size_t i = 0; i < N; ++i) {
    const std::vector<int> t = m.tok.encode(m.prepare(texts[i]), 0, false);
    out[i].original_tokens = static_cast<int>(t.size());
    auto add = [&](int begin, int end) {
      Job j{i, begin, {}};
      j.ids.push_back(m.tok.cls_id());
      j.ids.insert(j.ids.end(), t.begin() + begin, t.begin() + end);
      j.ids.push_back(m.tok.eos_id());
      jobs.push_back(std::move(j));
      ++windows[i];
    };
    if (static_cast<int>(t.size()) <= W) { add(0, static_cast<int>(t.size())); out[i].tokens = static_cast<int>(t.size()); }
    else if (m.opt.long_mode == EsmOptions::Long::Truncate) { add(0, W); out[i].tokens = W; out[i].truncated = true; }
    else {
      const int stride = m.opt.window_stride > 0 ? std::min(m.opt.window_stride, W) : std::max(1, W / 2);
      const int n = static_cast<int>(t.size());
      for (int s = 0;; s += stride) {
        const int begin = std::min(s, n - W);
        add(begin, begin + W);
        if (begin + W >= n) break;
      }
      out[i].tokens = n;
    }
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
      const int nres = static_cast<int>(job.ids.size()) - 2;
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
  const std::vector<int> ids = m.tok.encode(m.prepare(sequence), 0, false);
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
  const std::vector<int> ids = m.tok.encode(m.prepare(wild_type), 0, false);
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

void write_random_esm_model(const std::string& dir, const EsmRandomSpec& sp) {
  fs::create_directories(dir);
  std::vector<std::string> vocab = sp.vocab.empty() ? esm2_alphabet() : sp.vocab;
  const int V = static_cast<int>(vocab.size()), H = sp.hidden;
  if (sp.heads < 1 || H % sp.heads || (sp.rotary && (H / sp.heads) % 2)) throw std::invalid_argument("write_random_esm_model: hidden must be a multiple of heads (even head size for rotary)");
  int mask_id = -1;
  for (int i = 0; i < V; ++i) if (vocab[static_cast<size_t>(i)] == "<mask>") mask_id = i;
  {
    std::ofstream f(dir + "/vocab.txt");
    for (const std::string& t : vocab) f << t << "\n";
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
