#include "engine/esm_cli.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "engine/esm_data.h"
#include "engine/esm_embed.h"
#include "engine/esm_engine.h"
#include "engine/esm_head.h"
#include "engine/runner.h"
#include "io/safetensors.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

constexpr size_t kChunk = 1024;                   // sequences per embed() call (bounds memory, gives progress lines)

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

// ---- options ------------------------------------------------------------------------------------------------------------

struct Opts {
  std::string cmd;
  std::map<std::string, std::string> kv;
  bool flag(const std::string& k) const { return kv.count(k) != 0; }
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  std::string need(const std::string& k) const {
    auto it = kv.find(k);
    if (it == kv.end()) fail("--" + k + " is required (aic_lora esm-help lists the options)");
    return it->second;
  }
  double num(const std::string& k, double d, double lo, double hi) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (it->second.empty() || end != it->second.c_str() + it->second.size() || !std::isfinite(v)) fail("--" + k + " must be a number, not \"" + it->second + "\"");
    if (v < lo || v > hi) fail("--" + k + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v;
  }
  int integer(const std::string& k, int d, int lo, int hi) const {
    const double v = num(k, d, lo, hi);
    if (v != std::floor(v)) fail("--" + k + " must be a whole number");
    return static_cast<int>(v);
  }
};

struct Spec { std::vector<std::string> values, flags; };

const std::vector<std::string> kModelValues = {"model", "gpu-share", "slice-ms", "rows", "max-tokens", "long", "stride", "pool", "weight-budget-mb", "buckets"};
const std::vector<std::string> kModelFlags = {"cpu", "no-uppercase", "normalize"};

Spec spec_of(const std::string& cmd) {
  Spec s;
  auto add_model = [&] {
    s.values.insert(s.values.end(), kModelValues.begin(), kModelValues.end());
    s.flags.insert(s.flags.end(), kModelFlags.begin(), kModelFlags.end());
  };
  if (cmd == "esm-embed") { add_model(); s.values.insert(s.values.end(), {"input", "out", "tsv", "per-residue", "task"}); s.flags.insert(s.flags.end(), {"labels", "force", "similarity"}); }
  else if (cmd == "esm-train-head") {
    add_model();
    s.values.insert(s.values.end(), {"data", "embeddings", "cache", "out", "task", "epochs", "lr", "wd", "batch", "val-fraction", "patience", "seed"});
    s.flags.insert(s.flags.end(), {"no-standardize"});
  } else if (cmd == "esm-predict") { add_model(); s.values.insert(s.values.end(), {"head", "input", "out"}); s.flags.insert(s.flags.end(), {"ignore-tag"}); }
  else if (cmd == "esm-score") { add_model(); s.values.insert(s.values.end(), {"sequence", "fasta", "variants", "variants-file", "out"}); s.flags.insert(s.flags.end(), {"scan"}); }
  else if (cmd == "esm-make-tiny") { s.values = {"out", "hidden", "layers", "heads", "inter", "seed", "max-pos"}; s.flags = {"dna", "nt", "absolute", "no-lm-head"}; }
  else if (cmd == "esm-make-data") { s.values = {"out", "n", "len", "task", "seed"}; }
  return s;
}

Opts parse_opts(int argc, char** argv) {
  Opts o;
  o.cmd = argc >= 2 ? argv[1] : "";
  const Spec sp = spec_of(o.cmd);
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || k.size() < 3) fail("unexpected argument: " + k);
    const std::string name = k.substr(2);
    if (std::find(sp.flags.begin(), sp.flags.end(), name) != sp.flags.end()) { o.kv[name] = "1"; continue; }
    if (std::find(sp.values.begin(), sp.values.end(), name) == sp.values.end()) fail("unknown option " + k + " for " + o.cmd + " (aic_lora esm-help lists the options)");
    if (i + 1 >= argc) fail("missing value for " + k);
    o.kv[name] = argv[++i];
  }
  return o;
}

// ---- input files (engine/esm_data.h) -----------------------------------------------------------------------------------------

using Rec = EsmRecord;
std::vector<Rec> read_records(const std::string& path, bool labelled) { return read_esm_records(path, labelled); }
void encode_labels(const std::vector<Rec>& recs, HeadTask task, const std::string& path, EsmEmbeddingSet& set) { encode_esm_labels(recs, task, path, set); }
std::string digest(const std::string& s) { return esm_sequence_digest(s); }
std::string squeeze(const std::string& s) {
  std::string out;
  for (char c : s) if (!std::isspace(static_cast<unsigned char>(c))) out.push_back(c);
  return out;
}

HeadTask task_of(const Opts& o, const char* dflt = "classify") {
  const std::string t = o.str("task", dflt);
  if (t == "classify" || t == "classification") return HeadTask::Classify;
  if (t == "regress" || t == "regression") return HeadTask::Regress;
  fail("--task must be classify or regress, not \"" + t + "\"");
}

nn::EsmPool pool_of(const Opts& o) {
  const std::string p = o.str("pool", "mean");
  if (p == "mean") return nn::EsmPool::MeanResidues;
  if (p == "cls") return nn::EsmPool::Cls;
  if (p == "all") return nn::EsmPool::MeanAll;
  fail("--pool must be mean (residues), cls or all (every token), not \"" + p + "\"");
}

// ---- engine -----------------------------------------------------------------------------------------------------------------

struct Device {
  Session session;
  bool gpu = false;
  std::unique_ptr<EsmEngine> engine;
  std::string backend;
};

void open_engine(const Opts& o, Device& d) {
  EsmOptions eo;
  eo.rows = o.integer("rows", 4096, 3, 1 << 20);
  eo.max_tokens = o.integer("max-tokens", 0, 0, 1 << 20);
  eo.uppercase = !o.flag("no-uppercase");
  eo.normalize = o.flag("normalize");
  eo.window_stride = o.integer("stride", 0, 0, 1 << 20);
  eo.weight_budget_mb = static_cast<size_t>(o.integer("weight-budget-mb", static_cast<int>(eo.weight_budget_mb), 0, 1 << 20));
  if (o.has("buckets")) {  // "single" = one graph of max-tokens rows (one copy of the weights), or a comma list of row lengths
    const std::string b = o.str("buckets");
    if (b == "single") eo.single_bucket = true;
    else {
      std::string cur;
      for (char c : b + ",") {
        if (c != ',') { cur.push_back(c); continue; }
        char* end = nullptr;
        const long v = std::strtol(cur.c_str(), &end, 10);
        if (cur.empty() || end != cur.c_str() + cur.size() || v < 3 || v > nn::EsmConfig::kMaxRowTokens) fail("--buckets must be \"single\" or a comma list of row lengths between 3 and " + std::to_string(nn::EsmConfig::kMaxRowTokens) + ", not \"" + b + "\"");
        eo.buckets.push_back(static_cast<int>(v));
        cur.clear();
      }
    }
  }
  const std::string lm = o.str("long", "truncate");
  if (lm == "truncate") eo.long_mode = EsmOptions::Long::Truncate;
  else if (lm == "window") eo.long_mode = EsmOptions::Long::Window;
  else fail("--long must be truncate or window, not \"" + lm + "\"");
  pool_of(o);  // validate early
  const std::string dir = o.need("model");
  if (!fs::exists(dir + "/config.json")) fail(dir + " has no config.json (a Hugging Face ESM / Nucleotide Transformer folder is expected)");
  if (!o.flag("cpu")) {
    try {
      d.session = open_session(o.num("gpu-share", 0.75, 0.2, 1.0), o.num("slice-ms", 6.0, 0.5, 1000.0));
      d.gpu = true;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "warning: no OpenCL device (%s): using the CPU executor, which is far slower\n", e.what());
    }
  }
  if (d.gpu) {
    d.backend = "opencl: " + d.session.dev->name();
    d.engine = std::make_unique<EsmEmbedder>(d.session, dir, eo);
  } else {
    d.backend = "cpu";
    d.engine = std::make_unique<EsmEngine>(dir, esm_cpu_backend(), eo);
  }
  const nn::EsmConfig& c = d.engine->config();
  std::printf("model: %s  (%d layers, hidden %d, %d heads, vocab %d, %s positions, up to %d tokens per row)\n", dir.c_str(), c.layers, c.hidden, c.heads, c.vocab,
              c.rotary ? "rotary" : "learned absolute", d.engine->max_tokens());
  std::printf("device: %s\n", d.backend.c_str());
  if (d.engine->rotary_stored_deviation() > 0)
    std::printf("note: the checkpoint stores its rotary frequencies rounded to 16 bits (largest relative difference %.1e); the angles are computed from rope_theta, as transformers >= 5 does\n",
                d.engine->rotary_stored_deviation());
}

std::string cli_tag(const Opts& o, const EsmEngine& e) { return e.tag() + "|pool=" + o.str("pool", "mean"); }

struct Embedded {
  std::vector<EsmEmbedding> items;
  size_t truncated = 0, tokens = 0, pool_all_windowed = 0;
  double seconds = 0;
};

Embedded embed_records(EsmEngine& e, const std::vector<Rec>& recs, nn::EsmPool pool, bool per_residue) {
  Embedded out;
  out.items.reserve(recs.size());
  const auto t0 = std::chrono::steady_clock::now();
  auto last = t0;
  for (size_t at = 0; at < recs.size(); at += kChunk) {
    const size_t end = std::min(recs.size(), at + kChunk);
    std::vector<std::string> texts;
    for (size_t i = at; i < end; ++i) texts.push_back(recs[i].seq);
    std::vector<EsmEmbedding> part = e.embed(texts, pool, per_residue);
    for (EsmEmbedding& p : part) {
      out.truncated += p.truncated;
      out.pool_all_windowed += p.pool_all_is_residue_mean;
      out.tokens += static_cast<size_t>(p.tokens);
      out.items.push_back(std::move(p));
    }
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - last).count() > 2.0 && end < recs.size()) {
      std::printf("  embedded %zu / %zu\n", end, recs.size());
      std::fflush(stdout);
      last = now;
    }
  }
  out.seconds = seconds_since(t0);
  return out;
}

void print_embed_summary(const Embedded& em, size_t n, const EsmEngine& e) {
  std::printf("%zu sequences, %zu tokens in %.2fs (%.1f sequences/s; the first run includes kernel compilation), %zu graphs built, peak memory %.0f MB\n", n, em.tokens, em.seconds,
              em.seconds > 0 ? static_cast<double>(n) / em.seconds : 0.0, e.stats().graphs_built, peak_rss_mb());
  if (em.truncated) std::printf("note: %zu sequences were longer than %d tokens and were cut (use --long window to embed all of them)\n", em.truncated, e.max_tokens());
  if (em.pool_all_windowed)
    std::printf("note: %zu sequences were embedded in overlapping windows; for them --pool all is the mean over residues (the <cls> and end token of every window cannot be merged), the same as --pool mean\n", em.pool_all_windowed);
}

std::ofstream open_out(const std::string& path) {
  std::ofstream f(path, std::ios::trunc);
  if (!f) fail("cannot write " + path);
  return f;
}

void gather(const Embedded& em, size_t dim, EsmEmbeddingSet& set) {
  set.n = static_cast<int64_t>(em.items.size());
  set.dim = static_cast<int64_t>(dim);
  set.x.clear();
  set.x.reserve(em.items.size() * dim);
  for (const EsmEmbedding& it : em.items) {
    if (it.pooled.size() != dim) fail("internal error: pooled vector of the wrong size");
    set.x.insert(set.x.end(), it.pooled.begin(), it.pooled.end());
  }
}

// Cosine similarity matrix of the pooled vectors (at most 24 sequences: it is for eyeballing a handful of proteins, not for search).
void print_similarity(const std::vector<Rec>& recs, const Embedded& em) {
  constexpr size_t kMax = 24;
  const size_t n = std::min(recs.size(), kMax);
  std::vector<double> norm(n, 0.0);
  for (size_t i = 0; i < n; ++i) {
    for (float v : em.items[i].pooled) norm[i] += static_cast<double>(v) * v;
    norm[i] = std::sqrt(norm[i]);
  }
  std::printf("cosine similarity of the pooled embeddings%s\n", recs.size() > n ? " (first 24 sequences)" : "");
  std::printf("%-14s", "");
  for (size_t j = 0; j < n; ++j) std::printf(" %6zu", j + 1);
  std::printf("\n");
  for (size_t i = 0; i < n; ++i) {
    std::string name = recs[i].name.substr(0, 11);
    std::printf("%2zu %-11s", i + 1, name.c_str());
    for (size_t j = 0; j < n; ++j) {
      double dot = 0;
      for (size_t k = 0; k < em.items[i].pooled.size(); ++k) dot += static_cast<double>(em.items[i].pooled[k]) * em.items[j].pooled[k];
      std::printf(" %6.3f", norm[i] > 0 && norm[j] > 0 ? dot / (norm[i] * norm[j]) : 0.0);
    }
    std::printf("\n");
  }
}

// ---- commands -----------------------------------------------------------------------------------------------------------------

int cmd_embed(const Opts& o) {
  const bool labelled = o.flag("labels");
  const std::vector<Rec> recs = read_records(o.need("input"), labelled);
  if (!o.has("out") && !o.has("tsv") && !o.has("per-residue") && !o.flag("similarity")) fail("give at least one of --out FILE.safetensors, --tsv FILE, --per-residue FILE, --similarity");
  Device d;
  open_engine(o, d);
  EsmEngine& e = *d.engine;
  const bool per_residue = o.has("per-residue");
  if (per_residue) {  // refuse an output that cannot fit before spending the time
    double est = 0;
    for (const Rec& r : recs) est += static_cast<double>(std::min<size_t>(r.seq.size(), static_cast<size_t>(e.max_tokens()))) * e.dim() * 4.0;
    if (est > 2e9 && !o.flag("force")) fail("the per-residue output would be about " + std::to_string(static_cast<long long>(est / 1e6)) + " MB; split the input or pass --force");
  }
  const nn::EsmPool pool = pool_of(o);
  const Embedded em = embed_records(e, recs, pool, per_residue);
  print_embed_summary(em, recs.size(), e);
  EsmEmbeddingSet set;
  set.tag = cli_tag(o, e);
  gather(em, static_cast<size_t>(e.dim()), set);
  for (const Rec& r : recs) set.names.push_back(r.name);
  if (labelled) encode_labels(recs, task_of(o), o.need("input"), set);
  if (o.flag("similarity")) print_similarity(recs, em);
  if (o.has("out")) { save_embedding_set(o.need("out"), set); std::printf("wrote %s  [%lld x %lld]\n", o.need("out").c_str(), static_cast<long long>(set.n), static_cast<long long>(set.dim)); }
  if (o.has("tsv")) {
    std::ofstream f = open_out(o.need("tsv"));
    char buf[32];
    for (size_t i = 0; i < recs.size(); ++i) {
      f << recs[i].name;
      for (float v : em.items[i].pooled) { std::snprintf(buf, sizeof buf, "\t%.7g", static_cast<double>(v)); f << buf; }
      f << "\n";
    }
    if (!f) fail("write failed: " + o.need("tsv"));
    std::printf("wrote %s\n", o.need("tsv").c_str());
  }
  if (per_residue) {
    size_t total = 0;
    for (const EsmEmbedding& it : em.items) total += static_cast<size_t>(it.residues.numel() / static_cast<size_t>(e.dim()));
    Tensor all({static_cast<int64_t>(total), e.dim()}), lens({static_cast<int64_t>(em.items.size())});
    size_t at = 0;
    for (size_t i = 0; i < em.items.size(); ++i) {
      const Tensor& r = em.items[i].residues;
      std::copy(r.data(), r.data() + r.numel(), all.data() + at);
      at += r.numel();
      lens[i] = static_cast<float>(r.numel() / static_cast<size_t>(e.dim()));
    }
    {
      std::vector<std::pair<std::string, Tensor>> t;
      t.emplace_back("residues", std::move(all));
      t.emplace_back("lengths", std::move(lens));
      const std::string path = o.need("per-residue");
      const std::string tmp = path + ".tmp";
      io::write_safetensors(tmp, t);
      std::error_code ec;
      fs::rename(tmp, path, ec);
      if (ec) fail("cannot move " + tmp + " to " + path + ": " + ec.message());
      std::printf("wrote %s  [%zu residue vectors x %d]; row i of sequence k starts after the sum of lengths[0..k)\n", path.c_str(), total, e.dim());
    }
  }
  return 0;
}

int cmd_train_head(const Opts& o) {
  HeadOptions ho;
  ho.task = task_of(o);
  ho.epochs = o.integer("epochs", ho.epochs, 1, 1000000);
  ho.lr = o.num("lr", ho.lr, 1e-9, 100);
  ho.weight_decay = o.num("wd", ho.weight_decay, 0, 10);
  ho.batch = o.integer("batch", ho.batch, 1, 1 << 20);
  ho.val_fraction = o.num("val-fraction", ho.val_fraction, 0, 0.9);
  ho.patience = o.integer("patience", ho.patience, 0, 1000000);
  ho.seed = static_cast<uint64_t>(o.num("seed", 1, 0, 9e15));
  ho.standardize = !o.flag("no-standardize");
  if (o.has("data") == o.has("embeddings")) fail("give exactly one of --data FILE.tsv (label<TAB>sequence, or FASTA with \">name label\") and --embeddings FILE.safetensors");
  EsmEmbeddingSet set;
  if (o.has("embeddings")) {
    set = load_embedding_set(o.need("embeddings"));
    if (set.y.empty()) fail(o.need("embeddings") + " has no labels (make it with esm-embed --labels)");
    std::printf("loaded %lld cached embeddings of dimension %lld from %s\n", static_cast<long long>(set.n), static_cast<long long>(set.dim), o.need("embeddings").c_str());
  } else {
    const std::vector<Rec> recs = read_records(o.need("data"), true);
    Device d;
    open_engine(o, d);
    EsmEngine& e = *d.engine;
    const std::string tag = cli_tag(o, e);
    std::vector<std::string> names;
    for (const Rec& r : recs) names.push_back(digest(r.seq));
    bool cached = false;
    if (o.has("cache") && fs::exists(o.need("cache"))) {
      try {
        EsmEmbeddingSet c = load_embedding_set(o.need("cache"));
        if (c.tag == tag && c.names == names && c.dim == e.dim()) { set = std::move(c); cached = true; }
        else std::printf("cache %s was made for other sequences or another model / pooling: embedding again\n", o.need("cache").c_str());
      } catch (const std::exception& ex) {
        std::printf("cache %s is unusable (%s): embedding again\n", o.need("cache").c_str(), ex.what());
      }
    }
    if (cached) std::printf("using cached embeddings %s\n", o.need("cache").c_str());
    else {
      const Embedded em = embed_records(e, recs, pool_of(o), false);
      print_embed_summary(em, recs.size(), e);
      set.tag = tag;
      set.names = names;
      gather(em, static_cast<size_t>(e.dim()), set);
      if (o.has("cache")) {
        EsmEmbeddingSet tmp = set;
        encode_labels(recs, ho.task, o.need("data"), tmp);
        save_embedding_set(o.need("cache"), tmp);
        std::printf("cached the embeddings in %s\n", o.need("cache").c_str());
      }
    }
    encode_labels(recs, ho.task, o.need("data"), set);
  }
  if (ho.task == HeadTask::Classify) {
    std::vector<size_t> count(set.classes.size() ? set.classes.size() : 2, 0);
    for (float v : set.y) { const size_t c = static_cast<size_t>(v); if (c < count.size()) ++count[c]; }
    std::printf("classes:");
    for (size_t c = 0; c < count.size(); ++c) std::printf(" %s=%zu", set.classes.empty() ? std::to_string(c).c_str() : set.classes[c].c_str(), count[c]);
    std::printf("\n");
  }
  EsmHead head;
  const auto t0 = std::chrono::steady_clock::now();
  const HeadReport r = train_esm_head(set, ho, head);
  std::printf("trained a linear %s head on %lld examples, validated on %lld: %d epochs (best %d) in %.2fs\n", ho.task == HeadTask::Classify ? "classification" : "regression", static_cast<long long>(r.train_n),
              static_cast<long long>(r.val_n), r.epochs_run, r.best_epoch, seconds_since(t0));
  std::printf("train %s %.4f  loss %.4f", r.metric.c_str(), r.train_metric, r.train_loss);
  if (r.val_n > 0) std::printf("   |   validation %s %.4f  loss %.4f", r.metric.c_str(), r.val_metric, r.val_loss);
  std::printf("\n");
  if (r.val_n == 0) std::printf("note: no validation split (--val-fraction 0 or too few examples): the numbers above are training numbers\n");
  if (o.has("out")) { save_esm_head(o.need("out"), head); std::printf("wrote %s\n", o.need("out").c_str()); }
  else std::printf("(no --out: the head was not saved)\n");
  return 0;
}

int cmd_predict(const Opts& o) {
  const EsmHead head = load_esm_head(o.need("head"));
  const std::vector<Rec> recs = read_records(o.need("input"), false);
  Device d;
  open_engine(o, d);
  EsmEngine& e = *d.engine;
  if (head.dim != e.dim()) fail("the head was trained on " + std::to_string(head.dim) + "-dimensional embeddings, this model makes " + std::to_string(e.dim()));
  const std::string tag = cli_tag(o, e);
  if (!head.tag.empty() && head.tag != tag && !o.flag("ignore-tag"))
    fail("the head was trained on embeddings of \"" + head.tag + "\" but this run makes \"" + tag + "\" (another model, pooling or length setting); pass --ignore-tag to use it anyway");
  const Embedded em = embed_records(e, recs, pool_of(o), false);
  print_embed_summary(em, recs.size(), e);
  std::ofstream file;
  if (o.has("out")) file = open_out(o.need("out"));
  std::ostream& out = o.has("out") ? static_cast<std::ostream&>(file) : static_cast<std::ostream&>(std::cout);
  std::vector<float> s(static_cast<size_t>(head.outputs));
  char buf[32];
  for (size_t i = 0; i < recs.size(); ++i) {
    esm_head_scores(head, em.items[i].pooled.data(), s.data());
    out << recs[i].name << "\t";
    if (head.task == HeadTask::Classify) {
      const size_t c = static_cast<size_t>(std::max_element(s.begin(), s.end()) - s.begin());
      out << (head.classes.empty() ? std::to_string(c) : head.classes[c]);
    }
    for (float v : s) { std::snprintf(buf, sizeof buf, "%s%.6g", head.task == HeadTask::Classify ? "\t" : "", static_cast<double>(v)); out << buf; }
    out << "\n";
  }
  if (!out) fail("write failed");
  if (o.has("out")) std::printf("wrote %s\n", o.need("out").c_str());
  return 0;
}

int cmd_score(const Opts& o) {
  if (o.has("sequence") == o.has("fasta")) fail("give exactly one of --sequence SEQ and --fasta FILE");
  std::string wt;
  if (o.has("sequence")) wt = squeeze(o.need("sequence"));
  else {
    const std::vector<Rec> r = read_records(o.need("fasta"), false);
    if (r.size() != 1) fail(o.need("fasta") + " holds " + std::to_string(r.size()) + " sequences: esm-score takes exactly one wild type");
    wt = r[0].seq;
  }
  if (wt.empty()) fail("empty wild-type sequence");
  const int modes = int(o.has("variants")) + int(o.has("variants-file")) + int(o.flag("scan"));
  if (modes != 1) fail("give exactly one of --variants A12G,K45R:L7P  |  --variants-file FILE (one variant per line)  |  --scan (every substitution at every position)");
  Device d;
  open_engine(o, d);
  EsmEngine& e = *d.engine;
  if (!e.has_lm_head()) fail("this checkpoint has no masked-LM head (lm_head.*): use an EsmForMaskedLM checkpoint such as facebook/esm2_t12_35M_UR50D");
  std::ofstream file;
  if (o.has("out")) file = open_out(o.need("out"));
  std::ostream& out = o.has("out") ? static_cast<std::ostream&>(file) : static_cast<std::ostream&>(std::cout);
  char buf[48];
  const auto t0 = std::chrono::steady_clock::now();
  size_t rows = 0;
  if (o.flag("scan")) {
    const Tensor lp = e.masked_marginals(wt);
    const io::EsmTokenizer& tok = e.tokenizer();
    const std::vector<int> ids = e.encode_residues(wt);
    const int64_t V = lp.dim(1);
    out << "position\twild_type\tmutant\tscore\n";
    for (size_t p = 0; p < ids.size(); ++p) {
      const std::string w = tok.token(ids[p]);
      for (char m : std::string("ACDEFGHIKLMNPQRSTVWY")) {
        if (std::string(1, m) == w) continue;
        const int to = tok.id_of(std::string(1, m));
        if (to < 0 || to >= V) continue;
        std::snprintf(buf, sizeof buf, "%.6g", static_cast<double>(lp[p * static_cast<size_t>(V) + static_cast<size_t>(to)]) - lp[p * static_cast<size_t>(V) + static_cast<size_t>(ids[p])]);
        out << p + 1 << "\t" << w << "\t" << m << "\t" << buf << "\n";
        ++rows;
      }
    }
  } else {
    std::vector<std::string> variants;
    if (o.has("variants")) {
      std::string cur;
      for (char c : o.need("variants") + ",") {
        if (c == ',' || c == ' ' || c == ';' || c == '\t') { if (!cur.empty()) variants.push_back(cur); cur.clear(); }
        else cur.push_back(c);
      }
    } else {
      std::istringstream in(read_esm_text_file(o.need("variants-file")));
      std::string l;
      while (std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        l = squeeze(l);
        if (!l.empty() && l[0] != '#') variants.push_back(l);
      }
    }
    if (variants.empty()) fail("no variants given");
    const std::vector<double> sc = e.score_variants(wt, variants);
    out << "variant\tscore\n";
    for (size_t i = 0; i < variants.size(); ++i) { std::snprintf(buf, sizeof buf, "%.6g", sc[i]); out << variants[i] << "\t" << buf << "\n"; }
    rows = variants.size();
  }
  if (!out) fail("write failed");
  std::printf("scored %zu %s in %.2fs (%zu forward passes), peak memory %.0f MB\n", rows, o.flag("scan") ? "substitutions" : "variants", seconds_since(t0), e.stats().rows, peak_rss_mb());
  return 0;
}

int cmd_make_tiny(const Opts& o) {
  EsmRandomSpec sp;
  sp.hidden = o.integer("hidden", 64, 2, 8192);
  sp.layers = o.integer("layers", 2, 1, 128);
  sp.heads = o.integer("heads", 4, 1, 256);
  sp.inter = o.integer("inter", 4 * sp.hidden, 1, 1 << 16);
  sp.max_pos = o.integer("max-pos", 1026, 8, 1 << 14);
  sp.seed = static_cast<uint64_t>(o.integer("seed", 1, 0, 1 << 30));
  sp.rotary = !o.flag("absolute");
  sp.lm_head = !o.flag("no-lm-head");
  if (o.flag("nt")) {  // the real Nucleotide Transformer v1 layout: 4107-line vocab.txt over a 4105-row table, no end token, absolute positions
    if (o.flag("dna")) fail("give --nt or --dna, not both");
    sp.nt_v1 = true;
    sp.rotary = false;
    sp.token_dropout = true;
    sp.max_pos = o.integer("max-pos", 1002, 8, 1 << 14);
    sp.ln_eps = 1e-12f;
  }
  if (o.flag("dna")) {  // a small DNA vocabulary with 3-mers and an invented layout (quick tests; --nt is the real 6-mer layout)
    sp.vocab = {"<unk>", "<pad>", "<mask>", "<cls>", "<eos>", "<bos>"};
    const std::string acgt = "ACGT";
    for (char a : acgt) for (char b : acgt) for (char c : acgt) sp.vocab.push_back(std::string{a, b, c});
    for (char c : std::string("ACGTN")) sp.vocab.emplace_back(1, c);
    sp.token_dropout = false;
  }
  write_random_esm_model(o.need("out"), sp);
  std::printf("wrote a random %s model (hidden %d, %d layers, %d heads) to %s\n", o.flag("nt") ? "Nucleotide Transformer v1 layout" : o.flag("dna") ? "DNA (3-mer)" : "protein", sp.hidden, sp.layers, sp.heads, o.need("out").c_str());
  return 0;
}

int cmd_make_data(const Opts& o) {
  const int n = o.integer("n", 200, 4, 1 << 22), len = o.integer("len", 60, 12, 1 << 14);
  const HeadTask task = task_of(o);
  uint64_t s = static_cast<uint64_t>(o.integer("seed", 1, 0, 1 << 30)) * 2654435761u + 12345u;
  auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  std::ofstream f = open_out(o.need("out"));
  const std::string motif = "WCWHW";
  for (int i = 0; i < n; ++i) {
    const int L = len * 3 / 4 + static_cast<int>(next() % static_cast<uint64_t>(len / 2 + 1));
    std::string seq;
    for (int k = 0; k < L; ++k) seq.push_back(aa[next() % aa.size()]);
    if (task == HeadTask::Classify) {
      const bool has = i % 2 == 1;
      for (char& c : seq) if (c == 'W') c = 'A';  // the motif residues are rare outside the motif
      if (has) { const size_t at = next() % (seq.size() - motif.size()); seq.replace(at, motif.size(), motif); }
      f << (has ? "motif" : "plain") << "\t" << seq << "\n";
    } else {
      double y = 0;
      for (char c : seq) y += (c == 'K' || c == 'R') ? 1.0 : (c == 'D' || c == 'E') ? -1.0 : 0.0;
      y = y / static_cast<double>(seq.size()) * 10.0 + (static_cast<double>(next() % 1000) / 1000.0 - 0.5) * 0.2;
      char buf[32];
      std::snprintf(buf, sizeof buf, "%.4f", y);
      f << buf << "\t" << seq << "\n";
    }
  }
  if (!f) fail("write failed: " + o.need("out"));
  std::printf("wrote %d synthetic %s examples to %s\n", n, task == HeadTask::Classify ? "motif / plain classification" : "net-charge regression", o.need("out").c_str());
  return 0;
}

void print_help() {
  std::printf(
      "ESM-2 / Nucleotide Transformer commands (Hugging Face EsmModel / EsmForMaskedLM folders: config.json, model.safetensors, vocab.txt)\n"
      "  esm-embed      --model DIR --input FILE [--out FILE.safetensors] [--tsv FILE] [--per-residue FILE] [--similarity] [--labels --task classify|regress]\n"
      "  esm-train-head --model DIR --data FILE.tsv | --embeddings FILE   --out HEAD.safetensors [--task classify|regress] [--cache FILE]\n"
      "                 [--epochs N] [--lr X] [--wd X] [--batch N] [--val-fraction X] [--patience N] [--seed N] [--no-standardize]\n"
      "  esm-predict    --model DIR --head HEAD.safetensors --input FILE [--out FILE.tsv] [--ignore-tag]\n"
      "  esm-score      --model DIR (--sequence SEQ | --fasta FILE) (--variants A12G,K45R:L7P | --variants-file FILE | --scan) [--out FILE.tsv]\n"
      "  esm-make-tiny  --out DIR [--hidden N] [--layers N] [--heads N] [--inter N] [--nt | --dna] [--absolute] [--no-lm-head]\n"
      "  esm-make-data  --out FILE.tsv [--n N] [--len N] [--task classify|regress] [--seed N]\n"
      "model options (embed / train-head / predict / score): [--pool mean|cls|all] [--long truncate|window] [--stride N] [--max-tokens N] [--rows N] [--normalize]\n"
      "                 [--no-uppercase] [--cpu] [--gpu-share X] [--slice-ms X] [--weight-budget-mb N (default 512)] [--buckets single|N,N,...]\n"
      "input: FASTA (\">name [label]\") or lines \"sequence\", \"name<TAB>sequence\"; training data \"label<TAB>sequence\"\n"
      "--pool mean = mean over residues (without <cls>/<eos>), cls = the <cls> vector, all = mean over every token (a sequence embedded in several --long window\n"
      "windows has no such mean: it gets the mean over residues, and a note says so); sequences longer than the model's row limit (1024 tokens for ESM-2, 1000 for\n"
      "Nucleotide Transformer; --max-tokens may raise it for a rotary model up to 1024, never beyond the position table of an absolute one) are truncated unless\n"
      "--long window is given. Nucleotide Transformer v1 rows have no <eos>, as in its tokenizer. Every length bucket is a graph with its own copy of the weights:\n"
      "--weight-budget-mb caps what the cached graphs hold (older ones are dropped first), --buckets single uses one graph of --max-tokens rows (least memory).\n"
      "Variant scores are masked marginals log p(mut) - log p(wt), higher = preferred.\n");
}

}  // namespace

bool is_esm_command(const std::string& mode) {
  return mode == "esm-embed" || mode == "esm-train-head" || mode == "esm-predict" || mode == "esm-score" || mode == "esm-make-tiny" || mode == "esm-make-data" || mode == "esm-help";
}

int run_esm_command(int argc, char** argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "esm-help") { print_help(); return 0; }
    const Opts o = parse_opts(argc, argv);
    if (o.cmd == "esm-embed") return cmd_embed(o);
    if (o.cmd == "esm-train-head") return cmd_train_head(o);
    if (o.cmd == "esm-predict") return cmd_predict(o);
    if (o.cmd == "esm-score") return cmd_score(o);
    if (o.cmd == "esm-make-tiny") return cmd_make_tiny(o);
    if (o.cmd == "esm-make-data") return cmd_make_data(o);
    print_help();
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

}  // namespace aic::engine
