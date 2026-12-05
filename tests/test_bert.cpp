// CPU tests of the BERT encoder graph (nn/bert) against the float64 numpy reference of tests/data/bert_tiny
// (scripts/bert_reference.py, itself cross-checked against Hugging Face transformers): the same sequence alone, padded and in a batch
// must give the reference vector, whichever tensor-name convention the checkpoint uses.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <iostream>
#include <map>

#include "io/json.h"
#include "io/safetensors.h"
#include "nn/bert.h"
#include "runtime/executor.h"

using namespace aic;
namespace fs = std::filesystem;
static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

static std::string data_dir() {
  std::vector<fs::path> cands;
  if (const char* e = std::getenv("AIC_TEST_DATA")) cands.push_back(fs::path(e) / "bert_tiny");
  cands.push_back("tests/data/bert_tiny");
  cands.push_back("../tests/data/bert_tiny");
  for (const auto& c : cands) if (fs::exists(c / "expected.json")) return c.string();
  return "";
}

struct Case {
  std::vector<int> ids;
  std::vector<double> pooled, pooled_l2;
  std::vector<std::vector<double>> hidden;  // only the first cases
};

static std::vector<Case> load_cases(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/expected.json"));
  std::vector<Case> out;
  for (const io::Json& c : j.get("cases")->a) {
    Case k;
    for (const io::Json& v : c.get("ids")->a) k.ids.push_back(static_cast<int>(v.n));
    for (const io::Json& v : c.get("pooled")->a) k.pooled.push_back(v.n);
    for (const io::Json& v : c.get("pooled_l2")->a) k.pooled_l2.push_back(v.n);
    if (const io::Json* h = c.get("hidden"))
      for (const io::Json& row : h->a) {
        std::vector<double> r;
        for (const io::Json& v : row.a) r.push_back(v.n);
        k.hidden.push_back(std::move(r));
      }
    out.push_back(std::move(k));
  }
  return out;
}

// Loads every parameter of the model from the checkpoint (names with or without a prefix) and runs one padded batch.
struct Run {
  nn::BertConfig cfg;
  nn::BertModel model;
  std::unique_ptr<Executor> ex;
  Tensor words, positions, type_row;
};

static Run make_run(const std::string& dir, const std::string& weights, const std::string& prefix, int batch, int seq) {
  Run r;
  r.cfg = nn::read_bert_config(dir);
  r.cfg.batch = batch;
  r.cfg.seq = seq;
  r.model = nn::build_bert(r.cfg);
  Program prog = compile(r.model.g, r.model.pooled, {r.model.pooled, r.model.hidden_out}, 16, false);
  r.ex = std::make_unique<Executor>(std::move(prog));
  const io::SafetensorsFile st(dir + "/" + weights);
  for (const auto& [name, id] : r.model.params) r.ex->param(id) = st.load(prefix + name);
  r.words = st.load(prefix + "embeddings.word_embeddings.weight");
  r.positions = st.load(prefix + "embeddings.position_embeddings.weight");
  const Tensor types = st.load(prefix + "embeddings.token_type_embeddings.weight");
  r.type_row = Tensor({r.cfg.hidden});
  for (int h = 0; h < r.cfg.hidden; ++h) r.type_row[static_cast<size_t>(h)] = types[static_cast<size_t>(h)];
  return r;
}

// sequences[i] occupies batch row i; unused rows stay empty (length 0)
static void run(Run& r, const std::vector<std::vector<int>>& sequences) {
  const int H = r.cfg.hidden, S = r.cfg.seq, B = r.cfg.batch;
  Tensor emb({static_cast<int64_t>(B) * S, H}, 0.0f), lens({B}, 0.0f), pool({B, static_cast<int64_t>(B) * S}, 0.0f);
  for (size_t k = 0; k < sequences.size(); ++k) {
    const auto& t = sequences[k];
    lens[k] = static_cast<float>(t.size());
    for (size_t pos = 0; pos < t.size(); ++pos) {
      float* dst = emb.data() + (k * static_cast<size_t>(S) + pos) * static_cast<size_t>(H);
      const float* w = r.words.data() + static_cast<size_t>(t[pos]) * static_cast<size_t>(H);
      const float* p = r.positions.data() + (pos + static_cast<size_t>(r.cfg.pos_offset)) * static_cast<size_t>(H);
      for (int h = 0; h < H; ++h) dst[h] = w[h] + p[h] + r.type_row[static_cast<size_t>(h)];
      pool[k * static_cast<size_t>(B) * static_cast<size_t>(S) + k * static_cast<size_t>(S) + pos] = 1.0f / static_cast<float>(t.size());
    }
  }
  r.ex->set_input(r.model.emb, emb);
  r.ex->set_input(r.model.lens, lens);
  r.ex->set_input(r.model.pool, pool);
  r.ex->run();
}

static double max_diff(const float* got, const std::vector<double>& want) {
  double m = 0;
  for (size_t i = 0; i < want.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(got[i]) - want[i]));
  return m;
}

static void write_config(const std::string& path, const std::string& model_type, const std::string& act, const std::string& pos) {
  std::ofstream f(path);
  f << "{\"model_type\":\"" << model_type << "\",\"vocab_size\":64,\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,"
       "\"intermediate_size\":64,\"max_position_embeddings\":32,\"hidden_act\":\"" << act << "\",\"position_embedding_type\":\"" << pos << "\"}";
}

int main() {
  const std::string dir = data_dir();
  check(!dir.empty(), "fixture tests/data/bert_tiny found");
  if (dir.empty()) return 1;
  const std::vector<Case> cases = load_cases(dir);
  check(cases.size() >= 10, "fixture holds at least 10 sequences");
  constexpr double tol = 2e-5;  // float32 round-off against a float64 reference is about 1e-6 here

  std::cout << "[config]\n";
  const nn::BertConfig c = nn::read_bert_config(dir);
  check(c.hidden == 32 && c.layers == 2 && c.heads == 4 && c.inter == 64 && c.max_pos == 32 && c.vocab == 64, "dimensions read from config.json");
  check(std::fabs(c.ln_eps - 1e-2f) < 1e-9f && c.pos_offset == 0, "layer_norm_eps is read (not assumed) and positions start at 0");
  const std::string tmp = (fs::temp_directory_path() / "aic_test_bert").string();
  fs::create_directories(tmp);
  write_config(tmp + "/config.json", "bert", "gelu_new", "absolute");
  check(throws([&] { nn::read_bert_config(tmp); }), "tanh-GELU checkpoints are refused (not silently computed with erf)");
  write_config(tmp + "/config.json", "bert", "gelu", "relative_key");
  check(throws([&] { nn::read_bert_config(tmp); }), "relative position embeddings are refused");
  write_config(tmp + "/config.json", "llama", "gelu", "absolute");
  check(throws([&] { nn::read_bert_config(tmp); }), "a non-BERT model_type is refused");
  write_config(tmp + "/config.json", "xlm-roberta", "gelu", "absolute");
  check(nn::read_bert_config(tmp).pos_offset == 2, "XLM-R positions start after the padding index (offset 2 for pad_token_id 1)");
  nn::BertConfig too_long = c;
  too_long.seq = 33;
  check(throws([&] { nn::build_bert(too_long); }), "a graph longer than the position table is refused");

  std::cout << "[each sequence alone, exact length]\n";
  double worst = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    Run r = make_run(dir, "model.safetensors", "", 1, static_cast<int>(cases[i].ids.size()));
    run(r, {cases[i].ids});
    worst = std::max(worst, max_diff(r.ex->value(r.model.pooled), cases[i].pooled));
    if (!cases[i].hidden.empty()) {
      const float* h = r.ex->value(r.model.hidden_out);
      for (size_t t = 0; t < cases[i].hidden.size(); ++t) worst = std::max(worst, max_diff(h + t * static_cast<size_t>(c.hidden), cases[i].hidden[t]));
    }
  }
  std::cout << "      worst pooled/hidden error " << worst << "\n";
  check(worst < tol, "pooled vectors and hidden states equal the reference");

  std::cout << "[padding does not change the result]\n";
  Run padded = make_run(dir, "model.safetensors", "", 1, 32);
  worst = 0;
  for (const Case& k : cases) {
    run(padded, {k.ids});
    worst = std::max(worst, max_diff(padded.ex->value(padded.model.pooled), k.pooled));
  }
  std::cout << "      worst error " << worst << "\n";
  check(worst < tol, "every sequence padded to 32 rows gives the reference vector");

  std::cout << "[batches]\n";
  Run batch = make_run(dir, "model.safetensors", "", 4, 32);
  worst = 0;
  bool all_batches = true;
  for (size_t first = 0; first + 4 <= cases.size(); first += 4) {
    run(batch, {cases[first].ids, cases[first + 1].ids, cases[first + 2].ids, cases[first + 3].ids});
    for (size_t k = 0; k < 4; ++k) {
      const double d = max_diff(batch.ex->value(batch.model.pooled) + k * static_cast<size_t>(c.hidden), cases[first + k].pooled);
      worst = std::max(worst, d);
    }
  }
  std::cout << "      worst error " << worst << "\n";
  all_batches = worst < tol;
  check(all_batches, "mixed-length sequences in one batch each give their reference vector");
  // a half-empty batch: unused rows have length 0 and must not disturb the others or produce NaN
  run(batch, {cases[2].ids});
  bool finite = true;
  const float* all = batch.ex->value(batch.model.pooled);
  for (int i = 0; i < 4 * c.hidden; ++i) finite = finite && std::isfinite(all[i]);
  check(finite && max_diff(all, cases[2].pooled) < tol, "empty batch rows stay finite and the real row is unchanged");

  std::cout << "[checkpoint naming]\n";
  Run pref = make_run(dir, "model_prefixed.safetensors", "bert.", 1, 32);
  worst = 0;
  for (const Case& k : cases) {
    run(pref, {k.ids});
    worst = std::max(worst, max_diff(pref.ex->value(pref.model.pooled), k.pooled));
  }
  check(worst < tol, "a checkpoint whose tensors carry the bert. prefix gives the same vectors");

  fs::remove_all(tmp);
  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) : "\nall passed") << "\n";
  return g_fail ? 1 : 0;
}
