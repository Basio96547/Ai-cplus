// aic:gpu
// The GPU embedder with a fine-tuned encoder (engine/embed.h, EmbedOptions::delta_dir) and the semantic memory built on it:
//  * the embedder's tag follows the CONTENT of the delta's weights. Two trainings that differ only in the seed and write to folders of
//    the same name have result files of the same size; a memory built with one used to be accepted by the other and answered with
//    scores from two different embedding spaces. Now it is refused, while the same weights in another place are accepted.
//  * with a delta the embedder cuts texts at the seq the result was trained with (what predict_encoder does) unless max_len says
//    otherwise: the vectors of `embed --delta` are the ones the training measured, also for texts longer than that.
// Needs an OpenCL device (any runtime, incl. PoCL); exits 2 without one.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "engine/embed.h"
#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "engine/semantic_memory.h"
#include "tests/encoder_train_fixture.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
template <class F> static std::string error_of(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
static bool verbose() { return std::getenv("AIC_TEST_VERBOSE") != nullptr; }
static EventSink quiet_sink() {
  return [](const Event& e) { if (verbose() && e.kind == Event::Kind::Log) std::cout << "      | " << e.text << "\n"; };
}
static void train(EncoderTrainSpec sp) {
  fs::remove_all(sp.out_dir);
  Control ctl;
  train_encoder_on(make_cpu_exec_factory(), sp, quiet_sink(), ctl);
}
static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; }
  return d / std::sqrt(na * nb);
}

static EncoderTrainSpec spec(const std::string& ug, const std::string& data, const std::string& out, uint64_t seed) {
  EncoderTrainSpec sp = fx::base_spec(ug, data, out, EncoderTask::Embed);
  sp.subset = nn::BertSubset::LastN;
  sp.last_layers = 1;
  sp.steps = 15;
  sp.batch = 8;
  sp.seq = 24;
  sp.lr = 2e-3;
  sp.seed = seed;
  sp.keep_predictions = 0;
  return sp;
}

static std::vector<std::string> passages(uint64_t seed, size_t n) {
  Rng r(seed);
  std::vector<std::string> v;
  for (size_t i = 0; i < n; ++i) {
    std::string s;
    for (int w = 0; w < 5; ++w) s += (w ? " " : "") + fx::word_of(r, "abcdefghijklmnopqrstuvwxyz", 3, 5);
    v.push_back(s);
  }
  return v;
}

static void test_tag_and_memory(Session& session, const std::string& root, const std::string& ug) {
  std::cout << "[a memory is bound to the weights of its fine-tuned encoder]\n";
  const std::string data = root + "/pairs.tsv";
  fx::write_file(data, fx::make_pair_data(40, 3));
  const std::string r1 = root + "/run1/enc", r2 = root + "/run2/enc", r3 = root + "/run3/enc";
  train(spec(ug, data, r1, 1));
  train(spec(ug, data, r2, 2));
  train(spec(ug, data, r3, 1));
  const uintmax_t s1 = fs::file_size(r1 + "/encoder_delta.safetensors"), s2 = fs::file_size(r2 + "/encoder_delta.safetensors");
  check(fs::path(r1).filename() == fs::path(r2).filename() && s1 == s2, "two results in folders both named \"enc\", encoder_delta.safetensors " + std::to_string(s1) + " bytes each");
  auto open = [&](const std::string& delta) {
    EmbedOptions o;
    o.delta_dir = delta;
    return std::make_unique<Embedder>(session, ug, o);
  };
  const auto e1 = open(r1), e2 = open(r2), e3 = open(r3);
  EmbedOptions plain;
  Embedder base(session, ug, plain);
  std::cout << "      tags: " << e1->tag() << "\n            " << e2->tag() << "\n";
  check(e1->tag() != e2->tag(), "the tags of the two encoders differ");
  check(e1->tag() == e3->tag(), "the same training repeated into another folder has the same tag (so its memory is accepted)");
  check(e1->tag() != base.tag() && has(e1->tag(), "|delta:") && !has(e1->tag(), "enc:"), "a delta changes the tag, and the tag has a fingerprint, not the folder name");

  const std::vector<std::string> texts = passages(9, 12);
  std::vector<SemanticMemory::Item> items;
  for (size_t i = 0; i < texts.size(); ++i) items.push_back({"t" + std::to_string(i), texts[i]});
  const std::string mem_path = root + "/mem.json";
  fs::remove(mem_path);
  MemoryOptions mo;
  mo.path = mem_path;
  {
    SemanticMemory mem(*e1, mo);
    mem.add(items);
  }
  const std::string refusal = error_of([&] { SemanticMemory mem(*e2, mo); });
  check(has(refusal, "different embedding model or settings"), "a memory built with encoder 1 is refused by encoder 2 (\"" + refusal.substr(0, 90) + "...\")");
  std::string answer;
  {
    SemanticMemory mem(*e3, mo);  // same weights, another folder
    const auto hits = mem.search(texts[4], 3);
    answer = hits.empty() ? "" : hits[0].id;
    check(mem.size() == 12 && answer == "t4", "...and accepted by the repeated training of encoder 1: 12 items, a stored text finds itself first (" + answer + ")");
  }
  {
    SemanticMemory mem(*e2, mo, true);  // explicit re-indexing embeds the stored texts again with encoder 2
    check(mem.size() == 12 && mem.tag().find(e2->tag()) != std::string::npos, "with re-indexing encoder 2 takes the file over and rewrites its tag");
  }
  const std::string refusal_back = error_of([&] { SemanticMemory mem(*e1, mo); });
  check(has(refusal_back, "different embedding model or settings"), "after that, encoder 1 is refused by the file");
  const std::string refusal_base = error_of([&] { SemanticMemory mem(base, mo); });
  check(has(refusal_base, "different embedding model or settings"), "and so is the untouched model");
}

static void test_max_len(Session& session, const std::string& root, const std::string& ug) {
  std::cout << "[the embedder cuts texts where the training did]\n";
  const std::string data = root + "/pairs.tsv";
  EncoderTrainSpec sp = spec(ug, data, root + "/lora24", 1);
  sp.subset = nn::BertSubset::HeadOnly;  // LoRA only: the result holds an adapter, no encoder tensors
  sp.lora_rank = 4;
  sp.steps = 25;
  sp.lr = 3e-3;
  train(sp);
  check(read_encoder_result_info(sp.out_dir).seq == 24, "a result trained with seq 24 (the tiny model's position table holds 32)");

  Rng r(4);
  std::vector<std::string> texts;
  for (int n : {3, 5, 12, 20, 12, 20, 5, 12, 20, 3, 12, 20}) {
    std::string s;
    for (int w = 0; w < n; ++w) s += (w ? " " : "") + fx::word_of(r, "abcdefghijklmnopqrstuvwxyz", 3, 5);
    texts.push_back(s);
  }
  EncoderPredictSpec ps;
  ps.model_dir = ug;
  ps.result_dir = sp.out_dir;
  ps.texts = texts;
  ps.cpu = true;
  const auto want = predict_encoder_on(make_cpu_exec_factory(), ps);  // what the training measured: texts cut at 24 tokens

  auto min_cos_to_trainer = [&](const std::vector<std::vector<float>>& v) {
    double m = 1;
    for (size_t i = 0; i < texts.size(); ++i) m = std::min(m, cosine(v[i], want[i].embedding));
    return m;
  };
  EmbedOptions dflt, wide, exact;
  dflt.delta_dir = wide.delta_dir = exact.delta_dir = sp.out_dir;
  wide.max_len = 32;   // explicit: the longest the model's position table allows
  exact.max_len = 24;
  Embedder e_default(session, ug, dflt), e_wide(session, ug, wide), e_exact(session, ug, exact);
  check(e_default.max_len() == 24 && e_exact.max_len() == 24 && e_wide.max_len() == 32, "max_len() is the trained seq by default (24), and an explicit max_len wins (24, 32)");
  const double c_default = min_cos_to_trainer(e_default.embed(texts, "")), c_wide = min_cos_to_trainer(e_wide.embed(texts, "")), c_exact = min_cos_to_trainer(e_exact.embed(texts, ""));
  char buf[200];
  std::snprintf(buf, sizeof buf, "min cosine to predict_encoder over %zu texts, some longer than 24 tokens: default %.6f, max_len 24 %.6f, max_len 32 %.6f", texts.size(), c_default, c_exact, c_wide);
  std::cout << "      " << buf << "\n";
  check(c_default > 0.9999 && c_exact > 0.9999, "the default embedder agrees with predict_encoder on texts longer than the trained seq (fp16 weights on the GPU)");
  check(c_wide < c_default - 0.005, "...which an embedder that does not cut at 24 does not (the texts do reach past 24 tokens, so the check can tell)");
  check(e_default.tag() == e_exact.tag() && e_default.tag() != e_wide.tag(), "the tag records the effective max_len: the default equals an explicit 24, not 32");

  EmbedOptions none;
  Embedder e_plain(session, ug, none);
  check(e_plain.max_len() == std::min(kDefaultEmbedMaxLen, 32), "without a delta the default is " + std::to_string(kDefaultEmbedMaxLen) + ", cut to the model's position table (32): " + std::to_string(e_plain.max_len()));

  // rows bounds the work of one GPU run; a trained length above it means batches of one, not an error. An explicit max_len above rows is one.
  EmbedOptions small_rows = dflt;
  small_rows.rows = 16;
  std::string failed;
  try {
    Embedder e(session, ug, small_rows);
    const auto v = e.embed({texts[3]}, "");
    check(e.max_len() == 24 && !v.empty() && cosine(v[0], want[3].embedding) > 0.9999, "rows 16 with a result trained at seq 24: opens (batches of one) and still agrees with predict_encoder");
  } catch (const std::exception& e) { failed = e.what(); check(false, "rows 16 with a result trained at seq 24 must open: " + failed); }
  small_rows.max_len = 24;
  check(has(error_of([&] { Embedder e(session, ug, small_rows); }), "rows must be at least max_len"), "an explicit max_len above rows is still refused");
  EmbedOptions negative = dflt;
  negative.max_len = -1;
  EmbedOptions tiny = dflt;
  tiny.max_len = 2;
  check(!error_of([&] { Embedder e(session, ug, negative); }).empty() && !error_of([&] { Embedder e(session, ug, tiny); }).empty(), "max_len -1 and 2 are refused");
}

int main() {
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(open_session(1.0, 6.0));
  } catch (const std::exception& e) {
    std::cout << "No OpenCL device: " << e.what() << "\n";
    return 2;
  }
  std::cout << "device: " << session->dev->name() << "\n";
  const std::string root = (fs::temp_directory_path() / "aic_test_encoder_embedder_gpu").string();
  fs::remove_all(root);
  fs::create_directories(root);
  try {
    const std::string ug = fx::make_unigram_model(root);
    test_tag_and_memory(*session, root, ug);
    test_max_len(*session, root, ug);
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "FAILED: " + std::to_string(g_fail) + " checks\n" : "all encoder embedder checks passed\n");
  return g_fail ? 1 : 0;
}
