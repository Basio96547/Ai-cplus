// Contracts of encoder fine-tuning that are about what a result folder IS and what a bad setting THROWS (engine/encoder_train.h):
//  * the identity of a fine-tuned encoder (encoder_delta_id) follows the content of its weights: two trainings that end in different
//    weights never share it even when their folders have the same name and the same size (the default output folder is always
//    "encoder_out", and a result file's size depends only on the architecture and the subset), and the same weights give the same id
//    wherever the folder is. The embedder's tag, and with it the semantic memory's refusal of a foreign file, is built on it
//    (tests/test_encoder_embedder_gpu.cpp does that end to end).
//  * every bad setting of train_encoder_on / predict_encoder_on is a std::runtime_error, also those the graph builder of nn/ reports as
//    std::invalid_argument (a LoRA rank above the hidden size, a contrastive run with nothing to train), and no output folder is left.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <typeinfo>

#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "io/safetensors.h"
#include "nn/bert_train.h"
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
static bool verbose() { return std::getenv("AIC_TEST_VERBOSE") != nullptr; }
static EventSink quiet_sink() {
  return [](const Event& e) { if (verbose() && e.kind == Event::Kind::Log) std::cout << "      | " << e.text << "\n"; };
}
static EncoderTrainResult run_cpu(const EncoderTrainSpec& sp) {
  Control ctl;
  return train_encoder_on(make_cpu_exec_factory(), sp, quiet_sink(), ctl);
}

// "" when f does not throw; the message when it throws std::runtime_error; "<other: TYPE> message" for any other exception.
template <class F> static std::string runtime_error_of(F f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); }
  catch (const std::exception& e) { return std::string("<other: ") + typeid(e).name() + "> " + e.what(); }
  return "";
}
static bool is_runtime_error_text(const std::string& e) { return !e.empty() && e.rfind("<other:", 0) != 0; }

static std::string id_of(const std::string& dir) {
  const nn::BertDelta d(dir);
  return encoder_delta_id(d, read_encoder_result_info(dir).pool);
}
static uintmax_t delta_bytes(const std::string& dir) { return fs::file_size(dir + "/encoder_delta.safetensors"); }

static EncoderTrainSpec embed_spec(const std::string& ug, const std::string& data, const std::string& out, uint64_t seed) {
  EncoderTrainSpec sp = fx::base_spec(ug, data, out, EncoderTask::Embed);
  sp.subset = nn::BertSubset::LastN;
  sp.last_layers = 1;
  sp.steps = 15;
  sp.batch = 8;
  sp.seq = 24;
  sp.lr = 2e-3;
  sp.seed = seed;
  sp.keep_predictions = 0;
  fs::remove_all(out);
  return sp;
}

static void test_identity(const std::string& root, const std::string& ug) {
  std::cout << "[identity of a fine-tuned encoder]\n";
  const std::string data = root + "/pairs.tsv";
  fx::write_file(data, fx::make_pair_data(40, 3));
  // the same folder name in different places, the same settings, only the seed differs
  const std::string r1 = root + "/run1/enc", r2 = root + "/run2/enc", r3 = root + "/run3/enc";
  run_cpu(embed_spec(ug, data, r1, 1));
  run_cpu(embed_spec(ug, data, r2, 2));
  run_cpu(embed_spec(ug, data, r3, 1));
  check(fs::path(r1).filename() == fs::path(r2).filename() && delta_bytes(r1) == delta_bytes(r2), "two results, both folders named \"enc\", encoder_delta.safetensors of " + std::to_string(delta_bytes(r1)) + " bytes each: what the old tag looked at is equal");
  const std::string i1 = id_of(r1), i2 = id_of(r2), i3 = id_of(r3);
  check(i1 != i2, "...but the ids differ: " + i1 + " vs " + i2);
  check(i1 == i3, "the same training repeated (same seed, another place) has the same id " + i1);
  const std::string moved = root + "/somewhere/else/renamed_result";
  fs::create_directories(moved);
  for (const auto& e : fs::directory_iterator(r1)) fs::copy_file(e.path(), moved + "/" + e.path().filename().string());
  check(id_of(moved) == i1, "a copy of the folder under another name and path has the same id (a memory survives moving the result)");
  check(i1.size() == 16 + 5 && i1.substr(16) == ":mean", "the id is 16 hex digits and the pooling: " + i1);

  // one flipped bit of one weight is another encoder; rewriting the same tensors (another file layout) is not
  {
    const std::string tweaked = root + "/tweaked";
    fs::create_directories(tweaked);
    for (const auto& e : fs::directory_iterator(r1)) fs::copy_file(e.path(), tweaked + "/" + e.path().filename().string(), fs::copy_options::overwrite_existing);
    const io::SafetensorsFile st(tweaked + "/encoder_delta.safetensors");
    std::vector<std::pair<std::string, Tensor>> all;
    for (const auto& [name, info] : st.tensors()) all.emplace_back(name, st.load(name));
    io::write_safetensors(tweaked + "/encoder_delta.safetensors", all);
    check(id_of(tweaked) == i1, "the same tensors written to a file again (header and order may differ): the same id, so it depends on the weights, not on the bytes of the file");
    Tensor& t = all.back().second;
    uint32_t bits;
    std::memcpy(&bits, t.data(), 4);
    bits ^= 1u;  // the lowest mantissa bit of the first value of one tensor
    std::memcpy(t.data(), &bits, 4);
    io::write_safetensors(tweaked + "/encoder_delta.safetensors", all);
    check(id_of(tweaked) != i1, "one flipped bit in one weight: another id");
  }
  // the pooling is part of it
  {
    const nn::BertDelta d(r1);
    check(encoder_delta_id(d, nn::BertPool::Mean) != encoder_delta_id(d, nn::BertPool::Cls), "mean and CLS pooling of the same weights are different embedders");
  }
  // LoRA: the adapter tensors, rank and alpha count; a result without an encoder_delta file (head only + LoRA) has an id too
  {
    EncoderTrainSpec a = embed_spec(ug, data, root + "/lora_a/enc", 1), b = embed_spec(ug, data, root + "/lora_b/enc", 1), c = embed_spec(ug, data, root + "/lora_c/enc", 2);
    for (EncoderTrainSpec* s : {&a, &b, &c}) { s->subset = nn::BertSubset::HeadOnly; s->lora_rank = 4; s->lr = 3e-3; }
    run_cpu(a);
    run_cpu(b);
    run_cpu(c);
    check(!fs::exists(a.out_dir + "/encoder_delta.safetensors") && fs::exists(a.out_dir + "/adapter_model.safetensors"), "a head-only LoRA result holds only the adapter");
    check(id_of(a.out_dir) == id_of(b.out_dir) && id_of(a.out_dir) != id_of(c.out_dir), "LoRA results: same seed same id, another seed another id");
    // the same adapter with another alpha is another encoder (the merge scales by alpha / rank)
    const std::string alpha = root + "/lora_alpha";
    fs::create_directories(alpha);
    for (const auto& e : fs::directory_iterator(a.out_dir)) fs::copy_file(e.path(), alpha + "/" + e.path().filename().string(), fs::copy_options::overwrite_existing);
    std::string cfg = fx::slurp(alpha + "/adapter_config.json");
    const size_t at = cfg.find("\"lora_alpha\":");
    check(at != std::string::npos, "the PEFT config names lora_alpha");
    if (at != std::string::npos) {
      cfg.replace(at, cfg.find_first_of(",\n}", at) - at, "\"lora_alpha\": 3.5");
      fx::write_file(alpha + "/adapter_config.json", cfg);
      check(id_of(alpha) != id_of(a.out_dir), "the same adapter tensors with another lora_alpha: another id");
    }
  }
}

static void test_errors(const std::string& root, const std::string& wp, const std::string& ug) {
  std::cout << "[bad settings are std::runtime_error]\n";
  fx::write_file(root + "/cls.tsv", fx::make_cls_data(40, 4));
  fx::write_file(root + "/ner.tsv", fx::make_ner_data(30, 5));
  fx::write_file(root + "/emb.tsv", fx::make_pair_data(40, 6));
  struct Case { const char* what; EncoderTask task; void (*mutate)(EncoderTrainSpec&); const char* expect; };
  const Case cases[] = {
      {"LoRA rank above the hidden size (classification)", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.lora_rank = 4000; }, "lora_rank 4000"},
      {"LoRA rank above the hidden size (NER)", EncoderTask::Ner, [](EncoderTrainSpec& s) { s.lora_rank = 4000; }, "lora_rank"},
      {"LoRA rank above the hidden size (embeddings)", EncoderTask::Embed, [](EncoderTrainSpec& s) { s.lora_rank = 4000; }, "lora_rank"},
      {"contrastive run, head only, no LoRA: nothing to train", EncoderTask::Embed, [](EncoderTrainSpec& s) { s.subset = nn::BertSubset::HeadOnly; }, "nothing is trainable"},
      {"batch of a billion (classification)", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.batch = 1000000000; }, "batch"},
      {"batch of a billion (embeddings: batch * 3 would overflow an int)", EncoderTask::Embed, [](EncoderTrainSpec& s) { s.batch = 2000000000; }, "batch"},
      {"batch of 4097", EncoderTask::Ner, [](EncoderTrainSpec& s) { s.batch = 4097; }, "batch"},
      {"last_layers 0", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.last_layers = 0; }, "last_layers"},
      {"seq 3", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.seq = 3; }, "seq"},
      {"label smoothing 1", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.label_smoothing = 1; }, "label_smoothing"},
      {"temperature NaN", EncoderTask::Embed, [](EncoderTrainSpec& s) { s.temperature = std::nan(""); }, "temperature"},
      {"temperature infinite", EncoderTask::Embed, [](EncoderTrainSpec& s) { s.temperature = INFINITY; }, "temperature"},
      {"init_from a folder that is no result", EncoderTask::Cls, [](EncoderTrainSpec& s) { s.init_from = "/nonexistent"; }, "encoder_train.json"},
  };
  for (const Case& c : cases) {
    const bool embed = c.task == EncoderTask::Embed;
    const std::string data = root + (c.task == EncoderTask::Cls ? "/cls.tsv" : c.task == EncoderTask::Ner ? "/ner.tsv" : "/emb.tsv");
    EncoderTrainSpec sp = fx::base_spec(embed ? ug : wp, data, root + "/bad_out", c.task);
    sp.steps = 2;
    sp.keep_predictions = 0;
    c.mutate(sp);
    fs::remove_all(sp.out_dir);
    const std::string e = runtime_error_of([&] { run_cpu(sp); });
    check(is_runtime_error_text(e) && has(e, c.expect) && !fs::exists(sp.out_dir), std::string(c.what) + ": \"" + e.substr(0, 100) + "\"" + (fs::exists(sp.out_dir) ? " (output folder left behind)" : ""));
  }

  // a result whose encoder_train.json was edited into something the graph builder refuses: predict reports it the same way
  {
    EncoderTrainSpec sp = fx::base_spec(wp, root + "/cls.tsv", root + "/res_cls", EncoderTask::Cls);
    sp.subset = nn::BertSubset::LastN;
    sp.last_layers = 1;
    sp.steps = 3;
    sp.keep_predictions = 0;
    fs::remove_all(sp.out_dir);
    run_cpu(sp);
    std::string js = fx::slurp(sp.out_dir + "/encoder_train.json");
    const size_t at = js.find("\"last_layers\":");
    check(at != std::string::npos, "encoder_train.json names last_layers");
    if (at != std::string::npos) {
      js.replace(at, js.find_first_of(",}", at) - at, "\"last_layers\":0");
      fx::write_file(sp.out_dir + "/encoder_train.json", js);
      EncoderPredictSpec ps;
      ps.model_dir = wp;
      ps.result_dir = sp.out_dir;
      ps.texts = {"abc def"};
      const std::string e = runtime_error_of([&] { predict_encoder_on(make_cpu_exec_factory(), ps); });
      check(is_runtime_error_text(e) && has(e, "last_layers"), "predict with a result that says last_layers 0: \"" + e.substr(0, 80) + "\"");
    }
  }
}

int main() {
  const std::string root = (fs::temp_directory_path() / "aic_test_encoder_contract").string();
  fs::remove_all(root);
  fs::create_directories(root);
  try {
    const std::string wp = fx::make_wordpiece_model(root), ug = fx::make_unigram_model(root);
    test_identity(root, ug);
    test_errors(root, wp, ug);
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "FAILED: " + std::to_string(g_fail) + " checks\n" : "all encoder contract checks passed\n");
  return g_fail ? 1 : 0;
}
