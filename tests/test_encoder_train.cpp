// Encoder fine-tuning on the CPU executor (engine/encoder_train.h): parsers and their fuzzing, NER sub-word alignment, metrics,
// then the three tasks end to end on the tiny fixtures: loss goes down, a saved result reloads to exactly the predictions the training
// run made, a seed fixes every byte, a result can be continued, bad input fails with a readable error. Finally the REAL-SIZE
// architecture (multilingual-e5-small: 12 layers, hidden 384, 12 heads, ffn 1536) with random weights: one forward and one
// training step, with the time and the process's peak resident memory.
//   test_encoder_train                     everything (the real-size part with a small batch)
//   test_encoder_train realsize SUBSET [batch seq task]   only the real-size run; SUBSET = all|last|head|norm|lora; task = cls|embed
// Behaviour with real pretrained weights is not tested here (no network, no checkpoint): the models are random.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <set>

#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "io/safetensors.h"
#include "nn/bert_train.h"
#include "runtime/executor.h"
#include "tests/encoder_real_size.h"
#include "tests/encoder_train_fixture.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
template <class F> static std::string error_of(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.2e", v); return b; }
static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

static bool verbose() { return std::getenv("AIC_TEST_VERBOSE") != nullptr; }
static EventSink quiet_sink() {
  return [](const Event& e) { if (verbose() && e.kind == Event::Kind::Log) std::cout << "      | " << e.text << "\n"; };
}
static EncoderTrainResult run_cpu(const EncoderTrainSpec& sp, const EventSink& sink = quiet_sink()) {
  Control ctl;
  return train_encoder_on(make_cpu_exec_factory(), sp, sink, ctl);
}
static void run_cpu_noexcept(const EncoderTrainSpec& sp) {
  try { run_cpu(sp); } catch (const std::exception&) {}
}
static std::vector<EncoderPrediction> predict_cpu(const std::string& model, const std::string& result, const std::vector<std::string>& texts, int batch = 0) {
  EncoderPredictSpec ps;
  ps.model_dir = model;
  ps.result_dir = result;
  ps.texts = texts;
  ps.batch = batch;
  return predict_encoder_on(make_cpu_exec_factory(), ps);
}

// ======================================================================================================================================
//  parsers
// ======================================================================================================================================
static void test_parsers() {
  std::cout << "[data parsers]\n";
  ParseStats st;
  auto cls = parse_cls_tsv("\xEF\xBB\xBF" "pos\tgood film\r\nneg\tbad film\r\nno tab here\n\ttext without label\nlabel only\t\n\npos\t  spaced  \n", &st);
  check(cls.size() == 3 && cls[0].label == "pos" && cls[0].text == "good film" && cls[2].text == "spaced", "cls: BOM, CRLF and padding handled");
  check(st.lines == 7 && st.skipped == 4, "cls: lines without TAB, with an empty label or an empty text are counted and skipped (lines " + std::to_string(st.lines) + ", skipped " + std::to_string(st.skipped) + ")");
  check(parse_cls_tsv("").empty() && parse_cls_tsv("\n\n\n").empty() && parse_cls_tsv("a\tb").size() == 1, "cls: empty file, blank lines, no final newline");

  auto ner = parse_ner_conll("-DOCSTART-\tO\n\nEU\tB-ORG\nrejects\tO\n\n\n\nGerman\tB-MISC\n\nPeter B-PER\nBlackburn I-PER\n", &st);
  check(ner.size() == 3 && ner[0].words == std::vector<std::string>{"EU", "rejects"} && ner[0].tags == std::vector<std::string>{"B-ORG", "O"}, "ner: sentences split at blank lines, DOCSTART skipped");
  check(ner[2].words == std::vector<std::string>{"Peter", "Blackburn"} && ner[2].tags[1] == "I-PER", "ner: a space separates token and tag when the line has no TAB");
  auto four = parse_ner_conll("EU NNP B-NP B-ORG\nrejects VBZ B-VP O\n");
  check(four.size() == 1 && four[0].tags == std::vector<std::string>{"B-ORG", "O"} && four[0].words[0] == "EU", "ner: the CoNLL-2003 layout (tag = last column) is read");
  const std::string e1 = error_of([] { parse_ner_conll("a\tO\nlonely\nb\tO\n"); });
  check(has(e1, "line 2"), "ner: a token without a tag throws and names the line (\"" + e1 + "\")");
  check(throws([] { parse_ner_conll("word\t\n"); }) && throws([] { parse_ner_conll("\tO\n"); }), "ner: empty tag / empty token throw");
  check(parse_ner_conll("").empty() && parse_ner_conll("\n\n").empty(), "ner: empty file");

  bool hard = true;
  auto pairs = parse_pair_tsv("a b\tc d\ne\tf\n\nbad line\n", &hard, &st);
  check(pairs.size() == 2 && !hard && st.skipped == 2, "pairs: two columns, lines without a TAB skipped");
  pairs = parse_pair_tsv("a\tb\tn1\nc\td\tn2\n", &hard);
  check(pairs.size() == 2 && hard && pairs[1].negative == "n2", "pairs: third column = hard negative");
  check(has(error_of([&] { parse_pair_tsv("a\tb\tn1\nc\td\n", &hard); }), "1 of 2"), "pairs: a hard negative on only some rows throws");

  check(throws([] { parse_cls_tsv(std::string(kMaxLineBytes + 10, 'x') + "\tabc"); }), "a line longer than the cap throws (not a text file)");
  check(throws([] { read_text_file("/nonexistent/aic/data.tsv"); }), "a missing data file throws");

  check(split_words("  a\tb  c\r\nd ") == std::vector<std::string>{"a", "b", "c", "d"} && split_words("").empty() && split_words(" \t\n").empty(), "split_words");
}

static void test_parser_fuzz() {
  std::cout << "[parser fuzz]\n";
  Rng rng(99);
  const std::string seeds[] = {
      "pos\tgood film\nneg\tbad film\n", "EU\tB-ORG\nrejects\tO\n\nGerman\tB-MISC\n", "a b c\td e f\tn x y\n",
      std::string("\xEF\xBB\xBF" "x\ty\r\n\r\n"), "-DOCSTART-\tO\n\n", std::string("\0\0\t\0\n", 5), "\t\t\t\n\n\t", "\xFF\xFE\xC0\x80\t\xED\xA0\x80\n"};
  size_t ok = 0, threw = 0;
  auto feed = [&](const std::string& s) {
    for (int which = 0; which < 3; ++which) {
      try {
        if (which == 0) (void)parse_cls_tsv(s);
        else if (which == 1) (void)parse_ner_conll(s);
        else { bool h; (void)parse_pair_tsv(s, &h); }
        ++ok;
      } catch (const std::runtime_error&) { ++threw; }  // anything else (or a crash, or a hang) fails the test
    }
  };
  for (int it = 0; it < 4000; ++it) {
    std::string s = seeds[rng.below(std::size(seeds))];
    const int edits = 1 + static_cast<int>(rng.below(8));
    for (int e = 0; e < edits; ++e) {
      const size_t at = rng.below(s.size() + 1);
      switch (rng.below(5)) {
        case 0: s.insert(at, 1, static_cast<char>(rng.below(256))); break;
        case 1: if (!s.empty()) s.erase(at % s.size(), 1 + rng.below(3)); break;
        case 2: s.insert(at, "\t"); break;
        case 3: s.insert(at, "\n"); break;
        default: if (!s.empty()) s[at % s.size()] = static_cast<char>(rng.below(256)); break;
      }
    }
    feed(s);
  }
  std::string random(4096, '\0');
  for (int it = 0; it < 200; ++it) {
    for (char& c : random) c = static_cast<char>(rng.below(256));
    feed(random);
  }
  check(true, "4200 mutated / random inputs through the three parsers: only std::runtime_error, no crash, no hang (" + std::to_string(ok) + " parsed, " + std::to_string(threw) + " rejected)");

  // the result description is read from a file a user can edit
  const std::string dir = (fs::temp_directory_path() / "aic_test_encoder_info").string();
  fs::create_directories(dir);
  const std::string good = "{\"format\":\"aic-encoder-train/1\",\"task\":\"cls\",\"pool\":\"mean\",\"seq\":32,\"batch\":8,\"subset\":\"last\",\"last_layers\":1,\"lora_rank\":0,\"labels\":[\"a\",\"b\"]}";
  fx::write_file(dir + "/encoder_train.json", good);
  check(read_encoder_result_info(dir).labels.size() == 2, "encoder_train.json: a valid file is read");
  size_t info_ok = 0, info_threw = 0;
  for (int it = 0; it < 1500; ++it) {
    std::string s = good;
    const int edits = 1 + static_cast<int>(rng.below(4));
    for (int e = 0; e < edits; ++e) {
      const size_t at = rng.below(s.size());
      if (rng.below(3) == 0) s.erase(at, 1 + rng.below(6));
      else if (rng.below(2) == 0) s[at] = static_cast<char>(rng.below(256));
      else s.insert(at, 1, "\"{}[],:0-1"[rng.below(10)]);
    }
    fx::write_file(dir + "/encoder_train.json", s);
    try { (void)read_encoder_result_info(dir); ++info_ok; } catch (const std::runtime_error&) { ++info_threw; }
  }
  check(true, "1500 mutated encoder_train.json files: only std::runtime_error (" + std::to_string(info_ok) + " read, " + std::to_string(info_threw) + " rejected)");
  fs::remove_all(dir);
}

// ======================================================================================================================================
//  alignment and metrics
// ======================================================================================================================================
static void test_ner_alignment(const std::string& wp) {
  std::cout << "[NER sub-word alignment]\n";
  const TextTokenizer tok = TextTokenizer::from_dir(wp);
  // vocab: ... play(57) ##ing(58) ##ed(59) un(60) ##able(61) hello(62) world(63); letters a=5.., ##a=31..
  auto id = [&](const std::string& t) { const auto v = tok.encode(t); return v.empty() ? -99 : v[0]; };
  check(tok.encode("playing") == std::vector<int>{57, 58} && tok.encode("unable") == std::vector<int>{60, 61} && tok.encode("xyz") == std::vector<int>{id("x"), 31 + 'y' - 'a', 31 + 'z' - 'a'}, "the fixture vocabulary splits the way the tests assume");
  const std::vector<std::string> words = {"hello", "playing", "xyz", "world"};
  const std::vector<int> tags = {3, 4, 5, 6};
  const EncodedNer e = encode_ner(tok, words, &tags, 32);
  // [CLS] hello | play ##ing | x ##y ##z | world [SEP]
  check(e.ids.size() == 9 && e.ids.front() == tok.cls_id() && e.ids.back() == tok.sep_id(), "[CLS] pieces [SEP]");
  check(e.labels == std::vector<int>{-1, 3, 4, -1, 5, -1, -1, 6, -1}, "only the first piece of a word carries its tag; continuation pieces, [CLS] and [SEP] are -1");
  check(e.first_tok == std::vector<int>{1, 2, 4, 7}, "first_tok points at each word's first piece");

  // truncation: seq 6 leaves room for 5 tokens before [SEP]: hello(1) playing(2) = 3, then xyz needs 3 but only 2 fit
  const EncodedNer t = encode_ner(tok, words, &tags, 6);
  check(t.ids.size() == 6 && t.ids.back() == tok.sep_id() && t.first_tok == std::vector<int>{1, 2, 4, -1}, "a sentence longer than seq is cut: the word that does not fit completely keeps the pieces that do, later words get -1");
  check(t.labels == std::vector<int>{-1, 3, 4, -1, 5, -1}, "the cut word's first piece is labelled, [SEP] is not");
  const EncodedNer tiny = encode_ner(tok, words, &tags, 3);
  check(tiny.ids.size() == 3 && tiny.first_tok == std::vector<int>{1, -1, -1, -1}, "seq 3: [CLS] one piece [SEP]");
  const EncodedNer empty = encode_ner(tok, {}, nullptr, 8);
  check(empty.ids.size() == 2 && empty.first_tok.empty(), "no words: [CLS] [SEP]");
  const EncodedNer noprs = encode_ner(tok, words, nullptr, 32);
  check(noprs.ids == e.ids && std::all_of(noprs.labels.begin(), noprs.labels.end(), [](int l) { return l == -1; }), "without tags (prediction) the ids are the same and every label is -1");
  check(throws([&] { encode_ner(tok, words, &tags, 2); }) && throws([&] { std::vector<int> bad = {1}; encode_ner(tok, words, &bad, 8); }), "seq < 3 and a wrong tag count are programming errors that throw");
  const EncodedNer drop = encode_ner(tok, {"hello", "\xEF\xBF\xBD", "world"}, nullptr, 16);  // U+FFFD is removed by the normaliser
  check(drop.first_tok == std::vector<int>{1, -1, 2}, "a word the normaliser removes entirely has no token (first_tok -1) and shifts nothing else");
}

static void test_metrics() {
  std::cout << "[metrics]\n";
  auto F = [](const std::vector<std::vector<std::string>>& g, const std::vector<std::vector<std::string>>& p) { return span_f1(g, p); };
  SpanScore s = F({{"B-PER", "I-PER", "O", "B-LOC"}}, {{"B-PER", "I-PER", "O", "B-LOC"}});
  check(s.gold == 2 && s.predicted == 2 && s.correct == 2 && std::fabs(s.f1 - 1.0) < 1e-12, "identical tags: F1 1");
  s = F({{"B-PER", "I-PER", "O", "B-LOC"}}, {{"B-PER", "O", "O", "B-LOC"}});
  check(s.correct == 1 && s.predicted == 2 && s.gold == 2 && std::fabs(s.f1 - 0.5) < 1e-12, "a span cut short is wrong (exact match of start and end)");
  s = F({{"B-PER", "B-PER"}}, {{"B-PER", "I-PER"}});
  check(s.gold == 2 && s.predicted == 1 && s.correct == 0, "B B is two spans, B I one");
  s = F({{"PER", "PER", "O", "LOC"}}, {{"PER", "PER", "O", "LOC"}});
  check(s.gold == 2 && s.correct == 2, "plain class names (no B-/I-): a run of one type is a span");
  s = F({{"O", "O"}}, {{"O", "O"}});
  check(s.gold == 0 && s.predicted == 0 && s.f1 == 0.0, "no entities at all: precision, recall and F1 0, no division by zero");
  check(throws([&] { F({{"O"}}, {{"O", "O"}}); }) && throws([&] { F({{"O"}}, {}); }), "length mismatch throws");
  const std::vector<double> p = softmax_row(std::vector<float>{1000.f, 1001.f, -1000.f}.data(), 3);
  check(std::fabs(p[0] + p[1] + p[2] - 1.0) < 1e-12 && p[1] > p[0] && p[2] == 0.0, "softmax_row is stable for large logits");

  // info_nce_host against a hand computation: two unit vectors per side
  const std::vector<std::vector<float>> a = {{1, 0}, {0, 1}}, pos = {{1, 0}, {0.6f, 0.8f}};
  // anchor 0: logits (1, 0.6)/T, anchor 1: logits (0, 0.8)/T
  const double T = 0.5;
  auto ce = [](double l0, double l1, int y) { const double m = std::max(l0, l1); return std::log(std::exp(l0 - m) + std::exp(l1 - m)) + m - (y ? l1 : l0); };
  const double fwd = 0.5 * (ce(1 / T, 0.6 / T, 0) + ce(0, 0.8 / T, 1));
  const double bwd = 0.5 * (ce(1 / T, 0, 0) + ce(0.6 / T, 0.8 / T, 1));  // columns: positive 0 vs anchors (1, 0); positive 1 vs anchors (0.6, 0.8)
  check(std::fabs(info_nce_host(a, pos, {}, T, false) - fwd) < 1e-6 && std::fabs(info_nce_host(a, pos, {}, T, true) - 0.5 * (fwd + bwd)) < 1e-6, "info_nce_host: one-sided and symmetric values match a hand computation");
  const std::vector<std::vector<float>> neg = {{0, 1}};
  const double l0 = std::log(std::exp(1 / T) + std::exp(0.6 / T) + std::exp(0.0)) - 1 / T;
  const double l1 = std::log(std::exp(0.0) + std::exp(0.8 / T) + std::exp(1 / T)) - 0.8 / T;
  check(std::fabs(info_nce_host(a, pos, neg, T, true) - 0.5 * (l0 + l1)) < 1e-6, "info_nce_host with a hard negative is one-sided over positives + negatives");
  const Rng r1(5);
  Rng x(5), y(5), z(6);
  std::vector<size_t> v1(20), v2(20), v3(20);
  for (size_t i = 0; i < 20; ++i) v1[i] = v2[i] = v3[i] = i;
  x.shuffle(v1); y.shuffle(v2); z.shuffle(v3);
  check(v1 == v2 && v1 != v3 && std::set<size_t>(v1.begin(), v1.end()).size() == 20, "Rng: the same seed shuffles the same way, another seed differently, nothing is lost");
  (void)r1;
}

// ======================================================================================================================================
//  training
// ======================================================================================================================================
static bool same_predictions(const std::vector<EncoderPrediction>& a, const std::vector<EncoderPrediction>& b, double tol, double* worst = nullptr) {
  if (a.size() != b.size()) return false;
  double w = 0;
  bool ok = true;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].text != b[i].text || a[i].tags != b[i].tags || a[i].words != b[i].words || a[i].scores.size() != b[i].scores.size() || a[i].embedding.size() != b[i].embedding.size()) return false;
    for (size_t k = 0; k < a[i].scores.size(); ++k) {
      ok = ok && a[i].scores[k].label == b[i].scores[k].label;
      w = std::max(w, std::fabs(a[i].scores[k].probability - b[i].scores[k].probability));
    }
    for (size_t k = 0; k < a[i].embedding.size(); ++k) w = std::max(w, static_cast<double>(std::fabs(a[i].embedding[k] - b[i].embedding[k])));
  }
  if (worst) *worst = w;
  return ok && w <= tol;
}

static std::vector<std::string> texts_of(const std::vector<EncoderPrediction>& p) {
  std::vector<std::string> t;
  for (const auto& e : p) t.push_back(e.text);
  return t;
}

static void test_classification(const std::string& root, const std::string& wp) {
  std::cout << "[classification]\n";
  const std::string data = root + "/cls.tsv";
  fx::write_file(data, fx::make_cls_data(120, 11));
  struct Variant { const char* name; nn::BertSubset subset; int last; int lora; double lr; };
  const Variant variants[] = {{"last 1 layer", nn::BertSubset::LastN, 1, 0, 3e-3}, {"last 1 layer + LoRA r4", nn::BertSubset::LastN, 1, 4, 3e-3}, {"head only + LoRA r4", nn::BertSubset::HeadOnly, 1, 4, 3e-3},
                              {"norm+bias", nn::BertSubset::NormBias, 1, 0, 1e-2}, {"all", nn::BertSubset::All, 1, 0, 3e-3}};
  for (const Variant& v : variants) {
    EncoderTrainSpec sp = fx::base_spec(wp, data, root + "/cls_out", EncoderTask::Cls);
    sp.lr = v.lr;
    sp.subset = v.subset;
    sp.last_layers = v.last;
    sp.lora_rank = v.lora;
    sp.steps = 60;
    sp.pool = v.lora ? nn::BertPool::Cls : nn::BertPool::Mean;  // both poolings get exercised
    fs::remove_all(sp.out_dir);
    const EncoderTrainResult r = run_cpu(sp);
    const std::string tag = std::string(v.name) + ": ";
    char buf[160];
    std::snprintf(buf, sizeof buf, "loss %.3f -> %.3f, accuracy %.2f -> %.2f on %zu held-out, %.1f ms/step", r.loss_before, r.loss_after, r.metric_before, r.metric_after, r.eval_examples, r.ms_per_step);
    check(r.held_out && r.eval_examples == 12 && r.train_examples == 108 && r.steps_done == 60, tag + "10% held out (12 of 120), 60 steps");
    check(r.loss_after < r.loss_before - 0.3 && r.metric_after > r.metric_before, tag + buf);
    check(std::isfinite(r.loss_after) && r.metric_after >= 0.75, tag + "reaches accuracy >= 0.75 on held-out data (" + std::to_string(r.metric_after) + ")");

    // what was saved
    const bool trained_base = v.subset != nn::BertSubset::HeadOnly;
    const auto files = fx::folder_bytes(sp.out_dir);
    check(files.count("head.safetensors") && files.count("encoder_train.json") && files.count("encoder_delta.safetensors") == (trained_base ? 1u : 0u) && files.count("adapter_model.safetensors") == (v.lora ? 1u : 0u),
          tag + "result folder holds exactly the expected files (delta only when encoder tensors trained, adapter only with LoRA)");
    bool base_ok = true, no_word = true;
    for (const std::string& n : r.changed_tensors) {
      no_word = no_word && n.find("word_embeddings") == std::string::npos;
      if (v.subset == nn::BertSubset::LastN) base_ok = base_ok && n.rfind("encoder.layer.1.", 0) == 0;
    }
    check(no_word && base_ok && (r.changed_tensors.empty() == !trained_base), tag + "the word table is never in the delta" + (v.subset == nn::BertSubset::LastN ? ", and only layer 1 changed" : ""));
    if (v.subset == nn::BertSubset::LastN && !v.lora) check(r.changed_tensors.size() == 16, tag + "last layer = 16 tensors (6 weights, 6 biases, 4 LayerNorm) all changed (" + std::to_string(r.changed_tensors.size()) + ")");

    // reload: the saved folder + the untouched base model reproduce the training run's predictions on the held-out examples
    double worst = 0;
    const auto again = predict_cpu(wp, sp.out_dir, texts_of(r.predictions));
    check(r.predictions.size() == 6 && same_predictions(r.predictions, again, 0.0, &worst), tag + "reloading the saved result reproduces the trained predictions bit for bit (max diff " + sci(worst) + ")");
    const auto other_batch = predict_cpu(wp, sp.out_dir, texts_of(r.predictions), 3);
    check(same_predictions(r.predictions, other_batch, 0.0, &worst), tag + "...also with another batch size (max diff " + sci(worst) + ")");
  }

  // the untouched base gives other numbers: the delta really is what changes predictions
  {
    EncoderTrainSpec sp = fx::base_spec(wp, data, root + "/cls_out", EncoderTask::Cls);
    sp.subset = nn::BertSubset::LastN; sp.last_layers = 1; sp.steps = 60;
    fs::remove_all(sp.out_dir);
    const EncoderTrainResult r = run_cpu(sp);
    fs::remove(sp.out_dir + "/encoder_delta.safetensors");
    const auto without = predict_cpu(wp, sp.out_dir, texts_of(r.predictions));
    double worst = 0;
    check(!same_predictions(r.predictions, without, 1e-3, &worst), "without encoder_delta.safetensors the predictions change (max diff " + sci(worst) + "): the delta carries the encoder training");
  }

  // determinism: same seed -> every byte of the result folder and every step loss identical; another seed differs
  {
    EncoderTrainSpec a = fx::base_spec(wp, data, root + "/det_a", EncoderTask::Cls), b = a, c = a;
    for (EncoderTrainSpec* s : {&a, &b, &c}) { s->subset = nn::BertSubset::LastN; s->last_layers = 1; s->lora_rank = 2; s->steps = 20; }
    b.out_dir = root + "/det_b"; c.out_dir = root + "/det_c"; c.seed = 8;
    for (const auto& d : {a.out_dir, b.out_dir, c.out_dir}) fs::remove_all(d);
    const auto ra = run_cpu(a), rb = run_cpu(b), rc = run_cpu(c);
    check(ra.step_losses == rb.step_losses && ra.step_losses.size() == 20, "same seed: the 20 step losses are identical");
    check(fx::folder_bytes(a.out_dir) == fx::folder_bytes(b.out_dir), "same seed: every file of the result folder is byte-identical");
    check(ra.step_losses != rc.step_losses && fx::folder_bytes(a.out_dir) != fx::folder_bytes(c.out_dir), "another seed: a different run");
  }

  // continuing from an earlier result: it starts exactly where the first run ended
  {
    EncoderTrainSpec a = fx::base_spec(wp, data, root + "/cont_a", EncoderTask::Cls);
    a.subset = nn::BertSubset::LastN; a.last_layers = 1; a.lora_rank = 2; a.steps = 25;
    fs::remove_all(a.out_dir);
    const auto ra = run_cpu(a);
    EncoderTrainSpec b = a;
    b.out_dir = root + "/cont_b"; b.init_from = a.out_dir; b.steps = 5;
    fs::remove_all(b.out_dir);
    const auto rb = run_cpu(b);
    check(rb.loss_before == ra.loss_after && rb.metric_before == ra.metric_after, "init_from: the continued run's baseline equals the first run's final numbers exactly (loss " + std::to_string(rb.loss_before) + ")");
    // a continued run that trains less must not forget what the first one changed
    EncoderTrainSpec c = a;
    c.out_dir = root + "/cont_c"; c.init_from = a.out_dir; c.subset = nn::BertSubset::HeadOnly; c.steps = 5;
    fs::remove_all(c.out_dir);
    const auto rc = run_cpu(c);
    std::set<std::string> from_a(ra.changed_tensors.begin(), ra.changed_tensors.end()), from_c(rc.changed_tensors.begin(), rc.changed_tensors.end());
    check(!from_a.empty() && from_a == from_c && rc.loss_before == ra.loss_after, "init_from + head only: the earlier run's encoder tensors are carried into the new delta (" + std::to_string(from_c.size()) + " tensors)");
    const auto pa = predict_cpu(wp, c.out_dir, texts_of(rc.predictions));
    check(same_predictions(rc.predictions, pa, 0.0), "...and that folder reloads to the continued run's predictions");

    EncoderTrainSpec d = a;
    d.out_dir = root + "/cont_d"; d.init_from = a.out_dir; d.lora_rank = 4;
    check(has(error_of([&] { run_cpu(d); }), "LoRA rank"), "init_from with another LoRA rank is refused");
    d.lora_rank = 2; d.task = EncoderTask::Ner; d.data_file = root + "/ner.tsv";
    fx::write_file(d.data_file, fx::make_ner_data(40, 3));
    check(has(error_of([&] { run_cpu(d); }), "cls result"), "init_from of another task is refused");
    d = a; d.out_dir = root + "/cont_e"; d.init_from = a.out_dir; d.data_file = root + "/cls_new_label.tsv";
    fx::write_file(d.data_file, fx::make_cls_data(60, 2, {"alpha", "beta", "delta"}));
    check(has(error_of([&] { run_cpu(d); }), "delta") && !fs::exists(d.out_dir), "init_from with a label the head does not have is refused, and no output folder is left behind");
  }

  // cancel: from inside the sink at the first progress event
  {
    EncoderTrainSpec sp = fx::base_spec(wp, data, root + "/cancel_out", EncoderTask::Cls);
    sp.steps = 50; sp.log_every = 5;
    fs::remove_all(sp.out_dir);
    Control ctl;
    const auto r = train_encoder_on(make_cpu_exec_factory(), sp, [&](const Event& e) { if (e.kind == Event::Kind::Progress) ctl.cancel(); }, ctl);
    check(r.cancelled && r.steps_done == 5 && !fs::exists(sp.out_dir), "cancel: stops at the next step boundary, saves nothing, leaves no folder");
  }
}

static void test_ner(const std::string& root, const std::string& wp) {
  std::cout << "[token classification (NER)]\n";
  const std::string data = root + "/ner.tsv";
  fx::write_file(data, fx::make_ner_data(300, 21));
  for (int lora : {0, 4}) {
    EncoderTrainSpec sp = fx::base_spec(wp, data, root + "/ner_out", EncoderTask::Ner);
    sp.subset = nn::BertSubset::LastN; sp.last_layers = 1; sp.lora_rank = lora; sp.steps = 150; sp.lr = lora ? 6e-3 : 3e-3;
    fs::remove_all(sp.out_dir);
    const EncoderTrainResult r = run_cpu(sp);
    const std::string tag = std::string(lora ? "LoRA r4: " : "last layer: ");
    char buf[200];
    std::snprintf(buf, sizeof buf, "loss %.3f -> %.3f, token accuracy %.2f -> %.2f, entity F1 %.2f -> %.2f", r.loss_before, r.loss_after, r.token_accuracy_before, r.token_accuracy_after, r.metric_before, r.metric_after);
    check(r.labels == std::vector<std::string>{"B-LOC", "B-PER", "O"} && r.held_out && r.eval_examples == 30, tag + "labels sorted, 30 of 300 sentences held out");
    check(r.loss_after < r.loss_before - 0.3 && r.token_accuracy_after > r.token_accuracy_before, tag + buf);
    check(r.token_accuracy_after >= 0.8 && r.metric_after >= 0.6, tag + "token accuracy >= 0.8 and entity F1 >= 0.6 on held-out sentences");
    check(r.predictions.size() == 6 && r.predictions[0].tags.size() == r.predictions[0].words.size() && !r.predictions[0].words.empty(), tag + "predictions carry one tag per word");
    std::vector<std::string> texts;
    for (const auto& p : r.predictions) texts.push_back(p.text);
    double worst = 0;
    const auto again = predict_cpu(wp, sp.out_dir, texts);
    check(same_predictions(r.predictions, again, 0.0, &worst), tag + "reload reproduces the trained tags bit for bit (words and tags equal)");
  }
  // A sentence longer than the window: the words that were cut off are tagged "O", nothing throws.
  {
    EncoderTrainSpec sp = fx::base_spec(wp, data, root + "/ner_out2", EncoderTask::Ner);
    sp.steps = 3; sp.last_layers = 1;
    fs::remove_all(sp.out_dir);
    run_cpu(sp);
    std::string longs;
    for (int i = 0; i < 40; ++i) longs += "abc ";
    const auto p = predict_cpu(wp, sp.out_dir, {longs, "", "   "});
    check(p.size() == 3 && p[0].words.size() == 40 && p[0].tags.size() == 40 && p[0].tags.back() == "O" && p[1].words.empty() && p[1].tags.empty(), "prediction on a 40-word sentence (window 32) and on empty text: one tag per word, cut words get O");
  }
  // data errors
  {
    EncoderTrainSpec sp = fx::base_spec(wp, root + "/ner_bad.tsv", root + "/ner_bad_out", EncoderTask::Ner);
    fx::write_file(sp.data_file, "a\tO\nb\tO\nc\tO\nd\tB-X\ne\tB-X\nf\tO\ng\tO\nh\tO\nlonely\n");
    fs::remove_all(sp.out_dir);
    check(has(error_of([&] { run_cpu(sp); }), "line 9") && !fs::exists(sp.out_dir), "a CoNLL line without a tag: error names the line, no folder left");
    fx::write_file(sp.data_file, "a\tO\nb\tB-X\n\nc\tO\n");
    const std::string e2 = error_of([&] { run_cpu(sp); });
    check(has(e2, "usable examples"), "too little data: \"" + e2.substr(0, 80) + "\"");
  }
}

static void test_embed(const std::string& root, const std::string& ug, const std::string& wp) {
  std::cout << "[contrastive embeddings]\n";
  const std::string data = root + "/pairs.tsv";
  fx::write_file(data, fx::make_pair_data(400, 31));
  for (int variant = 0; variant < 3; ++variant) {  // 0: symmetric, 1: one-sided, 2: LoRA
    EncoderTrainSpec sp = fx::base_spec(ug, data, root + "/emb_out", EncoderTask::Embed);
    sp.subset = nn::BertSubset::LastN; sp.last_layers = 1; sp.steps = 200; sp.lr = 2e-3;
    sp.symmetric = variant != 1;
    sp.lora_rank = variant == 2 ? 4 : 0;
    fs::remove_all(sp.out_dir);
    const EncoderTrainResult r = run_cpu(sp);
    const std::string tag = std::string(variant == 0 ? "symmetric: " : variant == 1 ? "one-sided: " : "LoRA r4: ");
    char buf[220];
    std::snprintf(buf, sizeof buf, "InfoNCE %.3f -> %.3f, retrieval@1 %.2f -> %.2f, cosine of positives %.3f -> %.3f, of other pairs %.3f -> %.3f", r.loss_before, r.loss_after, r.metric_before, r.metric_after,
                  r.mean_positive_cosine_before, r.mean_positive_cosine_after, r.mean_negative_cosine_before, r.mean_negative_cosine_after);
    check(r.held_out && r.eval_examples == 40 && r.labels.empty(), tag + "40 of 400 pairs held out, no labels");
    check(r.loss_after < r.loss_before - 0.3 && (r.mean_positive_cosine_after - r.mean_negative_cosine_after) > (r.mean_positive_cosine_before - r.mean_negative_cosine_before) + 0.05, tag + buf);
    check(r.metric_after >= r.metric_before, tag + "retrieval@1 among the 40 held-out pairs does not get worse (" + std::to_string(r.metric_after) + ")");
    double worst = 0;
    const auto again = predict_cpu(ug, sp.out_dir, texts_of(r.predictions));
    check(r.predictions.size() == 6 && r.predictions[0].embedding.size() == 32 && same_predictions(r.predictions, again, 0.0, &worst), tag + "reloaded embeddings equal the trained ones bit for bit (max diff " + sci(worst) + ")");
    double norm = 0;
    for (float x : again[0].embedding) norm += static_cast<double>(x) * x;
    check(std::fabs(norm - 1.0) < 1e-5, tag + "embeddings are unit length");
  }
  // hard negatives (third column)
  {
    const std::string hdata = root + "/pairs_hard.tsv";
    fx::write_file(hdata, fx::make_pair_data(400, 31, true));
    EncoderTrainSpec sp = fx::base_spec(ug, hdata, root + "/emb_hard", EncoderTask::Embed);
    sp.subset = nn::BertSubset::LastN; sp.last_layers = 1; sp.steps = 200; sp.lr = 2e-3;
    fs::remove_all(sp.out_dir);
    const EncoderTrainResult r = run_cpu(sp);
    check(r.loss_after < r.loss_before - 0.2 && (r.mean_positive_cosine_after - r.mean_negative_cosine_after) > (r.mean_positive_cosine_before - r.mean_negative_cosine_before), "with hard negatives: loss " + std::to_string(r.loss_before) + " -> " + std::to_string(r.loss_after) + ", retrieval@1 " + std::to_string(r.metric_before) + " -> " + std::to_string(r.metric_after));
    const auto again = predict_cpu(ug, sp.out_dir, texts_of(r.predictions));
    check(same_predictions(r.predictions, again, 0.0), "with hard negatives: reload reproduces the embeddings bit for bit");
    check(fx::folder_bytes(sp.out_dir).count("head.safetensors") == 0, "an embedding result has no head file");
  }
  // data errors: the same anchor text in every pair cannot form a batch of distinct anchors
  {
    EncoderTrainSpec sp = fx::base_spec(ug, root + "/pairs_same.tsv", root + "/emb_bad", EncoderTask::Embed);
    std::string text;
    for (int i = 0; i < 40; ++i) text += "same anchor\tpositive number " + std::to_string(i) + "\n";
    fx::write_file(sp.data_file, text);
    fs::remove_all(sp.out_dir);
    const std::string e = error_of([&] { run_cpu(sp); });
    check(has(e, "distinct anchors") && !fs::exists(sp.out_dir), "pairs with one repeated anchor: error explains why (\"" + e.substr(0, 60) + "...\")");
    fx::write_file(sp.data_file, "a\tb\nc\n");
    check(throws([&] { run_cpu(sp); }), "too few pairs: error");
  }
  (void)wp;
}

static void test_errors(const std::string& root, const std::string& wp) {
  std::cout << "[input validation]\n";
  const std::string data = root + "/cls_err.tsv";
  fx::write_file(data, fx::make_cls_data(40, 4));
  EncoderTrainSpec ok = fx::base_spec(wp, data, root + "/err_out", EncoderTask::Cls);
  auto bad = [&](const char* what, auto mutate, const char* expect) {
    EncoderTrainSpec sp = ok;
    mutate(sp);
    std::error_code ec;
    fs::remove_all(sp.out_dir, ec);
    const std::string e = error_of([&] { run_cpu(sp); });
    check(!e.empty() && has(e, expect), std::string(what) + ": \"" + e.substr(0, 90) + "\"");
  };
  bad("no model folder", [](EncoderTrainSpec& s) { s.model_dir = ""; }, "model");
  bad("model folder without weights", [&](EncoderTrainSpec& s) { s.model_dir = root; }, "");
  bad("no data file", [](EncoderTrainSpec& s) { s.data_file = ""; }, "data file");
  bad("data file missing", [](EncoderTrainSpec& s) { s.data_file = "/nonexistent/data.tsv"; }, "cannot open");
  bad("steps 0", [](EncoderTrainSpec& s) { s.steps = 0; }, "steps");
  bad("negative lr", [](EncoderTrainSpec& s) { s.lr = -1; }, "lr");
  bad("NaN lr", [](EncoderTrainSpec& s) { s.lr = std::nan(""); }, "lr");
  bad("label smoothing 1", [](EncoderTrainSpec& s) { s.label_smoothing = 1; }, "label_smoothing");
  bad("seq 2", [](EncoderTrainSpec& s) { s.seq = 2; }, "seq");
  bad("temperature 0", [](EncoderTrainSpec& s) { s.temperature = 0; }, "temperature");
  bad("battery 150", [](EncoderTrainSpec& s) { s.min_battery_pct = 150; }, "battery");
  bad("output path below a file", [&](EncoderTrainSpec& s) { fx::write_file(root + "/afile", "x"); s.out_dir = root + "/afile/out"; }, "output folder");
  bad("one label only", [&](EncoderTrainSpec& s) { fx::write_file(root + "/one.tsv", "A\tx y z\nA\tq r s\nA\tq r s\nA\tq r s\nA\tq r s\nA\tq r s\nA\tq r s\nA\tq r s\nA\tq r s\n"); s.data_file = root + "/one.tsv"; }, "two different labels");
  bad("seven examples", [&](EncoderTrainSpec& s) { fx::write_file(root + "/few.tsv", fx::make_cls_data(7, 1)); s.data_file = root + "/few.tsv"; }, "usable examples");
  {
    EncoderTrainSpec sp = ok;
    sp.out_dir = root + "/err_leftover";
    sp.steps = 0;
    fs::remove_all(sp.out_dir);
    run_cpu_noexcept(sp);
    check(!fs::exists(sp.out_dir), "a run that fails validation leaves no output folder behind");
  }
  // the tokenizer must fit the word table
  {
    const std::string m = root + "/bad_vocab";
    fs::create_directories(m);
    fs::copy_file(fx::find_data("bert_tiny") / "config.json", m + "/config.json", fs::copy_options::overwrite_existing);
    fs::copy_file(fx::find_data("bert_tiny") / "model.safetensors", m + "/model.safetensors", fs::copy_options::overwrite_existing);
    std::string vocab = fx::wordpiece_vocab();
    for (int i = 0; i < 10; ++i) vocab += "extra" + std::to_string(i) + "\n";  // 74 ids, the table has 64 rows
    fx::write_file(m + "/vocab.txt", vocab);
    EncoderTrainSpec sp = ok;
    sp.model_dir = m;
    check(has(error_of([&] { run_cpu(sp); }), "more ids"), "a tokenizer with more ids than the word table has rows is refused");
  }
  // prediction errors
  check(throws([&] { predict_cpu(wp, root + "/does_not_exist", {"a"}); }) && has(error_of([&] { predict_cpu(wp, root, {"a"}); }), "encoder_train.json"), "predict: a folder that is not a result is refused with a clear message");
}

static void report_real_size(const char* name, const ExecFactory& factory, nn::BertSubset subset, int lora, bool embed, int batch, int seq) {
  const rs::RealSizeResult r = rs::real_size_run(factory, subset, lora, embed, batch, seq);
  bool ok = false;
  const std::string line = rs::describe(name, embed, batch, seq, r, &ok);
  check(ok, line);
}

int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "realsize") {  // one configuration per process so VmHWM is that configuration's peak
    const std::string s = argv[2];
    const int batch = argc > 3 ? std::atoi(argv[3]) : 16, seq = argc > 4 ? std::atoi(argv[4]) : 128;
    const bool embed = argc > 5 && std::string(argv[5]) == "embed";
    const nn::BertSubset sub = s == "lora" ? nn::BertSubset::HeadOnly : nn::parse_subset(s);
    try {
      report_real_size(s.c_str(), make_cpu_exec_factory(), sub, s == "lora" ? 8 : 0, embed, batch, seq);
    } catch (const std::exception& e) {
      std::cout << "  FAIL real-size run: " << e.what() << "\n";
      return 1;
    }
    return g_fail ? 1 : 0;
  }
  const std::string root = (fs::temp_directory_path() / "aic_test_encoder_train").string();
  fs::remove_all(root);
  fs::create_directories(root);
  test_parsers();
  test_parser_fuzz();
  std::string wp, ug;
  try {
    wp = fx::make_wordpiece_model(root);
    ug = fx::make_unigram_model(root);
  } catch (const std::exception& e) {
    std::cout << "  FAIL fixtures: " << e.what() << "\n";
    return 1;
  }
  // AIC_TEST_ONLY=ner,embed runs just those sections (development aid; the default is everything)
  const char* only = std::getenv("AIC_TEST_ONLY");
  auto wanted = [&](const char* name) { return !only || (std::string(",") + only + ",").find(std::string(",") + name + ",") != std::string::npos; };
  try {
    if (wanted("align")) test_ner_alignment(wp);
    if (wanted("metrics")) test_metrics();
    if (wanted("cls")) test_classification(root, wp);
    if (wanted("ner")) test_ner(root, wp);
    if (wanted("embed")) test_embed(root, ug, wp);
    if (wanted("errors")) test_errors(root, wp);
    if (wanted("realsize")) {
      std::cout << "[real-size architecture, CPU executor, random weights]\n";
      report_real_size("last 2 layers", make_cpu_exec_factory(), nn::BertSubset::LastN, 0, false, 2, 128);
    }
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "FAILED: " + std::to_string(g_fail) + " checks\n" : "all encoder training checks passed\n");
  return g_fail ? 1 : 0;
}
