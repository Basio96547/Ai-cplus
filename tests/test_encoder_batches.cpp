// Contrastive batches of encoder fine-tuning (engine/encoder_batch.h): no text may be in a batch twice, in ANY role. The encoder has no
// dropout, so a text that is the anchor of one pair and the positive of another (a chain (A,B),(B,C); both directions of a paraphrase
// (A,B),(B,A)) embeds identically in both rows and would be a "negative" with cosine exactly 1: the loss could not fall below a floor
// and the model would be taught to push identical inputs apart. First the rules and the sampler on synthetic keys (against an oracle
// written independently of the implementation), then training runs on the tiny Unigram model: data with shared texts must train as well
// as data without, and the held-out metrics must not count the query itself or a copy of the right answer as a wrong candidate.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <set>

#include "engine/encoder_batch.h"
#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
#include "tests/encoder_train_fixture.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}
template <class F> static std::string error_of(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
static bool verbose() { return std::getenv("AIC_TEST_VERBOSE") != nullptr; }

// ---- the oracle: written from the rules in engine/encoder_batch.h, not from PairBatch -----------------------------------------------
// Two rows of a batch conflict when a text of one is a text of the other in a role that makes it a false negative.
static bool rows_conflict(const PairKeys& x, const PairKeys& y) {
  if (x.a == y.a || x.p == y.p || x.a == y.p || x.p == y.a) return true;           // anchor / positive in every combination
  if (x.n >= 0 && (x.n == y.a || x.n == y.p)) return true;                          // hard negative that is another row's anchor / positive
  if (y.n >= 0 && (y.n == x.a || y.n == x.p)) return true;
  return false;                                                                    // two rows may share a hard negative
}
static bool batch_is_clean(const std::vector<size_t>& idx, const std::vector<PairKeys>& keys) {
  for (size_t i = 0; i < idx.size(); ++i) {
    const PairKeys& x = keys[idx[i]];
    if (x.n >= 0 && (x.n == x.a || x.n == x.p)) return false;
    for (size_t j = i + 1; j < idx.size(); ++j) if (rows_conflict(x, keys[idx[j]])) return false;
  }
  return true;
}

static std::vector<PairKeys> random_keys(Rng& r, size_t pairs, int pool, bool hard) {
  std::vector<PairKeys> k;
  while (k.size() < pairs) {
    PairKeys x;
    x.a = static_cast<int>(r.below(static_cast<size_t>(pool)));
    x.p = static_cast<int>(r.below(static_cast<size_t>(pool)));
    if (hard) x.n = static_cast<int>(r.below(static_cast<size_t>(pool)));
    if (!pair_is_degenerate(x)) k.push_back(x);
  }
  return k;
}

static void test_rules() {
  std::cout << "[which pairs may share a batch]\n";
  PairBatch b;
  check(b.add({1, 2, -1}) && b.add({3, 4, -1}) && b.size() == 2, "pairs without a common text are accepted");
  check(!b.add({1, 5, -1}) && !b.add({6, 2, -1}), "the same anchor / the same positive twice is refused (the old rule)");
  check(!b.add({2, 7, -1}), "a pair whose ANCHOR is the positive of another pair is refused (chain (A,B),(B,C))");
  check(!b.add({8, 1, -1}), "a pair whose POSITIVE is the anchor of another pair is refused (reverse pair (B,A))");
  check(b.size() == 2 && b.add({9, 10, -1}), "a refused pair changes nothing: the next fitting pair is still accepted");
  PairBatch same;
  check(same.add({5, 5, -1}) && !same.add({5, 9, -1}) && !same.add({9, 5, -1}), "a pair whose anchor and positive are one text is fine alone, and that text is taken");

  PairBatch h;
  check(h.add({1, 2, 9}) && h.add({3, 4, 9}), "two pairs may share a hard negative (it is a negative for every row)");
  check(!h.add({5, 6, 1}) && !h.add({5, 6, 2}), "a hard negative that is another row's anchor or positive is refused");
  check(!h.add({9, 10, -1}) && !h.add({11, 9, -1}), "an anchor / positive that is another row's hard negative is refused");
  check(!h.add({7, 8, 7}) && !h.add({7, 8, 8}), "a hard negative equal to the pair's own anchor / positive is refused");
  check(pair_is_degenerate({7, 8, 7}) && pair_is_degenerate({7, 8, 8}) && !pair_is_degenerate({7, 8, 9}) && !pair_is_degenerate({7, 8, -1}), "pair_is_degenerate names exactly those");
}

static void test_split() {
  std::cout << "[evaluation chunks]\n";
  std::vector<PairKeys> free_keys;
  for (int i = 0; i < 21; ++i) free_keys.push_back({2 * i, 2 * i + 1, -1});
  std::vector<size_t> items(21);
  for (size_t i = 0; i < items.size(); ++i) items[i] = i;
  const auto chunks = split_into_batches(items, 8, free_keys);
  check(chunks.size() == 3 && chunks[0].size() == 8 && chunks[1].size() == 8 && chunks[2].size() == 5 && chunks[1][0] == 8 && chunks[2][4] == 20, "without shared texts: consecutive chunks of 8, in order, like before");

  std::vector<PairKeys> chain;  // (s0,s1),(s1,s2),...,(s15,s16)
  for (int i = 0; i < 16; ++i) chain.push_back({i, i + 1, -1});
  items.resize(16);
  for (size_t i = 0; i < 16; ++i) items[i] = i;
  const auto cc = split_into_batches(items, 8, chain);
  std::set<size_t> seen;
  bool clean = true, small = true;
  for (const auto& c : cc) {
    clean = clean && batch_is_clean(c, chain);
    small = small && c.size() <= 8;
    for (size_t i : c) seen.insert(i);
  }
  check(clean && small && seen.size() == 16 && cc.size() == 2, "a chain of 16 pairs: every pair once, no chunk with a shared text, two chunks of 8 (evens and odds)");
  Rng r(3);
  bool all = true;
  for (int round = 0; round < 50; ++round) {
    const auto keys = random_keys(r, 30, 50, round % 2 == 1);
    std::vector<size_t> it(keys.size());
    for (size_t i = 0; i < it.size(); ++i) it[i] = i;
    size_t total = 0;
    for (const auto& c : split_into_batches(it, 6, keys)) { all = all && batch_is_clean(c, keys) && c.size() <= 6 && !c.empty(); total += c.size(); }
    all = all && total == keys.size();
  }
  check(all, "50 random data sets with many shared texts (half with hard negatives): every chunk is clean, no pair lost or doubled");
}

// The sampler of the old training loop, for data without shared texts.
static std::vector<std::vector<size_t>> old_batches(std::vector<size_t> order, size_t B, size_t count, Rng& rng) {
  size_t cursor = 0;
  rng.shuffle(order);
  std::vector<std::vector<size_t>> out;
  for (size_t b = 0; b < count; ++b) {
    std::vector<size_t> idx;
    while (idx.size() < B) {
      if (cursor >= order.size()) { rng.shuffle(order); cursor = 0; }
      idx.push_back(order[cursor++]);
    }
    out.push_back(idx);
  }
  return out;
}

// The sampler of the old contrastive loop (same anchor / same positive twice in a batch refused, nothing else), for keys that are all different.
static std::vector<std::vector<size_t>> old_pair_batches(std::vector<size_t> order, size_t B, size_t count, const std::vector<PairKeys>& keys, Rng& rng) {
  size_t cursor = 0;
  rng.shuffle(order);
  std::vector<std::vector<size_t>> out;
  for (size_t b = 0; b < count; ++b) {
    std::vector<size_t> idx;
    std::set<int> ak, pk;
    while (idx.size() < B) {
      if (cursor >= order.size()) { rng.shuffle(order); cursor = 0; }
      const size_t i = order[cursor++];
      if (ak.count(keys[i].a) || pk.count(keys[i].p)) continue;
      ak.insert(keys[i].a);
      pk.insert(keys[i].p);
      idx.push_back(i);
    }
    out.push_back(idx);
  }
  return out;
}

static void test_sampler() {
  std::cout << "[batch sampler]\n";
  std::vector<PairKeys> free_keys;
  for (int i = 0; i < 20; ++i) free_keys.push_back({2 * i, 2 * i + 1, -1});
  std::vector<size_t> order(20);
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  Rng r1(11), r2(11), r3(11), r4(11);
  const auto want_plain = old_batches(order, 8, 40, r1);
  const auto want_pairs = old_pair_batches(order, 8, 40, free_keys, r4);
  BatchSampler with_keys(order, 8, &free_keys, r2), without(order, 8, nullptr, r3);
  bool same_keys = true, same_plain = true;
  for (size_t b = 0; b < want_plain.size(); ++b) { same_keys = same_keys && with_keys.next(r2) == want_pairs[b]; same_plain = same_plain && without.next(r3) == want_plain[b]; }
  check(same_plain, "classification / NER (no keys): the same batches as the plain shuffled cursor (40 batches of 8 from 20 examples: several epochs, wrapping inside a batch)");
  check(same_keys, "contrastive data without shared texts: exactly the batches of the old loop, so such runs are unchanged (40 batches over several epochs)");

  Rng r(5);
  bool clean = true, full = true;
  std::set<size_t> covered;
  const auto keys = random_keys(r, 40, 70, false);
  std::vector<size_t> ord(keys.size());
  for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
  BatchSampler s(ord, 4, &keys, r);
  for (int b = 0; b < 400; ++b) {
    const auto idx = s.next(r);
    full = full && idx.size() == 4;
    clean = clean && batch_is_clean(idx, keys);
    covered.insert(idx.begin(), idx.end());
  }
  check(full && clean, "400 batches of 4 from 40 pairs that share many texts: always 4 pairs, never a text twice");
  check(covered.size() == keys.size(), "...and every pair comes up (" + std::to_string(covered.size()) + " of " + std::to_string(keys.size()) + ")");
  const auto hkeys = random_keys(r, 40, 200, true);
  BatchSampler hs(ord, 5, &hkeys, r);
  bool hclean = true;
  for (int b = 0; b < 300; ++b) hclean = hclean && batch_is_clean(hs.next(r), hkeys);
  check(hclean, "with hard negatives: 300 batches of 5, no anchor / positive / hard-negative text in conflict");

  // a chain has batches of at most half its pairs; a bad first choice must not make the sampler give up
  std::vector<PairKeys> chain;
  for (int i = 0; i < 16; ++i) chain.push_back({i, i + 1, -1});
  std::vector<size_t> co(16);
  for (size_t i = 0; i < co.size(); ++i) co[i] = i;
  Rng rc(21);
  BatchSampler cs(co, 6, &chain, rc);
  bool chain_ok = true;
  std::string err;
  try { for (int b = 0; b < 200; ++b) chain_ok = chain_ok && batch_is_clean(cs.next(rc), chain); } catch (const std::exception& e) { err = e.what(); chain_ok = false; }
  check(chain_ok, "a chain of 16 pairs, batches of 6 (the largest possible is 8): found every time, restarting a pass that got stuck" + (err.empty() ? "" : " (" + err + ")"));
  std::vector<PairKeys> chain8(chain.begin(), chain.begin() + 8);
  std::vector<size_t> c8(8);
  for (size_t i = 0; i < c8.size(); ++i) c8[i] = i;
  Rng r8(2);
  BatchSampler s8(c8, 8, &chain8, r8);
  const std::string e8 = error_of([&] { s8.next(r8); });
  check(has(e8, "batch of 8") && has(e8, "no text occurs twice") && has(e8, "--batch"), "a chain of 8 pairs cannot form a batch of 8: a readable error (\"" + e8.substr(0, 70) + "...\")");
  std::vector<PairKeys> same_anchor;
  for (int i = 0; i < 10; ++i) same_anchor.push_back({0, i + 1, -1});
  std::vector<size_t> sa(10);
  for (size_t i = 0; i < sa.size(); ++i) sa[i] = i;
  BatchSampler ss(sa, 2, &same_anchor, r);
  check(!error_of([&] { ss.next(r); }).empty(), "ten pairs with one anchor cannot form a batch of 2 (the old rule still holds)");
}

// ---- training ---------------------------------------------------------------------------------------------------------------------
static EventSink quiet_sink() {
  return [](const Event& e) { if (verbose() && e.kind == Event::Kind::Log) std::cout << "      | " << e.text << "\n"; };
}
static EncoderTrainResult run_cpu(const EncoderTrainSpec& sp, const EventSink& sink = quiet_sink()) {
  Control ctl;
  return train_encoder_on(make_cpu_exec_factory(), sp, sink, ctl);
}
static std::string sentence(Rng& r, int words = 5) {
  std::string s;
  for (int i = 0; i < words; ++i) s += (i ? " " : "") + fx::word_of(r, "abcdefghijklmnopqrstuvwxyz", 3, 6);
  return s;
}
static EncoderTrainSpec spec(const std::string& ug, const std::string& data, const std::string& out) {
  EncoderTrainSpec sp = fx::base_spec(ug, data, out, EncoderTask::Embed);
  sp.subset = nn::BertSubset::All;
  sp.seq = 40;
  sp.lr = 3e-3;
  sp.seed = 5;
  sp.log_every = 50;
  sp.keep_predictions = 0;
  fs::remove_all(out);
  return sp;
}
static std::string pair_line(const std::string& a, const std::string& p, const std::string& n = "") { return a + "\t" + p + (n.empty() ? "" : "\t" + n) + "\n"; }
static double last_loss(const EncoderTrainResult& r) { return r.step_losses.empty() ? 1e9 : r.step_losses.back(); }
static std::string fmt3(double v) { char b[32]; std::snprintf(b, sizeof b, "%.4f", v); return b; }

static void test_training(const std::string& root, const std::string& ug) {
  std::cout << "[training with shared texts]\n";
  Rng r(17);
  // 1. every pair listed in both directions (paraphrase data): (a,b) and (b,a)
  {
    std::string both, one;
    for (int i = 0; i < 16; ++i) {
      const std::string a = sentence(r), b = sentence(r);
      both += pair_line(a, b) + pair_line(b, a);
      one += pair_line(a, b);
    }
    fx::write_file(root + "/both.tsv", both);
    fx::write_file(root + "/one.tsv", one);
    EncoderTrainSpec sp = spec(ug, root + "/both.tsv", root + "/o_both");
    sp.steps = 200;
    const EncoderTrainResult both_r = run_cpu(sp);
    sp = spec(ug, root + "/one.tsv", root + "/o_one");
    sp.steps = 200;
    const EncoderTrainResult one_r = run_cpu(sp);
    check(both_r.train_examples == 29 && one_r.train_examples == 16, "32 listed pairs (both directions) keep all 32 as examples; 29 train, 3 held out");
    check(last_loss(one_r) < 0.01, "one direction only: the loss at the last step is " + fmt3(last_loss(one_r)));
    check(last_loss(both_r) < 0.01 && both_r.loss_after < 0.01 && both_r.metric_after == 1.0,
          "both directions: the loss at the last step is " + fmt3(last_loss(both_r)) + " (it used to stall at about 0.18: the reverse pair was a copy of the positive in the same batch), held-out retrieval@1 " + fmt3(both_r.metric_after));
  }
  // 2. clusters of three texts, listed as (A,B) and (B,C): B is the positive of one pair and the anchor of another. A, B and C belong
  // together, so the data can be fitted perfectly, but only when the two pairs of a cluster are never in one batch.
  {
    std::string clusters;
    for (int i = 0; i < 9; ++i) {
      const std::string A = sentence(r), B = sentence(r), C = sentence(r);
      clusters += pair_line(A, B) + pair_line(B, C);
    }
    fx::write_file(root + "/clusters.tsv", clusters);
    EncoderTrainSpec sp = spec(ug, root + "/clusters.tsv", root + "/o_clusters");
    sp.steps = 200;
    const EncoderTrainResult c = run_cpu(sp);
    std::cout << "      clusters of three: loss " << fmt3(c.loss_before) << " -> " << fmt3(c.loss_after) << ", last step " << fmt3(last_loss(c)) << ", retrieval@1 " << fmt3(c.metric_before) << " -> " << fmt3(c.metric_after) << "\n";
    check(last_loss(c) < 0.05 && c.loss_after < 0.05, "B as positive of one pair and anchor of another: the loss falls to " + fmt3(last_loss(c)) + " (held-out " + fmt3(c.loss_after) + "); with the two pairs of a cluster in one batch it stalled at about 0.15");
    check(c.metric_after > c.metric_before && c.metric_after >= 0.5, "retrieval@1 " + fmt3(c.metric_before) + " -> " + fmt3(c.metric_after) + " (the other texts of the cluster are right answers too, so it need not reach 1)");
  }
  // 3. a batch that cannot be formed is reported before anything is trained or saved
  {
    std::vector<std::string> s;
    for (int i = 0; i < 9; ++i) s.push_back(sentence(r));
    std::string chain;
    for (int i = 0; i < 8; ++i) chain += pair_line(s[static_cast<size_t>(i)], s[static_cast<size_t>(i) + 1]);
    fx::write_file(root + "/chain8.tsv", chain);
    EncoderTrainSpec sp = spec(ug, root + "/chain8.tsv", root + "/o_chain8");
    bool trained = false;
    const std::string e = error_of([&] { run_cpu(sp, [&](const Event& ev) { if (ev.kind == Event::Kind::Stage && std::string(ev.text) == "train") trained = true; }); });
    check(has(e, "batch of 8") && has(e, "no text occurs twice") && !trained && !fs::exists(sp.out_dir), "8 chained pairs with batch 8: error before the model is loaded, no output folder (\"" + e.substr(0, 60) + "...\")");
  }
  // 4. hard negatives: the negative of one pair is the positive of the next one
  {
    std::vector<std::string> a, p;
    const int N = 24;
    for (int i = 0; i < N; ++i) { a.push_back(sentence(r)); p.push_back(sentence(r)); }
    std::string hard;
    for (int i = 0; i < N; ++i) hard += pair_line(a[static_cast<size_t>(i)], p[static_cast<size_t>(i)], p[static_cast<size_t>((i + 1) % N)]);
    fx::write_file(root + "/hard.tsv", hard);
    EncoderTrainSpec sp = spec(ug, root + "/hard.tsv", root + "/o_hard");
    sp.steps = 200;
    const EncoderTrainResult h = run_cpu(sp);
    check(last_loss(h) < 0.05, "hard negatives that are other pairs' positives: the loss at the last step is " + fmt3(last_loss(h)) + " (the pair of a text and the pair that has it as hard negative are never in one batch)");
    // a pair whose hard negative is its own positive or anchor cannot be trained on: dropped, and said so
    std::string degenerate = hard + pair_line("same one here", "other text there", "same one here") + pair_line("left side text", "right side text", "right side text");
    fx::write_file(root + "/hard_bad.tsv", degenerate);
    sp = spec(ug, root + "/hard_bad.tsv", root + "/o_hard_bad");
    sp.steps = 40;
    std::string said;
    const EncoderTrainResult hb = run_cpu(sp, [&](const Event& ev) { if (ev.kind == Event::Kind::Log && ev.text.find("hard negative is the same text") != std::string::npos) said = ev.text; });
    check(hb.train_examples + hb.eval_examples >= static_cast<size_t>(N) && has(said, "dropped 2"), "2 pairs whose hard negative is their own anchor / positive are dropped with a message (\"" + said + "\")");
  }
  // 5. texts that differ only in white space are the same input: one pair listed twice that way is one pair
  {
    std::string text;
    for (int i = 0; i < 12; ++i) text += pair_line(sentence(r), sentence(r));
    text += pair_line("alpha  beta gamma", "delta epsilon") + pair_line("alpha beta   gamma", "delta  epsilon");
    fx::write_file(root + "/ws.tsv", text);
    EncoderTrainSpec sp = spec(ug, root + "/ws.tsv", root + "/o_ws");
    sp.steps = 10;
    std::string said;
    const EncoderTrainResult w = run_cpu(sp, [&](const Event& ev) { if (ev.kind == Event::Kind::Log && ev.text.find("duplicate") != std::string::npos) said = ev.text; });
    check(w.train_examples == 13 && has(said, "dropped 1 duplicate"), "the same pair with other spacing is a duplicate (token ids, not strings, decide): " + said);
  }
}

int main() {
  const std::string root = (fs::temp_directory_path() / "aic_test_encoder_batches").string();
  fs::remove_all(root);
  fs::create_directories(root);
  try {
    test_rules();
    test_split();
    test_sampler();
    test_training(root, fx::make_unigram_model(root));
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "FAILED: " + std::to_string(g_fail) + " checks\n" : "all encoder batch checks passed\n");
  return g_fail ? 1 : 0;
}
