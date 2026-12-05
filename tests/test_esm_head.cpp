// engine/esm_head (linear head on cached embeddings: AdamW, accuracy / Spearman, safetensors files) and engine/esm_data (FASTA / TSV
// input) on the CPU, plus an end-to-end run: random ESM encoder -> mean-pooled embeddings of synthetic motif sequences -> head.
// The motif data is synthetic and the encoder is random: this shows the pipeline learns what is in the embeddings, not that
// pretrained ESM-2 features solve a biological task (no pretrained weights here).
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "engine/esm_data.h"
#include "engine/esm_engine.h"
#include "engine/esm_head.h"
#include "esm_fixture.h"
#include "io/safetensors.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }
template <class F> static bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 88172645463325252ull + 1) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  double uni() { return static_cast<double>(next() >> 11) / 9007199254740992.0; }
  double gauss() { return std::sqrt(-2.0 * std::log(uni() + 1e-300)) * std::cos(6.283185307179586 * uni()); }
};

// C Gaussian blobs in D dimensions.
static EsmEmbeddingSet blobs(int C, int per, int D, uint64_t seed, double scale = 1.0, double offset = 0.0) {
  Rng r(seed);
  std::vector<std::vector<double>> centre(static_cast<size_t>(C), std::vector<double>(static_cast<size_t>(D)));
  for (auto& c : centre) for (double& v : c) v = 1.5 * r.gauss();
  EsmEmbeddingSet s;
  s.n = static_cast<int64_t>(C) * per;
  s.dim = D;
  s.tag = "blobs";
  for (int i = 0; i < per; ++i)
    for (int c = 0; c < C; ++c) {
      for (int d = 0; d < D; ++d) s.x.push_back(static_cast<float>((centre[static_cast<size_t>(c)][static_cast<size_t>(d)] + r.gauss()) * scale + offset));
      s.y.push_back(static_cast<float>(c));
    }
  for (int c = 0; c < C; ++c) s.classes.push_back("class" + std::to_string(c));
  return s;
}

static std::string tmp_path(const std::string& leaf) { return esmtest::scratch_dir("head") + "/" + leaf; }

static void metrics_tests() {
  std::cout << "[metrics]\n";
  check(accuracy_of({1, 2, 3, 4}, {1, 2, 0, 4}) == 0.75, "accuracy");
  check(std::isnan(accuracy_of({}, {})) && throws([] { accuracy_of({1}, {1, 2}); }), "accuracy of nothing is NaN, size mismatch is refused");
  // reference values from scipy.stats
  const double s1 = spearman_of({1, 2, 3, 4, 5, 6}, {2, 1, 4, 3, 6, 6}), p1 = pearson_of({1, 2, 3, 4, 5, 6}, {2, 1, 4, 3, 6, 6});
  check(std::fabs(s1 - 0.8696565534786727) < 1e-12 && std::fabs(p1 - 0.8798335881615015) < 1e-12, "Spearman and Pearson match scipy (ties in one vector)");
  const std::vector<double> a = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5}, b = {2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4};
  check(std::fabs(spearman_of(a, b) - 0.1384567651467695) < 1e-12 && std::fabs(pearson_of(a, b) - 0.09422924859889797) < 1e-12, "Spearman with ties on both sides matches scipy");
  check(std::isnan(spearman_of({1, 1, 1}, {1, 2, 3})) && std::isnan(spearman_of({1}, {2})), "constant or single-element input gives NaN");
  check(std::fabs(spearman_of({1, 2, 3, 4}, {10, 100, 1000, 10000}) - 1.0) < 1e-12 && std::fabs(spearman_of({1, 2, 3, 4}, {4, 3, 2, 1}) + 1.0) < 1e-12, "monotone -> +-1");
}

static void file_tests() {
  std::cout << "[embedding / head files]\n";
  EsmEmbeddingSet s = blobs(3, 5, 4, 1);
  for (int i = 0; i < 15; ++i) s.names.push_back("seq" + std::to_string(i));
  const std::string p = tmp_path("emb.safetensors");
  save_embedding_set(p, s);
  check(!fs::exists(p + ".tmp"), "no temporary file is left behind");
  const EsmEmbeddingSet r = load_embedding_set(p);
  check(r.n == 15 && r.dim == 4 && r.x == s.x && r.y == s.y && r.tag == "blobs" && r.classes == s.classes && r.names == s.names, "an embedding set round-trips exactly (vectors, labels, tag, classes, names)");
  EsmEmbeddingSet u;
  u.n = 2; u.dim = 3; u.x = {1, 2, 3, 4, 5, 6};
  save_embedding_set(p, u);
  const EsmEmbeddingSet ur = load_embedding_set(p);
  check(ur.y.empty() && ur.tag.empty() && ur.classes.empty() && ur.names.empty() && ur.x == u.x, "an unlabelled set without tag / names round-trips (and overwrites the old file)");
  check(throws([&] { EsmEmbeddingSet bad = u; bad.x.pop_back(); save_embedding_set(p, bad); }) && throws([&] { EsmEmbeddingSet bad = u; bad.y = {1}; save_embedding_set(p, bad); }) &&
            throws([&] { EsmEmbeddingSet bad = u; bad.x[2] = NAN; save_embedding_set(p, bad); }) && throws([&] { EsmEmbeddingSet bad = u; bad.names = {"a\nb", "c"}; save_embedding_set(p, bad); }) &&
            throws([&] { EsmEmbeddingSet bad = u; bad.dim = 0; save_embedding_set(p, bad); }),
        "saving refuses size disagreements, non-finite values and names with line breaks");
  check(throws([&] { save_embedding_set(tmp_path("no/such/dir/x.safetensors"), u); }), "saving into a missing folder fails with an error, not silently");

  // hostile files written with the plain safetensors writer
  auto write = [&](const std::vector<std::pair<std::string, Tensor>>& t) { const std::string q = tmp_path("hostile.safetensors"); io::write_safetensors(q, t); return q; };
  const Tensor emb({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
  check(!throws([&] { load_embedding_set(write({{"embeddings", emb}})); }), "the minimal file (only \"embeddings\") loads");
  check(throws([&] { load_embedding_set(write({{"other", emb}})); }), "a safetensors file without \"embeddings\" is refused");
  check(throws([&] { load_embedding_set(write({{"embeddings", Tensor({6}, std::vector<float>(6, 1.0f))}})); }), "embeddings must be 2-D");
  check(throws([&] { load_embedding_set(write({{"embeddings", emb}, {"labels", Tensor({3}, std::vector<float>{0, 1, 0})}})); }), "labels must have one value per row");
  check(throws([&] { load_embedding_set(write({{"embeddings", Tensor({1, 2}, std::vector<float>{1.0f, NAN})}})); }) && throws([&] { load_embedding_set(write({{"embeddings", Tensor({1, 2}, std::vector<float>{1.0f, INFINITY})}})); }),
        "non-finite embeddings are refused");
  check(throws([&] { load_embedding_set(write({{"embeddings", emb}, {"tag", Tensor({2}, std::vector<float>{65.0f, 300.0f})}})); }) && throws([&] { load_embedding_set(write({{"embeddings", emb}, {"tag", Tensor({2}, std::vector<float>{65.0f, 1.5f})}})); }),
        "a tag holding values that are not bytes is refused");
  check(throws([&] { load_embedding_set(write({{"embeddings", emb}, {"names", Tensor({6}, std::vector<float>{65, 10, 66, 10, 67, 10})}})); }), "the number of names must equal the number of rows");
  check(throws([&] { load_embedding_set(write({{"embeddings", emb}, {"version", Tensor({1}, 2.0f)}})); }), "an unknown version is refused");
  check(throws([&] { load_embedding_set(write({{"embeddings", Tensor({0, 0})}})); }), "a zero-width set is refused");
  {  // truncation of a good file at every length < full: refused, never a crash
    save_embedding_set(p, s);
    std::string bytes;
    { std::ifstream f(p, std::ios::binary); bytes.assign(std::istreambuf_iterator<char>(f), {}); }
    bool all = true;
    for (size_t cut = 0; cut < bytes.size(); cut += (cut < 400 ? 1 : 7)) {
      std::ofstream f(tmp_path("cut.safetensors"), std::ios::binary | std::ios::trunc);
      f.write(bytes.data(), static_cast<std::streamsize>(cut));
      f.close();
      all = all && throws([&] { load_embedding_set(tmp_path("cut.safetensors")); });
    }
    check(all, "every truncation of a valid file is refused");
  }

  EsmHead h;
  h.task = HeadTask::Classify; h.dim = 3; h.outputs = 2; h.w = {1, 2, 3, 4, 5, 6}; h.b = {0.5f, -0.5f}; h.classes = {"no", "yes"}; h.tag = "model|x";
  const std::string hp = tmp_path("head.safetensors");
  save_esm_head(hp, h);
  const EsmHead hr = load_esm_head(hp);
  check(hr.task == h.task && hr.dim == 3 && hr.outputs == 2 && hr.w == h.w && hr.b == h.b && hr.classes == h.classes && hr.tag == h.tag, "a head round-trips exactly");
  float sc[2];
  const float x[3] = {1, 0, -1};
  esm_head_scores(hr, x, sc);
  check(std::fabs(sc[0] - (1 - 3 + 0.5f)) < 1e-6 && std::fabs(sc[1] - (4 - 6 - 0.5f)) < 1e-6 && esm_head_class(hr, x) == 0, "scores are W x + b, the class is the arg max");
  check(throws([&] { EsmHead bad = h; bad.w.pop_back(); save_esm_head(hp, bad); }) && throws([&] { EsmHead bad = h; bad.outputs = 1; bad.w.resize(3); bad.b.resize(1); bad.classes.clear(); save_esm_head(hp, bad); }) &&
            throws([&] { EsmHead bad = h; bad.w[0] = INFINITY; save_esm_head(hp, bad); }) && throws([&] { EsmHead bad = h; bad.classes = {"only"}; save_esm_head(hp, bad); }),
        "saving a head refuses size disagreements, one-class classifiers, non-finite weights, wrong class counts");
  auto hwrite = [&](const std::vector<std::pair<std::string, Tensor>>& t) { const std::string q = tmp_path("hh.safetensors"); io::write_safetensors(q, t); return q; };
  const Tensor w({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}), b({2}, std::vector<float>{0, 0}), task({1}, 0.0f);
  check(!throws([&] { load_esm_head(hwrite({{"weight", w}, {"bias", b}, {"task", task}})); }), "a minimal head file loads");
  check(throws([&] { load_esm_head(hwrite({{"weight", w}, {"bias", b}})); }) && throws([&] { load_esm_head(hwrite({{"weight", w}, {"bias", Tensor({3}, 0.0f)}, {"task", task}})); }) &&
            throws([&] { load_esm_head(hwrite({{"weight", w}, {"bias", b}, {"task", Tensor({1}, 7.0f)}})); }) && throws([&] { load_esm_head(hwrite({{"weight", Tensor({6}, 1.0f)}, {"bias", b}, {"task", task}})); }) &&
            throws([&] { load_esm_head(hwrite({{"weight", w}, {"bias", b}, {"task", Tensor({1}, 1.0f)}})); }) && throws([&] { load_esm_head(hwrite({{"weight", Tensor({2, 3}, std::vector<float>{1, 2, 3, 4, 5, NAN})}, {"bias", b}, {"task", task}})); }),
        "missing tensors, bias / task / weight shape mismatches, a regressor with two outputs and non-finite weights are refused");
  check(throws([&] { load_esm_head(tmp_path("absent.safetensors")); }) && throws([&] { load_esm_head(p); }), "a missing file and an embedding file are not heads");
}

static void training_tests() {
  std::cout << "[head training]\n";
  HeadOptions o;
  o.epochs = 200;
  const EsmEmbeddingSet s = blobs(3, 100, 16, 7);
  EsmHead h;
  const HeadReport r = train_esm_head(s, o, h);
  std::cout << "       blobs: train acc " << r.train_metric << ", val acc " << r.val_metric << ", " << r.epochs_run << " epochs (best " << r.best_epoch << "), train n " << r.train_n << ", val n " << r.val_n << "\n";
  check(r.metric == "accuracy" && r.train_n == 240 && r.val_n == 60, "stratified 80 / 20 split of 3 x 100 examples");
  check(r.val_metric > 0.9 && r.train_metric > 0.9, "separable Gaussian blobs: accuracy > 0.9 on training and held-out data");
  check(h.dim == 16 && h.outputs == 3 && h.classes == s.classes && h.tag == "blobs" && r.best_epoch >= 1 && r.best_epoch <= r.epochs_run, "head shape, class names and model tag are carried over");
  // the saved head works on the raw embeddings: recompute accuracy from the head alone
  const std::vector<float> sc = esm_head_predict(h, s);
  size_t hit = 0;
  for (int64_t i = 0; i < s.n; ++i) hit += esm_head_class(h, s.x.data() + static_cast<size_t>(i * s.dim)) == static_cast<int>(s.y[static_cast<size_t>(i)]);
  check(sc.size() == static_cast<size_t>(s.n * 3) && static_cast<double>(hit) / static_cast<double>(s.n) > 0.9, "the returned head classifies the raw (unstandardised) embeddings");

  // determinism and seeds
  EsmHead h2, h3;
  train_esm_head(s, o, h2);
  HeadOptions o2 = o;
  o2.seed = 2;
  const HeadReport r3 = train_esm_head(s, o2, h3);
  check(h.w == h2.w && h.b == h2.b, "the same data and options give bit-identical heads");
  check(h.w != h3.w && r3.val_n == r.val_n, "another seed changes the split / order");

  // standardisation folding: features scaled by 1000 and shifted give the same classifier
  const EsmEmbeddingSet big = blobs(3, 100, 16, 7, 1000.0, 5000.0);
  EsmHead hb;
  const HeadReport rb = train_esm_head(big, o, hb);
  double worst = 0;
  const std::vector<float> sb = esm_head_predict(hb, big);
  for (size_t i = 0; i < sc.size(); ++i) worst = std::max(worst, static_cast<double>(std::fabs(sc[i] - sb[i])));
  std::cout << "       scaled copy: val acc " << rb.val_metric << ", largest logit difference " << worst << "\n";
  check(worst < 0.05 && std::fabs(rb.val_metric - r.val_metric) < 1e-9, "features x1000 + 5000 train to the same classifier: standardisation is folded into the head exactly");
  HeadOptions raw = o;
  raw.standardize = false;
  EsmHead hr;
  const HeadReport rr = train_esm_head(s, raw, hr);
  check(rr.val_metric > 0.8, "training without standardisation also works on well-scaled features (" + std::to_string(rr.val_metric) + ")");

  // options
  HeadOptions nv = o;
  nv.val_fraction = 0;
  EsmHead hn;
  const HeadReport rn = train_esm_head(s, nv, hn);
  check(rn.val_n == 0 && rn.train_n == 300 && std::isnan(rn.val_metric) && rn.epochs_run == 200 && rn.best_epoch == 200, "no validation split: everything trains, the validation metric is NaN, the last epoch is kept");
  HeadOptions pat = o;
  pat.epochs = 5000;
  pat.patience = 10;
  EsmHead hp;
  const HeadReport rp = train_esm_head(s, pat, hp);
  check(rp.epochs_run < 5000 && rp.epochs_run >= 10, "patience stops training when the validation score stops improving (" + std::to_string(rp.epochs_run) + " epochs)");

  // errors
  auto bad_opts = [&](auto mutate) { HeadOptions b = o; mutate(b); EsmHead x; return throws([&] { train_esm_head(s, b, x); }); };
  check(bad_opts([](HeadOptions& b) { b.epochs = 0; }) && bad_opts([](HeadOptions& b) { b.lr = 0; }) && bad_opts([](HeadOptions& b) { b.lr = NAN; }) && bad_opts([](HeadOptions& b) { b.weight_decay = -1; }) &&
            bad_opts([](HeadOptions& b) { b.batch = 0; }) && bad_opts([](HeadOptions& b) { b.val_fraction = 0.95; }) && bad_opts([](HeadOptions& b) { b.patience = -1; }),
        "invalid options are refused");
  auto bad_set = [&](auto mutate) { EsmEmbeddingSet b = s; mutate(b); EsmHead x; return throws([&] { train_esm_head(b, o, x); }); };
  check(bad_set([](EsmEmbeddingSet& b) { b.y.clear(); }) && bad_set([](EsmEmbeddingSet& b) { b.y[3] = 1.5f; }) && bad_set([](EsmEmbeddingSet& b) { b.y[3] = -1; }) && bad_set([](EsmEmbeddingSet& b) { b.x[5] = NAN; }) &&
            bad_set([](EsmEmbeddingSet& b) { b.y[0] = 9; }) && bad_set([](EsmEmbeddingSet& b) { b.n = 1; b.x.resize(16); b.y.resize(1); }) && bad_set([](EsmEmbeddingSet& b) { for (float& v : b.y) v = 0; }) &&
            bad_set([](EsmEmbeddingSet& b) { b.x.pop_back(); }),
        "missing labels, fractional / negative / out-of-range labels, NaN features, a single class or example, size mismatches are refused");
  {  // a class that exists in the names but has no example
    EsmEmbeddingSet b = s;
    b.classes.push_back("never seen");
    EsmHead x;
    check(throws([&] { train_esm_head(b, o, x); }), "a class without any example is refused by name");
  }
  {  // constant feature columns and classes without names
    EsmEmbeddingSet b = s;
    for (int64_t i = 0; i < b.n; ++i) b.x[static_cast<size_t>(i * b.dim)] = 3.0f;
    b.classes.clear();
    EsmHead x;
    const HeadReport rc = train_esm_head(b, o, x);
    bool finite = true;
    for (float v : x.w) finite = finite && std::isfinite(v);
    check(finite && x.classes.size() == 3 && x.classes[2] == "2" && rc.val_metric > 0.85, "a constant feature does not break standardisation; unnamed classes are numbered");
  }
  {  // a class with a single example stays in training
    EsmEmbeddingSet b = blobs(2, 30, 6, 3);
    b.x.insert(b.x.end(), {9, 9, 9, 9, 9, 9});
    b.y.push_back(2);
    b.classes.push_back("rare");
    b.n += 1;
    EsmHead x;
    const HeadReport rc = train_esm_head(b, o, x);
    check(rc.train_n + rc.val_n == 61 && x.outputs == 3, "a class with one example is kept for training, never only in validation");
  }

  // regression
  Rng rg(5);
  EsmEmbeddingSet reg;
  reg.n = 300; reg.dim = 12; reg.tag = "reg";
  std::vector<double> wtrue(12);
  for (double& v : wtrue) v = rg.gauss();
  for (int64_t i = 0; i < reg.n; ++i) {
    double y = 3.0;
    for (int d = 0; d < 12; ++d) { const double xv = rg.gauss() * (1 + d) + 10 * d; reg.x.push_back(static_cast<float>(xv)); y += wtrue[static_cast<size_t>(d)] * (xv - 10 * d) / (1 + d) * 4.0; }
    reg.y.push_back(static_cast<float>(y + 0.1 * rg.gauss()));
  }
  HeadOptions ro;
  ro.task = HeadTask::Regress;
  ro.epochs = 400;
  EsmHead rh;
  const HeadReport rrep = train_esm_head(reg, ro, rh);
  double var = 0, mean = 0;
  for (float v : reg.y) mean += v / 300.0;
  for (float v : reg.y) var += (v - mean) * (v - mean) / 300.0;
  std::cout << "       regression: train spearman " << rrep.train_metric << ", val spearman " << rrep.val_metric << ", val mse " << rrep.val_loss << " (target variance " << var << ")\n";
  check(rrep.metric == "spearman" && rrep.val_metric > 0.98 && rrep.val_loss < 0.05 * var, "linear regression recovers a noisy linear target (Spearman > 0.98, MSE < 5% of the variance)");
  check(rh.task == HeadTask::Regress && rh.outputs == 1 && rh.classes.empty(), "a regression head has one output and no classes");
  const std::vector<float> pred = esm_head_predict(rh, reg);
  double mse = 0;
  for (size_t i = 0; i < pred.size(); ++i) mse += (pred[i] - reg.y[i]) * (pred[i] - reg.y[i]) / 300.0;
  check(mse < 0.05 * var, "the head predicts in the units of the target on raw features (de-standardised)");
  EsmEmbeddingSet badreg = reg;
  badreg.y[4] = INFINITY;
  EsmHead x;
  check(throws([&] { train_esm_head(badreg, ro, x); }), "a non-finite target is refused");
}

static void data_tests() {
  std::cout << "[sequence files]\n";
  auto recs = parse_esm_records(">p1 first protein\nMKT\nAYI\n>p2\nGGG\n", "t.fa", false);
  check(recs.size() == 2 && recs[0].name == "p1" && recs[0].seq == "MKTAYI" && recs[1].name == "p2" && recs[1].seq == "GGG", "FASTA with multi-line sequences");
  recs = parse_esm_records(">a pos\nAC\n>b neg\nGT\n", "t.fa", true);
  check(recs.size() == 2 && recs[0].label == "pos" && recs[1].label == "neg", "labelled FASTA: the label is the second header word");
  check(throws([&] { parse_esm_records(">a\nAC\n", "t.fa", true); }), "labelled FASTA without a label is refused");
  recs = parse_esm_records("# comment\r\nMKT AYI\r\n\r\nname2\tGGG\r\n", "t.txt", false);
  check(recs.size() == 2 && recs[0].seq == "MKTAYI" && recs[0].name == "seq1" && recs[1].name == "name2" && recs[1].seq == "GGG", "plain lines: CRLF, comments, blank lines, spaces inside, optional name");
  recs = parse_esm_records("pos\tMKT\nneg\tGGG\n", "t.tsv", true);
  check(recs.size() == 2 && recs[0].label == "pos" && recs[1].seq == "GGG", "labelled lines");
  check(throws([&] { parse_esm_records("MKT\n", "t.tsv", true); }) && throws([&] { parse_esm_records("\tMKT\n", "t.tsv", true); }), "a labelled line needs a non-empty label and a tab");
  check(throws([&] { parse_esm_records("", "t", false); }) && throws([&] { parse_esm_records("\n\n# only a comment\n", "t", false); }), "an empty file is refused");
  check(throws([&] { parse_esm_records(">a\n>b\nAC\n", "t.fa", false); }) && throws([&] { parse_esm_records(">a\nAC\n>b\n", "t.fa", false); }), "a FASTA record without a sequence is refused");
  check(throws([&] { parse_esm_records("AC\n>a\nAC\n", "t.fa", false); }) == false, "plain text containing '>' later is only FASTA when it starts with '>'");
  check(throws([&] { parse_esm_records("\n>a\nAC\n>b\nGT\nAA\n", "t.fa", false); }) == false, "leading blank lines before the first FASTA header are fine");
  std::string msg;
  try { parse_esm_records("pos\tAC\nnegGT\n", "my.tsv", true); } catch (const std::exception& e) { msg = e.what(); }
  check(msg.find("my.tsv:2") != std::string::npos, "errors name the file and line (" + msg + ")");
  std::string huge(kEsmMaxSeqChars + 1, 'A');
  check(throws([&] { parse_esm_records(huge, "huge", false); }) && throws([&] { parse_esm_records(">x\n" + huge + "\n", "huge", false); }), "a sequence beyond the length limit is refused (plain and FASTA)");
  check(throws([&] { read_esm_records(tmp_path("missing.fa"), false); }), "a missing file is refused");

  EsmEmbeddingSet set;
  const auto labelled = parse_esm_records("b\tAC\na\tGT\nb\tTT\n", "t", true);
  encode_esm_labels(labelled, HeadTask::Classify, "t", set);
  check(set.classes == std::vector<std::string>({"a", "b"}) && set.y == std::vector<float>({1, 0, 1}), "class names are the sorted labels, y their indices");
  const auto numeric = parse_esm_records("1.5\tAC\n-2e1\tGT\n", "t", true);
  encode_esm_labels(numeric, HeadTask::Regress, "t", set);
  check(set.y == std::vector<float>({1.5f, -20.0f}) && set.classes.empty(), "regression labels are numbers");
  check(throws([&] { encode_esm_labels(labelled, HeadTask::Regress, "t", set); }) && throws([&] { encode_esm_labels(parse_esm_records("nan\tAC\n", "t", true), HeadTask::Regress, "t", set); }) &&
            throws([&] { encode_esm_labels(parse_esm_records("1x\tAC\n", "t", true), HeadTask::Regress, "t", set); }),
        "non-numeric and non-finite regression labels are refused");
  check(esm_sequence_digest("MKT") == esm_sequence_digest("MKT") && esm_sequence_digest("MKT") != esm_sequence_digest("MKS") && esm_sequence_digest("").size() == 16, "sequence digests are stable and distinguish sequences");
}

// ---- random encoder + synthetic motif data -> head -----------------------------------------------------------------------------------

static std::string motif_seq(Rng& r, bool motif) {
  const std::string aa = "ACDEFGHIKLMNPQRSTVWY";
  const size_t L = 28 + r.next() % 13;
  std::string s;
  for (size_t i = 0; i < L; ++i) {
    char c = aa[r.next() % 20];
    if (c == 'W') c = 'A';  // W only occurs inside the motif
    s.push_back(c);
  }
  if (motif) s.replace(r.next() % (L - 5), 5, "WCWHW");
  return s;
}

static void end_to_end_test() {
  std::cout << "[random encoder -> embeddings -> head on synthetic motif data]\n";
  EsmRandomSpec spec;
  spec.hidden = 64; spec.layers = 2; spec.heads = 4; spec.inter = 128; spec.seed = 3;
  const std::string dir = esmtest::scratch_dir("e2e");
  write_random_esm_model(dir, spec);
  EsmOptions opt;
  opt.rows = 1024;
  EsmEngine eng(dir, esm_cpu_backend(), opt);
  Rng r(11);
  std::vector<std::string> texts;
  EsmEmbeddingSet set;
  for (int i = 0; i < 240; ++i) { const bool m = i % 2 == 1; texts.push_back(motif_seq(r, m)); set.y.push_back(m ? 1.0f : 0.0f); }
  const auto emb = eng.embed(texts);
  set.n = 240; set.dim = eng.dim(); set.tag = eng.tag(); set.classes = {"plain", "motif"};
  for (const auto& e : emb) set.x.insert(set.x.end(), e.pooled.begin(), e.pooled.end());
  HeadOptions o;
  o.epochs = 300;
  EsmHead h;
  const HeadReport rep = train_esm_head(set, o, h);
  std::cout << "       motif vs plain, mean-pooled random-encoder features: train acc " << rep.train_metric << ", held-out acc " << rep.val_metric << " (" << rep.val_n << " held out)\n";
  check(rep.val_metric > 0.75, "a linear head on mean-pooled embeddings finds a 5-residue motif far above chance (chance is 0.5)");
  // the head file works on a fresh engine's output
  const std::string hp = tmp_path("motif_head.safetensors");
  save_esm_head(hp, h);
  const EsmHead back = load_esm_head(hp);
  std::vector<std::string> fresh;
  std::vector<int> truth;
  for (int i = 0; i < 40; ++i) { const bool m = i % 2 == 0; fresh.push_back(motif_seq(r, m)); truth.push_back(m ? 1 : 0); }
  const auto fe = eng.embed(fresh);
  std::vector<int> pred;
  for (const auto& e : fe) pred.push_back(esm_head_class(back, e.pooled.data()));
  const double acc = accuracy_of(pred, truth);
  std::cout << "       accuracy on 40 fresh sequences through the saved head file: " << acc << "\n";
  check(acc > 0.7 && back.tag == eng.tag(), "the saved head classifies fresh sequences embedded by the same engine, and carries the engine's tag");
  fs::remove_all(dir);
}

int main() {
  metrics_tests();
  file_tests();
  training_tests();
  data_tests();
  end_to_end_test();
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
