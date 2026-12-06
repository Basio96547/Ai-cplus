// aic:gpu
// The esm-* command line (engine/esm_cli.cpp, run on the CPU executor with --cpu): the Nucleotide Transformer v1 layout end to end, a head
// trained under "--model dir/" used under "--model dir", the window stride in the embedding tag, --buckets, --pool all on windowed
// sequences, --max-tokens above a rotary config's length. Output is captured from the process's stdout / stderr.
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#include "engine/esm_cli.h"
#include "engine/esm_head.h"
#include "esm_fixture.h"

using namespace aic;
using namespace aic::engine;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_text(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
}

struct Run { int rc = 0; std::string out, err; };

// Runs `aic_lora esm-...` in this process with fd 1 and fd 2 redirected to files.
static Run cli(const std::string& tmp, std::vector<std::string> args) {
  args.insert(args.begin(), "aic_lora");
  std::vector<char*> argv;
  for (std::string& a : args) argv.push_back(a.data());
  const std::string po = tmp + "/stdout.txt", pe = tmp + "/stderr.txt";
  std::fflush(stdout);
  std::fflush(stderr);
  const int so = dup(1), se = dup(2);
  const int fo = open(po.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644), fe = open(pe.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  dup2(fo, 1);
  dup2(fe, 2);
  Run r;
  r.rc = run_esm_command(static_cast<int>(argv.size()), argv.data());
  std::fflush(stdout);
  std::fflush(stderr);
  dup2(so, 1);
  dup2(se, 2);
  close(fo); close(fe); close(so); close(se);
  r.out = slurp(po);
  r.err = slurp(pe);
  return r;
}

static std::string dna(std::mt19937& rng, size_t n) {
  std::string s;
  for (size_t i = 0; i < n; ++i) s.push_back("ACGT"[rng() % 4]);
  return s;
}

int main() {
  const std::string tmp = scratch_dir("cli");
  std::mt19937 rng(7);

  std::cout << "[Nucleotide Transformer v1 layout through the command line]\n";
  const std::string nt = tmp + "/nt";
  Run r = cli(tmp, {"esm-make-tiny", "--out", nt, "--nt", "--hidden", "16", "--layers", "1", "--heads", "2", "--inter", "32"});
  check(r.rc == 0 && fs::file_size(nt + "/vocab.txt") == 28718 && slurp(nt + "/tokenizer_config.json").find("\"eos_token\": null") != std::string::npos, "esm-make-tiny --nt writes the real layout: 4107-line vocab.txt, tokenizer_config.json without an end token: " + r.err);
  std::string lines, labelled;
  for (int i = 0; i < 40; ++i) {
    const std::string s = dna(rng, 20 + rng() % 60);
    lines += s + "\n";
    labelled += std::string(i % 2 ? "up" : "down") + "\t" + s + "\n";
  }
  write_text(tmp + "/dna.txt", lines);
  write_text(tmp + "/dna_labelled.tsv", labelled);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", nt, "--input", tmp + "/dna.txt", "--tsv", tmp + "/dna.tsv"});
  check(r.rc == 0 && r.out.find("vocab 4105") != std::string::npos && r.out.find("up to 1000 tokens per row") != std::string::npos, "esm-embed loads the 4107-token vocabulary over the 4105-row table (rc " + std::to_string(r.rc) + "): " + r.err);
  size_t rows = 0;
  { std::istringstream in(slurp(tmp + "/dna.tsv")); std::string l; while (std::getline(in, l)) rows += !l.empty(); }
  check(rows == 40, "one embedding per sequence");

  std::cout << "[a head trained under --model dir/ is used under --model dir]\n";
  r = cli(tmp, {"esm-train-head", "--cpu", "--model", nt + "/", "--data", tmp + "/dna_labelled.tsv", "--out", tmp + "/head.st", "--epochs", "5"});
  check(r.rc == 0 && fs::exists(tmp + "/head.st"), "train with a trailing slash: " + r.err);
  r = cli(tmp, {"esm-predict", "--cpu", "--model", nt, "--head", tmp + "/head.st", "--input", tmp + "/dna.txt"});
  check(r.rc == 0 && r.err.find("tag") == std::string::npos, "predict without the slash accepts the head (no tag mismatch): " + r.err);
  const std::string moved = tmp + "/moved_elsewhere";
  fs::create_directories(moved);
  for (const auto& e : fs::directory_iterator(nt)) fs::copy_file(e.path(), moved + "/" + e.path().filename().string());
  r = cli(tmp, {"esm-predict", "--cpu", "--model", moved, "--head", tmp + "/head.st", "--input", tmp + "/dna.txt"});
  check(r.rc == 0, "the same model copied to another folder name still finds its head: " + r.err);

  std::cout << "[window stride is part of the embedding tag]\n";
  const std::string prot = tmp + "/prot";
  r = cli(tmp, {"esm-make-tiny", "--out", prot, "--hidden", "32", "--layers", "2", "--heads", "4"});
  check(r.rc == 0, "protein model written");
  std::string seqs;
  for (size_t n : {200, 64, 65, 10, 130}) { std::string s; for (size_t i = 0; i < n; ++i) s.push_back("ACDEFGHIKLMNPQRSTVWY"[rng() % 20]); seqs += s + "\n"; }
  write_text(tmp + "/prot.txt", seqs);
  EsmEmbeddingSet s8, s16;
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--out", tmp + "/e8.st", "--long", "window", "--max-tokens", "34", "--stride", "8"});
  check(r.rc == 0, "stride 8 run: " + r.err);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--out", tmp + "/e16.st", "--long", "window", "--max-tokens", "34", "--stride", "16"});
  s8 = load_embedding_set(tmp + "/e8.st");
  s16 = load_embedding_set(tmp + "/e16.st");
  double diff = 0;
  for (size_t i = 0; i < s8.x.size(); ++i) diff = std::max(diff, static_cast<double>(std::fabs(s8.x[i] - s16.x[i])));
  check(diff > 1e-4 && s8.tag != s16.tag, "stride 8 and 16 give different embeddings and different tags (they used to share one)");

  std::cout << "[--pool all with windows]\n";
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/pa.tsv", "--long", "window", "--max-tokens", "34", "--pool", "all"});
  check(r.rc == 0 && r.out.find("4 sequences were embedded in overlapping windows") != std::string::npos && r.out.find("--pool all is the mean over residues") != std::string::npos, "the switch is announced: " + r.out);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/pm.tsv", "--long", "window", "--max-tokens", "34"});
  check(r.rc == 0 && r.out.find("overlapping windows") == std::string::npos, "no note for --pool mean");

  std::cout << "[graph budget and buckets]\n";
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/b.tsv", "--buckets", "single", "--max-tokens", "256"});
  check(r.rc == 0 && r.out.find(" 1 graphs built") != std::string::npos, "--buckets single: one graph for five different lengths: " + r.out);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/b2.tsv", "--buckets", "70,140", "--max-tokens", "256", "--weight-budget-mb", "0"});
  check(r.rc == 0 && r.out.find(" 3 graphs built") != std::string::npos, "--buckets 70,140 (+ the 256 limit): three graphs, budget 0 accepted: " + r.out);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/b3.tsv", "--buckets", "2"});
  check(r.rc != 0 && r.err.find("--buckets") != std::string::npos, "a bucket length below 3 is refused with the option's name: " + r.err);
  r = cli(tmp, {"esm-embed", "--cpu", "--model", prot, "--input", tmp + "/prot.txt", "--tsv", tmp + "/b4.tsv", "--buckets", "single"});
  check(r.rc == 0, "single with the default 1024 limit works as well: " + r.err);
  check(slurp(tmp + "/b.tsv").size() > 0 && slurp(tmp + "/pm.tsv").size() > 0, "outputs were written");

  std::cout << "[row limit of a rotary model]\n";
  const fs::path sp = find_data("esm/rotary_smallpos");
  if (sp.empty()) check(false, "fixture esm/rotary_smallpos found");
  else {
    write_text(tmp + "/long.txt", [&] { std::string s; for (int i = 0; i < 200; ++i) s.push_back("LAGVSERTIDPKQNFYMHWC"[rng() % 20]); return s + "\n"; }());
    r = cli(tmp, {"esm-embed", "--cpu", "--model", sp.string(), "--input", tmp + "/long.txt", "--tsv", tmp + "/l1.tsv"});
    check(r.rc == 0 && r.out.find("up to 128 tokens per row") != std::string::npos && r.out.find("were longer than 128 tokens and were cut") != std::string::npos, "default: the config's 128, the 200 residues are cut and the note says so");
    r = cli(tmp, {"esm-embed", "--cpu", "--model", sp.string(), "--input", tmp + "/long.txt", "--tsv", tmp + "/l2.tsv", "--max-tokens", "500"});
    check(r.rc == 0 && r.out.find("up to 500 tokens per row") != std::string::npos && r.out.find("were cut") == std::string::npos, "--max-tokens 500: honoured, nothing is cut");
    r = cli(tmp, {"esm-embed", "--cpu", "--model", sp.string(), "--input", tmp + "/long.txt", "--tsv", tmp + "/l3.tsv", "--max-tokens", "2000"});
    check(r.rc != 0 && r.err.find("1024") != std::string::npos, "--max-tokens 2000: refused, naming the 1024 limit: " + r.err);
  }

  std::cout << "[help]\n";
  r = cli(tmp, {"esm-help"});
  check(r.rc == 0 && r.out.find("--buckets") != std::string::npos && r.out.find("--nt") != std::string::npos && r.out.find("windows has no such mean") != std::string::npos, "esm-help documents --buckets, --nt and what --pool all does with windows");

  fs::remove_all(tmp);
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
