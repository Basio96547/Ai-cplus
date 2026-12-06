// Audio networks (nn/audionets) on the CPU reference executor:
//  1. torch float64 goldens (scripts/make_audionets_fixture.py): MatchboxNet (NeMo layout), ECAPA-TDNN (SpeechBrain layout),
//     PANNs CNN6 / MobileNetV1, random-init with randomised BatchNorm: eval-mode forward, train-mode forward, loss, EVERY
//     parameter gradient and the BatchNorm running statistics after one train step
//  2. gradients exactly for the trainable parameters, none for the running statistics
//  3. parameter counts of the published sizes (MatchboxNet-3x1x64 77K, ECAPA-TDNN C=512 / C=1024, PANNs CNN6 4.8M)
//  4. builder errors, initialisation (deterministic, BatchNorm identity), safetensors save / load (prefixes, shape mismatch,
//     corrupt files)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>

#include "io/safetensors.h"
#include "tests/audionets_cases.h"
#include "tests/gradcheck.h"

using namespace aic;

static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++test::g_failures;
}

template <class F>
static bool throws(F&& f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

static double g_worst_eval = 0, g_worst_train = 0, g_worst_grad = 0, g_worst_stats = 0;
constexpr double kTolFwd = 2e-5, kTolGrad = 2e-4;

static void test_goldens(const an::Golden& gold) {
  for (const an::Case& c : gold.cases) {
    // ---- eval mode (frozen running statistics)
    an::Result e = an::run_cpu(c, gold, false);
    double ee = an::norm_err(e.embedding, gold.get(c, "eval_embedding"));
    if (c.has("eval_logits")) ee = std::max(ee, an::norm_err(e.logits, gold.get(c, "eval_logits")));
    if (c.has("eval_loss")) ee = std::max(ee, std::fabs(e.loss - gold.get(c, "eval_loss")[0]) / std::max(1e-6, std::fabs(static_cast<double>(gold.get(c, "eval_loss")[0]))));
    // ---- train mode: batch statistics, backward
    std::unique_ptr<nn::AudioNet> net;
    an::Result t = an::run_cpu(c, gold, true, &net);
    double te = an::norm_err(t.embedding, gold.get(c, "train_embedding"));
    if (c.has("train_logits")) te = std::max(te, an::norm_err(t.logits, gold.get(c, "train_logits")));
    if (c.has("train_loss")) te = std::max(te, std::fabs(t.loss - gold.get(c, "train_loss")[0]) / std::max(1e-6, std::fabs(static_cast<double>(gold.get(c, "train_loss")[0]))));
    // gradients: exactly the trainable parameters, each against torch
    std::set<std::string> want;
    for (const auto& kv : c.t) if (kv.first.rfind("g:", 0) == 0) want.insert(kv.first.substr(2));
    double ge = 0;
    bool same_set = t.grads.size() == want.size();
    for (const auto& kv : t.grads) same_set = same_set && want.count(kv.first);
    std::string worst_name;
    double scale = 0;  // largest gradient value of the case: the unit for gradients that are mathematically zero
    for (const std::string& name : want) { const Tensor r = gold.get(c, "g:" + name); for (size_t i = 0; i < r.numel(); ++i) scale = std::max(scale, static_cast<double>(std::fabs(r[i]))); }
    for (const std::string& name : want) {
      const auto it = t.grads.find(name);
      const Tensor ref = gold.get(c, "g:" + name);
      double mx = 0;
      for (size_t i = 0; i < ref.numel(); ++i) mx = std::max(mx, static_cast<double>(std::fabs(ref[i])));
      double e1;
      if (it == t.grads.end()) e1 = 1e9;
      else if (mx < 1e-9 * std::max(scale, 1e-30)) {  // structurally zero (e.g. the bias in front of a softmax): float32 noise must stay far below the other gradients
        double got = 0;
        for (size_t i = 0; i < it->second.numel(); ++i) got = std::max(got, static_cast<double>(std::fabs(it->second[i])));
        e1 = got / std::max(scale, 1e-30) * 1e2;  // reported on the same scale as the others: 1e-6 of the largest gradient counts as 1e-4
      } else e1 = an::norm_err(it->second, ref, 1e-5);
      if (e1 > ge) { ge = e1; worst_name = name; }
    }
    if (ge > kTolGrad) std::printf("     worst gradient %s: error %.3e\n", worst_name.c_str(), ge);
    // running statistics after the step: torch's updated buffers vs the host-side fold of our batch statistics
    double se = 0;
    nn::AudioWeights w = an::golden_weights(gold, c, *net);
    if (t.stats.numel()) {
      nn::update_bn_stats(*net, w, t.stats.data(), 0.1f);
      for (const nn::BnLayer& l : net->bns) {
        se = std::max(se, an::norm_err(w.at(l.name + ".running_mean"), gold.get(c, "new:" + l.name + ".running_mean"), 1e-3));
        se = std::max(se, an::norm_err(w.at(l.name + ".running_var"), gold.get(c, "new:" + l.name + ".running_var"), 1e-3));
      }
    }
    g_worst_eval = std::max(g_worst_eval, ee); g_worst_train = std::max(g_worst_train, te);
    g_worst_grad = std::max(g_worst_grad, ge); g_worst_stats = std::max(g_worst_stats, se);
    char msg[320];
    std::snprintf(msg, sizeof msg, "%-30s eval %.1e  train %.1e  grads %.1e (%zu tensors%s)  running stats %.1e  (%zu BN layers, %lld params)", c.name.c_str(), ee, te, ge, want.size(),
                  same_set ? "" : ", WRONG SET", se, net->bns.size(), static_cast<long long>(nn::count_trainable(*net)));
    check(ee < kTolFwd && te < kTolFwd && ge < kTolGrad && se < kTolFwd && same_set, msg);
  }
  std::printf("     worst over %zu cases: eval %.2e, train %.2e, grads %.2e, running stats %.2e\n", gold.cases.size(), g_worst_eval, g_worst_train, g_worst_grad, g_worst_stats);
}

static void test_param_counts() {
  struct Row { const char* what; int64_t got; double lo, hi; };
  nn::EcapaConfig paper_c1024 = nn::EcapaConfig::ecapa(1024, 80, 300, 2);
  paper_c1024.channels.back() = 1536;
  auto count = [](const nn::AudioNet& n) { return nn::count_trainable(n); };
  const Row rows[] = {
      {"MatchboxNet-3x1x64 (NeMo reports ~77K, 30 classes; here 12)", count(nn::build_matchboxnet(nn::MatchboxConfig::matchboxnet(3, 1, 64, 64, 30, 101, 1), false)), 74e3, 80e3},
      {"ECAPA-TDNN C=512 (paper 6.2M)", count(nn::build_ecapa(nn::EcapaConfig::ecapa(512, 80, 300, 2), true)), 6.0e6, 6.5e6},
      {"ECAPA-TDNN C=1024, MFA 1536 (paper 14.7M)", count(nn::build_ecapa(paper_c1024, true)), 14.2e6, 15.2e6},
      {"ECAPA-TDNN C=1024, MFA 3072 (SpeechBrain's published layout)", count(nn::build_ecapa(nn::EcapaConfig::ecapa(1024, 80, 300, 2), true)), 20.4e6, 21.2e6},
      {"PANNs CNN6 (paper 4.8M)", count(nn::build_melcnn(nn::MelCnnConfig::cnn6(527, 1001, 64, 1), false)), 4.7e6, 4.9e6},
      // the paper's 4.2M is conv + fc1 without the 527-way AudioSet head (1024 * 527 + 527 parameters)
      {"PANNs MobileNetV1 without fc_audioset (paper 4.2M)", count(nn::build_melcnn(nn::MelCnnConfig::mobilenet_v1(527, 1001, 64, 1), false)) - (1024 * 527 + 527), 4.1e6, 4.4e6},
  };
  for (const Row& r : rows) {
    char msg[200];
    std::snprintf(msg, sizeof msg, "%-62s %9lld parameters", r.what, static_cast<long long>(r.got));
    check(r.got >= r.lo && r.got <= r.hi, msg);
  }
}

static void test_errors() {
  auto mb = [](auto f) { nn::MatchboxConfig c = nn::MatchboxConfig::matchboxnet(3, 1, 8, 10, 5, 24, 2); f(c); return nn::build_matchboxnet(c, false); };
  check(throws([&] { mb([](nn::MatchboxConfig& c) { c.blocks[1].kernel = 12; }); }), "matchbox: an even kernel is rejected");
  check(throws([&] { mb([](nn::MatchboxConfig& c) { c.blocks.clear(); }); }), "matchbox: no blocks is rejected");
  check(throws([&] { mb([](nn::MatchboxConfig& c) { c.blocks[1].stride = 2; }); }), "matchbox: a strided residual block is rejected");
  check(throws([&] { mb([](nn::MatchboxConfig& c) { c.classes = 0; }); }), "matchbox: zero classes is rejected");
  check(!throws([&] { mb([](nn::MatchboxConfig&) {}); }), "matchbox: the default 3x1x8 builds");
  auto ec = [](auto f, bool train = false) { nn::EcapaConfig c = nn::EcapaConfig::ecapa(16, 10, 24, 2, 3); c.se_channels = 8; c.attention_channels = 8; f(c); return nn::build_ecapa(c, train); };
  check(throws([&] { ec([](nn::EcapaConfig& c) { c.res2_scale = 5; }); }), "ecapa: channels not divisible by the Res2 scale are rejected");
  check(throws([&] { ec([](nn::EcapaConfig& c) { c.frames = 4; }); }), "ecapa: too few frames for the reflect padding are rejected");
  check(throws([&] { ec([](nn::EcapaConfig& c) { c.batch = 1; }, true); }), "ecapa: a training graph with batch 1 is rejected (BN over the pooled statistics)");
  check(!throws([&] { ec([](nn::EcapaConfig& c) { c.batch = 1; }, false); }), "ecapa: the frozen-statistics graph accepts batch 1");
  check(throws([&] { ec([](nn::EcapaConfig& c) { c.kernels.pop_back(); }); }), "ecapa: inconsistent layer lists are rejected");
  check(!throws([&] { nn::build_melcnn(nn::MelCnnConfig::cnn6(5, 20, 16, 2), false); }), "melcnn: a 20 x 16 patch survives four 2x2 poolings");
  check(throws([&] { nn::build_melcnn(nn::MelCnnConfig::cnn6(5, 20, 2, 2), false); }), "melcnn: input too small for four 2x2 poolings is rejected");
  check(throws([&] { nn::MelCnnConfig::mobilenet_v1(5, 70, 32, 2, 0.0); }), "mobilenet: width 0 is rejected");
}

static void test_init_and_io() {
  nn::AudioNet net = nn::build_ecapa(nn::EcapaConfig::ecapa(16, 10, 24, 2, 3), true);
  const nn::AudioWeights a = nn::init_weights(net, 5), b = nn::init_weights(net, 5), c = nn::init_weights(net, 6);
  bool same = true, differs = false, bn_identity = true, finite = true;
  for (const auto& [name, t] : a) {
    same = same && std::equal(t.data(), t.data() + t.numel(), b.at(name).data());
    differs = differs || !std::equal(t.data(), t.data() + t.numel(), c.at(name).data());
    for (size_t i = 0; i < t.numel(); ++i) finite = finite && std::isfinite(t[i]);
  }
  for (const nn::BnLayer& l : net.bns)
    for (size_t i = 0; i < a.at(l.name + ".weight").numel(); ++i)
      bn_identity = bn_identity && a.at(l.name + ".weight")[i] == 1.0f && a.at(l.name + ".bias")[i] == 0.0f && a.at(l.name + ".running_mean")[i] == 0.0f && a.at(l.name + ".running_var")[i] == 1.0f;
  check(same && differs && finite && bn_identity, "init_weights: deterministic per seed, different across seeds, BatchNorm starts as the identity");

  // He-uniform scale of a conv weight
  const Tensor& w0 = a.at("blocks.0.conv.conv.weight");
  const double bound = std::sqrt(6.0 / (10.0 * 5.0));
  double mx = 0;
  for (size_t i = 0; i < w0.numel(); ++i) mx = std::max(mx, static_cast<double>(std::fabs(w0[i])));
  check(mx <= bound && mx > 0.8 * bound, "init_weights: conv weights are He-uniform (bound sqrt(6 / fan_in))");

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "aic_audionets_test";
  std::filesystem::create_directories(dir);
  const std::string f = (dir / "w.safetensors").string();
  nn::save_weights(net, a, f);
  std::vector<std::string> unused;
  const nn::AudioWeights r = nn::load_weights(net, f, &unused);
  bool round = unused.empty() && r.size() == a.size();
  for (const auto& [name, t] : a) round = round && std::equal(t.data(), t.data() + t.numel(), r.at(name).data());
  check(round, "save_weights / load_weights round-trip is bit exact");

  // a prefixed checkpoint (all names behind "model.") and extra tensors that no parameter claims
  std::vector<std::pair<std::string, Tensor>> pre;
  for (const auto& [name, t] : a) pre.emplace_back("model." + name, t);
  pre.emplace_back("model.spectrogram_extractor.stft.conv_real.weight", Tensor({2, 2}, 1.0f));
  io::write_safetensors((dir / "pre.safetensors").string(), pre);
  const nn::AudioWeights r2 = nn::load_weights(net, (dir / "pre.safetensors").string(), &unused);
  check(r2.size() == a.size() && unused.size() == 1 && unused[0] == "model.spectrogram_extractor.stft.conv_real.weight", "load_weights: a common name prefix is detected, unclaimed tensors are reported");

  // a different network: missing tensors / shape mismatch give readable errors
  nn::AudioNet other = nn::build_ecapa(nn::EcapaConfig::ecapa(24, 10, 24, 2, 3), true);
  std::string msg;
  try { nn::load_weights(other, f); } catch (const std::exception& e) { msg = e.what(); }
  check(msg.find("has shape") != std::string::npos && msg.find("this network needs") != std::string::npos, "load_weights: a width mismatch names the tensor and both shapes (" + msg.substr(0, 150) + ")");
  msg.clear();
  try { nn::load_weights(nn::build_matchboxnet(nn::MatchboxConfig::matchboxnet(1, 1, 8, 10, 3, 24, 1), false), f); } catch (const std::exception& e) { msg = e.what(); }
  check(msg.find("not a checkpoint of the requested network") != std::string::npos, "load_weights: another architecture's file is refused with a readable message");

  // squeezed 1x1-conv layout ([out, in] instead of [out, in, 1]) is accepted
  {
    std::vector<std::pair<std::string, Tensor>> sq;
    for (const auto& [name, t] : a) {
      if (name == "fc.conv.weight") sq.emplace_back(name, Tensor({t.dim(0), t.dim(1)}, std::vector<float>(t.data(), t.data() + t.numel())));
      else sq.emplace_back(name, t);
    }
    io::write_safetensors((dir / "sq.safetensors").string(), sq);
    check(!throws([&] { nn::load_weights(net, (dir / "sq.safetensors").string()); }), "load_weights: [out,in] for a 1x1 conv is accepted");
  }

  // corrupt files: truncations and bit flips never crash, they throw or (for flipped payload bytes) load
  std::string raw;
  { std::ifstream in(f, std::ios::binary); raw.assign(std::istreambuf_iterator<char>(in), {}); }
  int rejected = 0, loaded = 0;
  uint64_t s = 12345;
  auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
  for (int i = 0; i < 300; ++i) {
    std::string m = raw;
    if (i % 3 == 0) m.resize(rnd() % m.size());
    else if (i % 3 == 1) { for (int k = 0; k < 4; ++k) m[rnd() % std::min<size_t>(m.size(), 4096)] ^= static_cast<char>(1u << (rnd() % 8)); }  // header
    else { for (int k = 0; k < 4; ++k) m[rnd() % m.size()] = static_cast<char>(rnd()); }
    const std::string p = (dir / "bad.safetensors").string();
    { std::ofstream out(p, std::ios::binary); out.write(m.data(), static_cast<std::streamsize>(m.size())); }
    try { nn::load_weights(net, p); ++loaded; } catch (const std::exception&) { ++rejected; }
  }
  check(rejected + loaded == 300 && rejected > 0, "load_weights: 300 truncated / bit-flipped checkpoints: " + std::to_string(rejected) + " rejected, " + std::to_string(loaded) + " loaded, none crashed");
  std::filesystem::remove_all(dir);
}

int main() {
  try {
    const an::Golden gold = an::load_golden();
    test_goldens(gold);
    test_param_counts();
    test_errors();
    test_init_and_io();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  if (test::g_failures) { std::printf("\n%d FAILED\n", test::g_failures); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
