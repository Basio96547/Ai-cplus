// aic:gpu
// Encoder fine-tuning on the OpenCL executor (engine/encoder_train_gpu.cpp): the gradients of the whole BERT training graph on the GPU
// against the CPU executor (same weights, rounded to fp16 so both hold exactly the same numbers), the three tasks trained through
// the GPU factory, results reloaded on the GPU and on the CPU, the GPU embedder with a trained delta, and the real-size architecture
// (random weights): one forward and one training step with time and VmHWM. Needs an OpenCL device (any runtime, incl. PoCL); exits 2
// without one. With real pretrained weights nothing here was run: the models are random and the tolerances say how far two executors
// of the same graph drift apart (fp16 frozen weights on the GPU, fp32 accumulation order), not how well a model fine-tunes.
//   test_encoder_train_gpu realsize SUBSET [batch seq task]    only the real-size run (one configuration per process: VmHWM is a peak)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>

#include "backends/adreno/adreno_executor.h"
#include "engine/embed.h"
#include "engine/encoder_data.h"
#include "engine/encoder_train.h"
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
static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.2e", v); return b; }
static bool verbose() { return std::getenv("AIC_TEST_VERBOSE") != nullptr; }
static EventSink quiet_sink() {
  return [](const Event& e) { if (verbose() && e.kind == Event::Kind::Log) std::cout << "      | " << e.text << "\n"; };
}

static Tensor round_fp16(const Tensor& t) {
  Tensor r = t;
  for (size_t i = 0; i < r.numel(); ++i) r[i] = half_to_float(float_to_half(r[i]));
  return r;
}

// ---- whole-graph gradients: CPU executor vs OpenCL ---------------------------------------------------------------------------------------
struct ParityCase { const char* name; nn::BertTask task; nn::BertSubset subset; int last; int lora; bool hard; nn::BertPool pool; };

static void gradient_parity(cl::Device& dev, const ParityCase& c) {
  nn::BertConfig cfg = nn::read_bert_config((fx::find_data("bert_tiny")).string());
  cfg.seq = 16;
  const bool embed = c.task == nn::BertTask::Embed;
  const int groups = embed ? (c.hard ? 3 : 2) : 1;
  cfg.batch = 4 * groups;
  nn::BertTrainSpec bs;
  bs.task = c.task; bs.subset = c.subset; bs.last_layers = c.last; bs.lora_rank = c.lora; bs.pool = c.pool; bs.num_classes = 3; bs.hard_negatives = c.hard; bs.temperature = 0.1f;
  const nn::BertTrainModel m = nn::build_bert_train(cfg, bs);
  const std::vector<int> keep = {m.pooled};
  Executor cpu(compile(m.g, m.loss, keep, 16, true));
  AdrenoExecutor gpu(compile(m.g, m.loss, keep, AdrenoExecutor::program_alignment_floats(dev), true), dev);
  const nn::BertCheckpoint ck((fx::find_data("bert_tiny")).string());
  uint64_t k = 0;
  auto both = [&](int id, const Tensor& t) {
    const Tensor r = round_fp16(t);
    cpu.param(id) = r;
    gpu.set_param(id, r);
  };
  nn::load_base_params(ck, m, nullptr, both);
  for (int id : m.lora_params) both(id, Tensor::randn(m.g.node(id).shape, ++k * 31 + 7, 0.15f));  // a non-zero B too, or A would get no gradient
  if (m.head_w >= 0) { both(m.head_w, Tensor::randn(m.g.node(m.head_w).shape, 91, 0.3f)); both(m.head_b, Tensor::randn(m.g.node(m.head_b).shape, 92, 0.1f)); }
  // inputs: random word rows, ragged lengths (one empty sequence is not used: every pair needs a non-empty text)
  const int R = cfg.batch * cfg.seq;
  const Tensor word = Tensor::randn({R, cfg.hidden}, 5, 0.4f);
  std::vector<std::vector<int>> store(static_cast<size_t>(cfg.batch));
  std::vector<const std::vector<int>*> seqs;
  for (int b = 0; b < cfg.batch; ++b) {
    store[static_cast<size_t>(b)].assign(static_cast<size_t>(b % 4 == 0 ? cfg.seq : b % 4 == 1 ? 9 : b % 4 == 2 ? 3 : 1), 0);
    seqs.push_back(&store[static_cast<size_t>(b)]);
  }
  Tensor lens, pool;
  nn::fill_lens_pool(seqs, cfg.seq, c.pool, lens, pool);
  Tensor labels;
  if (m.labels >= 0) {
    labels = Tensor(m.g.node(m.labels).shape, 0.0f);
    for (size_t i = 0; i < labels.numel(); ++i) labels[i] = c.task == nn::BertTask::Token ? static_cast<float>(static_cast<int>(i * 7 % 5) - 1) : static_cast<float>(i % 3);
  }
  cpu.set_input(m.word, word); cpu.set_input(m.lens, lens); cpu.set_input(m.pool, pool);
  gpu.set_input(m.word, word); gpu.set_input(m.lens, lens); gpu.set_input(m.pool, pool);
  if (m.labels >= 0) { cpu.set_input(m.labels, labels); gpu.set_input(m.labels, labels); }
  cpu.run();
  gpu.run();
  const double lc = cpu.loss(), lg = gpu.loss();
  double worst = 0, global = 1e-12;
  std::string worst_name;
  size_t n = 0;
  const auto& pg = cpu.program().param_grads;
  for (size_t i = 0; i < pg.size(); ++i) {
    const float* a = cpu.value(pg[i].second);
    for (size_t j = 0; j < static_cast<size_t>(numel_of(cpu.program().graph.node(pg[i].second).shape)); ++j) global = std::max(global, std::fabs(static_cast<double>(a[j])));
  }
  for (size_t i = 0; i < pg.size(); ++i) {
    const Tensor g = gpu.read(gpu.program().param_grads[i].second);
    const float* a = cpu.value(pg[i].second);
    // The key bias has an exactly-zero gradient (softmax ignores a shift of every key), so its "relative" error is noise over noise:
    // every tensor's scale is floored at 1e-3 of the largest gradient of the whole model.
    double mx = 1e-3 * global, err = 0;
    for (size_t j = 0; j < g.numel(); ++j) mx = std::max(mx, std::fabs(static_cast<double>(a[j])));
    for (size_t j = 0; j < g.numel(); ++j) err = std::max(err, std::fabs(static_cast<double>(a[j]) - g[j]));
    if (err / mx > worst) { worst = err / mx; worst_name = cpu.program().graph.node(pg[i].first).name; }
    ++n;
  }
  const bool ok = std::fabs(lc - lg) <= 2e-4 * std::max(1.0, std::fabs(lc)) && worst < 5e-3 && n == m.trainable.size();
  check(ok, std::string(c.name) + ": loss " + std::to_string(lc) + " vs " + std::to_string(lg) + ", " + std::to_string(n) + " gradient tensors, worst relative difference " + sci(worst) + " (" + worst_name + ")");
}

// ---- training through the GPU factory --------------------------------------------------------------------------------------------------
static bool same_predictions(const std::vector<EncoderPrediction>& a, const std::vector<EncoderPrediction>& b, double tol, double* worst) {
  if (a.size() != b.size()) return false;
  double w = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].tags != b[i].tags || a[i].scores.size() != b[i].scores.size() || a[i].embedding.size() != b[i].embedding.size()) return false;
    for (size_t k = 0; k < a[i].scores.size(); ++k) w = std::max(w, std::fabs(a[i].scores[k].probability - b[i].scores[k].probability));
    for (size_t k = 0; k < a[i].embedding.size(); ++k) w = std::max(w, static_cast<double>(std::fabs(a[i].embedding[k] - b[i].embedding[k])));
  }
  *worst = w;
  return w <= tol;
}
static std::vector<std::string> texts_of(const std::vector<EncoderPrediction>& p) {
  std::vector<std::string> t;
  for (const auto& e : p) t.push_back(e.text);
  return t;
}
static double cosine(const std::vector<float>& x, const std::vector<float>& y) {
  double d = 0, nx = 0, ny = 0;
  for (size_t i = 0; i < x.size(); ++i) { d += static_cast<double>(x[i]) * y[i]; nx += static_cast<double>(x[i]) * x[i]; ny += static_cast<double>(y[i]) * y[i]; }
  return d / std::sqrt(nx * ny);
}

static void train_on_gpu(Session& session, const std::string& root, const std::string& wp, const std::string& ug) {
  std::cout << "[training through the OpenCL executor]\n";
  fx::write_file(root + "/cls.tsv", fx::make_cls_data(120, 11));
  fx::write_file(root + "/ner.tsv", fx::make_ner_data(300, 21));
  fx::write_file(root + "/pairs.tsv", fx::make_pair_data(400, 31));
  struct Run { const char* name; EncoderTask task; std::string model, data; int lora; nn::BertSubset subset; int steps; double lr; nn::BertPool pool; };
  const Run runs[] = {
      {"cls, last layer + LoRA r4, CLS pooling", EncoderTask::Cls, wp, root + "/cls.tsv", 4, nn::BertSubset::LastN, 60, 3e-3, nn::BertPool::Cls},
      {"cls, all tensors, mean pooling", EncoderTask::Cls, wp, root + "/cls.tsv", 0, nn::BertSubset::All, 60, 3e-3, nn::BertPool::Mean},
      {"ner, last layer + LoRA r4", EncoderTask::Ner, wp, root + "/ner.tsv", 4, nn::BertSubset::LastN, 150, 6e-3, nn::BertPool::Mean},
      {"embed, last layer + LoRA r4", EncoderTask::Embed, ug, root + "/pairs.tsv", 4, nn::BertSubset::LastN, 150, 2e-3, nn::BertPool::Mean},
      {"embed, last layer, CLS pooling", EncoderTask::Embed, ug, root + "/pairs.tsv", 0, nn::BertSubset::LastN, 150, 2e-3, nn::BertPool::Cls},
  };
  for (const Run& r : runs) {
    EncoderTrainSpec sp = fx::base_spec(r.model, r.data, root + "/gpu_out", r.task);
    sp.cpu = false;
    sp.subset = r.subset; sp.last_layers = 1; sp.lora_rank = r.lora; sp.steps = r.steps; sp.lr = r.lr; sp.pool = r.pool;
    fs::remove_all(sp.out_dir);
    Control ctl;
    const EncoderTrainResult g = train_encoder(session, sp, quiet_sink(), ctl);
    const std::string tag = std::string(r.name) + ": ";
    check(g.backend == "opencl" && g.steps_done == r.steps, tag + "ran on the OpenCL executor");
    char buf[200];
    std::snprintf(buf, sizeof buf, "loss %.3f -> %.3f, %s %.2f -> %.2f, %.1f ms/step, VmHWM %.0f MB", g.loss_before, g.loss_after, g.metric_name.c_str(), g.metric_before, g.metric_after, g.ms_per_step, g.peak_mb);
    check(g.loss_after < g.loss_before - 0.2 && std::isfinite(g.loss_after), tag + buf);

    // the same run on the CPU executor: the curves agree to fp16 / accumulation-order noise
    EncoderTrainSpec sc = sp;
    sc.cpu = true;
    sc.out_dir = root + "/cpu_out";
    fs::remove_all(sc.out_dir);
    Control ctl2;
    const EncoderTrainResult c = train_encoder_on(make_cpu_exec_factory(), sc, quiet_sink(), ctl2);
    double dmax = 0;
    for (size_t i = 0; i < std::min(g.step_losses.size(), c.step_losses.size()); ++i) dmax = std::max(dmax, std::fabs(g.step_losses[i] - c.step_losses[i]));
    check(g.step_losses.size() == c.step_losses.size() && std::fabs(g.step_losses[0] - c.step_losses[0]) < 2e-3 && dmax < 0.15,
          tag + "step losses vs the CPU executor: first step differs by " + sci(std::fabs(g.step_losses[0] - c.step_losses[0])) + ", worst over " + std::to_string(c.step_losses.size()) + " steps " + sci(dmax) + " (fp16 frozen weights on the GPU, chaotic drift)");
    check(std::fabs(g.loss_after - c.loss_after) < 0.12 + 0.2 * std::fabs(c.loss_after), tag + "final held-out loss GPU " + std::to_string(g.loss_after) + " vs CPU " + std::to_string(c.loss_after));

    // reload: the GPU result on the GPU and on the CPU, the CPU result on the GPU
    EncoderPredictSpec ps;
    ps.model_dir = r.model; ps.result_dir = sp.out_dir; ps.texts = texts_of(g.predictions);
    double w = 0;
    const auto gpu_again = predict_encoder(session, ps);
    check(g.predictions.size() == 6 && same_predictions(g.predictions, gpu_again, 1e-3, &w), tag + "reload on the GPU matches the training run's own predictions (max diff " + sci(w) + ": the forward-only build holds every weight in fp16, the training build only the frozen ones)");
    ps.cpu = true;
    const auto cpu_of_gpu = predict_encoder(session, ps);
    check(same_predictions(g.predictions, cpu_of_gpu, 5e-3, &w), tag + "the GPU-trained result run on the CPU executor agrees with it (max diff " + sci(w) + ")");
    ps.result_dir = sc.out_dir; ps.texts = texts_of(c.predictions); ps.cpu = false;
    const auto gpu_of_cpu = predict_encoder(session, ps);
    check(same_predictions(c.predictions, gpu_of_cpu, 5e-3, &w), tag + "the CPU-trained result run on the GPU agrees with the CPU's predictions (max diff " + sci(w) + ")");
  }
}

// ---- the GPU embedder with a trained delta ----------------------------------------------------------------------------------------------------
static void embedder_with_delta(Session& session, const std::string& root, const std::string& ug) {
  std::cout << "[GPU embedder with a trained delta (EmbedOptions::delta_dir)]\n";
  for (int variant = 0; variant < 2; ++variant) {  // 0: last layer + LoRA, mean pooling   1: all tensors, CLS pooling
    EncoderTrainSpec sp = fx::base_spec(ug, root + "/pairs.tsv", root + "/emb_delta", EncoderTask::Embed);
    sp.subset = variant == 0 ? nn::BertSubset::LastN : nn::BertSubset::All; sp.last_layers = 1; sp.lora_rank = variant == 0 ? 4 : 0;
    sp.pool = variant == 0 ? nn::BertPool::Mean : nn::BertPool::Cls; sp.steps = 120; sp.lr = 2e-3;
    fs::remove_all(sp.out_dir);
    Control ctl;
    const EncoderTrainResult r = train_encoder_on(make_cpu_exec_factory(), sp, quiet_sink(), ctl);
    const std::vector<std::string> texts = texts_of(r.predictions);
    EmbedOptions plain, tuned;
    tuned.delta_dir = sp.out_dir;
    Embedder base(session, ug, plain), fine(session, ug, tuned);
    const auto vb = base.embed(texts, ""), vf = fine.embed(texts, "");
    EncoderPredictSpec ps;
    ps.model_dir = ug; ps.result_dir = sp.out_dir; ps.texts = texts; ps.cpu = true;
    const auto ref = predict_encoder_on(make_cpu_exec_factory(), ps);  // the trainer's own forward pass, fp32
    double min_cos = 1, max_vs_base = -1;
    for (size_t i = 0; i < texts.size(); ++i) {
      min_cos = std::min(min_cos, cosine(vf[i], ref[i].embedding));
      max_vs_base = std::max(max_vs_base, cosine(vf[i], vb[i]));
    }
    const std::string tag = std::string(variant == 0 ? "LoRA + mean pooling: " : "full + CLS pooling: ");
    char buf[240];
    std::snprintf(buf, sizeof buf, "Embedder(delta_dir) agrees with the trainer's fp32 forward pass: min cosine %.6f over %zu texts (fp16 weights on the GPU)", min_cos, texts.size());
    check(min_cos > 0.999, tag + buf);
    std::snprintf(buf, sizeof buf, "...and differs from the untouched model: highest cosine to the base embedding %.4f", max_vs_base);
    check(max_vs_base < 0.99, tag + buf);
    check(base.tag() != fine.tag() && fine.tag().find("delta:") != std::string::npos, tag + "the embedder's tag changes with the delta, so a semantic memory built with another encoder is refused");
  }
  EmbedOptions bad;
  bad.delta_dir = root + "/does_not_exist";
  bool threw = false;
  try { Embedder e(session, ug, bad); } catch (const std::exception&) { threw = true; }
  check(threw, "a delta folder that does not exist is refused");
}

static void real_size(const ExecFactory& factory, const char* name, nn::BertSubset sub, int lora, bool embed, int batch, int seq) {
  const rs::RealSizeResult r = rs::real_size_run(factory, sub, lora, embed, batch, seq);
  bool ok = false;
  const std::string line = rs::describe(name, embed, batch, seq, r, &ok);
  check(ok, line);
}

int main(int argc, char** argv) {
  std::unique_ptr<Session> session;
  try {
    session = std::make_unique<Session>(open_session(1.0, 6.0));
  } catch (const std::exception& e) {
    std::cout << "No OpenCL device: " << e.what() << "\n";
    return 2;
  }
  std::cout << "device: " << session->dev->name() << "\n";
  if (argc >= 3 && std::string(argv[1]) == "realsize") {
    const std::string s = argv[2];
    const int batch = argc > 3 ? std::atoi(argv[3]) : 16, seq = argc > 4 ? std::atoi(argv[4]) : 128;
    const bool embed = argc > 5 && std::string(argv[5]) == "embed";
    try {
      real_size(make_gpu_exec_factory(*session), s.c_str(), s == "lora" ? nn::BertSubset::HeadOnly : nn::parse_subset(s), s == "lora" ? 8 : 0, embed, batch, seq);
    } catch (const std::exception& e) {
      std::cout << "  FAIL real-size run: " << e.what() << "\n";
      return 1;
    }
    return g_fail ? 1 : 0;
  }
  const std::string root = (fs::temp_directory_path() / "aic_test_encoder_train_gpu").string();
  fs::remove_all(root);
  fs::create_directories(root);
  try {
    const std::string wp = fx::make_wordpiece_model(root), ug = fx::make_unigram_model(root);
    std::cout << "[whole-graph gradients, CPU executor vs OpenCL]\n";
    const ParityCase cases[] = {
        {"cls, all tensors + LoRA r4 on the last layer, mean pooling", nn::BertTask::Cls, nn::BertSubset::All, 1, 4, false, nn::BertPool::Mean},
        {"cls, head only + LoRA r4 on every layer, CLS pooling", nn::BertTask::Cls, nn::BertSubset::HeadOnly, 1, 4, false, nn::BertPool::Cls},
        {"token classification, last layer, ignored labels", nn::BertTask::Token, nn::BertSubset::LastN, 1, 0, false, nn::BertPool::Mean},
        {"embedding, norm + bias only", nn::BertTask::Embed, nn::BertSubset::NormBias, 1, 0, false, nn::BertPool::Mean},
        {"embedding with hard negatives, all tensors", nn::BertTask::Embed, nn::BertSubset::All, 1, 0, true, nn::BertPool::Mean},
    };
    for (const ParityCase& c : cases) gradient_parity(*session->dev, c);
    train_on_gpu(*session, root, wp, ug);
    embedder_with_delta(*session, root, ug);
    std::cout << "[real-size architecture, OpenCL executor, random weights]\n";
    real_size(make_gpu_exec_factory(*session), "last 2 layers", nn::BertSubset::LastN, 0, false, 2, 128);
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    ++g_fail;
  }
  fs::remove_all(root);
  std::cout << (g_fail ? "FAILED: " + std::to_string(g_fail) + " checks\n" : "all encoder GPU checks passed\n");
  return g_fail ? 1 : 0;
}
