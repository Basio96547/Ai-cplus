// aic:gpu
// ViT and CLIP on the OpenCL device (PoCL on a PC, Adreno on the phone):
//  1. real-size random-weight forwards, each in its own process so VmHWM (peak resident memory) is per run: ViT-B/16 (86M
//     parameters), CLIP ViT-B/32 vision tower and text tower, on the CPU executor and on OpenCL; time and memory are
//     reported and the two outputs compared;
//  2. the tiny transformers fixtures (tests/data/vit_tiny, clip_tiny) through the engine classes on the device;
//  3. fp16 weight storage: the device keeps frozen matmul weights as fp16. Error of the device versus fp32 (transformers),
//     versus a CPU run on exactly the weights the device holds (the probe asks the executor which ones those are), and
//     of that CPU run versus fp32: the device adds nothing beyond the storage rounding;
//  4. attn_bidir limits (head size <= 128, <= 1024 tokens): a model beyond them is refused with a readable message.
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <functional>
#include <random>
#include <set>

#include "backends/adreno/adreno_executor.h"
#include "engine/graph_runner.h"
#include "engine/graph_runner_gpu.h"
#include "engine/image_cli.h"
#include "engine/image_embed.h"
#include "engine/memory.h"
#include "engine/vit_classify.h"
#include "io/image_decode.h"
#include "io/safetensors.h"
#include "nn/clip.h"
#include "nn/vit.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;
using engine::ClipEmbedder;
using engine::ClipOptions;
using engine::VitClassifier;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- one measurement per child process --------------------------------------------------------------------------
std::string isolated(const std::function<std::string()>& fn) {
  int fd[2];
  if (pipe(fd) != 0) throw std::runtime_error("pipe failed");
  std::fflush(nullptr);
  const pid_t pid = fork();
  if (pid < 0) throw std::runtime_error("fork failed");
  if (pid == 0) {
    close(fd[0]);
    std::string out;
    int code = 0;
    try { out = fn(); } catch (const std::exception& e) { out = std::string("ERROR ") + e.what(); code = 1; }
    for (size_t at = 0; at < out.size();) {
      const ssize_t w = write(fd[1], out.data() + at, out.size() - at);
      if (w <= 0) break;
      at += static_cast<size_t>(w);
    }
    _exit(code);
  }
  close(fd[1]);
  std::string out;
  char buf[512];
  for (ssize_t r; (r = read(fd[0], buf, sizeof buf)) > 0;) out.append(buf, static_cast<size_t>(r));
  close(fd[0]);
  int status = 0;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || (WEXITSTATUS(status) != 0 && out.rfind("ERROR", 0) != 0)) return "ERROR the child process died (status " + std::to_string(status) + ")";
  return out;
}

struct Net {
  Graph g;
  int out = -1;
  std::map<std::string, int> params;
  std::vector<std::pair<int, Tensor>> inputs;
};

Tensor random_tensor(const std::vector<int64_t>& shape, std::mt19937_64& rng, float scale) {
  Tensor t(shape);
  std::uniform_real_distribution<float> u(-scale, scale);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = u(rng);
  return t;
}

// Deterministic random weights: LayerNorm scales 1, biases 0, the rest uniform +-0.05 (keeps activations in a sane range).
Tensor random_param(const std::string& name, const std::vector<int64_t>& shape, std::mt19937_64& rng) {
  const bool bias = name.size() > 5 && name.compare(name.size() - 5, 5, ".bias") == 0;
  const bool norm = name.find("norm") != std::string::npos || name.find("layrnorm") != std::string::npos;
  if (bias) return Tensor(shape, 0.0f);
  if (norm) return Tensor(shape, 1.0f);
  return random_tensor(shape, rng, 0.05f);
}

Net make_net(const std::string& which) {
  Net n;
  std::mt19937_64 rng(1234);
  if (which == "vit_b16") {
    nn::VitConfig c;  // google/vit-base-patch16-224: 86M parameters with a 1000-way head
    c.num_labels = 1000;
    for (int i = 0; i < c.num_labels; ++i) c.id2label.push_back("LABEL_" + std::to_string(i));
    c.batch = 1;
    nn::VitModel m = nn::build_vit(c);
    n.g = std::move(m.g);
    n.out = m.logits;
    n.params = m.params;
    n.inputs.push_back({m.pixels, random_tensor({1, 3, 224, 224}, rng, 1.0f)});
    n.inputs.push_back({m.lens, Tensor({1}, static_cast<float>(c.tokens()))});
  } else if (which == "clip_vision_b32") {
    nn::ClipConfig c;  // openai/clip-vit-base-patch32 defaults
    c.vision.patch = 32;
    nn::ClipVisionModel m = nn::build_clip_vision(c, 1);
    n.g = std::move(m.g);
    n.out = m.embeds;
    n.params = m.params;
    n.inputs.push_back({m.pixels, random_tensor({1, 3, 224, 224}, rng, 1.0f)});
    n.inputs.push_back({m.lens, Tensor({1}, static_cast<float>(c.vision.tokens()))});
  } else if (which == "clip_text_b32") {
    nn::ClipConfig c;
    nn::ClipTextModel m = nn::build_clip_text(c, 1, 77);
    n.g = std::move(m.g);
    n.out = m.embeds;
    n.params = m.params;
    n.inputs.push_back({m.emb, random_tensor({77, 512}, rng, 0.1f)});
    Tensor pick({1, 77}, 0.0f);
    pick[12] = 1.0f;
    n.inputs.push_back({m.pick, pick});
  } else {
    throw std::runtime_error("unknown net " + which);
  }
  return n;
}

// Child: build, load random weights, run once (first run: kernel compilation on the device) and three more times.
std::string measure(const std::string& which, bool gpu, const std::string& out_file) {
  const double t0 = now_s();
  Net n = make_net(which);
  std::unique_ptr<engine::Session> session;
  engine::RunnerFactory factory;
  if (gpu) {
    try { session = std::make_unique<engine::Session>(engine::open_session(1.0, 6.0)); } catch (const std::exception& e) { return std::string("SKIP ") + e.what(); }
    factory = engine::gpu_runner_factory(*session);
  } else {
    factory = engine::cpu_runner_factory();
  }
  std::mt19937_64 rng(99);
  size_t total = 0;
  auto runner = factory(n.g, {n.out});
  for (const auto& [name, id] : n.params) {
    Tensor t = random_param(name, n.g.node(id).shape, rng);
    total += t.numel();
    runner->set_param(id, t);
  }
  for (const auto& [id, t] : n.inputs) runner->set_input(id, t);
  const double load_s = now_s() - t0;
  const double t1 = now_s();
  runner->run();
  Tensor first = runner->read(n.out);
  const double first_s = now_s() - t1;
  double best = first_s;  // the CPU reference executor takes minutes per forward at this size: one run is enough
  for (int rep = 0; rep < (gpu ? 3 : 0); ++rep) {
    const double t2 = now_s();
    runner->run();
    first = runner->read(n.out);
    best = std::min(best, now_s() - t2);
  }
  {
    std::ofstream f(out_file, std::ios::binary);
    f.write(reinterpret_cast<const char*>(first.data()), static_cast<std::streamsize>(first.numel() * sizeof(float)));
  }
  char b[200];
  std::snprintf(b, sizeof b, "OK load=%.3f first=%.3f steady=%.3f hwm=%.1f params=%zu", load_s, first_s, best, peak_rss_mb(), total);
  return b;
}

struct Measured {
  bool ok = false, skipped = false;
  double load_s = 0, first_s = 0, steady_s = 0, hwm_mb = 0;
  size_t params = 0;
  std::string error;
};

Measured parse_measure(const std::string& s) {
  Measured m;
  if (s.rfind("SKIP", 0) == 0) { m.skipped = true; m.error = s; return m; }
  unsigned long long params = 0;
  if (std::sscanf(s.c_str(), "OK load=%lf first=%lf steady=%lf hwm=%lf params=%llu", &m.load_s, &m.first_s, &m.steady_s, &m.hwm_mb, &params) == 5) { m.ok = true; m.params = params; }
  else m.error = s;
  return m;
}

// ---- fp16 storage: three runs of the same graph -------------------------------------------------------------------
struct ThreeWay {
  double gpu_vs_gold = 0, gpu_vs_cpu16 = 0, cpu16_vs_gold = 0, cpu32_vs_gold = 0, scale = 0;
  size_t half = 0, matmul_weights = 0;
};

Tensor run_cpu(const Graph& g, int out, const std::vector<std::pair<int, Tensor>>& inputs, const std::map<std::string, int>& params, const io::SafetensorsFile& st, const std::string& prefix,
               const std::set<int>& round_to_half) {
  Executor ex(compile(g, out, {out}, 16, false));
  for (const auto& [name, id] : params) {
    Tensor t = st.load(st.has(prefix + name) ? prefix + name : name);
    if (round_to_half.count(id))
      for (size_t i = 0; i < t.numel(); ++i) t[i] = half_to_float(float_to_half(t[i]));
    ex.param(id) = t;
  }
  for (const auto& [id, t] : inputs) ex.set_input(id, t);
  ex.run();
  Tensor r(g.node(out).shape);
  std::memcpy(r.data(), ex.value(out), r.numel() * sizeof(float));
  return r;
}

ThreeWay three_way(cl::Device& dev, const Graph& g, int out, const std::vector<std::pair<int, Tensor>>& inputs, const std::map<std::string, int>& params, const io::SafetensorsFile& st,
                   const std::string& prefix, const Tensor& gold) {
  ThreeWay r;
  AdrenoExecutor gpu(compile(g, out, {out}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
  std::set<int> half;
  for (const auto& [name, id] : params) {
    gpu.set_param(id, st.load(st.has(prefix + name) ? prefix + name : name));
    try { gpu.get_param(id); } catch (const std::invalid_argument&) { half.insert(id); }  // "not a readable param": the device holds only the fp16 copy
  }
  for (const auto& [id, t] : inputs) gpu.set_input(id, t);
  gpu.run();
  const Tensor got = gpu.read(out);
  const Tensor c32 = run_cpu(g, out, inputs, params, st, prefix, {}), c16 = run_cpu(g, out, inputs, params, st, prefix, half);
  r.gpu_vs_gold = max_abs_diff(got, gold);
  r.gpu_vs_cpu16 = max_abs_diff(got, c16);
  r.cpu16_vs_gold = max_abs_diff(c16, gold);
  r.cpu32_vs_gold = max_abs_diff(c32, gold);
  r.scale = max_abs(gold);
  r.half = half.size();
  std::set<int> mm;
  for (int i = 0; i < static_cast<int>(g.size()); ++i)
    if (g.node(i).op == Op::MatMul && g.node(g.node(i).in[1]).op == Op::Param) mm.insert(g.node(i).in[1]);
  r.matmul_weights = mm.size();
  return r;
}

void write_text(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

fs::path clip_model_dir(const fs::path& data, const std::string& name, const std::string& tmp_name) {
  const fs::path dst = fs::path(temp_dir(tmp_name));
  fs::copy(data / "clip_tiny" / name, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  for (const char* f : {"vocab.json", "merges.txt", "tokenizer.json"}) fs::copy_file(data / "clip_tokenizer" / f, dst / f, fs::copy_options::overwrite_existing);
  return dst;
}

std::vector<int> ints(const io::Json& a) {
  std::vector<int> v;
  for (const io::Json& x : a.a) v.push_back(static_cast<int>(x.n));
  return v;
}

double worst_rows(const std::vector<std::vector<float>>& got, const Tensor& want) {
  const size_t W = want.numel() / got.size();
  double e = 0;
  for (size_t i = 0; i < got.size(); ++i) e = std::max(e, max_abs_diff(got[i].data(), want.data() + i * W, W));
  return e;
}

// Tensor of [n, ...] made by cycling the rows of `t` ([k, ...]).
Tensor cycle_rows(const Tensor& t, int n) {
  std::vector<int64_t> shape = t.shape();
  const size_t k = static_cast<size_t>(shape[0]), row = t.numel() / k;
  shape[0] = n;
  Tensor r(shape);
  for (int i = 0; i < n; ++i) std::memcpy(r.data() + static_cast<size_t>(i) * row, t.data() + (static_cast<size_t>(i) % k) * row, row * sizeof(float));
  return r;
}

// tolerance of device results against fp32 transformers: fp16 weights (11 bits) through two layers of the tiny models
constexpr double kFp16Tol = 4e-3;

}  // namespace

int main() {
  const fs::path data = data_dir();
  char msg[400];

  // ---- 1. real-size, one process per run ------------------------------------------------------------------------
  std::cout << "[real size, random weights, one process per run: time and peak memory (VmHWM)]\n";
  const std::string tmp = temp_dir("clip_gpu");
  bool have_gpu = true;
  // The CPU reference executor needs ~2.5 minutes for the three nets (naive, one thread); AIC_TEST_FAST=1 skips it
  // (the OpenCL outputs are then only checked for finiteness).
  const bool with_cpu = !std::getenv("AIC_TEST_FAST");
  struct Spec { const char* name; const char* label; };
  for (const Spec& s : {Spec{"vit_b16", "ViT-B/16 (google/vit-base-patch16-224 shapes, 1 image 224x224, 1000 labels)"},
                        Spec{"clip_vision_b32", "CLIP ViT-B/32 vision tower (1 image 224x224 -> 512)"}, Spec{"clip_text_b32", "CLIP ViT-B/32 text tower (1 text of 77 tokens -> 512, token table not counted)"}}) {
    const std::string f_cpu = tmp + "/" + s.name + "_cpu.f32", f_gpu = tmp + "/" + s.name + "_gpu.f32";
    Measured c;
    if (with_cpu) {
      c = parse_measure(isolated([&] { return measure(s.name, false, f_cpu); }));
      check(c.ok, std::string(s.name) + " on the CPU executor runs" + (c.ok ? "" : ": " + c.error));
    }
    if (c.ok) {
      std::snprintf(msg, sizeof msg, "%s on the CPU executor: %.1fM parameters, build+load %.2fs, one forward %.2fs, peak memory %.0f MB", s.label, static_cast<double>(c.params) / 1e6, c.load_s, c.first_s, c.hwm_mb);
      std::cout << "  info " << msg << "\n";
    }
    const Measured g = parse_measure(isolated([&] { return measure(s.name, true, f_gpu); }));
    if (g.skipped) { have_gpu = false; std::cout << "SKIP real-size OpenCL runs: " << g.error << "\n"; continue; }
    check(g.ok, std::string(s.name) + " on OpenCL runs" + (g.ok ? "" : ": " + g.error));
    if (!g.ok) continue;
    std::snprintf(msg, sizeof msg, "%s on OpenCL: build+load %.2fs, first run %.2fs (kernel compilation), best of 3 more %.2fs, peak memory %.0f MB", s.label, g.load_s, g.first_s, g.steady_s, g.hwm_mb);
    std::cout << "  info " << msg << "\n";
    if (!c.ok) {
      const std::vector<float> b = read_floats(f_gpu);
      bool finite = !b.empty();
      double mx = 0;
      for (float x : b) { finite = finite && std::isfinite(x); mx = std::max(mx, std::abs(static_cast<double>(x))); }
      check(finite && mx > 1e-3, std::string(s.name) + ": the OpenCL output is finite and not all zero (no CPU reference: AIC_TEST_FAST)");
      continue;
    }
    const std::vector<float> a = read_floats(f_cpu), b = read_floats(f_gpu);
    const double e = a.size() == b.size() ? max_abs_diff(a.data(), b.data(), a.size()) : 1e30, sc = [&] { double m = 0; for (float x : a) m = std::max(m, std::abs(static_cast<double>(x))); return m; }();
    bool finite = true;
    for (float x : a) finite = finite && std::isfinite(x);
    for (float x : b) finite = finite && std::isfinite(x);
    const double cs = cosine(a, b);
    std::snprintf(msg, sizeof msg, "%s: OpenCL (fp16 weights) vs CPU (fp32): max error %.3g of values up to %.3g, cosine %.6f", s.name, e, sc, cs);
    check(finite && a.size() == b.size() && sc > 1e-3 && cs > 0.999 && e < 0.05 * sc + 1e-3, msg);
    check(c.params == g.params, std::string(s.name) + ": both runs counted the same parameters");
    if (std::string(s.name) == "vit_b16") check(c.params > 85000000 && c.params < 88000000, "ViT-B/16 has 86M parameters (" + std::to_string(c.params) + ")");
  }

  if (!have_gpu) {
    std::cout << "\nSKIP the OpenCL tests: no device\n";
    std::cout << (g_fail ? "\nSOME CLIP/VIT GPU TESTS FAILED\n" : "\nALL CLIP/VIT GPU TESTS PASSED (no device: only the CPU parts ran)\n");
    return g_fail ? 1 : 0;
  }

  engine::Session session = engine::open_session(1.0, 6.0);
  std::cout << "device: " << session.dev->name() << "\n";
  const engine::RunnerFactory gpu = engine::gpu_runner_factory(session);

  // ---- 2. tiny transformers fixtures through the engine classes on the device -----------------------------------
  double worst_vit = 0, worst_clip_img = 0, worst_clip_txt = 0;
  for (const std::string name : {"vit_model", "vit_cls", "vit_p4", "deit_teacher"}) {
    std::cout << "[" << name << " on the device]\n";
    const fs::path dir = data / "vit_tiny" / name;
    const io::Json meta = io::parse_json(io::read_file((dir / "case.json").string()));
    const Golden gold = load_golden(dir, *meta.get("tensors"));
    const int B = static_cast<int>(meta.num("batch", 0));
    engine::VitOptions vo;
    vo.batch = 8;  // the device's fast fp16 matmul path needs rows = batch x tokens to be a multiple of 8 (3 images: five padded rows)
    VitClassifier clf(gpu, dir.string(), vo);
    const Tensor px = gold.tensor("pixel_values");
    std::vector<Tensor> pixels;
    for (int b = 0; b < B; ++b) {
      Tensor one({3, clf.config().image, clf.config().image});
      std::memcpy(one.data(), px.data() + static_cast<size_t>(b) * one.numel(), one.numel() * sizeof(float));
      pixels.push_back(one);
    }
    const bool head = clf.has_classifier();
    const auto got = head ? clf.logits_pixels(pixels) : clf.features_pixels(pixels);
    const Tensor want = gold.tensor(head ? "logits" : "pooler_output");
    const double e = worst_rows(got, want);
    worst_vit = std::max(worst_vit, e);
    std::snprintf(msg, sizeof msg, "%s of %d images (batch 8, five padded rows): max error vs transformers %.3g (values up to %.2f)", head ? "logits" : "pooler_output", B, e, max_abs(want));
    check(got.size() == pixels.size() && e < kFp16Tol, msg);
    for (const io::Json& ej : meta.get("e2e")->a) {
      const std::string path = ej.get("image")->s, key = fs::path(path).filename().string();
      const io::Image img = io::decode_image_file((data / path.substr(path.find("tests/data/") == 0 ? 11 : 0)).string());
      const Tensor w = gold.tensor(head ? "e2e_logits_" + key : "e2e_pooler_" + key);
      const auto g1 = head ? clf.logits({img})[0] : clf.features({img})[0];
      const double d = max_abs_diff(g1.data(), w.data(), w.numel());
      worst_vit = std::max(worst_vit, d);
      std::snprintf(msg, sizeof msg, "photo %s -> image processor -> device: max error %.3g", key.c_str(), d);
      check(g1.size() == w.numel() && d < kFp16Tol, msg);
    }
  }

  for (const std::string name : {"clip_quick", "clip_gelu"}) {
    std::cout << "[" << name << " on the device]\n";
    const fs::path src = data / "clip_tiny" / name;
    const io::Json meta = io::parse_json(io::read_file((src / "case.json").string()));
    const Golden gold = load_golden(src, *meta.get("tensors"));
    const fs::path dir = clip_model_dir(data, name, "clipgpu_" + name);
    ClipOptions o;
    o.normalize = false;
    o.short_seq = 8;
    o.text_rows = 24;
    o.image_batch = 8;  // 3 images in a batch of 8: the fp16 matmul path of the device, five padded rows
    ClipEmbedder raw(gpu, dir.string(), o);
    const Tensor px = gold.tensor("pixel_values");
    std::vector<Tensor> list;
    for (int b = 0; b < 3; ++b) {
      Tensor one({3, 32, 32});
      std::memcpy(one.data(), px.data() + static_cast<size_t>(b) * one.numel(), one.numel() * sizeof(float));
      list.push_back(one);
    }
    {
      const Tensor want = gold.tensor("image_features");
      const double e = worst_rows(raw.embed_pixels(list), want);
      worst_clip_img = std::max(worst_clip_img, e);
      std::snprintf(msg, sizeof msg, "get_image_features [3 x 24] on the device (batch 8, five padded rows): max error %.3g (values up to %.2f)", e, max_abs(want));
      check(e < kFp16Tol, msg);
    }
    std::vector<std::vector<int>> ids, raw_ids;
    for (const io::Json& t : meta.get("text_ids")->a) ids.push_back(ints(t));
    for (const io::Json& t : meta.get("raw_ids")->a) raw_ids.push_back(ints(t));
    {
      const Tensor want = gold.tensor("text_features");
      const double e = worst_rows(raw.embed_token_ids(ids), want);
      worst_clip_txt = std::max(worst_clip_txt, e);
      std::snprintf(msg, sizeof msg, "get_text_features for %zu texts (two buckets) on the device: max error %.3g (values up to %.2f)", ids.size(), e, max_abs(want));
      check(e < kFp16Tol, msg);
      const Tensor want_raw = gold.tensor("raw_features");
      const double e2 = worst_rows(raw.embed_token_ids(raw_ids), want_raw);
      worst_clip_txt = std::max(worst_clip_txt, e2);
      std::snprintf(msg, sizeof msg, "ids that separate the end-of-text rules: max error %.3g", e2);
      check(e2 < kFp16Tol, msg);
      std::vector<std::string> texts;
      for (const io::Json& t : meta.get("texts")->a) texts.push_back(t.s);
      check(worst_rows(raw.embed(texts, ""), want) < kFp16Tol, "embed(texts) on the device: tokenizer + text tower");
    }
    // photos through the whole path, device against the CPU executor (the same code, only the runner differs)
    ClipEmbedder dev_norm(gpu, dir.string()), cpu_norm(engine::cpu_runner_factory(), dir.string());
    std::vector<io::Image> photos;
    for (const char* p : {"image_processor/photo_400x300.png", "image_processor/tall_240x640.png", "image_processor/wide_1200x90.png"}) photos.push_back(io::decode_image_file((data / p).string()));
    const auto a = dev_norm.embed_images(photos), b = cpu_norm.embed_images(photos);
    double worst_cos = 1.0;
    for (size_t i = 0; i < a.size(); ++i) worst_cos = std::min(worst_cos, cosine(a[i], b[i]));
    std::snprintf(msg, sizeof msg, "3 photos (400x300, 240x640, 1200x90 -> processor -> tower): device vs CPU cosine >= %.6f", worst_cos);
    check(a.size() == 3 && worst_cos > 0.9999, msg);
    const auto ta = dev_norm.embed({"a photo of a cat", "two dogs"}, ""), tb = cpu_norm.embed({"a photo of a cat", "two dogs"}, "");
    check(ta.size() == 2 && cosine(ta[0], tb[0]) > 0.9999 && cosine(ta[1], tb[1]) > 0.9999, "text vectors: device vs CPU cosine > 0.9999");
  }
  std::printf("\nsummary: device vs transformers max errors: ViT %.3g, CLIP image %.3g, CLIP text %.3g (tolerance %.0e)\n", worst_vit, worst_clip_img, worst_clip_txt, kFp16Tol);

  // ---- 3. fp16 weight storage ------------------------------------------------------------------------------------
  std::cout << "[fp16 weight storage on the device]\n";
  for (const std::string name : {"clip_quick", "clip_gelu"}) {
    const fs::path src = data / "clip_tiny" / name;
    const io::Json meta = io::parse_json(io::read_file((src / "case.json").string()));
    const Golden gold = load_golden(src, *meta.get("tensors"));
    nn::ClipConfig cfg = nn::read_clip_config(src.string());
    constexpr int kBatch = 8;  // rows = 8 x tokens is a multiple of 8: the shape the device's fast fp16 matmul path needs
    nn::ClipVisionModel m = nn::build_clip_vision(cfg, kBatch);
    const io::SafetensorsFile st((src / "model.safetensors").string());
    const ThreeWay r = three_way(*session.dev, m.g, m.embeds, {{m.pixels, cycle_rows(gold.tensor("pixel_values"), kBatch)}, {m.lens, Tensor({kBatch}, static_cast<float>(cfg.vision.tokens()))}}, m.params, st, "",
                                 cycle_rows(gold.tensor("image_features"), kBatch));
    std::snprintf(msg, sizeof msg, "%s vision tower: %zu of %zu matmul weights are fp16 on the device; max error vs transformers: device %.3g, CPU fp32 %.3g, CPU with the same fp16 weights %.3g; device vs that CPU run %.3g (values up to %.2f)", name.c_str(),
                  r.half, r.matmul_weights, r.gpu_vs_gold, r.cpu32_vs_gold, r.cpu16_vs_gold, r.gpu_vs_cpu16, r.scale);
    check(r.half > 0 && r.cpu32_vs_gold < 5e-4 && r.cpu16_vs_gold > r.cpu32_vs_gold && r.gpu_vs_gold < kFp16Tol && r.gpu_vs_cpu16 < 5e-5 && r.gpu_vs_cpu16 < r.gpu_vs_gold, msg);
  }
  for (const std::string name : {"vit_cls", "vit_p4"}) {
    const fs::path dir = data / "vit_tiny" / name;
    const io::Json meta = io::parse_json(io::read_file((dir / "case.json").string()));
    const Golden gold = load_golden(dir, *meta.get("tensors"));
    nn::VitConfig cfg = nn::read_vit_config(dir.string());
    cfg.batch = 8;  // rows = 8 x tokens is a multiple of 8: the shape the device's fast fp16 matmul path needs
    const io::SafetensorsFile st((dir / "model.safetensors").string());
    std::string prefix;
    for (const char* p : {"", "vit.", "deit."}) if (st.has(std::string(p) + "embeddings.cls_token")) { prefix = p; break; }
    cfg.pooler = cfg.pooler && st.has(prefix + "pooler.dense.weight");
    nn::VitModel m = nn::build_vit(cfg);
    const ThreeWay r = three_way(*session.dev, m.g, m.logits, {{m.pixels, cycle_rows(gold.tensor("pixel_values"), cfg.batch)}, {m.lens, Tensor({cfg.batch}, static_cast<float>(cfg.tokens()))}}, m.params, st, prefix,
                                 cycle_rows(gold.tensor("logits"), cfg.batch));
    std::snprintf(msg, sizeof msg, "%s classifier: %zu of %zu matmul weights are fp16 on the device; logits max error vs transformers: device %.3g, CPU fp32 %.3g, CPU with the same fp16 weights %.3g; device vs that CPU run %.3g (values up to %.2f)", name.c_str(),
                  r.half, r.matmul_weights, r.gpu_vs_gold, r.cpu32_vs_gold, r.cpu16_vs_gold, r.gpu_vs_cpu16, r.scale);
    check(r.half > 0 && r.cpu32_vs_gold < 5e-4 && r.gpu_vs_gold < kFp16Tol && r.gpu_vs_cpu16 < 5e-5, msg);
  }

  // ---- 4. attn_bidir limits ---------------------------------------------------------------------------------------
  std::cout << "[device limits of attn_bidir]\n";
  {
    auto refused = [&](nn::VitConfig c, const char* what) {
      std::string text;
      try {
        nn::VitModel m = nn::build_vit(c);
        gpu(m.g, {m.cls});
      } catch (const std::exception& e) { text = e.what(); }
      check(text.find("attn_bidir") != std::string::npos && text.find("<=") != std::string::npos, std::string(what) + " is refused with a readable message: \"" + text.substr(0, 90) + "\"");
    };
    nn::VitConfig many;  // 1025 tokens: patch 32 on a 1024 px image
    many.hidden = 16; many.layers = 1; many.heads = 2; many.inter = 16; many.image = 1024; many.patch = 32; many.batch = 1;
    refused(many, "1025 tokens");
    nn::VitConfig wide;  // head size 129
    wide.hidden = 258; wide.layers = 1; wide.heads = 2; wide.inter = 16; wide.image = 32; wide.patch = 16; wide.batch = 1;
    refused(wide, "head size 129");
    nn::VitConfig edge;  // head size exactly 128 (a square grid plus [CLS] cannot make exactly 1024 tokens, so the token limit has no edge case here)
    edge.hidden = 256; edge.layers = 1; edge.heads = 2; edge.inter = 16; edge.image = 32; edge.patch = 16; edge.batch = 1;
    bool ok = true;
    try { nn::VitModel m = nn::build_vit(edge); gpu(m.g, {m.cls}); } catch (const std::exception&) { ok = false; }
    check(ok, "head size 128 (the limit itself) is accepted");
  }

  // ---- 5. the command line functions end to end, on the device and on the CPU executor ----------------------------
  std::cout << "[CLI: clip-embed-image, clip-embed-text, clip-search, vit-predict]\n";
  {
    const fs::path model = clip_model_dir(data, "clip_quick", "clipgpu_cli_model"), photos = temp_dir("clipgpu_cli_photos");
    for (const char* f : {"image_processor/photo_400x300.png", "image_processor/tall_240x640.png", "jpeg/photo_128x96_420.jpg"}) fs::copy_file(data / f, photos / fs::path(f).filename());
    write_text(photos / "broken.png", "this is not a photo");
    const std::string tmpd = temp_dir("clipgpu_cli_out");
    using Args = std::map<std::string, std::string>;
    auto vectors = [](const std::string& file) {
      const io::Json j = io::parse_json(io::read_file(file));
      std::vector<std::vector<float>> v;
      for (const io::Json& row : j.get("vectors")->a) {
        v.emplace_back();
        for (const io::Json& x : row.a) v.back().push_back(static_cast<float>(x.n));
      }
      return v;
    };
    ClipEmbedder ref(engine::cpu_runner_factory(), model.string());
    const auto want_text = ref.embed({"a photo of a cat"}, "");
    std::vector<io::Image> imgs;
    for (const char* f : {"jpeg/photo_128x96_420.jpg", "image_processor/photo_400x300.png", "image_processor/tall_240x640.png"}) imgs.push_back(io::decode_image_file((data / f).string()));
    const auto want_img = ref.embed_images(imgs);  // the CLI lists the folder sorted by name: broken.png (skipped), photo_128x96_420.jpg, photo_400x300.png, tall_240x640.png
    for (const std::string dev : {"cpu", "gpu"}) {
      const double tol = dev == "cpu" ? 1e-5 : 4e-3;
      const std::string out_t = tmpd + "/text_" + dev + ".json", out_i = tmpd + "/image_" + dev + ".json";
      int c1 = engine::run_image_command("clip-embed-text", {{"model", model.string()}, {"text", "a photo of a cat"}, {"device", dev}, {"out", out_t}});
      const auto vt = vectors(out_t);
      check(c1 == 0 && vt.size() == 1 && max_abs_diff(vt[0].data(), want_text[0].data(), want_text[0].size()) < tol, "clip-embed-text --device " + dev + ": exit 0, vector equals the library's");
      int c2 = engine::run_image_command("clip-embed-image", {{"model", model.string()}, {"image", photos.string()}, {"device", dev}, {"out", out_i}});
      const auto vi = vectors(out_i);
      double e = 1e30;
      if (vi.size() == 3) { e = 0; for (size_t i = 0; i < 3; ++i) e = std::max(e, max_abs_diff(vi[i].data(), want_img[i].data(), want_img[i].size())); }
      std::snprintf(msg, sizeof msg, "clip-embed-image --device %s on a folder with a corrupt file: exit 0, 3 photos embedded and the corrupt one skipped, max error %.3g", dev.c_str(), e);
      check(c2 == 0 && vi.size() == 3 && e < tol, msg);

      const std::string idx = tmpd + "/photos_" + dev + ".idx";
      Args search = {{"model", model.string()}, {"device", dev}, {"index", idx}, {"add", photos.string()}, {"query", "a photo of a cat"}, {"k", "2"}};
      check(engine::run_image_command("clip-search", search) == 0, "clip-search --device " + dev + ": index the folder and answer a text query: exit 0");
      const engine::MemoryIndex saved = engine::MemoryIndex::load(idx);
      check(saved.size() == 3 && saved.dim() == 24 && saved.contains((photos / "photo_400x300.png").string()), "the index file holds the 3 readable photos under their paths");
      search.erase("add");
      search["query-image"] = (photos / "tall_240x640.png").string();
      search["classify"] = photos.string();
      search["labels"] = "cat, dog, car";
      check(engine::run_image_command("clip-search", search) == 0, "clip-search again from the saved index: a query photo and zero-shot labels: exit 0");
      check(engine::MemoryIndex::load(idx).size() == 3, "the saved index is unchanged by queries");
    }
    // errors are exceptions with a message (the program prints "error: ..." and exits 1)
    const std::string m = model.string();
    check(throws([&] { engine::run_image_command("clip-embed-text", {{"text", "x"}}); }), "no --model: error");
    check(throws([&] { engine::run_image_command("clip-embed-text", {{"model", m}}); }), "no text: error");
    check(throws([&] { engine::run_image_command("clip-embed-text", {{"model", m}, {"text", "x"}, {"device", "tpu"}}); }), "--device tpu: error");
    check(throws([&] { engine::run_image_command("clip-search", {{"model", m}, {"query", "x"}, {"k", "five"}}); }), "--k five: error");
    check(throws([&] { engine::run_image_command("clip-search", {{"model", m}}); }), "clip-search without anything to do: error");
    check(throws([&] { engine::run_image_command("clip-embed-image", {{"model", m}, {"image", tmpd + "/missing.png"}, {"device", "cpu"}}); }), "a missing photo: error");
    check(throws([&] { engine::run_image_command("clip-embed-image", {{"model", m}, {"image", (photos / "broken.png").string()}, {"device", "cpu"}}); }), "only a corrupt photo: error");
    check(throws([&] { engine::run_image_command("clip-embed-image", {{"model", tmpd}, {"image", photos.string()}, {"device", "cpu"}}); }), "a folder that is not a model: error");
    {
      const fs::path other = clip_model_dir(data, "clip_gelu", "clipgpu_cli_other");
      check(throws([&] { engine::run_image_command("clip-search", {{"model", other.string()}, {"device", "cpu"}, {"index", tmpd + "/photos_cpu.idx"}, {"query", "x"}}); }), "an index made by another model is refused");
    }
    // vit-predict
    const fs::path vit = data / "vit_tiny" / "vit_cls";
    for (const std::string dev : {"cpu", "gpu"}) {
      const std::string out = tmpd + "/vit_" + dev + ".json";
      const int code = engine::run_image_command("vit-predict", {{"model", vit.string()}, {"image", photos.string()}, {"device", dev}, {"topk", "3"}, {"out", out}});
      const io::Json j = io::parse_json(io::read_file(out));
      VitClassifier clf(engine::cpu_runner_factory(), vit.string());
      bool same = code == 0 && j.get("results")->a.size() == 3;
      for (size_t i = 0; same && i < 3; ++i) {
        const io::Json& r = j.get("results")->a[i];
        const auto top = clf.predict({imgs[i]}, 3)[0];
        same = same && r.get("top")->a.size() == 3 && static_cast<int>(r.get("top")->a[0].get("id")->n) == top[0].id && r.get("top")->a[0].get("label")->s == top[0].label;
      }
      check(same, "vit-predict --device " + dev + ": exit 0, the best label of every photo equals the library's, top 3 in the JSON");
    }
    check(engine::run_image_command("vit-predict", {{"model", (data / "vit_tiny" / "vit_model").string()}, {"image", (photos / "photo_400x300.png").string()}, {"device", "cpu"}}) == 0, "vit-predict on a checkpoint without a classifier head prints image features: exit 0");
  }

  std::cout << (g_fail ? "\nSOME CLIP/VIT GPU TESTS FAILED\n" : "\nALL CLIP/VIT GPU TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
