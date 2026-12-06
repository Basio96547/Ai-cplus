// aic:gpu
// ViT / CLIP review fixes that need the OpenCL device (PoCL on a PC, Adreno on the phone):
//  1. the default (automatic) batch keeps the frozen weights in fp16 on the device: its rows are a multiple of 8, where the old default
//     batch of 4 (68 rows for the tiny model, 788 for ViT-B/16) made every weight fall back to fp32;
//  2. default-option embedders on the device agree with the CPU executor, banners of 1 x 2500 pixels included;
//  3. the command line: a model folder spelled with a trailing slash or renamed opens the saved index, a folder with a corrupt file and
//     a very thin banner is indexed completely, --classify-index classifies from the stored vectors without embedding again,
//     --batch 0 (automatic), a given batch, and errors.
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
#include "runtime/executor.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;
using engine::ClipEmbedder;
using engine::ClipOptions;

namespace {

void write_text(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

fs::path clip_model_dir(const fs::path& data, const std::string& name, const std::string& tmp_name, const std::string& leaf = "m") {
  const fs::path dst = fs::path(temp_dir(tmp_name)) / leaf;
  fs::create_directories(dst);
  fs::copy(data / "clip_tiny" / name, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  for (const char* f : {"vocab.json", "merges.txt", "tokenizer.json"}) fs::copy_file(data / "clip_tokenizer" / f, dst / f, fs::copy_options::overwrite_existing);
  return dst;
}

// How many weights of the CLIP vision tower the device keeps only as fp16 for this batch (the fast matmul path needs rows % 8 == 0).
size_t fp16_weights(cl::Device& dev, const nn::ClipConfig& cfg, int batch, const io::SafetensorsFile& st) {
  nn::ClipVisionModel m = nn::build_clip_vision(cfg, batch);
  AdrenoExecutor gpu(compile(m.g, m.embeds, {m.embeds}, AdrenoExecutor::program_alignment_floats(dev), false), dev);
  size_t half = 0;
  for (const auto& [name, id] : m.params) {
    gpu.set_param(id, st.load(name));
    try { gpu.get_param(id); } catch (const std::invalid_argument&) { ++half; }  // "not a readable param": only the fp16 copy lives on the device
  }
  return half;
}

}  // namespace

int main() {
  const fs::path data = data_dir();
  char msg[400];
  engine::Session session = engine::open_session(1.0, 6.0);
  std::cout << "device: " << session.dev->name() << "\n";
  const engine::RunnerFactory gpu = engine::gpu_runner_factory(session);

  std::cout << "[the default batch keeps the weights in fp16 on the device]\n";
  {
    const fs::path src = data / "clip_tiny" / "clip_quick";
    const nn::ClipConfig cfg = nn::read_clip_config(src.string());
    const io::SafetensorsFile st((src / "model.safetensors").string());
    const fs::path dir = clip_model_dir(data, "clip_quick", "vcrg_default");
    ClipEmbedder def(gpu, dir.string());
    const int automatic = def.image_batch(), old_default = 4;
    const size_t half_auto = fp16_weights(*session.dev, cfg, automatic, st), half_old = fp16_weights(*session.dev, cfg, old_default, st);
    std::snprintf(msg, sizeof msg, "%d tokens per photo: automatic batch %d (%d rows) keeps %zu weights in fp16, the old default batch 4 (%d rows) keeps %zu", cfg.vision.tokens(), automatic, automatic * cfg.vision.tokens(), half_auto,
                  old_default * cfg.vision.tokens(), half_old);
    check(cfg.vision.tokens() % 2 == 1 && (automatic * cfg.vision.tokens()) % 8 == 0 && half_auto > 0 && half_old == 0, msg);
    // ViT-B/16, ViT-L/14, ViT-B/32 as the device sees them: rows of one run
    check((nn::aligned_batch(197, 4) * 197) % 8 == 0 && (nn::aligned_batch(257, 4) * 257) % 8 == 0 && (nn::aligned_batch(50, 4) * 50) % 8 == 0 && (4 * 197) % 8 != 0, "ViT-B/16 (197 tokens), ViT-L/14 (257) and ViT-B/32 (50) get a batch whose rows are a multiple of 8; 4 x 197 = 788 rows were not");
  }

  std::cout << "[default options, device against the CPU executor]\n";
  {
    const fs::path dir = clip_model_dir(data, "clip_quick", "vcrg_dev");
    ClipEmbedder dev(gpu, dir.string()), cpu(engine::cpu_runner_factory(), dir.string());
    check(dev.tag() == cpu.tag(), "the tag does not depend on the runner");
    std::vector<io::Image> photos;
    for (const char* p : {"image_processor/photo_400x300.png", "image_extreme/thin_1x2500.png", "image_processor/tall_240x640.png", "image_extreme/thin_2500x1.png", "jpeg/photo_128x96_420.jpg"})
      photos.push_back(io::decode_image_file((data / p).string()));
    const auto a = dev.embed_images(photos), b = cpu.embed_images(photos);
    double worst = 1.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::min(worst, cosine(a[i], b[i]));
    std::snprintf(msg, sizeof msg, "5 photos (two thin banners among them) with default options: device vs CPU cosine >= %.6f", worst);
    check(a.size() == 5 && worst > 0.9999, msg);
    engine::VitClassifier vdev(gpu, (data / "vit_tiny" / "vit_cls").string()), vcpu(engine::cpu_runner_factory(), (data / "vit_tiny" / "vit_cls").string());
    const auto la = vdev.logits(photos), lb = vcpu.logits(photos);
    double worst_vit = 1.0;
    for (size_t i = 0; i < la.size(); ++i) worst_vit = std::min(worst_vit, cosine(la[i], lb[i]));
    check(vdev.tag() == vcpu.tag() && la.size() == 5 && worst_vit > 0.999, "ViT with default options: device vs CPU logits agree");
  }

  std::cout << "[command line]\n";
  {
    const fs::path model = clip_model_dir(data, "clip_quick", "vcrg_cli_model");
    const fs::path photos = temp_dir("vcrg_cli_photos");
    for (const char* f : {"image_processor/photo_400x300.png", "image_extreme/thin_1x2500.png", "image_extreme/thin_2500x1.png", "jpeg/photo_128x96_420.jpg"}) fs::copy_file(data / f, photos / fs::path(f).filename());
    write_text(photos / "broken.png", "this is not a photo");
    write_text(photos / "broken2.jpg", "\xFF\xD8\xFF\xE0 junk");
    const std::string tmpd = temp_dir("vcrg_cli_out");
    using Args = std::map<std::string, std::string>;
    for (const std::string dev : {"cpu", "gpu"}) {
      const std::string idx = tmpd + "/photos_" + dev + ".idx";
      Args add = {{"model", model.string()}, {"device", dev}, {"index", idx}, {"add", photos.string()}, {"query", "a photo of a cat"}, {"k", "2"}};
      check(engine::run_image_command("clip-search", add) == 0, "clip-search --device " + dev + ": a folder with two corrupt files and two thin banners: exit 0");
      const engine::MemoryIndex saved = engine::MemoryIndex::load(idx);
      check(saved.size() == 4 && saved.contains((photos / "thin_1x2500.png").string()) && saved.contains((photos / "thin_2500x1.png").string()) && !saved.contains((photos / "broken.png").string()),
            "the index holds the 4 good photos, banners included, and not the corrupt files");
      // the same index, the model folder spelled another way / renamed / moved
      Args again = {{"model", model.string() + "/"}, {"device", dev}, {"index", idx}, {"query", "a photo of a cat"}};
      check(engine::run_image_command("clip-search", again) == 0, "the index opens with the model folder spelled with a trailing slash");
      const fs::path moved = clip_model_dir(data, "clip_quick", "vcrg_cli_moved_" + dev, "renamed_model_folder");
      again["model"] = moved.string();
      check(engine::run_image_command("clip-search", again) == 0, "... and with a copy of the folder under another name");
      // nothing is embedded again: the zero-shot step over the stored vectors leaves the index as it is
      Args zs = {{"model", model.string()}, {"device", dev}, {"index", idx}, {"classify-index", "1"}, {"labels", "cat, dog, car"}, {"classify-lines", "2"}, {"topk", "2"}};
      check(engine::run_image_command("clip-search", zs) == 0 && engine::MemoryIndex::load(idx).size() == 4, "--classify-index 1 --labels: exit 0, the index is unchanged");
      Args no_labels = {{"model", model.string()}, {"device", dev}, {"index", idx}, {"classify-index", "1"}};
      check(throws([&] { engine::run_image_command("clip-search", no_labels); }), "--classify-index without --labels: error");
      // a second --add of the same folder embeds nothing new and exits 0
      check(engine::run_image_command("clip-search", add) == 0 && engine::MemoryIndex::load(idx).size() == 4, "adding the same folder again: exit 0, still 4 photos");
    }
    // --batch: 0 is automatic, a number is used as given, nonsense is an error
    const std::string out0 = tmpd + "/b0.json", out1 = tmpd + "/b1.json";
    check(engine::run_image_command("clip-embed-image", {{"model", model.string()}, {"image", photos.string()}, {"device", "cpu"}, {"batch", "0"}, {"out", out0}}) == 0 &&
              engine::run_image_command("clip-embed-image", {{"model", model.string()}, {"image", photos.string()}, {"device", "cpu"}, {"batch", "1"}, {"out", out1}}) == 0,
          "clip-embed-image --batch 0 and --batch 1: exit 0");
    const io::Json j0 = io::parse_json(io::read_file(out0)), j1 = io::parse_json(io::read_file(out1));
    double diff = 1e30;
    if (j0.get("vectors")->a.size() == 4 && j1.get("vectors")->a.size() == 4) {
      diff = 0;
      for (size_t i = 0; i < 4; ++i)
        for (size_t d = 0; d < j0.get("vectors")->a[i].a.size(); ++d) diff = std::max(diff, std::abs(j0.get("vectors")->a[i].a[d].n - j1.get("vectors")->a[i].a[d].n));
    }
    std::snprintf(msg, sizeof msg, "4 good photos, the two corrupt files skipped: the vectors do not depend on the batch (max difference %.3g)", diff);
    check(diff < 1e-5, msg);
    check(throws([&] { engine::run_image_command("clip-embed-image", {{"model", model.string()}, {"image", photos.string()}, {"device", "cpu"}, {"batch", "65"}}); }) &&
              throws([&] { engine::run_image_command("clip-embed-image", {{"model", model.string()}, {"image", photos.string()}, {"device", "cpu"}, {"batch", "-1"}}); }),
          "--batch 65 and --batch -1: error");
    const int code = engine::run_image_command("vit-predict", {{"model", (data / "vit_tiny" / "vit_cls").string()}, {"image", photos.string()}, {"device", "cpu"}, {"topk", "2"}, {"out", tmpd + "/vit.json"}});
    const io::Json vj = io::parse_json(io::read_file(tmpd + "/vit.json"));
    check(code == 0 && vj.get("results")->a.size() == 4, "vit-predict with the automatic batch on the same folder: exit 0, 4 photos (the corrupt ones skipped)");
  }

  std::cout << (g_fail ? "\nSOME VIT/CLIP ROBUSTNESS GPU TESTS FAILED\n" : "\nALL VIT/CLIP ROBUSTNESS GPU TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
