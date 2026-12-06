// CPU tests for the review fixes of ViT / CLIP (engine/image_embed, vit_classify, image_index, io/image_processor, io/image):
//  1. the model tag follows the content of the checkpoint (weights fingerprint, configuration, image processor settings), not the
//     name or spelling of its folder: "m", "m/", "./m", a copy in another folder and a rename open the same index; another
//     checkpoint of the same architecture and size (a fine-tune saved to the same folder name) is refused;
//  2. one bad photo does not fail a run (ImageRejected, run_without_rejected, add_files), the embedded batches are stored and saved
//     as the run goes (checkpoints), a failing model run keeps the earlier batches;
//  3. very thin photos (a 1 x 2500 banner) are processed like transformers does, in the memory of the crop: the windowed resize is
//     bit-exact with cutting the crop out of the full resize, and the pixel_values equal the PIL backend's (tests/data/image_extreme);
//  4. logit_scale is exp(logit_scale) as in transformers (no clamp at 100);
//  5. the automatic batch makes rows a multiple of 8 (the device's fp16 weight path), results do not depend on the batch;
//  6. the EXIF decision: the engine embeds JPEGs upright, transformers' processors keep the stored pixels;
//  7. zero-shot over stored vectors.
#include <chrono>
#include <functional>
#include <random>
#include <set>

#include "engine/graph_runner.h"
#include "engine/image_embed.h"
#include "engine/image_index.h"
#include "engine/image_rejected.h"
#include "engine/memory.h"
#include "engine/vit_classify.h"
#include "io/image.h"
#include "io/image_decode.h"
#include "io/image_processor.h"
#include "io/safetensors.h"
#include "nn/clip.h"
#include "nn/vit.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;
using engine::ClipEmbedder;
using engine::ClipOptions;
using engine::ImageIndex;
using engine::ImageIndexOptions;
using engine::ImageRejected;

namespace {

char msg[512];

void write_text(const fs::path& p, const std::string& s) {
  std::ofstream f(p, std::ios::binary);
  f << s;
}

// A clip_tiny case + the tokenizer files, in <parent>/<leaf>.
fs::path clip_dir(const fs::path& data, const std::string& name, const std::string& parent, const std::string& leaf = "m") {
  const fs::path dst = fs::path(temp_dir(parent)) / leaf;
  fs::create_directories(dst);
  fs::copy(data / "clip_tiny" / name, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
  for (const char* f : {"vocab.json", "merges.txt", "tokenizer.json"}) fs::copy_file(data / "clip_tokenizer" / f, dst / f, fs::copy_options::overwrite_existing);
  return dst;
}

// The weights of a folder rewritten (float32, same tensors, same file size) after `edit` changed each tensor.
void rewrite_weights(const fs::path& dir, const std::function<void(const std::string&, Tensor&)>& edit) {
  const io::SafetensorsFile st((dir / "model.safetensors").string());
  std::vector<std::pair<std::string, Tensor>> all;
  for (const auto& [name, info] : st.tensors()) {
    Tensor t = st.load(name);
    edit(name, t);
    all.emplace_back(name, std::move(t));
  }
  io::write_safetensors((dir / "model.safetensors").string(), all);
}

ClipEmbedder open_clip(const fs::path& dir, ClipOptions o = {}) { return ClipEmbedder(engine::cpu_runner_factory(), dir.string(), o); }

io::Image solid(int w, int h, int r, int g, int b) {
  io::Image im;
  im.width = w; im.height = h; im.channels = 3;
  im.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
  for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) { im.pixels[3 * i] = static_cast<uint8_t>(r); im.pixels[3 * i + 1] = static_cast<uint8_t>(g); im.pixels[3 * i + 2] = static_cast<uint8_t>(b); }
  return im;
}

void write_png(const fs::path& p, const io::Image& im) {
  const std::vector<uint8_t> bytes = io::encode_png(im);
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

// ---- fake embedders: mean colour of a photo / colour words of a text ----------------------------------------------------
struct FakeImages : engine::ImageEmbedder {
  std::string name = "fake-clip";
  float scale = 100.0f;
  int calls = 0;
  int fail_on_call = -1;                         // the call (1-based) that throws std::runtime_error (the model run failed)
  std::function<void(int)> on_call;              // called at the start of every call with its number
  int dim() const override { return 4; }
  std::string tag() const override { return name; }
  float logit_scale() const override { return scale; }
  std::vector<std::vector<float>> embed_images(const std::vector<io::Image>& images) override {
    ++calls;
    if (on_call) on_call(calls);
    // photos the processor "refuses": solid (1, 2, 3)
    for (size_t i = 0; i < images.size(); ++i)
      if (images[i].pixels.size() >= 3 && images[i].pixels[0] == 1 && images[i].pixels[1] == 2 && images[i].pixels[2] == 3) throw ImageRejected(i, "fake: this photo is refused");
    if (calls == fail_on_call) throw std::runtime_error("fake: the model run failed");
    std::vector<std::vector<float>> out;
    for (const io::Image& im : images) {
      double s[3] = {0, 0, 0};
      const size_t n = static_cast<size_t>(im.width) * static_cast<size_t>(im.height);
      for (size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) s[k] += im.pixels[i * static_cast<size_t>(im.channels) + static_cast<size_t>(k)];
      std::vector<float> v = {static_cast<float>(s[0] / static_cast<double>(n) / 255), static_cast<float>(s[1] / static_cast<double>(n) / 255), static_cast<float>(s[2] / static_cast<double>(n) / 255), 0.5f};
      if (im.pixels[0] == 9 && im.pixels[1] == 9 && im.pixels[2] == 9) v[1] = NAN;  // a vector the index cannot store
      out.push_back(v);
    }
    return out;
  }
};

struct FakeTexts : engine::TextEmbedder {
  std::string name = "fake-clip";
  int dim() const override { return 4; }
  std::string tag() const override { return name; }
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string&) override {
    std::vector<std::vector<float>> out;
    for (const std::string& t : texts) out.push_back({t.find("red") != std::string::npos ? 1.0f : 0.0f, t.find("green") != std::string::npos ? 1.0f : 0.0f, 0.0f, 0.5f});
    return out;
  }
};

}  // namespace

int main() {
  const fs::path data = data_dir();

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[very thin photos: pixel_values against transformers' PIL backend]\n";
  {
    const fs::path dir = data / "image_extreme";
    const io::Json cases = io::parse_json(io::read_file((dir / "cases.json").string()));
    const std::vector<float> blob = read_floats(dir / "expected.bin");
    std::function<void(const io::Json&, std::string&)> dump = [&](const io::Json& j, std::string& s) {
      switch (j.type) {
        case io::Json::Type::Null: s += "null"; break;
        case io::Json::Type::Bool: s += j.b ? "true" : "false"; break;
        case io::Json::Type::Num: { char b[40]; std::snprintf(b, sizeof b, "%.17g", j.n); s += b; break; }
        case io::Json::Type::Str: s += "\"" + j.s + "\""; break;
        case io::Json::Type::Arr: s += "["; for (size_t i = 0; i < j.a.size(); ++i) { if (i) s += ","; dump(j.a[i], s); } s += "]"; break;
        case io::Json::Type::Obj: s += "{"; for (size_t i = 0; i < j.o.size(); ++i) { if (i) s += ","; s += "\"" + j.o[i].first + "\":"; dump(j.o[i].second, s); } s += "}"; break;
      }
    };
    const double rss_before = peak_rss_mb();
    int n = 0, bad = 0;
    double worst = 0, slowest = 0;
    std::string worst_case;
    for (const io::Json& c : cases.get("cases")->a) {
      std::string cfg_text;
      dump(*c.get("config"), cfg_text);
      const io::ImageProcessorConfig cfg = io::parse_image_processor_config(cfg_text, io::ProcessorFamily::Clip, 32);
      const io::Image img = io::decode_image_file((dir / c.get("image")->s).string());
      const auto t0 = std::chrono::steady_clock::now();
      Tensor ours;
      try {
        ours = io::process_image(img, cfg);
      } catch (const std::exception& e) {
        std::cout << "  FAIL " << c.get("tag")->s << " " << c.get("image")->s << ": " << e.what() << "\n";
        ++bad;
        continue;
      }
      slowest = std::max(slowest, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      std::vector<int64_t> shape;
      for (const io::Json& d : c.get("shape")->a) shape.push_back(static_cast<int64_t>(d.n));
      Tensor want(shape);
      std::memcpy(want.data(), blob.data() + static_cast<size_t>(c.get("off")->n), want.numel() * sizeof(float));
      ++n;
      const double e = ours.shape() == want.shape() ? max_abs_diff(ours, want) : 1e30;
      if (e > worst) { worst = e; worst_case = c.get("tag")->s + " " + c.get("image")->s; }
      if (e != 0) ++bad;
    }
    std::snprintf(msg, sizeof msg, "%d thin-photo cases (1 x 2500 .. 3000 x 2, every resample filter, crops larger than the resized image): max |ours - transformers| = %.3g (%s)", n, worst, worst_case.c_str());
    check(n >= 25 && bad == 0 && worst == 0.0, msg);
    std::snprintf(msg, sizeof msg, "the 1 x 2500 banner at 224 px (224 x 560000 resized) took at most %.2fs and %.0f MB more peak memory (the full resize needs 376 MB)", slowest, peak_rss_mb() - rss_before);
    check(slowest < 20.0 && peak_rss_mb() - rss_before < 100.0, msg);
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[resize_window equals the window of the full resize]\n";
  {
    std::mt19937 rng(20240607);
    auto rnd = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    int total = 0, mismatches = 0, vertical_first = 0, same_width = 0, same_height = 0;
    const io::Filter filters[] = {io::Filter::Nearest, io::Filter::Box, io::Filter::Bilinear, io::Filter::Hamming, io::Filter::Bicubic, io::Filter::Lanczos};
    for (int it = 0; it < 4000; ++it) {
      const int ch = (it % 3 == 0) ? 1 : (it % 3 == 1) ? 3 : 4;
      const int w = rnd(1, 60), h = rnd(1, 60);
      io::Image img;
      img.width = w; img.height = h; img.channels = ch;
      img.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(ch));
      for (auto& p : img.pixels) p = static_cast<uint8_t>(rng() % 256);
      int ow = rnd(1, 130), oh = rnd(1, 130);
      if (it % 7 == 0) ow = w;   // no horizontal pass
      if (it % 11 == 0) oh = h;  // no vertical pass
      if (ow == w && oh == h) ow = w + 1;
      const io::Filter f = filters[it % 6];
      const io::Image full = io::resize(img, ow, oh, f);
      const int x0 = rnd(0, ow - 1), y0 = rnd(0, oh - 1), wn = rnd(1, ow - x0), hn = rnd(1, oh - y0);
      const io::Image win = io::resize_window(img, ow, oh, f, x0, y0, wn, hn);
      const io::Image want = io::crop(full, x0, y0, wn, hn);
      ++total;
      if (win.width != want.width || win.height != want.height || win.channels != want.channels || win.pixels != want.pixels) ++mismatches;
      if ((h - oh) > 0 && (h - oh) > (w - ow) * 2) ++vertical_first;
      same_width += ow == w;
      same_height += oh == h;
    }
    std::snprintf(msg, sizeof msg, "%d random windows (gray, RGB, RGBA; every filter): %d differ from the full resize cut down (%d with the vertical pass first, %d without a horizontal, %d without a vertical pass)", total, mismatches,
                  vertical_first, same_width, same_height);
    check(mismatches == 0 && vertical_first > 100 && same_width > 100 && same_height > 100, msg);
    check(throws([&] { io::resize_window(solid(4, 4, 1, 1, 1), 8, 8, io::Filter::Bicubic, 5, 0, 4, 4); }) && throws([&] { io::resize_window(solid(4, 4, 1, 1, 1), 8, 8, io::Filter::Bicubic, 0, 0, 0, 4); }),
          "a window outside the resized image, or an empty one, throws");
    // whole pipeline: the window path (process_image) against the pipeline built from the full resize + hf_center_crop, for thin and crop-larger-than-image cases
    int differ = 0, cases = 0;
    for (int it = 0; it < 300; ++it) {
      io::ImageProcessorConfig c = io::default_image_processor(io::ProcessorFamily::Clip, rnd(8, 40));
      if (it % 3 == 0) { c.crop_height = rnd(5, 60); c.crop_width = rnd(5, 60); }
      c.resample = filters[it % 6];
      io::Image img = solid(rnd(1, 90), rnd(1, 90), 0, 0, 0);
      if (it % 4 == 0) img = solid(rnd(1, 3), rnd(40, 300), 0, 0, 0);
      if (it % 4 == 1) img = solid(rnd(40, 300), rnd(1, 3), 0, 0, 0);
      for (auto& p : img.pixels) p = static_cast<uint8_t>(rng() % 256);
      const Tensor got = io::process_image(img, c);
      const auto [nw, nh] = io::processor_resized_size(img.width, img.height, c);
      io::Image ref = nw == img.width && nh == img.height ? img : io::resize(img, nw, nh, c.resample);
      ref = io::hf_center_crop(ref, c.crop_height, c.crop_width);
      io::ImageProcessorConfig plain = c;
      plain.do_resize = plain.do_center_crop = false;
      const Tensor want = io::process_image(ref, plain);
      ++cases;
      if (got.shape() != want.shape() || max_abs_diff(got, want) != 0.0) ++differ;
    }
    std::snprintf(msg, sizeof msg, "process_image (windowed) equals resize + hf_center_crop for %d random sizes, crops and filters (%d differ)", cases, differ);
    check(differ == 0, msg);
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[safetensors fingerprint]\n";
  {
    const fs::path a = clip_dir(data, "clip_quick", "vcr_fp_a"), b = clip_dir(data, "clip_gelu", "vcr_fp_b");
    const uint64_t fa = io::SafetensorsFile((a / "model.safetensors").string()).fingerprint();
    const uint64_t fb = io::SafetensorsFile((b / "model.safetensors").string()).fingerprint();
    check(fa != 0 && fa != fb, "two checkpoints of one architecture and one file size have different fingerprints");
    // the same tensors with a differently spaced header and extra metadata: the same fingerprint
    std::ifstream in(a / "model.safetensors", std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    uint64_t hlen = 0;
    for (int i = 7; i >= 0; --i) hlen = (hlen << 8) | static_cast<unsigned char>(bytes[static_cast<size_t>(i)]);
    std::string header = bytes.substr(8, hlen);
    if (header.find("\"format\":\"pt\"") != std::string::npos) header.replace(header.find("\"format\":\"pt\""), 13, "\"format\":\"pt\",\"note\":\"re-spaced\"");
    header += std::string(64, ' ');
    std::string respaced(8, '\0');
    for (int i = 0; i < 8; ++i) respaced[static_cast<size_t>(i)] = static_cast<char>((header.size() >> (8 * i)) & 0xFF);
    respaced += header + bytes.substr(8 + hlen);
    const fs::path moved = fs::path(temp_dir("vcr_fp_moved")) / "weights_renamed.safetensors";
    write_text(moved, respaced);
    check(io::SafetensorsFile(moved.string()).fingerprint() == fa, "the same tensors under another file name, with another header spacing and metadata: the same fingerprint");
    // a change in the first / last bytes of the data is seen
    std::string first = bytes, last = bytes;
    first[8 + hlen] ^= 0x01;
    last[last.size() - 1] ^= 0x01;
    const fs::path first_file = fs::path(temp_dir("vcr_fp_first")) / "m.safetensors", last_file = fs::path(temp_dir("vcr_fp_last")) / "m.safetensors";
    write_text(first_file, first);
    write_text(last_file, last);
    check(io::SafetensorsFile(first_file.string()).fingerprint() != fa, "one flipped bit in the first data byte changes the fingerprint");
    check(io::SafetensorsFile(last_file.string()).fingerprint() != fa, "one flipped bit in the last data byte changes the fingerprint");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[model tag: content, not the folder]\n";
  {
    const fs::path a = clip_dir(data, "clip_quick", "vcr_tag_a");
    const std::string tag = open_clip(a).tag();
    check(tag.find("|m|") == std::string::npos && tag.rfind("clip|v32x2p8|t32x2|24|w", 0) == 0, "the tag has sizes and fingerprints, not the folder name: " + tag);
    check(open_clip(a.string() + "/").tag() == tag, "the folder spelled with a trailing slash: the same tag");
    check(open_clip(a / ".." / "m").tag() == tag && open_clip(a / "." ).tag() == tag, "spelled m/../m and m/. : the same tag");
    {
      const fs::path cwd = fs::current_path();
      fs::current_path(a);
      const std::string dot = open_clip(".").tag(), dotdot = open_clip("./").tag();
      fs::current_path(cwd);
      check(dot == tag && dotdot == tag, "spelled \".\" from inside the folder: the same tag");
    }
    const fs::path renamed = clip_dir(data, "clip_quick", "vcr_tag_renamed", "another_name");
    check(open_clip(renamed).tag() == tag, "a copy under another folder name and another parent: the same tag");
    const fs::path other = clip_dir(data, "clip_gelu", "vcr_tag_b");  // same folder name "m", other weights and activation, same file size
    check(fs::file_size(other / "model.safetensors") == fs::file_size(a / "model.safetensors") && open_clip(other).tag() != tag, "another checkpoint of the same size in a folder of the same name: another tag");
    const fs::path tuned = clip_dir(data, "clip_quick", "vcr_tag_tuned");
    std::mt19937 rng(5);
    rewrite_weights(tuned, [&](const std::string&, Tensor& t) { for (size_t i = 0; i < t.numel(); ++i) t[i] += 1e-3f * (static_cast<float>(rng() % 2001) / 1000.0f - 1.0f); });
    check(open_clip(tuned).tag() != tag, "a \"fine-tune\" (every weight nudged by 1e-3, same tensors and sizes): another tag");
    // settings of the image processor are part of what a vector depends on; spelling of the json is not
    const fs::path respelled = clip_dir(data, "clip_quick", "vcr_tag_json");
    write_text(respelled / "preprocessor_config.json", io::read_file((a / "preprocessor_config.json").string()) + "\n\n");
    check(open_clip(respelled).tag() == tag, "preprocessor_config.json with other whitespace: the same tag");
    const fs::path other_mean = clip_dir(data, "clip_quick", "vcr_tag_mean");
    std::string pre = io::read_file((a / "preprocessor_config.json").string());
    pre.replace(pre.find("0.48145466"), 10, "0.49145466");
    write_text(other_mean / "preprocessor_config.json", pre);
    check(open_clip(other_mean).tag() != tag, "another image_mean: another tag");
    // a saved index opens whichever way the folder is spelled, and is refused for other weights
    const std::string idx_path = temp_dir("vcr_tag_index") + "/photos.idx";
    {
      ClipEmbedder e = open_clip(a);
      ImageIndexOptions o;
      o.path = idx_path;
      ImageIndex idx(e, e, o);
      const auto rep = idx.add_files({(data / "image_processor" / "photo_400x300.png").string(), (data / "image_processor" / "tall_240x640.png").string(), (data / "image_processor" / "wide_1200x90.png").string()});
      check(rep.added == 3 && rep.failed.empty() && idx.size() == 3, "3 photos indexed with the model folder spelled \"m\"");
    }
    for (const fs::path& spelling : {fs::path(a.string() + "/"), a / ".." / "m", renamed}) {
      ClipEmbedder e = open_clip(spelling);
      ImageIndexOptions o;
      o.path = idx_path;
      bool ok = false;
      try { ImageIndex idx(e, e, o); ok = idx.size() == 3; } catch (const std::exception&) {}
      check(ok, "the saved index opens with the folder spelled " + spelling.string().substr(spelling.string().size() > 24 ? spelling.string().size() - 24 : 0));
    }
    for (const fs::path& wrong : {other, tuned, other_mean}) {
      ClipEmbedder e = open_clip(wrong);
      ImageIndexOptions o;
      o.path = idx_path;
      check(throws([&] { ImageIndex idx(e, e, o); }), "the saved index is refused by another checkpoint / other processor settings");
    }

    // the same for the ViT classifier
    const fs::path vit_src = data / "vit_tiny" / "vit_cls";
    auto vit_copy = [&](const std::string& parent, const std::string& leaf) {
      const fs::path d = fs::path(temp_dir(parent)) / leaf;
      fs::create_directories(d);
      fs::copy(vit_src, d, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
      return d;
    };
    const fs::path va = vit_copy("vcr_vit_a", "m"), vb = vit_copy("vcr_vit_b", "other");
    auto vit_tag = [&](const fs::path& d) { return engine::VitClassifier(engine::cpu_runner_factory(), d.string()).tag(); };
    check(vit_tag(va) == vit_tag(vb) && vit_tag(va) == vit_tag(fs::path(va.string() + "/")) && vit_tag(va).find("|m|") == std::string::npos, "ViT tag: a copy in another folder, a trailing slash: the same tag, no folder name in it");
    rewrite_weights(vb, [&](const std::string&, Tensor& t) { for (size_t i = 0; i < t.numel(); ++i) t[i] += 1e-3f * static_cast<float>(i % 7); });
    check(vit_tag(va) != vit_tag(vb), "ViT tag: other weights of the same size: another tag");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[logit_scale is exp(logit_scale)]\n";
  {
    auto with_scale = [&](double v, const std::string& parent) {
      const fs::path d = clip_dir(data, "clip_quick", parent);
      rewrite_weights(d, [&](const std::string& name, Tensor& t) { if (name == "logit_scale") t[0] = static_cast<float>(v); });
      return d;
    };
    const fs::path hi = with_scale(6.0, "vcr_scale_hi"), lo = with_scale(2.0, "vcr_scale_lo"), edge = with_scale(4.6052, "vcr_scale_edge");
    const double w_hi = open_clip(hi).logit_scale(), w_lo = open_clip(lo).logit_scale(), w_edge = open_clip(edge).logit_scale();
    std::snprintf(msg, sizeof msg, "logit_scale 6.0 gives %.3f (exp(6) = 403.429, transformers does not clamp), 2.0 gives %.4f, 4.6052 gives %.3f", w_hi, w_lo, w_edge);
    check(std::abs(w_hi - std::exp(6.0)) < 1e-3 * std::exp(6.0) && std::abs(w_lo - std::exp(2.0)) < 1e-4 * std::exp(2.0) && std::abs(w_edge - 100.0) < 0.01, msg);
    // the zero-shot softmax uses it: a sharper scale gives a sharper distribution
    ClipEmbedder e_hi = open_clip(hi), e_lo = open_clip(lo);
    engine::ZeroShotClassifier z_hi(e_hi, e_hi, {"a", "b", "c"}), z_lo(e_lo, e_lo, {"a", "b", "c"});
    const io::Image photo = io::decode_image_file((data / "image_processor" / "photo_400x300.png").string());
    const auto top_hi = z_hi.classify({photo}, 3)[0], top_lo = z_lo.classify({photo}, 3)[0];
    check(top_hi[0].index == top_lo[0].index && top_hi[0].prob > top_lo[0].prob, "the same weights with logit_scale 6 instead of 2 give the same best label with a sharper probability (zero-shot uses the scale)");
    FakeImages bad_scale;
    FakeTexts t;
    bad_scale.scale = NAN;
    check(throws([&] { engine::ZeroShotClassifier z(bad_scale, t, {"red"}); }), "a zero-shot classifier refuses a logit_scale that is not finite");
    bad_scale.scale = 0.0f;
    check(throws([&] { engine::ZeroShotClassifier z(bad_scale, t, {"red"}); }), "... or not positive");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[batch sizes: rows a multiple of 8]\n";
  {
    check(nn::aligned_batch(197, 4) == 8 && nn::aligned_batch(257, 4) == 8 && nn::aligned_batch(50, 4) == 4 && nn::aligned_batch(145, 4) == 8 && nn::aligned_batch(198, 4) == 4 &&
              nn::aligned_batch(16, 3) == 3 && nn::aligned_batch(77, 3) == 8 && nn::aligned_batch(77, 9) == 16 && nn::aligned_batch(8, 1) == 1 && nn::aligned_batch(1, 1) == 8,
          "aligned_batch: ViT-B/16 (197 tokens) and ViT-L/14 (257) need 8, ViT-B/32 (50) 4; 3 x 16, 8 x 77 rows are multiples of 8");
    for (int tokens : {1, 2, 3, 5, 17, 50, 65, 77, 145, 197, 198, 257, 577})
      for (int at_least : {1, 3, 4, 9}) {
        const int b = nn::aligned_batch(tokens, at_least);
        if (b < at_least || (b * tokens) % 8 != 0 || (b > at_least && ((b - 1) * tokens) % 8 == 0 && b - 1 >= at_least)) { check(false, "aligned_batch(" + std::to_string(tokens) + ", " + std::to_string(at_least) + ") = " + std::to_string(b)); break; }
      }
    nn::VitConfig b16;  // ViT-B/16 at 224
    b16.image = 224; b16.patch = 16;
    nn::ClipVisionConfig b32;  // CLIP ViT-B/32 at 224
    check(nn::aligned_batch(b16.tokens(), 4) == 8 && nn::aligned_batch(b32.tokens(), 4) == 4, "ViT-B/16 -> batch 8 (1576 rows), CLIP ViT-B/32 -> batch 4 (200 rows)");

    const fs::path a = clip_dir(data, "clip_quick", "vcr_batch");
    ClipEmbedder def = open_clip(a);
    ClipOptions three;
    three.image_batch = 3;
    ClipEmbedder explicit3 = open_clip(a, three);
    check(def.image_batch() == nn::aligned_batch(def.config().vision.tokens(), 4) && (def.image_batch() * def.config().vision.tokens()) % 8 == 0 && explicit3.image_batch() == 3,
          "the automatic image batch of the tiny model (" + std::to_string(def.config().vision.tokens()) + " tokens) is " + std::to_string(def.image_batch()) + ", an explicit one is kept");
    check(throws([&] { ClipOptions o; o.image_batch = -1; open_clip(a, o); }) && throws([&] { ClipOptions o; o.image_batch = 257; open_clip(a, o); }), "image_batch outside [0, 256] throws");
    std::vector<io::Image> photos;
    for (const char* f : {"image_processor/photo_400x300.png", "image_processor/tall_240x640.png", "image_processor/wide_1200x90.png", "jpeg/photo_128x96_420.jpg", "image_processor/photo_400x300.png"})
      photos.push_back(io::decode_image_file((data / f).string()));
    const auto v_def = def.embed_images(photos), v_3 = explicit3.embed_images(photos);
    ClipOptions one;
    one.image_batch = 1;
    ClipEmbedder explicit1 = open_clip(a, one);
    const auto v_1 = explicit1.embed_images(photos);
    double e = 0;
    for (size_t i = 0; i < photos.size(); ++i) e = std::max({e, max_abs_diff(v_def[i].data(), v_3[i].data(), v_def[i].size()), max_abs_diff(v_def[i].data(), v_1[i].data(), v_def[i].size())});
    std::snprintf(msg, sizeof msg, "5 photos: batch automatic, 3 and 1 give the same vectors (max difference %.3g)", e);
    check(e < 1e-5, msg);
    // text buckets: an odd sequence length is rounded up to a batch whose rows are a multiple of 8; texts alone or together agree
    ClipOptions txt;
    txt.short_seq = 5;
    txt.text_rows = 20;
    ClipEmbedder te = open_clip(a, txt);
    const std::vector<std::string> texts = {"a cat", "dog", "a", "red", "sun", "two cats on a sofa", "a photo of a very long sentence about nothing", "x", "y y", "z", "the end", "a b c d e f g h"};
    const auto together = te.embed(texts, "");
    double te_err = 0;
    for (size_t i = 0; i < texts.size(); ++i) te_err = std::max(te_err, max_abs_diff(together[i].data(), te.embed({texts[i]}, "")[0].data(), together[i].size()));
    std::snprintf(msg, sizeof msg, "%zu texts in short (5) and long buckets: together or one by one, max difference %.3g", texts.size(), te_err);
    check(together.size() == texts.size() && te_err < 1e-5, msg);

    const fs::path vit = data / "vit_tiny" / "vit_cls";
    engine::VitClassifier vdef(engine::cpu_runner_factory(), vit.string());
    engine::VitOptions vo;
    vo.batch = 3;
    engine::VitClassifier v3(engine::cpu_runner_factory(), vit.string(), vo);
    check(vdef.batch() == nn::aligned_batch(vdef.config().tokens(), 4) && (vdef.batch() * vdef.config().tokens()) % 8 == 0 && v3.batch() == 3, "ViT: automatic batch " + std::to_string(vdef.batch()) + " (" + std::to_string(vdef.config().tokens()) + " tokens), explicit 3 kept");
    const auto l_def = vdef.logits(photos), l_3 = v3.logits(photos);
    double le = 0;
    for (size_t i = 0; i < photos.size(); ++i) le = std::max(le, max_abs_diff(l_def[i].data(), l_3[i].data(), l_def[i].size()));
    check(le < 1e-4, "ViT logits do not depend on the batch");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[a rejected photo]\n";
  {
    // run_without_rejected on its own
    std::vector<io::Image> imgs = {solid(2, 2, 10, 10, 10), solid(2, 2, 1, 2, 3), solid(2, 2, 20, 20, 20), solid(2, 2, 1, 2, 3), solid(2, 2, 30, 30, 30)};
    std::vector<std::string> names = {"a", "b", "c", "d", "e"};
    std::vector<engine::FailedPhoto> failed;
    FakeImages fake;
    int runs = 0;
    const auto out = engine::run_without_rejected(imgs, names, failed, [&](const std::vector<io::Image>& part) { ++runs; return fake.embed_images(part); });
    check(out.size() == 3 && names == std::vector<std::string>({"a", "c", "e"}) && imgs.size() == 3 && failed.size() == 2 && failed[0].first == "b" && failed[1].first == "d" && runs == 3 && !failed[0].second.empty(),
          "run_without_rejected: the two refused photos are taken out and named, the other three embedded (3 runs)");
    std::vector<io::Image> none;
    std::vector<std::string> no_names;
    check(engine::run_without_rejected(none, no_names, failed, [&](const std::vector<io::Image>& part) { return fake.embed_images(part); }).empty(), "no photos: nothing is run");
    std::vector<io::Image> one = {solid(2, 2, 1, 2, 3)};
    std::vector<std::string> one_name = {"only"};
    check(engine::run_without_rejected(one, one_name, failed, [&](const std::vector<io::Image>& part) { return fake.embed_images(part); }).empty() && one.empty() && failed.back().first == "only", "all photos refused: an empty result");
    std::vector<io::Image> two = {solid(2, 2, 5, 5, 5), solid(2, 2, 6, 6, 6)};
    std::vector<std::string> two_names = {"x", "y"};
    check(throws([&] { engine::run_without_rejected(two, two_names, failed, [&](const std::vector<io::Image>&) -> std::vector<int> { throw std::runtime_error("device lost"); }); }) && two.size() == 2,
          "any other exception leaves run_without_rejected untouched");
    check(throws([&] { engine::run_without_rejected(two, two_names, failed, [&](const std::vector<io::Image>&) -> std::vector<int> { throw ImageRejected(7, "bad index"); }); }), "an ImageRejected for a position that does not exist is rethrown");

    // the real embedders say which photo
    const fs::path a = clip_dir(data, "clip_quick", "vcr_rej");
    ClipEmbedder e = open_clip(a);
    io::Image broken = solid(8, 8, 5, 5, 5);
    broken.pixels.resize(10);
    io::Image empty;
    size_t at = 99;
    try { e.embed_images({solid(8, 8, 1, 2, 3), broken, solid(8, 8, 4, 5, 6)}); } catch (const ImageRejected& r) { at = r.index(); }
    check(at == 1, "ClipEmbedder: a photo with a pixel buffer of the wrong size is ImageRejected, index 1");
    at = 99;
    try { e.embed_images({empty}); } catch (const ImageRejected& r) { at = r.index(); }
    check(at == 0, "ClipEmbedder: a photo without pixels is ImageRejected, index 0");
    at = 99;
    try { e.embed_images({solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), broken}); } catch (const ImageRejected& r) { at = r.index(); }
    check(at == 9, "ClipEmbedder: the position counts the whole list, not the chunk of the run (index 9)");
    ClipOptions two_per_run;
    two_per_run.image_batch = 2;
    ClipEmbedder e2 = open_clip(a, two_per_run);
    at = 99;
    try { e2.embed_images({solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), broken}); } catch (const ImageRejected& r) { at = r.index(); }
    check(at == 3, "ClipEmbedder with 2 photos per run: index 3 of the whole list");
    // a processor setting that cannot fit the model is NOT a photo problem: an ordinary exception for every photo
    {
      const fs::path bad = clip_dir(data, "clip_quick", "vcr_rej_cfg");
      write_text(bad / "preprocessor_config.json", "{\"size\": {\"shortest_edge\": 32}, \"crop_size\": {\"height\": 24, \"width\": 24}}");
      ClipEmbedder eb = open_clip(bad);
      bool plain = false;
      try { eb.embed_images({solid(8, 8, 1, 2, 3)}); } catch (const ImageRejected&) {} catch (const std::exception&) { plain = true; }
      check(plain, "a crop size that is not the model's image size is an ordinary error, not a rejected photo");
    }
    engine::VitClassifier v(engine::cpu_runner_factory(), (data / "vit_tiny" / "vit_cls").string(), [] { engine::VitOptions o; o.batch = 2; return o; }());
    at = 99;
    try { v.logits({solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), solid(8, 8, 1, 2, 3), broken, solid(8, 8, 1, 2, 3)}); } catch (const ImageRejected& r) { at = r.index(); }
    check(at == 3, "VitClassifier with 2 photos per run: the rejected photo is index 3 of the whole list");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[add_files: bad photos, checkpoints, a failing run]\n";
  {
    const fs::path dir = fs::path(temp_dir("vcr_files"));
    auto photo = [&](const std::string& name, int r, int g, int b) { write_png(dir / name, solid(6, 6, r, g, b)); return (dir / name).string(); };
    std::vector<std::string> paths = {photo("p00.png", 200, 10, 10), photo("p01_refused.png", 1, 2, 3), photo("p02.png", 10, 200, 10), photo("p03.png", 10, 10, 200), photo("p04_refused.png", 1, 2, 3), photo("p05_nan.png", 9, 9, 9),
                                      photo("p06.png", 100, 100, 10), photo("p07.png", 50, 60, 70)};
    write_text(dir / "p08_corrupt.png", "not a photo");
    paths.push_back((dir / "p08_corrupt.png").string());
    paths.push_back(photo("p09.png", 90, 80, 70));
    {
      FakeImages fi;
      FakeTexts ft;
      ImageIndexOptions o;
      o.batch = 3;
      ImageIndex idx(fi, ft, o);
      const auto rep = idx.add_files(paths);
      std::set<std::string> failed;
      for (const auto& f : rep.failed) failed.insert(fs::path(f.first).filename().string());
      check(rep.added == 6 && idx.size() == 6 && failed == std::set<std::string>({"p01_refused.png", "p04_refused.png", "p05_nan.png", "p08_corrupt.png"}),
            "10 files: two refused photos, an unusable vector and a corrupt file are listed in `failed`, the other 6 are indexed");
      bool reasons = true;
      for (const auto& f : rep.failed) reasons = reasons && !f.second.empty();
      check(reasons && idx.contains(paths[0]) && idx.contains(paths[9]) && !idx.contains(paths[1]), "every failure has a reason; the good photos around the bad ones are in");
    }
    // a failing model run: the batches before it stay, in memory and in the file
    {
      FakeImages fi;
      FakeTexts ft;
      fi.fail_on_call = 3;
      ImageIndexOptions o;
      o.batch = 3;
      o.path = (dir / "failing.idx").string();
      ImageIndex idx(fi, ft, o);
      std::vector<std::string> good;
      for (int i = 0; i < 9; ++i) good.push_back(photo("g" + std::to_string(i) + ".png", 20 + 10 * i, 30, 40));
      bool threw = false;
      try { idx.add_files(good); } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("model run failed") != std::string::npos; }
      check(threw && idx.size() == 6, "the model run fails on the 3rd batch: the exception reaches the caller, the 6 photos of the first two batches are stored");
      check(fs::exists(o.path) && engine::MemoryIndex::load(o.path).size() == 6, "... and saved in the file (the default 20 s checkpoint was not due: the error path writes it)");
      // run it again with a working embedder: the file opens and the rest is added
      FakeImages fi2;
      ImageIndex again(fi2, ft, [&] { ImageIndexOptions x = o; return x; }());
      std::vector<std::string> rest;
      for (const auto& g : good) if (!again.contains(g)) rest.push_back(g);
      const auto rep = again.add_files(rest);
      check(again.size() == 9 && rep.added == 3 && rest.size() == 3, "run again: only the 3 missing photos are embedded, the index holds all 9");
    }
    // checkpoint_seconds = 0: the file is written after every batch (what a killed run would leave)
    {
      FakeImages fi;
      FakeTexts ft;
      ImageIndexOptions o;
      o.batch = 2;
      o.checkpoint_seconds = 0;
      o.path = (dir / "checkpoint.idx").string();
      ImageIndex idx(fi, ft, o);
      std::vector<size_t> on_disk;
      fi.on_call = [&](int call) { on_disk.push_back(fs::exists(o.path) ? engine::MemoryIndex::load(o.path).size() : 0); (void)call; };
      std::vector<std::string> ps;
      for (int i = 0; i < 7; ++i) ps.push_back(photo("c" + std::to_string(i) + ".png", 20 * i + 5, 30, 40));
      idx.add_files(ps);
      check(on_disk == std::vector<size_t>({0, 2, 4, 6}) && engine::MemoryIndex::load(o.path).size() == 7, "checkpoint_seconds = 0: the file holds 0, 2, 4, 6 photos when batches 1..4 start, and all 7 at the end");
    }
    // a long checkpoint interval: nothing is written until the end
    {
      FakeImages fi;
      FakeTexts ft;
      ImageIndexOptions o;
      o.batch = 2;
      o.checkpoint_seconds = 1e9;
      o.path = (dir / "late.idx").string();
      ImageIndex idx(fi, ft, o);
      bool written_early = false;
      fi.on_call = [&](int) { written_early = written_early || fs::exists(o.path); };
      std::vector<std::string> ps;
      for (int i = 0; i < 5; ++i) ps.push_back(photo("l" + std::to_string(i) + ".png", 20 * i + 5, 30, 40));
      idx.add_files(ps);
      check(!written_early && fs::exists(o.path) && engine::MemoryIndex::load(o.path).size() == 5, "a long checkpoint interval: the file is written once, at the end");
    }
    // autosave off: no file at all, not even after a failure
    {
      FakeImages fi;
      FakeTexts ft;
      fi.fail_on_call = 2;
      ImageIndexOptions o;
      o.batch = 2;
      o.autosave = false;
      o.path = (dir / "never.idx").string();
      ImageIndex idx(fi, ft, o);
      std::vector<std::string> ps;
      for (int i = 0; i < 5; ++i) ps.push_back(photo("n" + std::to_string(i) + ".png", 20 * i + 5, 30, 40));
      check(throws([&] { idx.add_files(ps); }) && idx.size() == 2 && !fs::exists(o.path), "autosave off: the first batch is in memory after a failure, nothing is written");
    }
    // add() keeps its all-or-nothing promise
    {
      FakeImages fi;
      FakeTexts ft;
      ImageIndex idx(fi, ft);
      std::vector<engine::ImageItem> items = {{"a", "", solid(4, 4, 10, 20, 30)}, {"b", "", solid(4, 4, 1, 2, 3)}, {"c", "", solid(4, 4, 40, 50, 60)}};
      check(throws([&] { idx.add(items); }) && idx.size() == 0, "add(): one refused photo fails the call and nothing is stored");
    }
    // the real model: thin banners are indexed (they used to fail the whole run), and equal their stand-alone embedding
    {
      const fs::path model = clip_dir(data, "clip_quick", "vcr_real_files");
      ClipEmbedder e = open_clip(model);
      ImageIndexOptions o;
      o.batch = static_cast<size_t>(e.image_batch());
      ImageIndex idx(e, e, o);
      const std::vector<std::string> ps = {(data / "image_extreme" / "thin_1x2500.png").string(), (data / "image_processor" / "photo_400x300.png").string(), (data / "image_extreme" / "thin_2500x1.png").string(),
                                           (data / "image_extreme" / "thin_2x2700.png").string()};
      const auto rep = idx.add_files(ps);
      check(rep.added == 4 && rep.failed.empty() && idx.size() == 4, "banners of 1 x 2500, 2500 x 1 and 2 x 2700 pixels are indexed with the photo next to them");
      const auto want = e.embed_images({io::decode_image_file(ps[0])})[0];
      const auto got = idx.vector_at(0);
      double err = 0;
      for (size_t i = 0; i < want.size(); ++i) err = std::max(err, static_cast<double>(std::abs(want[i] - got[i])));
      check(idx.ids()[0] == ps[0] && err < 1e-6, "the stored vector of the 1 x 2500 banner equals its stand-alone embedding");
    }
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[EXIF: the engine embeds JPEGs upright]\n";
  {
    const fs::path model = clip_dir(data, "clip_quick", "vcr_exif");
    ClipEmbedder e = open_clip(model);
    const std::string path = (data / "jpeg" / "exif_6_pillow.jpg").string();
    io::DecodeImageOptions stored;
    stored.apply_exif_orientation = false;
    const io::Image upright = io::decode_image_file(path), raw = io::decode_image_file(path, stored);
    const io::Image rotated = io::apply_orientation(raw, 6);
    check(upright.width == raw.height && upright.height == raw.width && upright.pixels == rotated.pixels, "decode_image_file turns exif orientation 6 upright (what PIL.ImageOps.exif_transpose gives)");
    const auto v_up = e.embed_images({upright})[0], v_raw = e.embed_images({raw})[0], v_rot = e.embed_images({rotated})[0];
    std::snprintf(msg, sizeof msg, "the vector of the file equals the one of the upright pixels (max difference %.3g) and differs from the stored, sideways pixels' (cosine %.4f)", max_abs_diff(v_up.data(), v_rot.data(), v_up.size()), cosine(v_up, v_raw));
    check(max_abs_diff(v_up.data(), v_rot.data(), v_up.size()) == 0.0 && cosine(v_up, v_raw) < 0.9999, msg);
    ImageIndex idx(e, e);
    idx.add_files({path});
    const auto stored_vec = idx.vector_at(0);
    check(max_abs_diff(stored_vec.data(), v_up.data(), v_up.size()) < 1e-6, "an index built from the file holds the upright vector");
    const std::string plain = (data / "jpeg" / "exif_1_pillow.jpg").string();
    check(io::decode_image_file(plain).pixels == io::decode_image_file(plain, stored).pixels, "orientation 1: nothing changes");
  }

  // ---------------------------------------------------------------------------------------------------------------------
  std::cout << "[zero-shot over stored vectors]\n";
  {
    const fs::path model = clip_dir(data, "clip_quick", "vcr_zs");
    ClipEmbedder e = open_clip(model);
    ImageIndex idx(e, e);
    const std::vector<std::string> ps = {(data / "image_processor" / "photo_400x300.png").string(), (data / "image_processor" / "tall_240x640.png").string(), (data / "image_processor" / "wide_1200x90.png").string()};
    idx.add_files(ps);
    engine::ZeroShotClassifier z(e, e, {"a cat", "a dog", "a car", "a tree"});
    std::vector<io::Image> imgs;
    for (const auto& p : ps) imgs.push_back(io::decode_image_file(p));
    const auto direct = z.classify(imgs, 4);
    std::vector<std::vector<float>> vecs;
    for (size_t i = 0; i < idx.size(); ++i) vecs.push_back(idx.vector_at(i));
    const auto stored_res = z.classify_vectors(vecs, 4);
    bool same = direct.size() == 3 && stored_res.size() == 3;
    double worst = 0;
    for (size_t i = 0; same && i < 3; ++i)
      for (size_t k = 0; k < 4; ++k) {
        same = same && direct[i][k].index == stored_res[i][k].index;
        worst = std::max(worst, static_cast<double>(std::abs(direct[i][k].prob - stored_res[i][k].prob)));
      }
    std::snprintf(msg, sizeof msg, "classifying the index's stored vectors gives the same labels and probabilities as embedding the photos again (max probability difference %.3g)", worst);
    check(same && worst < 1e-5, msg);
    check(throws([&] { z.classify_vectors({std::vector<float>(3, 1.0f)}, 2); }), "a vector of the wrong dimension throws");
    check(idx.ids() == ps && throws([&] { idx.vector_at(3); }), "ids() in insertion order; vector_at outside the index throws");
  }

  std::cout << (g_fail ? "\nSOME VIT/CLIP ROBUSTNESS TESTS FAILED\n" : "\nALL VIT/CLIP ROBUSTNESS TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
