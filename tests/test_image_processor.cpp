// CPU tests for io/image_processor: pixel_values equal to transformers' PIL-backend image processors (CLIP, ViT, DeiT) on photos
// of tests/data (jpeg, png, gray, CMYK, RGBA, palette + transparency, EXIF-rotated) and larger synthetic ones, over many
// preprocessor_config.json variants (scripts/make_image_processor_fixture.py); within 2 8-bit levels of transformers 5's default
// torchvision backend; the geometry of the resize step for 624 sizes; alpha compositing over white for all 65536 (alpha, value)
// pairs; the real openai/clip-vit-base-patch32 preprocessor_config.json; bad / hostile configs.
#include <algorithm>
#include <functional>
#include <random>

#include "io/image_decode.h"
#include "io/image_processor.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace vc;

int main() {
  const fs::path data = data_dir();
  const fs::path dir = data / "image_processor";

  std::cout << "[pixel_values against transformers]\n";
  {
    const io::Json cases = io::parse_json(io::read_file((dir / "cases.json").string()));
    std::vector<float> blob = read_floats(dir / "expected.bin");
    auto fetch = [&](const io::Json& t) {
      std::vector<int64_t> shape;
      for (const io::Json& d : t.get("shape")->a) shape.push_back(static_cast<int64_t>(d.n));
      Tensor out(shape);
      std::memcpy(out.data(), blob.data() + static_cast<size_t>(t.get("off")->n), out.numel() * sizeof(float));
      return out;
    };
    int n = 0, shape_bad = 0, tv_n = 0, tv_bad = 0;
    double worst = 0, worst_tv = 0;
    std::string worst_case;
    for (const io::Json& c : cases.get("cases")->a) {
      const std::string path = c.get("image")->s, tag = c.get("tag")->s;
      const io::ProcessorFamily family = c.get("family")->s == "clip" ? io::ProcessorFamily::Clip : io::ProcessorFamily::Vit;
      // The case's "config" object as the text of a preprocessor_config.json (io::Json has no writer; the fixture only uses these types).
      std::string cfg_text;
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
      dump(*c.get("config"), cfg_text);
      const io::ImageProcessorConfig cfg = io::parse_image_processor_config(cfg_text, family, 32);
      const io::Image img = io::decode_image_file((data / path).string());
      const Tensor ours = io::process_image(img, cfg);
      const Tensor want = fetch(*c.get("out"));
      ++n;
      if (ours.shape() != want.shape()) {
        ++shape_bad;
        std::cout << "  FAIL shape " << tag << " " << path << "\n";
        continue;
      }
      const double e = max_abs_diff(ours, want);
      if (e > worst) { worst = e; worst_case = tag + " " + path; }
      if (const io::Json* tv = c.get("tv")) {
        const Tensor t = fetch(*tv);
        ++tv_n;
        const double d = max_abs_diff(ours, t);
        worst_tv = std::max(worst_tv, d);
        if (d > 0.0301) ++tv_bad;
      }
      if (e > 0) std::cout << "  note " << tag << " " << path << ": max |ours - transformers| = " << e << "\n";
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "%d processor cases: shapes equal, max |ours - transformers PIL backend| = %.3g (%s)", n, worst, worst_case.c_str());
    check(n >= 60 && shape_bad == 0 && worst == 0.0, msg);
    std::snprintf(msg, sizeof msg, "%d cases also against transformers 5's torchvision backend: max difference %.4f (<= 0.0301, two 8-bit levels)", tv_n, worst_tv);
    check(tv_n >= 15 && tv_bad == 0, msg);
  }

  std::cout << "[resize geometry]\n";
  {
    const io::Json sizes = io::parse_json(io::read_file((dir / "resize_sizes.json").string()));
    int bad = 0;
    for (const io::Json& s : sizes.a) {
      io::ImageProcessorConfig c = io::default_image_processor(io::ProcessorFamily::Clip, static_cast<int>(s.a[2].n));
      const auto wh = io::processor_resized_size(static_cast<int>(s.a[0].n), static_cast<int>(s.a[1].n), c);
      if (wh.first != static_cast<int>(s.a[3].n) || wh.second != static_cast<int>(s.a[4].n)) ++bad;
    }
    check(!sizes.a.empty() && bad == 0, std::to_string(sizes.a.size()) + " (width, height, size) triples: same output size as get_resize_output_image_size");
  }

  std::cout << "[alpha over white]\n";
  {
    std::ifstream f(dir / "alpha_over_white.bin", std::ios::binary);
    std::vector<uint8_t> want((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    io::Image rgba;
    rgba.width = rgba.height = 256;
    rgba.channels = 4;
    rgba.pixels.resize(256 * 256 * 4);
    for (int y = 0; y < 256; ++y)
      for (int x = 0; x < 256; ++x) {
        uint8_t* p = rgba.row(y) + x * 4;
        p[0] = static_cast<uint8_t>(x);
        p[1] = static_cast<uint8_t>(255 - x);
        p[2] = static_cast<uint8_t>((x * 7 + y * 3) % 256);
        p[3] = static_cast<uint8_t>(y);
      }
    const io::Image rgb = io::convert_to_rgb_like_pillow(rgba);
    check(want.size() == rgb.pixels.size() && rgb.channels == 3 && std::memcmp(want.data(), rgb.pixels.data(), want.size()) == 0,
          "RGBA over white equals PIL.Image.alpha_composite for all 65536 (alpha, colour) pairs, 3 channels (196608 bytes)");
    // io::to_rgb (Pillow's paste with a mask) happens to give the same bytes over a white background; the two stay separate
    // implementations so that each is checked against Pillow on its own
    const io::Image paste = io::to_rgb(rgba);
    size_t diff = 0;
    for (size_t i = 0; i < want.size(); ++i) diff += paste.pixels[i] != want[i];
    check(diff == 0, "io::to_rgb over white gives the same bytes as alpha_composite (" + std::to_string(diff) + " of " + std::to_string(want.size()) + " differ)");
    io::Image gray;
    gray.width = 2; gray.height = 1; gray.channels = 1; gray.pixels = {7, 200};
    const io::Image g3 = io::convert_to_rgb_like_pillow(gray);
    check(g3.channels == 3 && g3.pixels == std::vector<uint8_t>({7, 7, 7, 200, 200, 200}), "gray -> RGB replicates the value");
  }

  std::cout << "[rescale arithmetic]\n";
  {
    // transformers multiplies in float64 by rescale_factor (a python float 1/255) and rounds to float32; torchvision divides in float32
    int differ = 0;
    for (int x = 0; x < 256; ++x) differ += static_cast<float>(x * (1.0 / 255.0)) != static_cast<float>(x) / 255.0f;
    std::cout << "  info float64 multiply vs float32 divide differ for " << differ << " of 256 byte values (we do the multiply, like transformers)\n";
    io::Image px;
    px.width = 256; px.height = 1; px.channels = 3;
    px.pixels.resize(256 * 3);
    for (int x = 0; x < 256; ++x) for (int k = 0; k < 3; ++k) px.pixels[static_cast<size_t>(x) * 3 + static_cast<size_t>(k)] = static_cast<uint8_t>(x);
    io::ImageProcessorConfig c;
    c.do_resize = c.do_center_crop = c.do_normalize = false;
    const Tensor t = io::process_image(px, c);
    bool ok = t.shape() == std::vector<int64_t>({3, 1, 256});
    for (int x = 0; x < 256 && ok; ++x) ok = t[static_cast<size_t>(x)] == static_cast<float>(x * (1.0 / 255.0));
    check(ok, "rescale only: x * (1/255) in float64, rounded to float32");
  }

  std::cout << "[configs]\n";
  {
    bool found = false;
    const io::ImageProcessorConfig hub = io::read_image_processor_config((data / "clip_hub").string(), io::ProcessorFamily::Clip, 224, &found);
    const io::ImageProcessorConfig def = io::default_image_processor(io::ProcessorFamily::Clip, 224);
    check(found && hub.resize_shortest == 224 && hub.crop_height == 224 && hub.crop_width == 224 && hub.resample == io::Filter::Bicubic && hub.mean == def.mean && hub.std == def.std &&
              hub.do_center_crop && hub.do_normalize && hub.do_rescale && hub.rescale_factor == 1.0 / 255.0,
          "the real openai/clip-vit-base-patch32 preprocessor_config.json reads as the CLIP defaults (int size = shorter side)");
    found = true;
    const io::ImageProcessorConfig absent = io::read_image_processor_config((data / "clip_tokenizer").string(), io::ProcessorFamily::Clip, 224, &found);
    check(!found && absent.resize_shortest == 224, "no preprocessor_config.json: the defaults for the model's image size, found = false");
    const io::ImageProcessorConfig v = io::parse_image_processor_config("{\"size\": 224}", io::ProcessorFamily::Vit, 224);
    check(v.resize_height == 224 && v.resize_width == 224 && v.resize_shortest == 0, "ViT family: an int size means height = width");
    const io::ImageProcessorConfig n = io::parse_image_processor_config("{\"size\": 224, \"do_resize\": null, \"resample\": null}", io::ProcessorFamily::Clip, 32);
    check(n.resize_shortest == 224 && n.do_resize && n.resample == io::Filter::Bicubic, "null values keep the defaults");
    check(io::parse_image_processor_config("{}", io::ProcessorFamily::Vit, 64).mean == std::array<float, 3>({0.5f, 0.5f, 0.5f}), "ViT defaults: mean 0.5");
    const char* bad[] = {"[]", "{\"size\": 0}", "{\"size\": -3}", "{\"size\": 99999}", "{\"size\": 2.5}", "{\"size\": \"big\"}", "{\"size\": {\"longest_edge\": 100}}",
                         "{\"size\": {\"height\": 10}}", "{\"size\": {}}", "{\"crop_size\": {\"height\": 10}}", "{\"crop_size\": [1, 2]}", "{\"resample\": 6}", "{\"resample\": \"cubic\"}",
                         "{\"image_mean\": [0.5, 0.5]}", "{\"image_mean\": [\"a\", 1, 2]}", "{\"image_std\": [0, 1, 1]}", "{\"image_std\": 0}", "{\"rescale_factor\": 0}",
                         "{\"rescale_factor\": -1}", "{\"do_pad\": true}", "{\"do_resize\": 1}", "{\"do_normalize\": \"yes\"}", "{\"size\": ", "", "not json", "{\"size\": 1e400}"};
    int thrown = 0;
    for (const char* b : bad) thrown += throws([&] { io::parse_image_processor_config(b, io::ProcessorFamily::Clip, 224); });
    check(thrown == static_cast<int>(sizeof bad / sizeof bad[0]), "malformed or unsupported preprocessor_config.json files throw (" + std::to_string(thrown) + " of " + std::to_string(sizeof bad / sizeof bad[0]) + ")");
    check(throws([] { io::default_image_processor(io::ProcessorFamily::Clip, 0); }) && throws([] { io::default_image_processor(io::ProcessorFamily::Vit, 100000); }), "image sizes outside [1, 8192] are refused");
  }

  std::cout << "[hostile input]\n";
  {
    io::ImageProcessorConfig c = io::default_image_processor(io::ProcessorFamily::Clip, 224);
    io::Image sliver;
    sliver.width = 1; sliver.height = 20000; sliver.channels = 3;
    sliver.pixels.assign(static_cast<size_t>(20000) * 3, 128);
    // shorter side 1 -> 224, longer 20000 * 224 = 4.48M: transformers resizes to 224 x 4480000 (1 Gpx) and crops 224 x 224. Only the
    // crop is computed here, so this is processed in the memory of the crop (tests/test_vitclip_robust.cpp checks the pixels)
    check(!throws([&] { io::process_image(sliver, c); }) && io::process_image(sliver, c).shape() == std::vector<int64_t>({3, 224, 224}), "a 1 x 20000 sliver (resized to 224 x 4480000) gives a [3, 224, 224] tensor");
    io::Image absurd;
    absurd.width = 1; absurd.height = 10000000; absurd.channels = 3;
    absurd.pixels.assign(static_cast<size_t>(10000000) * 3, 128);
    check(throws([&] { io::process_image(absurd, c); }), "a 1 x 10 million sliver (resized side 2.24 billion: more than an int) is refused");
    io::Image empty;
    check(throws([&] { io::process_image(empty, c); }), "an empty image throws");
    io::Image bad_channels;
    bad_channels.width = bad_channels.height = 2; bad_channels.channels = 2; bad_channels.pixels.assign(8, 0);
    check(throws([&] { io::process_image(bad_channels, c); }), "a 2-channel image throws");
    io::Image short_pixels;
    short_pixels.width = short_pixels.height = 4; short_pixels.channels = 3; short_pixels.pixels.assign(10, 0);
    check(throws([&] { io::process_image(short_pixels, c); }), "a pixel buffer that is too small throws");
    // corrupt preprocessor_config.json files: parse or throw, never crash; whatever parses must give a bounded output size
    std::string seed = io::read_file((data / "clip_hub" / "preprocessor_config.json").string());
    std::mt19937 rng(7);
    int parsed = 0, rejected = 0;
    for (int i = 0; i < 3000; ++i) {
      std::string s = seed;
      const int edits = 1 + static_cast<int>(rng() % 4);
      for (int e = 0; e < edits; ++e) {
        const size_t at = rng() % s.size();
        switch (rng() % 4) {
          case 0: s[at] = static_cast<char>(rng() % 256); break;
          case 1: s.erase(at, 1 + rng() % 8); break;
          case 2: s.insert(at, std::string(1 + rng() % 6, "0123456789-e.\"[]{}tnf:,"[rng() % 23])); break;
          default: s.resize(at); break;
        }
        if (s.empty()) s = "x";
      }
      try {
        const io::ImageProcessorConfig p = io::parse_image_processor_config(s, io::ProcessorFamily::Clip, 224);
        const auto out = io::processor_output_size(640, 480, p);
        if (out.first < 1 || out.second < 1 || out.first > 8192 * 64 || out.second > 8192 * 64) { check(false, "unbounded output size"); break; }
        ++parsed;
      } catch (const std::exception&) {
        ++rejected;
      }
    }
    check(parsed + rejected == 3000, "3000 corrupted preprocessor_config.json: " + std::to_string(parsed) + " parsed, " + std::to_string(rejected) + " rejected, no crash");
  }

  std::cout << (g_fail ? "\nSOME IMAGE PROCESSOR TESTS FAILED\n" : "\nALL IMAGE PROCESSOR TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
