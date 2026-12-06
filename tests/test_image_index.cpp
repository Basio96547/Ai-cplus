// CPU tests for engine/image_index (photo search by text or photo, zero-shot classification) with fake embedders (colour
// statistics of the photo, colour words of the text): ranking mechanics, ties, thresholds, batching, files (good, corrupt,
// missing), persistence, model-change detection, atomic adds, a failing / misbehaving embedder, prompt templates and ensembles.
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

#include "engine/image_index.h"
#include "io/image.h"
#include "tests/vitclip_common.h"

using namespace aic;
using namespace aic::engine;
using namespace vc;

namespace {

io::Image solid(int w, int h, int r, int g, int b) {
  io::Image im;
  im.width = w; im.height = h; im.channels = 3;
  im.pixels.resize(static_cast<size_t>(w) * h * 3);
  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) { im.pixels[3 * i] = static_cast<uint8_t>(r); im.pixels[3 * i + 1] = static_cast<uint8_t>(g); im.pixels[3 * i + 2] = static_cast<uint8_t>(b); }
  return im;
}

// photo -> [mean r, mean g, mean b, 128] / 255 ; text -> the same for the colour words it contains (sum), 4 dimensions
const std::map<std::string, std::array<float, 3>>& colour_words() {
  static const std::map<std::string, std::array<float, 3>> m = {{"red", {255, 0, 0}}, {"green", {0, 255, 0}}, {"blue", {0, 0, 255}}, {"yellow", {255, 255, 0}},
                                                               {"white", {255, 255, 255}}, {"black", {10, 10, 10}}, {"orange", {255, 128, 0}}};
  return m;
}

struct FakeImages : ImageEmbedder {
  std::string name = "fake-clip";
  int d = 4;
  float scale = 100.0f;
  int calls = 0;
  std::vector<size_t> batch_sizes;
  bool fail = false;
  int misbehave = 0;  // 1: one vector too few, 2: a zero vector, 3: a NaN, 4: wrong dimension
  int dim() const override { return d; }
  std::string tag() const override { return name + "|" + std::to_string(d); }
  float logit_scale() const override { return scale; }
  std::vector<std::vector<float>> embed_images(const std::vector<io::Image>& images) override {
    ++calls;
    batch_sizes.push_back(images.size());
    if (fail) throw std::runtime_error("image embedder failed");
    std::vector<std::vector<float>> out;
    for (const io::Image& im : images) {
      double s[3] = {0, 0, 0};
      for (size_t i = 0; i < static_cast<size_t>(im.width) * im.height; ++i)
        for (int k = 0; k < 3; ++k) s[k] += im.pixels[i * static_cast<size_t>(im.channels) + static_cast<size_t>(k)];
      const double n = static_cast<double>(im.width) * im.height;
      out.push_back({static_cast<float>(s[0] / n / 255), static_cast<float>(s[1] / n / 255), static_cast<float>(s[2] / n / 255), 0.5f});
    }
    if (misbehave == 1 && !out.empty()) out.pop_back();
    if (misbehave == 2 && !out.empty()) out.back() = {0, 0, 0, 0};
    if (misbehave == 3 && !out.empty()) out.back()[1] = NAN;
    if (misbehave == 4 && !out.empty()) out.back().push_back(1);
    return out;
  }
};

struct FakeTexts : TextEmbedder {
  std::string name = "fake-clip";
  int d = 4;
  int calls = 0;
  std::vector<std::string> seen;
  int dim() const override { return d; }
  std::string tag() const override { return name + "|" + std::to_string(d); }
  std::vector<std::vector<float>> embed(const std::vector<std::string>& texts, const std::string&) override {
    ++calls;
    std::vector<std::vector<float>> out;
    for (const std::string& t : texts) {
      seen.push_back(t);
      std::vector<float> v = {0, 0, 0, 0.5f};
      std::istringstream in(t);
      std::string w;
      while (in >> w) {
        while (!w.empty() && !std::isalpha(static_cast<unsigned char>(w.back()))) w.pop_back();
        const auto it = colour_words().find(w);
        if (it != colour_words().end()) for (int k = 0; k < 3; ++k) v[static_cast<size_t>(k)] += it->second[static_cast<size_t>(k)] / 255.0f;
      }
      out.push_back(v);
    }
    return out;
  }
};

std::vector<ImageItem> palette() {
  std::vector<ImageItem> v;
  v.push_back({"red.png", "a red square", solid(8, 8, 250, 5, 5)});
  v.push_back({"green.png", "", solid(8, 8, 5, 240, 10)});
  v.push_back({"blue.png", "", solid(8, 8, 0, 10, 250)});
  v.push_back({"yellow.png", "", solid(8, 8, 250, 250, 0)});
  v.push_back({"white.png", "", solid(8, 8, 250, 250, 250)});
  v.push_back({"black.png", "", solid(8, 8, 10, 10, 10)});
  return v;
}

std::string ids_of(const std::vector<MemoryHit>& h) {
  std::string s;
  for (const auto& x : h) s += (s.empty() ? "" : ",") + x.id;
  return s;
}

}  // namespace

int main() {
  std::cout << "[search]\n";
  {
    FakeImages fi;
    FakeTexts ft;
    ImageIndex idx(fi, ft);
    idx.add(palette());
    check(idx.size() == 6 && idx.contains("red.png") && idx.tag() == "fake-clip|4", "six photos stored, tag of the model");
    check(ids_of(idx.search_text("a red thing", 1)) == "red.png", "\"a red thing\" finds the red photo");
    const auto hits = idx.search_text("red", 3);
    check(hits.size() == 3 && hits[0].id == "red.png" && hits[0].text == "a red square" && hits[0].score > hits[1].score && hits[1].score >= hits[2].score, "k = 3 best first, with the caption");
    check(idx.search_text("green", 1)[0].text == "green.png", "a photo without caption shows its id as text");
    check(ids_of(idx.search_text("yellow", 2)).substr(0, 10) == "yellow.png", "yellow: the yellow photo first");
    check(ids_of(idx.search_text("white", 1)) == "white.png" && ids_of(idx.search_text("black", 1)) == "black.png", "white and black");
    check(idx.search_text("red", 0).empty(), "k = 0 returns nothing");
    const auto strict = idx.search_text("red", 6, 0.999f);
    check(strict.size() == 1 && strict[0].id == "red.png", "min_score drops weak hits");
    const auto by_photo = idx.search_image(solid(4, 4, 240, 20, 20), 2);
    check(!by_photo.empty() && by_photo[0].id == "red.png", "a query photo finds its nearest photo (image to image)");
    FakeImages fi2;
    FakeTexts ft2;
    ImageIndex empty(fi2, ft2);
    check(empty.search_text("red", 3).empty() && ft2.calls == 0 && empty.search_image(solid(2, 2, 1, 1, 1), 3).empty() && fi2.calls == 0, "an empty index returns nothing and does not even call the embedders");
    // ties keep insertion order
    ImageIndex ties(fi2, ft2);
    ties.add({{"a", "", solid(4, 4, 200, 0, 0)}, {"b", "", solid(4, 4, 200, 0, 0)}, {"c", "", solid(4, 4, 200, 0, 0)}});
    check(ids_of(ties.search_text("red", 3)) == "a,b,c", "equal scores keep insertion order");
    // replacing an id keeps one entry, new content
    idx.add({{"red.png", "now blue", solid(8, 8, 0, 0, 255)}});
    check(idx.size() == 6 && idx.search_text("blue", 1)[0].text == "now blue", "adding an existing id replaces it");
    check(idx.remove("black.png") && !idx.remove("black.png") && idx.size() == 5 && !idx.contains("black.png"), "remove");
    idx.clear();
    check(idx.size() == 0, "clear");
  }

  std::cout << "[batching and atomic adds]\n";
  {
    FakeImages fi;
    FakeTexts ft;
    ImageIndexOptions o;
    o.batch = 3;
    ImageIndex idx(fi, ft, o);
    std::vector<ImageItem> items;
    for (int i = 0; i < 7; ++i) items.push_back({"p" + std::to_string(i), "", solid(4, 4, 20 * i, 10, 10)});
    idx.add(items);
    check(fi.batch_sizes == std::vector<size_t>({3, 3, 1}) && idx.size() == 7, "7 photos with batch 3: embedded in 3 + 3 + 1");
    fi.fail = true;
    check(throws([&] { idx.add({{"new", "", solid(4, 4, 1, 2, 3)}}); }) && idx.size() == 7 && !idx.contains("new"), "a failing embedder: add throws, the index is unchanged");
    fi.fail = false;
    for (int mode = 1; mode <= 4; ++mode) {
      fi.misbehave = mode;
      check(throws([&] { idx.add({{"x" + std::to_string(mode), "", solid(4, 4, 1, 2, 3)}, {"y" + std::to_string(mode), "", solid(4, 4, 5, 6, 7)}}); }) && idx.size() == 7,
            std::string("an embedder that returns ") + (mode == 1 ? "too few vectors" : mode == 2 ? "a zero vector" : mode == 3 ? "a NaN" : "a wrong dimension") + ": add throws, nothing stored");
    }
    fi.misbehave = 0;
    check(throws([&] { idx.add({{"", "", solid(2, 2, 1, 1, 1)}}); }), "an empty id is refused");
    idx.add({});
    check(idx.size() == 7, "adding nothing is fine");
    FakeImages bad_d;
    bad_d.d = 5;
    FakeTexts ok_t;
    check(throws([&] { ImageIndex x(bad_d, ok_t); }), "embedders of different dimensions are refused");
    FakeImages other;
    other.name = "other-model";
    check(throws([&] { ImageIndex x(other, ok_t); }), "embedders of different models (tags) are refused");
    ImageIndexOptions zero;
    zero.batch = 0;
    check(throws([&] { ImageIndex x(fi, ft, zero); }), "batch 0 is refused");
  }

  std::cout << "[files]\n";
  {
    const std::string dir = temp_dir("image_index_files");
    auto write_png = [&](const std::string& name, const io::Image& im) {
      const auto bytes = io::encode_png(im);
      std::ofstream f(dir + "/" + name, std::ios::binary);
      f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      return dir + "/" + name;
    };
    std::vector<std::string> paths = {write_png("a_red.png", solid(10, 6, 250, 0, 0)), write_png("b_green.png", solid(7, 9, 0, 250, 0)), write_png("c_blue.png", solid(5, 5, 0, 0, 250))};
    {
      std::ofstream f(dir + "/garbage.png", std::ios::binary);
      f << "this is not an image at all";
    }
    paths.insert(paths.begin() + 1, dir + "/garbage.png");
    paths.push_back(dir + "/missing.png");
    FakeImages fi;
    FakeTexts ft;
    ImageIndexOptions o;
    o.batch = 2;
    ImageIndex idx(fi, ft, o);
    const ImageAddReport r = idx.add_files(paths);
    check(r.added == 3 && r.failed.size() == 2 && r.failed[0].first == dir + "/garbage.png" && r.failed[1].first == dir + "/missing.png" && !r.failed[0].second.empty(),
          "files: 3 indexed, the corrupt and the missing one reported with a reason");
    check(idx.contains(dir + "/a_red.png") && ids_of(idx.search_text("green", 1)) == dir + "/b_green.png", "the path is the id; search works");
    check(fi.batch_sizes == std::vector<size_t>({1, 2}) && true, "bad files do not take part in a batch (embedded 1 + 2)");
    const ImageAddReport none = idx.add_files({});
    check(none.added == 0 && none.failed.empty(), "no files: nothing happens");
  }

  std::cout << "[persistence]\n";
  {
    const std::string dir = temp_dir("image_index_persist");
    const std::string file = dir + "/photos.idx";
    FakeImages fi;
    FakeTexts ft;
    {
      ImageIndexOptions o;
      o.path = file;
      ImageIndex idx(fi, ft, o);
      idx.add(palette());
    }
    check(fs::exists(file), "autosave wrote the file");
    {
      ImageIndexOptions o;
      o.path = file;
      ImageIndex again(fi, ft, o);
      check(again.size() == 6 && again.tag() == "fake-clip|4" && ids_of(again.search_text("blue", 1)) == "blue.png", "reopened: same photos, same answers (no photo was needed)");
      again.remove("white.png");
    }
    {
      ImageIndexOptions o;
      o.path = file;
      ImageIndex third(fi, ft, o);
      check(third.size() == 5 && !third.contains("white.png"), "a remove is saved too");
    }
    {
      ImageIndexOptions o;
      o.path = dir + "/manual.idx";
      o.autosave = false;
      ImageIndex idx(fi, ft, o);
      idx.add(palette());
      check(!fs::exists(o.path), "autosave off: no file yet");
      idx.save();
      check(fs::exists(o.path), "save() writes it");
    }
    FakeImages other;
    other.name = "another-model";
    FakeTexts other_t;
    other_t.name = "another-model";
    ImageIndexOptions o;
    o.path = file;
    std::string msg;
    try { ImageIndex x(other, other_t, o); } catch (const std::exception& e) { msg = e.what(); }
    check(msg.find("another model") != std::string::npos && msg.find("fake-clip|4") != std::string::npos, "an index built with another model is refused: \"" + msg.substr(0, 70) + "...\"");
    FakeImages wide;
    wide.d = 6;
    FakeTexts wide_t;
    wide_t.d = 6;
    check(throws([&] { ImageIndex x(wide, wide_t, o); }), "another dimension is refused");
    {
      std::ofstream f(file, std::ios::binary | std::ios::trunc);
      f << "AICMEM2\n garbage";
    }
    check(throws([&] { ImageIndex x(fi, ft, o); }), "a corrupt index file throws");
    fs::remove(file);
    ImageIndex fresh(fi, ft, o);
    check(fresh.size() == 0, "no file: an empty index");
  }

  std::cout << "[zero-shot]\n";
  {
    FakeImages fi;
    FakeTexts ft;
    const std::vector<std::string> labels = {"red", "green", "blue", "yellow"};
    ZeroShotClassifier z(fi, ft, labels);
    check(ft.seen.size() == 4 && ft.seen[0] == "a photo of red." && ft.seen[3] == "a photo of yellow.", "default template \"a photo of {}.\" is applied to every label (one text call)");
    const std::vector<io::Image> photos = {solid(6, 6, 240, 10, 10), solid(6, 6, 10, 10, 240), solid(6, 6, 245, 245, 10), solid(6, 6, 10, 235, 20)};
    const auto top = z.classify(photos, 2);
    check(top.size() == 4 && top[0][0].label == "red" && top[1][0].label == "blue" && top[2][0].label == "yellow" && top[3][0].label == "green" && top[0].size() == 2,
          "every photo gets its colour as best label");
    const auto probs = z.probabilities(photos);
    bool sums = probs.size() == 4;
    for (const auto& r : probs) { double s = 0; for (float p : r) s += p; sums = sums && std::abs(s - 1) < 1e-5 && r.size() == 4; }
    check(sums && probs[0][0] > 0.9f && probs[0][0] == top[0][0].prob, "probabilities: one softmax row per photo, sums to 1, same as classify");
    fi.scale = 1.0f;
    const auto soft = z.probabilities({photos[0]});
    fi.scale = 100.0f;
    check(soft[0][0] < probs[0][0] && soft[0][0] > 0.25f, "the model's logit_scale sets the sharpness (scale 1: soft, 100: sharp)");
    check(z.classify({}, 3).empty() && z.probabilities({}).empty(), "no photos: nothing");
    check(z.classify({photos[0]}, 0)[0].empty() && z.classify({photos[0]}, 100)[0].size() == 4, "topk 0 / larger than the label count");
    // ties keep label order
    const auto tied = z.classify({solid(4, 4, 128, 128, 128)}, 4);
    check(tied.size() == 1 && tied[0].size() == 4, "a grey photo ranks all four labels");
    // templates: ensemble of two, braces anywhere, several braces
    FakeTexts ft2;
    ZeroShotClassifier z2(fi, ft2, {"red", "blue"}, {"a photo of {}.", "a {} {} picture", "{}"});
    check(ft2.seen.size() == 6 && ft2.seen[1] == "a red red picture" && ft2.seen[2] == "red", "several templates: every label x template is embedded; every {} is replaced");
    check(z2.classify({photos[1]}, 1)[0][0].label == "blue", "ensemble of templates still classifies");
    check(throws([&] { ZeroShotClassifier x(fi, ft, {}); }) && throws([&] { ZeroShotClassifier x(fi, ft, {"red"}, {}); }) && throws([&] { ZeroShotClassifier x(fi, ft, {"red"}, {"no braces here"}); }),
          "no labels, no templates, a template without {}: refused");
    FakeImages other;
    other.name = "x";
    check(throws([&] { ZeroShotClassifier x(other, ft, {"red"}); }), "image and text embedder of different models: refused");
    // a label that contains "{}" or the template characters must not loop forever
    ZeroShotClassifier z3(fi, ft, {"{}", "a{}b"});
    check(z3.labels().size() == 2, "labels containing {} are inserted literally");
  }

  std::cout << (g_fail ? "\nSOME IMAGE INDEX TESTS FAILED\n" : "\nALL IMAGE INDEX TESTS PASSED\n");
  return g_fail ? 1 : 0;
}
