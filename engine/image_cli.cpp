#include "engine/image_cli.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>

#include "engine/graph_runner_gpu.h"
#include "engine/image_embed.h"
#include "engine/image_index.h"
#include "engine/runner.h"
#include "engine/vit_classify.h"
#include "io/image_decode.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

struct Opts {
  const std::map<std::string, std::string>& kv;
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  // Numbers are validated: a typo ("--k five") is an error, not a silent 0.
  double num(const std::string& k, double d, double lo, double hi) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v) || v < lo || v > hi) {
      char b[96];
      std::snprintf(b, sizeof b, " must be a number between %g and %g, not \"", lo, hi);
      throw std::runtime_error("--" + k + b + it->second + "\"");
    }
    return v;
  }
  size_t count(const std::string& k, size_t d, size_t lo, size_t hi) const { return static_cast<size_t>(num(k, static_cast<double>(d), static_cast<double>(lo), static_cast<double>(hi))); }
};

struct Backend {
  std::unique_ptr<Session> session;  // the factory keeps a reference to it
  RunnerFactory factory;
  std::string name;
};

bool open_backend(const Opts& o, Backend& b) {
  const std::string dev = o.str("device", "gpu");
  if (dev == "cpu") {
    b.factory = cpu_runner_factory();
    b.name = "cpu (reference executor)";
    return true;
  }
  if (dev != "gpu") throw std::runtime_error("--device must be gpu or cpu");
  const double share = o.num("gpu-share", 0.75, 0.05, 1.0), slice = o.num("slice-ms", 6.0, 0.5, 1000.0);
  try {
    b.session = std::make_unique<Session>(open_session(share, slice));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "no OpenCL device: %s\n", e.what());
    return false;
  }
  b.factory = gpu_runner_factory(*b.session);
  b.name = b.session->dev->name();
  return true;
}

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_photo_name(const fs::path& p) {
  const std::string e = lower(p.extension().string());
  return e == ".png" || e == ".bmp" || e == ".ppm" || e == ".pgm" || e == ".pnm" || e == ".jpg" || e == ".jpeg";
}

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<std::string> out;
  std::string l;
  while (std::getline(f, l)) {
    if (out.empty() && l.rfind("\xEF\xBB\xBF", 0) == 0) l.erase(0, 3);
    while (!l.empty() && (l.back() == '\r' || l.back() == '\n')) l.pop_back();
    if (!l.empty()) out.push_back(l);
  }
  return out;
}

// A file, or a folder (its PNG / BMP / PNM / JPEG files, sorted by name, not recursive).
void add_photo_path(const std::string& path, std::vector<std::string>& out) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(path, ec))
      if (e.is_regular_file(ec) && is_photo_name(e.path())) names.push_back(e.path().string());
    if (ec) throw std::runtime_error("cannot list " + path + ": " + ec.message());
    std::sort(names.begin(), names.end());
    out.insert(out.end(), names.begin(), names.end());
  } else {
    if (!fs::exists(path, ec)) throw std::runtime_error("no such file or folder: " + path);
    out.push_back(path);
  }
}

// --image FILE|DIR (also --dir) and --list FILE (one path per line)
std::vector<std::string> photo_paths(const Opts& o, const char* key = "image", const char* list_key = "list") {
  std::vector<std::string> out;
  if (o.has(key)) add_photo_path(o.str(key), out);
  if (std::string(key) == "image" && o.has("dir")) add_photo_path(o.str("dir"), out);
  if (o.has(list_key)) for (const std::string& l : read_lines(o.str(list_key))) add_photo_path(l, out);
  return out;
}

std::string json_str(const std::string& s) {
  std::string r = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { r += '\\'; r += static_cast<char>(c); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); r += b; }
    else r += static_cast<char>(c);
  }
  return r + "\"";
}

std::string json_vec(const std::vector<float>& v) {
  std::string r = "[";
  for (size_t k = 0; k < v.size(); ++k) { char b[40]; std::snprintf(b, sizeof b, "%.9g", static_cast<double>(v[k])); r += (k ? "," : "") + std::string(b); }
  return r + "]";
}

void write_text_file(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << text;
  if (!f) throw std::runtime_error("writing " + path + " failed");
}

std::string head(const std::vector<float>& v, size_t n = 6) {
  std::string s = "[";
  for (size_t k = 0; k < n && k < v.size(); ++k) { char b[24]; std::snprintf(b, sizeof b, "%s%.4f", k ? ", " : "", static_cast<double>(v[k])); s += b; }
  return s + (v.size() > n ? ", ...]" : "]");
}

double cosine(const std::vector<float>& x, const std::vector<float>& y) {
  double d = 0, nx = 0, ny = 0;
  for (size_t i = 0; i < x.size(); ++i) { d += static_cast<double>(x[i]) * y[i]; nx += static_cast<double>(x[i]) * x[i]; ny += static_cast<double>(y[i]) * y[i]; }
  return nx > 0 && ny > 0 ? d / std::sqrt(nx * ny) : 0;
}

void print_cosines(const std::vector<std::vector<float>>& v) {
  if (v.size() < 2 || v.size() > 8) return;
  std::printf("cosine similarity:\n");
  for (size_t i = 0; i < v.size(); ++i) {
    for (size_t k = 0; k < v.size(); ++k) std::printf(" %6.3f", cosine(v[i], v[k]));
    std::printf("\n");
  }
}

// At most `n` bytes without cutting a UTF-8 character in two (labels may be Arabic, Chinese ...).
std::string cut_utf8(const std::string& s, size_t n) {
  if (s.size() <= n) return s;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n);
}

std::string base_name(const std::string& p) {
  const std::string n = fs::path(p).filename().string();
  return n.empty() ? p : n;
}

ClipOptions clip_options(const Opts& o) {
  ClipOptions c;
  c.image_batch = static_cast<int>(o.count("batch", static_cast<size_t>(c.image_batch), 0, 64));  // 0 = automatic (rows a multiple of 8: fp16 weights on the device)
  c.normalize = o.num("normalize", 1, 0, 1) != 0;
  return c;
}

void print_run_header(const Backend& b, const ClipEmbedder& e, double load_s) {
  std::printf("device: %s\n", b.name.c_str());
  std::printf("model: %s, dimension %d, image %d px (%d photos per run), text up to %d tokens%s; loaded in %.2fs\n", e.tag().c_str(), e.dim(), e.config().vision.image, e.image_batch(),
              e.config().text.max_pos, e.processor_from_file() ? "" : " (no preprocessor_config.json: OpenAI defaults)", load_s);
}

void print_footer() { std::printf("peak memory: %.0f MB\n", peak_rss_mb()); }

// Decodes `paths` chunk by chunk (bounds the memory of decoded photos) and embeds them; unreadable files and photos the image
// processor refuses are reported and skipped.
struct Embedded {
  std::vector<std::string> paths;
  std::vector<std::vector<float>> vecs;
  std::vector<std::pair<std::string, std::string>> failed;
  double decode_s = 0, embed_s = 0;
};

Embedded embed_photo_files(ImageEmbedder& e, const std::vector<std::string>& paths, size_t chunk) {
  Embedded r;
  for (size_t at = 0; at < paths.size(); at += chunk) {
    std::vector<io::Image> imgs;
    std::vector<std::string> ok;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = at; i < std::min(paths.size(), at + chunk); ++i) {
      try { imgs.push_back(io::decode_image_file(paths[i])); ok.push_back(paths[i]); }
      catch (const std::exception& ex) { r.failed.emplace_back(paths[i], ex.what()); }
    }
    r.decode_s += seconds_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    auto v = run_without_rejected(imgs, ok, r.failed, [&](const std::vector<io::Image>& part) { return e.embed_images(part); });
    r.embed_s += seconds_since(t1);
    for (size_t i = 0; i < v.size(); ++i) { r.paths.push_back(ok[i]); r.vecs.push_back(std::move(v[i])); }
  }
  return r;
}

void report_failed(const std::vector<std::pair<std::string, std::string>>& failed) {
  for (const auto& f : failed) std::fprintf(stderr, "skipped %s: %s\n", f.first.c_str(), f.second.c_str());
}

// ---- clip-embed-image -------------------------------------------------------------------------------------------
int cmd_clip_embed_image(const Opts& o) {
  const std::vector<std::string> paths = photo_paths(o);
  if (paths.empty()) throw std::runtime_error("give --image FILE|DIR (or --dir DIR, or --list FILE with one path per line)");
  Backend b;
  if (!open_backend(o, b)) return 2;
  const auto t0 = std::chrono::steady_clock::now();
  ClipEmbedder e(b.factory, o.str("model"), clip_options(o));
  print_run_header(b, e, seconds_since(t0));
  Embedded r = embed_photo_files(e, paths, static_cast<size_t>(e.image_batch()));
  report_failed(r.failed);
  if (r.vecs.empty()) throw std::runtime_error("none of the " + std::to_string(paths.size()) + " files could be read as a photo");
  std::printf("%zu photos embedded in %.2fs (%.2f photos/s; decoding %.2fs; the first run includes kernel compilation)\n", r.vecs.size(), r.embed_s,
              static_cast<double>(r.vecs.size()) / std::max(r.embed_s, 1e-9), r.decode_s);
  for (size_t i = 0; i < r.vecs.size() && i < 20; ++i) std::printf("[%zu] %s\n     %s\n", i, base_name(r.paths[i]).c_str(), head(r.vecs[i]).c_str());
  print_cosines(r.vecs);
  if (o.has("out")) {
    std::string j = "{\"model\":" + json_str(e.tag()) + ",\"dim\":" + std::to_string(e.dim()) + ",\"files\":[";
    for (size_t i = 0; i < r.paths.size(); ++i) j += (i ? "," : "") + json_str(r.paths[i]);
    j += "],\"vectors\":[";
    for (size_t i = 0; i < r.vecs.size(); ++i) j += (i ? "," : "") + json_vec(r.vecs[i]);
    write_text_file(o.str("out"), j + "]}\n");
    std::printf("vectors written to %s\n", o.str("out").c_str());
  }
  print_footer();
  return 0;
}

// ---- clip-embed-text --------------------------------------------------------------------------------------------
std::vector<std::string> query_texts(const Opts& o, const char* text_key, const char* file_key) {
  std::vector<std::string> t;
  if (o.has(text_key)) t.push_back(o.str(text_key));
  if (o.has(file_key)) for (const std::string& l : read_lines(o.str(file_key))) t.push_back(l);
  return t;
}

int cmd_clip_embed_text(const Opts& o) {
  const std::vector<std::string> texts = query_texts(o, "text", "file");
  if (texts.empty()) throw std::runtime_error("give --text TEXT or --file FILE (one text per line)");
  Backend b;
  if (!open_backend(o, b)) return 2;
  const auto t0 = std::chrono::steady_clock::now();
  ClipEmbedder e(b.factory, o.str("model"), clip_options(o));
  print_run_header(b, e, seconds_since(t0));
  const auto t1 = std::chrono::steady_clock::now();
  const auto v = e.embed(texts, "");
  std::printf("%zu texts embedded in %.2fs (the first run includes kernel compilation)\n", texts.size(), seconds_since(t1));
  for (size_t i = 0; i < v.size() && i < 20; ++i) std::printf("[%zu] %s\n     %s\n", i, cut_utf8(texts[i], 60).c_str(), head(v[i]).c_str());
  print_cosines(v);
  if (o.has("out")) {
    std::string j = "{\"model\":" + json_str(e.tag()) + ",\"dim\":" + std::to_string(e.dim()) + ",\"texts\":[";
    for (size_t i = 0; i < texts.size(); ++i) j += (i ? "," : "") + json_str(texts[i]);
    j += "],\"vectors\":[";
    for (size_t i = 0; i < v.size(); ++i) j += (i ? "," : "") + json_vec(v[i]);
    write_text_file(o.str("out"), j + "]}\n");
    std::printf("vectors written to %s\n", o.str("out").c_str());
  }
  print_footer();
  return 0;
}

// ---- clip-search ------------------------------------------------------------------------------------------------
std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t at = 0;
  while (at <= s.size()) {
    size_t e = s.find(sep, at);
    if (e == std::string::npos) e = s.size();
    std::string part = s.substr(at, e - at);
    const size_t a = part.find_first_not_of(" \t"), z = part.find_last_not_of(" \t");
    if (a != std::string::npos) out.push_back(part.substr(a, z - a + 1));
    at = e + 1;
  }
  return out;
}

void print_hits(const std::string& what, const std::vector<MemoryHit>& hits, size_t total, double seconds) {
  std::printf("%s: %zu of %zu photos, %.0f ms\n", what.c_str(), hits.size(), total, 1000 * seconds);
  for (const auto& h : hits) {
    const bool same = h.text == h.id;
    std::printf("  %.3f  %s%s%s\n", static_cast<double>(h.score), h.id.c_str(), same ? "" : "  ", same ? "" : cut_utf8(h.text, 80).c_str());
  }
}

int cmd_clip_search(const Opts& o) {
  const std::vector<std::string> to_add = [&] {
    std::vector<std::string> v;
    if (o.has("add")) add_photo_path(o.str("add"), v);
    if (o.has("add-list")) for (const std::string& l : read_lines(o.str("add-list"))) add_photo_path(l, v);
    return v;
  }();
  const std::vector<std::string> queries = query_texts(o, "query", "queries-file");
  const bool by_photo = o.has("query-image"), classify = o.has("classify"), classify_stored = o.num("classify-index", 0, 0, 1) != 0;
  if (to_add.empty() && queries.empty() && !by_photo && !classify && !classify_stored)
    throw std::runtime_error("nothing to do: give --add FILE|DIR, --query TEXT (or --queries-file FILE), --query-image FILE, --classify FILE|DIR --labels a,b,c or --classify-index 1 --labels a,b,c");
  std::vector<std::string> labels;
  if (classify || classify_stored) {
    if (o.has("labels")) labels = split(o.str("labels"), ',');
    if (o.has("labels-file")) for (const std::string& l : read_lines(o.str("labels-file"))) labels.push_back(l);
    if (labels.empty()) throw std::runtime_error("--classify and --classify-index need --labels a,b,c (or --labels-file FILE, one label per line)");
  }
  std::vector<std::string> templates = split(o.str("template", "a photo of {}."), '|');
  const size_t k = o.count("k", 5, 1, 100000), topk = o.count("topk", 3, 1, 1000);
  const float min_score = static_cast<float>(o.num("min-score", -2, -2, 1));

  Backend b;
  if (!open_backend(o, b)) return 2;
  const auto t0 = std::chrono::steady_clock::now();
  ClipEmbedder e(b.factory, o.str("model"), clip_options(o));
  print_run_header(b, e, seconds_since(t0));
  if ((!queries.empty() || classify || classify_stored) && !e.has_tokenizer()) throw std::runtime_error("text queries need the tokenizer files in the model folder (vocab.json + merges.txt, or tokenizer.json)");

  ImageIndexOptions io_opt;
  io_opt.path = o.str("index");
  io_opt.batch = static_cast<size_t>(e.image_batch());
  ImageIndex index(e, e, io_opt);
  if (!io_opt.path.empty()) std::printf("index %s: %zu photos before this run\n", io_opt.path.c_str(), index.size());

  const size_t size_before = index.size();
  if (!to_add.empty()) {
    const bool reindex = o.num("reindex", 0, 0, 1) != 0;
    std::vector<std::string> fresh;
    for (const std::string& p : to_add) if (reindex || !index.contains(p)) fresh.push_back(p);
    if (fresh.size() < to_add.size()) std::printf("%zu photos are in the index already and are not embedded again (--reindex 1 embeds them again)\n", to_add.size() - fresh.size());
    if (!fresh.empty()) {
      const auto t1 = std::chrono::steady_clock::now();
      ImageAddReport rep;
      try {
        rep = index.add_files(fresh);
      } catch (const std::exception& ex) {  // the model run failed: the batches before it are stored (and saved, with --index)
        std::fprintf(stderr, "stopped after %zu of %zu new photos: %s\n", index.size() - size_before, fresh.size(), ex.what());
        if (!io_opt.path.empty()) std::fprintf(stderr, "the %zu photos embedded so far are saved in %s: run the same command again to go on with the rest\n", index.size() - size_before, io_opt.path.c_str());
        throw;
      }
      const double s = seconds_since(t1);
      report_failed(rep.failed);
      std::printf("%zu photos added in %.2fs (%.2f photos/s including decoding and the first kernel compilation); the index holds %zu photos\n", rep.added, s,
                  static_cast<double>(rep.added) / std::max(s, 1e-9), index.size());
    }
  }

  for (const std::string& q : queries) {
    const auto t1 = std::chrono::steady_clock::now();
    const auto hits = index.search_text(q, k, min_score);
    print_hits("query \"" + q + "\"", hits, index.size(), seconds_since(t1));
  }
  if (!queries.empty() && index.size() == 0) std::printf("the index is empty: add photos with --add FILE|DIR\n");
  if (by_photo) {
    const io::Image q = io::decode_image_file(o.str("query-image"));
    const auto t1 = std::chrono::steady_clock::now();
    const auto hits = index.search_image(q, k, min_score);
    print_hits("photo " + base_name(o.str("query-image")), hits, index.size(), seconds_since(t1));
  }
  if (classify_stored) {
    // the photos of the index, from the vectors it keeps: no photo is decoded or embedded again
    ZeroShotClassifier z(e, e, labels, templates);
    const size_t n = index.size(), show = o.count("classify-lines", 20, 0, 1000000);
    std::printf("zero-shot over %zu labels (template%s: %s), the %zu photos of the index (stored vectors, nothing is embedded again)\n", labels.size(), templates.size() > 1 ? "s" : "",
                o.str("template", "a photo of {}.").c_str(), n);
    if (n == 0) std::printf("the index is empty: add photos with --add FILE|DIR\n");
    const std::vector<std::string> ids = index.ids();
    std::vector<size_t> wins(labels.size(), 0);
    for (size_t at = 0; at < n; at += 256) {
      std::vector<std::vector<float>> vecs;
      for (size_t i = at; i < std::min(n, at + 256); ++i) vecs.push_back(index.vector_at(i));
      const auto res = z.classify_vectors(vecs, topk);
      for (size_t i = 0; i < res.size(); ++i) {
        if (!res[i].empty()) ++wins[res[i][0].index];
        if (at + i >= show) continue;
        std::printf("  %s:", base_name(ids[at + i]).c_str());
        for (const auto& sc : res[i]) std::printf("  %s %.1f%%", cut_utf8(sc.label, 40).c_str(), 100.0 * static_cast<double>(sc.prob));
        std::printf("\n");
      }
    }
    if (n > show) std::printf("  ... %zu more photos (--classify-lines N shows more)\n", n - show);
    if (n > 0) {
      std::printf("best label of each photo:");
      for (size_t l = 0; l < labels.size(); ++l) if (wins[l]) std::printf("  %s %zu", cut_utf8(labels[l], 40).c_str(), wins[l]);
      std::printf("\n");
    }
  }
  if (classify) {
    std::vector<std::string> paths;
    add_photo_path(o.str("classify"), paths);
    ZeroShotClassifier z(e, e, labels, templates);
    std::printf("zero-shot over %zu labels (template%s: %s), %zu photos\n", labels.size(), templates.size() > 1 ? "s" : "", o.str("template", "a photo of {}.").c_str(), paths.size());
    const size_t chunk = io_opt.batch;  // decode a few photos at a time: a big folder never sits in memory as decoded pixels
    double classify_s = 0;
    for (size_t at = 0; at < paths.size(); at += chunk) {
      std::vector<io::Image> imgs;
      std::vector<std::string> ok;
      std::vector<std::pair<std::string, std::string>> failed;
      for (size_t i = at; i < std::min(paths.size(), at + chunk); ++i) {
        try { imgs.push_back(io::decode_image_file(paths[i])); ok.push_back(paths[i]); }
        catch (const std::exception& ex) { failed.emplace_back(paths[i], ex.what()); }
      }
      const auto t1 = std::chrono::steady_clock::now();
      const auto res = run_without_rejected(imgs, ok, failed, [&](const std::vector<io::Image>& part) { return z.classify(part, topk); });
      classify_s += seconds_since(t1);
      report_failed(failed);
      for (size_t i = 0; i < res.size(); ++i) {
        std::printf("  %s:", base_name(ok[i]).c_str());
        for (const auto& s : res[i]) std::printf("  %s %.1f%%", cut_utf8(s.label, 40).c_str(), 100.0 * static_cast<double>(s.prob));
        std::printf("\n");
      }
    }
    std::printf("zero-shot: %.2fs for the embedding of %zu photos (decoding not counted)\n", classify_s, paths.size());
  }
  print_footer();
  return 0;
}

// ---- vit-predict ------------------------------------------------------------------------------------------------
int cmd_vit_predict(const Opts& o) {
  const std::vector<std::string> paths = photo_paths(o);
  if (paths.empty()) throw std::runtime_error("give --image FILE|DIR (or --dir DIR, or --list FILE with one path per line)");
  const size_t topk = o.count("topk", 5, 1, 1000);
  VitOptions vo;
  vo.batch = static_cast<int>(o.count("batch", static_cast<size_t>(vo.batch), 0, 64));  // 0 = automatic (rows a multiple of 8: fp16 weights on the device)
  Backend b;
  if (!open_backend(o, b)) return 2;
  const auto t0 = std::chrono::steady_clock::now();
  VitClassifier c(b.factory, o.str("model"), vo);
  std::printf("device: %s\n", b.name.c_str());
  std::printf("model: %s, %d labels%s, %d photos per run; loaded in %.2fs\n", c.tag().c_str(), c.has_classifier() ? c.config().num_labels : 0,
              c.has_classifier() ? "" : " (no classifier head: printing image features)", c.batch(), seconds_since(t0));
  const size_t chunk = static_cast<size_t>(c.batch());
  std::vector<std::string> done;
  std::vector<std::vector<VitPrediction>> preds;
  std::vector<std::vector<float>> feats;
  std::vector<std::pair<std::string, std::string>> failed;
  double decode_s = 0, run_s = 0;
  for (size_t at = 0; at < paths.size(); at += chunk) {
    std::vector<io::Image> imgs;
    std::vector<std::string> ok;
    const auto t1 = std::chrono::steady_clock::now();
    for (size_t i = at; i < std::min(paths.size(), at + chunk); ++i) {
      try { imgs.push_back(io::decode_image_file(paths[i])); ok.push_back(paths[i]); }
      catch (const std::exception& ex) { failed.emplace_back(paths[i], ex.what()); }
    }
    decode_s += seconds_since(t1);
    const auto t2 = std::chrono::steady_clock::now();
    if (c.has_classifier()) {
      auto p = run_without_rejected(imgs, ok, failed, [&](const std::vector<io::Image>& part) { return c.predict(part, topk); });
      for (auto& x : p) preds.push_back(std::move(x));
    } else {
      auto f = run_without_rejected(imgs, ok, failed, [&](const std::vector<io::Image>& part) { return c.features(part); });
      for (auto& x : f) feats.push_back(std::move(x));
    }
    run_s += seconds_since(t2);
    for (auto& p : ok) done.push_back(std::move(p));
  }
  report_failed(failed);
  if (done.empty()) throw std::runtime_error("none of the " + std::to_string(paths.size()) + " files could be read as a photo");
  std::printf("%zu photos in %.2fs (%.2f photos/s; decoding %.2fs; the first run includes kernel compilation)\n", done.size(), run_s, static_cast<double>(done.size()) / std::max(run_s, 1e-9), decode_s);
  std::string j = "{\"model\":" + json_str(c.tag()) + ",\"results\":[";
  for (size_t i = 0; i < done.size(); ++i) {
    std::printf("%s\n", base_name(done[i]).c_str());
    j += (i ? "," : "") + std::string("{\"file\":") + json_str(done[i]);
    if (c.has_classifier()) {
      j += ",\"top\":[";
      for (size_t r = 0; r < preds[i].size(); ++r) {
        const VitPrediction& p = preds[i][r];
        std::printf("  %5.1f%%  %-30s (class %d, logit %.3f)\n", 100.0 * static_cast<double>(p.prob), cut_utf8(p.label, 30).c_str(), p.id, static_cast<double>(p.logit));
        char nb[64];
        std::snprintf(nb, sizeof nb, ",\"prob\":%.9g,\"logit\":%.9g}", static_cast<double>(p.prob), static_cast<double>(p.logit));
        j += (r ? "," : "") + std::string("{\"id\":") + std::to_string(p.id) + ",\"label\":" + json_str(p.label) + nb;
      }
      j += "]";
    } else {
      std::printf("  %s\n", head(feats[i]).c_str());
      j += ",\"features\":" + json_vec(feats[i]);
    }
    j += "}";
  }
  if (o.has("out")) {
    write_text_file(o.str("out"), j + "]}\n");
    std::printf("results written to %s\n", o.str("out").c_str());
  }
  print_footer();
  return 0;
}

}  // namespace

bool is_image_command(const std::string& mode) { return mode == "clip-embed-image" || mode == "clip-embed-text" || mode == "clip-search" || mode == "vit-predict"; }

const char* image_command_usage() {
  return "  aic_lora clip-embed-image --model DIR (--image FILE|DIR | --list FILE) [--out FILE.json] [--device gpu|cpu]\n"
         "  aic_lora clip-embed-text  --model DIR (--text TEXT | --file FILE) [--out FILE.json]\n"
         "  aic_lora clip-search      --model DIR [--index FILE] [--add FILE|DIR] (--query TEXT | --queries-file FILE | --query-image FILE) [--k 5]\n"
         "                            --classify FILE|DIR --labels a,b,c [--template \"a photo of {}.\"]   (zero-shot)\n"
         "                            --classify-index 1 --labels a,b,c   (zero-shot over the photos already in --index: nothing is embedded again)\n"
         "  aic_lora vit-predict      --model DIR (--image FILE|DIR | --list FILE) [--topk 5] [--out FILE.json]\n";
}

int run_image_command(const std::string& mode, const std::map<std::string, std::string>& kv) {
  const Opts o{kv};
  if (!o.has("model")) throw std::runtime_error("--model DIR is required");
  if (mode == "clip-embed-image") return cmd_clip_embed_image(o);
  if (mode == "clip-embed-text") return cmd_clip_embed_text(o);
  if (mode == "clip-search") return cmd_clip_search(o);
  if (mode == "vit-predict") return cmd_vit_predict(o);
  throw std::runtime_error("unknown command " + mode);
}

}  // namespace aic::engine
