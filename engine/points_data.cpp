// aic:cpu-only
// PointNet datasets, synthetic shapes, batches and metrics (see engine/points_data.h).
#include "engine/points_data.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace aic::engine {

namespace fs = std::filesystem;
using io::PointCloud;
using io::Rng;

namespace {

constexpr double kPi = 3.14159265358979323846;

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool is_cloud_file(const fs::path& p) {
  const std::string e = lower(p.extension().string());
  return e == ".xyz" || e == ".txt" || e == ".pts" || e == ".csv" || e == ".npy" || e == ".off" || e == ".ply";
}

std::vector<fs::path> list_files(const fs::path& dir, bool clouds_only = true) {
  std::vector<fs::path> out;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code e2;
    if (!it->is_regular_file(e2)) continue;
    const std::string n = it->path().filename().string();
    if (n.empty() || n[0] == '.') continue;
    if (clouds_only && !is_cloud_file(it->path())) continue;
    out.push_back(it->path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<fs::path> list_dirs(const fs::path& dir) {
  std::vector<fs::path> out;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code e2;
    if (!it->is_directory(e2)) continue;
    const std::string n = it->path().filename().string();
    if (!n.empty() && n[0] != '.') out.push_back(it->path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::string> read_lines(const fs::path& p, size_t max_bytes = 256u << 20) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error(p.string() + ": cannot open the file");
  std::vector<std::string> out;
  std::string line;
  size_t total = 0;
  while (std::getline(f, line)) {
    if (out.empty() && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);  // a UTF-8 byte-order mark (Excel, Notepad) is not part of the first name
    total += line.size() + 1;
    if (total > max_bytes) throw std::runtime_error(p.string() + ": list file is larger than " + std::to_string(max_bytes >> 20) + " MB");
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    out.push_back(line);
  }
  return out;
}

struct Entry {
  fs::path path;
  std::string seg_path;     // segmentation: label file ("" = labels are in the cloud)
  int label = -1;           // classification: class index
  int split = 0;            // 0 = random, 1 = train, 2 = test
};

fs::path resolve(const fs::path& base, const std::string& p) {
  const fs::path q(p);
  return q.is_absolute() ? q : base / q;
}

bool all_integers(const std::vector<std::string>& v) {
  for (const std::string& s : v) {
    if (s.empty() || s.size() > 9) return false;
    size_t i = s[0] == '-' ? 1 : 0;
    if (i == s.size()) return false;
    for (; i < s.size(); ++i) if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
  }
  return true;
}

// ---- classification discovery ------------------------------------------------------------------------------------------------

struct Found {
  std::vector<Entry> entries;
  std::vector<std::string> classes;
  bool predefined = false;
};

Found discover_cls_dir(const fs::path& dir, const std::function<void(const std::string&)>& log) {
  Found f;
  // modelnet40_normal_resampled: <name>_shape_names.txt, <name>_train.txt, <name>_test.txt
  fs::path names_file, train_file, test_file;
  for (const fs::path& p : list_files(dir, false)) {
    const std::string n = p.filename().string();
    if (n.size() > 16 && n.compare(n.size() - 16, 16, "_shape_names.txt") == 0) names_file = p;
    else if (n.size() > 10 && n.compare(n.size() - 10, 10, "_train.txt") == 0) train_file = p;
    else if (n.size() > 9 && n.compare(n.size() - 9, 9, "_test.txt") == 0) test_file = p;
  }
  if (!names_file.empty() && !train_file.empty() && !test_file.empty()) {
    for (const std::string& l : read_lines(names_file)) if (!l.empty()) f.classes.push_back(l);
    std::sort(f.classes.begin(), f.classes.end());
    f.predefined = true;
    for (int part = 1; part <= 2; ++part) {
      for (const std::string& l : read_lines(part == 1 ? train_file : test_file)) {
        if (l.empty()) continue;
        const size_t us = l.find_last_of('_');
        const std::string cls = us == std::string::npos ? l : l.substr(0, us);
        const auto it = std::lower_bound(f.classes.begin(), f.classes.end(), cls);
        if (it == f.classes.end() || *it != cls) throw std::runtime_error(dir.string() + ": \"" + l + "\" in the split list belongs to no class of " + names_file.filename().string());
        Entry e;
        e.path = dir / cls / (l + ".txt");
        e.label = static_cast<int>(it - f.classes.begin());
        e.split = part;
        f.entries.push_back(std::move(e));
      }
    }
    if (log) log("modelnet40_normal_resampled layout: " + std::to_string(f.classes.size()) + " classes, split from the " + train_file.filename().string() + " / " + test_file.filename().string() + " lists");
    return f;
  }
  const std::vector<fs::path> class_dirs = list_dirs(dir);
  if (class_dirs.empty()) throw std::runtime_error(dir.string() + ": no class sub-folders (expected DIR/<class>/*.off|ply|npy|xyz|txt, or pass a path<TAB>label list)");
  bool any_split = false;
  for (const fs::path& cd : class_dirs) {
    std::vector<fs::path> train, test, all;
    std::error_code ec;
    if (fs::is_directory(cd / "train", ec) || fs::is_directory(cd / "test", ec)) {
      train = list_files(cd / "train");
      test = list_files(cd / "test");
      any_split = any_split || !train.empty() || !test.empty();
    } else {
      all = list_files(cd);
    }
    if (train.empty() && test.empty() && all.empty()) {
      if (log) log("warning: class folder " + cd.filename().string() + " holds no readable point cloud files, skipped");
      continue;
    }
    const int ci = static_cast<int>(f.classes.size());
    f.classes.push_back(cd.filename().string());
    for (const auto& p : train) f.entries.push_back({p, "", ci, 1});
    for (const auto& p : test) f.entries.push_back({p, "", ci, 2});
    for (const auto& p : all) f.entries.push_back({p, "", ci, 0});
  }
  f.predefined = any_split;
  if (f.classes.empty()) throw std::runtime_error(dir.string() + ": none of the class folders holds a point cloud file (.xyz .txt .pts .csv .npy .off .ply)");
  return f;
}

Found discover_cls_list(const fs::path& list) {
  Found f;
  std::vector<std::pair<std::string, std::string>> rows;
  size_t ln = 0;
  for (const std::string& l : read_lines(list)) {
    ++ln;
    if (l.empty() || l[0] == '#') continue;
    const size_t tab = l.find('\t');
    if (tab == std::string::npos || tab == 0 || tab + 1 >= l.size()) throw std::runtime_error(list.string() + ": line " + std::to_string(ln) + ": expected \"path<TAB>label\"");
    rows.emplace_back(l.substr(0, tab), l.substr(tab + 1));
  }
  std::set<std::string> uniq;
  for (const auto& r : rows) uniq.insert(r.second);
  f.classes.assign(uniq.begin(), uniq.end());
  if (all_integers(f.classes)) std::sort(f.classes.begin(), f.classes.end(), [](const std::string& a, const std::string& b) { return std::stol(a) < std::stol(b); });
  std::map<std::string, int> idx;
  for (size_t i = 0; i < f.classes.size(); ++i) idx[f.classes[i]] = static_cast<int>(i);
  for (const auto& r : rows) {
    Entry e;
    e.path = resolve(list.parent_path(), r.first);
    e.label = idx[r.second];
    f.entries.push_back(std::move(e));
  }
  return f;
}

// ---- segmentation discovery --------------------------------------------------------------------------------------------------

void pair_points_dir(const fs::path& points, const fs::path& labels, std::vector<Entry>& out, const std::function<void(const std::string&)>& log) {
  size_t missing = 0;
  for (const fs::path& p : list_files(points)) {
    fs::path lab;
    for (const char* ext : {".seg", ".labels", ".txt"}) {
      const fs::path c = labels / (p.stem().string() + ext);
      std::error_code ec;
      if (fs::is_regular_file(c, ec)) { lab = c; break; }
    }
    if (lab.empty()) { ++missing; continue; }
    Entry e;
    e.path = p;
    e.seg_path = lab.string();
    out.push_back(std::move(e));
  }
  if (missing && log) log("warning: " + std::to_string(missing) + " clouds in " + points.string() + " have no label file in " + labels.string() + " and are skipped");
}

std::vector<Entry> discover_seg(const fs::path& path, bool label_column, const std::function<void(const std::string&)>& log) {
  std::vector<Entry> out;
  std::error_code ec;
  if (fs::is_regular_file(path, ec)) {  // a list: cloud<TAB>labelfile
    size_t ln = 0;
    for (const std::string& l : read_lines(path)) {
      ++ln;
      if (l.empty() || l[0] == '#') continue;
      const size_t tab = l.find('\t');
      Entry e;
      if (tab == std::string::npos) {
        if (!label_column) throw std::runtime_error(path.string() + ": line " + std::to_string(ln) + ": expected \"cloud<TAB>labelfile\" (or pass label_column when the labels are inside the clouds)");
        e.path = resolve(path.parent_path(), l);
      } else {
        e.path = resolve(path.parent_path(), l.substr(0, tab));
        e.seg_path = resolve(path.parent_path(), l.substr(tab + 1)).string();
      }
      out.push_back(std::move(e));
    }
    return out;
  }
  if (!fs::is_directory(path, ec)) throw std::runtime_error(path.string() + ": no such file or folder");
  if (fs::is_directory(path / "points", ec) && fs::is_directory(path / "points_label", ec)) {
    pair_points_dir(path / "points", path / "points_label", out, log);
  } else {
    for (const fs::path& cat : list_dirs(path))
      if (fs::is_directory(cat / "points", ec) && fs::is_directory(cat / "points_label", ec)) pair_points_dir(cat / "points", cat / "points_label", out, log);
  }
  if (out.empty()) {
    if (!label_column) throw std::runtime_error(path.string() + ": no points/ + points_label/ folders found; for clouds with a label column pass label_column (x y z [nx ny nz] label per line)");
    for (const fs::path& p : list_files(path)) { Entry e; e.path = p; out.push_back(std::move(e)); }
  }
  return out;
}

// ---- loading ---------------------------------------------------------------------------------------------------------------------

struct Loaded {
  PointsExample ex;
  std::string error;
};

}  // namespace

int32_t apply_label_offset(int32_t label, int offset) {
  if (label < 0) return label;
  const int64_t v = static_cast<int64_t>(label) + offset;
  return static_cast<int32_t>(std::min<int64_t>(v, std::numeric_limits<int32_t>::max()));  // the offset is a few million at most: only the top can overflow
}

PointsDataset load_points_dataset(const std::string& path, const PointsLoadOptions& opt) {
  if (opt.points < 1 || opt.points > (1 << 20)) throw std::runtime_error("points must be in [1, 1048576]");
  if (!(opt.test_fraction >= 0.0 && opt.test_fraction < 1.0)) throw std::runtime_error("test_fraction must be in [0, 1)");
  const auto log = [&](const std::string& s) { if (opt.log) opt.log(s); };
  std::error_code ec;
  Found found;
  std::vector<Entry>& entries = found.entries;
  if (!fs::exists(path, ec)) throw std::runtime_error(path + ": no such file or folder");
  if (opt.seg) {
    entries = discover_seg(path, opt.label_column, log);
  } else {
    found = fs::is_directory(path, ec) ? discover_cls_dir(path, log) : discover_cls_list(path);
  }
  if (entries.empty()) throw std::runtime_error(path + ": no point cloud files found");
  // deterministic order, then the optional per-class / total caps
  Rng rng(opt.seed ^ 0xC0FFEEull);
  if (!opt.seg && opt.max_per_class) {
    std::map<std::pair<int, int>, std::vector<size_t>> by;
    for (size_t i = 0; i < entries.size(); ++i) by[{entries[i].label, entries[i].split}].push_back(i);
    std::vector<char> keep(entries.size(), 0);
    for (auto& kv : by) {
      std::vector<size_t>& v = kv.second;
      for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rng.below(i)]);
      for (size_t i = 0; i < v.size() && i < opt.max_per_class; ++i) keep[v[i]] = 1;
    }
    std::vector<Entry> kept;
    for (size_t i = 0; i < entries.size(); ++i) if (keep[i]) kept.push_back(entries[i]);
    entries.swap(kept);
  }
  if (opt.seg && opt.max_clouds && entries.size() > opt.max_clouds) {
    for (size_t i = entries.size(); i > 1; --i) std::swap(entries[i - 1], entries[rng.below(i)]);
    entries.resize(opt.max_clouds);
  }
  const double per_cloud = static_cast<double>(opt.points) * (12.0 + (opt.seg ? 4.0 : 0.0)) + 256.0;
  if (per_cloud * static_cast<double>(entries.size()) > static_cast<double>(opt.max_bytes))
    throw std::runtime_error(std::to_string(entries.size()) + " clouds x " + std::to_string(opt.points) + " points need about " + std::to_string(static_cast<uint64_t>(per_cloud * static_cast<double>(entries.size())) >> 20) +
                             " MB, above the limit of " + std::to_string(opt.max_bytes >> 20) + " MB: use fewer points or a cap per class");
  log("reading " + std::to_string(entries.size()) + " point clouds, resampling each to " + std::to_string(opt.points) + " points (" + (opt.resample == io::Resample::Farthest ? "farthest point" : "random") + " sampling)");

  // parse + resample + normalise in parallel (each result goes to its own slot: the order never depends on the thread timing)
  std::vector<Loaded> loaded(entries.size());
  std::atomic<size_t> next{0}, done{0};
  const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  const int nthreads = std::max(1, std::min({opt.threads > 0 ? opt.threads : 4, hw, static_cast<int>(entries.size())}));
  std::mutex log_mu;
  auto worker = [&] {
    for (;;) {
      const size_t i = next.fetch_add(1);
      if (i >= entries.size()) return;
      const Entry& e = entries[i];
      Loaded& out = loaded[i];
      try {
        io::PointLoadOptions lo;
        lo.mesh_points = opt.mesh_points;
        lo.seed = opt.seed * 1000003ull + i;
        lo.label_column = opt.seg && e.seg_path.empty();
        PointCloud pc = io::load_point_cloud(e.path.string(), lo);
        if (opt.seg && !e.seg_path.empty()) pc.labels = io::load_labels(e.seg_path, pc.size());
        pc = io::resample(pc, static_cast<size_t>(opt.points), opt.resample, lo.seed);
        io::normalize_unit_sphere(pc);
        out.ex.xyz = std::move(pc.xyz);
        if (opt.seg) {
          out.ex.part = std::move(pc.labels);
          for (int32_t& l : out.ex.part) l = apply_label_offset(l, opt.label_offset);
        }
        out.ex.label = e.label;
        out.ex.name = e.path.filename().string();
      } catch (const std::exception& ex) {
        out.error = ex.what();
      }
      const size_t d = done.fetch_add(1) + 1;
      if (opt.log && (d % 500 == 0 || d == entries.size())) {
        std::lock_guard<std::mutex> g(log_mu);
        log("  read " + std::to_string(d) + "/" + std::to_string(entries.size()));
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < nthreads; ++t) pool.emplace_back(worker);
  worker();
  for (std::thread& t : pool) t.join();

  PointsDataset ds;
  ds.seg = opt.seg;
  ds.points = opt.points;
  ds.class_names = found.classes;
  ds.predefined_split = found.predefined;
  std::vector<size_t> good;
  std::string first_bad;
  for (size_t i = 0; i < loaded.size(); ++i) {
    if (loaded[i].error.empty()) good.push_back(i);
    else {
      ++ds.skipped;
      if (ds.skipped <= 3) log("skipped: " + loaded[i].error);
      if (first_bad.empty()) first_bad = loaded[i].error;
    }
  }
  if (good.empty()) throw std::runtime_error("none of the " + std::to_string(entries.size()) + " files could be read; first error: " + first_bad);
  if (ds.skipped * 5 > loaded.size()) throw std::runtime_error(std::to_string(ds.skipped) + " of " + std::to_string(loaded.size()) + " files are unreadable (more than 20 %); first error: " + first_bad);
  if (ds.skipped) log("warning: " + std::to_string(ds.skipped) + " unreadable files left out");

  // label range and class count
  if (opt.seg) {
    int32_t lo = 0, hi = -1;
    bool first = true;
    for (size_t i : good) for (int32_t l : loaded[i].ex.part) { if (l < 0) continue; if (first) { lo = hi = l; first = false; } lo = std::min(lo, l); hi = std::max(hi, l); }
    if (first) throw std::runtime_error("no non-negative point label found in the data (labels after label_offset " + std::to_string(opt.label_offset) + ")");
    ds.classes = opt.classes > 0 ? opt.classes : hi + 1;
    if (hi >= ds.classes) throw std::runtime_error("a point label " + std::to_string(hi) + " is outside 0.." + std::to_string(ds.classes - 1) + " (classes = " + std::to_string(ds.classes) + "); check label_offset");
    log("part labels seen: " + std::to_string(lo) + ".." + std::to_string(hi) + " -> " + std::to_string(ds.classes) + " classes" + (lo >= 1 && opt.label_offset == 0 ? "  (the smallest label is " + std::to_string(lo) + ": if the files are 1-based, pass label_offset -1)" : ""));
  } else {
    ds.classes = static_cast<int>(found.classes.size());
    std::vector<int> count(static_cast<size_t>(ds.classes), 0);
    for (size_t i : good) ++count[static_cast<size_t>(loaded[i].ex.label)];
    std::string s;
    for (int c = 0; c < ds.classes; ++c) if (ds.classes <= 12) s += " " + found.classes[static_cast<size_t>(c)] + "=" + std::to_string(count[static_cast<size_t>(c)]);
    log(std::to_string(ds.classes) + " classes" + (s.empty() ? "" : ":" + s));
    if (ds.classes < 2) throw std::runtime_error("classification needs at least two classes");
  }

  // split
  std::vector<size_t> train_idx, test_idx;
  if (found.predefined) {
    for (size_t i : good) (entries[i].split == 2 ? test_idx : train_idx).push_back(i);
    if (train_idx.empty()) throw std::runtime_error("the dataset's own split has no training clouds");
  } else if (opt.seg) {
    std::vector<size_t> order = good;
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.below(i)]);
    const size_t nt = order.size() >= 10 ? static_cast<size_t>(std::llround(opt.test_fraction * static_cast<double>(order.size()))) : 0;
    test_idx.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(nt));
    train_idx.assign(order.begin() + static_cast<std::ptrdiff_t>(nt), order.end());
  } else {
    std::vector<std::vector<size_t>> by(static_cast<size_t>(ds.classes));
    for (size_t i : good) by[static_cast<size_t>(loaded[i].ex.label)].push_back(i);
    const bool hold = good.size() >= 10;
    for (auto& v : by) {
      for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rng.below(i)]);
      size_t nt = hold && v.size() >= 3 ? std::max<size_t>(1, static_cast<size_t>(std::llround(opt.test_fraction * static_cast<double>(v.size())))) : 0;
      if (opt.test_fraction == 0.0) nt = 0;
      nt = std::min(nt, v.size() - 1);
      test_idx.insert(test_idx.end(), v.begin(), v.begin() + static_cast<std::ptrdiff_t>(nt));
      train_idx.insert(train_idx.end(), v.begin() + static_cast<std::ptrdiff_t>(nt), v.end());
    }
    std::sort(train_idx.begin(), train_idx.end());
    std::sort(test_idx.begin(), test_idx.end());
  }
  for (size_t i : train_idx) ds.train.push_back(std::move(loaded[i].ex));
  for (size_t i : test_idx) ds.test.push_back(std::move(loaded[i].ex));
  log(std::to_string(ds.train.size()) + " training clouds, " + std::to_string(ds.test.size()) + " held out" + (found.predefined ? " (the dataset's own split)" : ""));
  return ds;
}

// ---- synthetic shapes -------------------------------------------------------------------------------------------------------------

const char* synth_shape_name(int s) {
  static const char* n[kSynthShapes] = {"sphere", "cube", "cylinder", "cone", "torus"};
  return s >= 0 && s < kSynthShapes ? n[s] : "?";
}
const char* synth_part_name(int p) {
  static const char* n[kSynthParts] = {"base", "column", "head", "ring"};
  return p >= 0 && p < kSynthParts ? n[p] : "?";
}

namespace {

using V3 = std::array<double, 3>;

// A piece of surface: a total area and a sampler that returns a uniform point on it.
struct Piece {
  double area = 0;
  std::function<V3(Rng&)> sample;
  int label = 0;
};

V3 on_sphere(Rng& r, double radius) {
  V3 v{r.normal(), r.normal(), r.normal()};
  const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (!(n > 1e-12)) return {0, 0, radius};
  const double s = radius / n;
  return {v[0] * s, v[1] * s, v[2] * s};
}

V3 on_disc(Rng& r, double radius, double z) {
  const double a = r.uniform(0, 2 * kPi), rr = radius * std::sqrt(r.uniform());
  return {rr * std::cos(a), rr * std::sin(a), z};
}

Piece sphere_piece(double radius, V3 c, int label) {
  return {4 * kPi * radius * radius, [=](Rng& r) { V3 p = on_sphere(r, radius); return V3{p[0] + c[0], p[1] + c[1], p[2] + c[2]}; }, label};
}

Piece box_piece(V3 h, V3 c, int label) {
  const double ax = h[1] * h[2], ay = h[0] * h[2], az = h[0] * h[1];  // quarter areas of the three face pairs
  return {8 * (ax + ay + az), [=](Rng& r) {
            const double u = r.uniform() * (ax + ay + az);
            const int axis = u < ax ? 0 : u < ax + ay ? 1 : 2;
            V3 p{r.uniform(-h[0], h[0]), r.uniform(-h[1], h[1]), r.uniform(-h[2], h[2])};
            p[static_cast<size_t>(axis)] = r.uniform() < 0.5 ? -h[static_cast<size_t>(axis)] : h[static_cast<size_t>(axis)];
            return V3{p[0] + c[0], p[1] + c[1], p[2] + c[2]};
          }, label};
}

Piece cylinder_piece(double radius, double height, V3 c, int label, bool caps = true) {
  const double lat = 2 * kPi * radius * height, cap = kPi * radius * radius;
  const double total = lat + (caps ? 2 * cap : 0.0);
  return {total, [=](Rng& r) {
            const double u = r.uniform() * total;
            if (u < lat) {
              const double a = r.uniform(0, 2 * kPi);
              return V3{c[0] + radius * std::cos(a), c[1] + radius * std::sin(a), c[2] + r.uniform(-0.5, 0.5) * height};
            }
            V3 p = on_disc(r, radius, c[2] + (u < lat + cap ? -0.5 : 0.5) * height);
            return V3{p[0] + c[0], p[1] + c[1], p[2]};
          }, label};
}

Piece cone_piece(double radius, double height, V3 c, int label) {  // base at c.z - h/2, apex at c.z + h/2
  const double slant = std::sqrt(radius * radius + height * height), lat = kPi * radius * slant, base = kPi * radius * radius, total = lat + base;
  return {total, [=](Rng& r) {
            if (r.uniform() * total < lat) {
              const double t = std::sqrt(r.uniform()), a = r.uniform(0, 2 * kPi);  // t = distance from the apex as a fraction of the slant
              return V3{c[0] + radius * t * std::cos(a), c[1] + radius * t * std::sin(a), c[2] + height * (0.5 - t)};
            }
            V3 p = on_disc(r, radius, c[2] - 0.5 * height);
            return V3{p[0] + c[0], p[1] + c[1], p[2]};
          }, label};
}

Piece torus_piece(double major, double minor, V3 c, int label) {
  return {4 * kPi * kPi * major * minor, [=](Rng& r) {
            for (;;) {  // rejection: the ring is longer on the outside by (R + r cos v) / (R + r)
              const double u = r.uniform(0, 2 * kPi), v = r.uniform(0, 2 * kPi);
              if (r.uniform() * (major + minor) <= major + minor * std::cos(v))
                return V3{c[0] + (major + minor * std::cos(v)) * std::cos(u), c[1] + (major + minor * std::cos(v)) * std::sin(u), c[2] + minor * std::sin(v)};
            }
          }, label};
}

PointCloud sample_pieces(const std::vector<Piece>& pieces, size_t n, Rng& rng, float noise, bool labels) {
  double total = 0;
  for (const Piece& p : pieces) total += p.area;
  PointCloud pc;
  pc.xyz.resize(n * 3);
  if (labels) pc.labels.resize(n);
  const double yaw = rng.uniform(0, 2 * kPi), cs = std::cos(yaw), sn = std::sin(yaw);
  for (size_t i = 0; i < n; ++i) {
    double u = rng.uniform() * total;
    size_t k = 0;
    while (k + 1 < pieces.size() && u >= pieces[k].area) { u -= pieces[k].area; ++k; }
    const V3 p = pieces[k].sample(rng);
    pc.xyz[i * 3] = static_cast<float>(cs * p[0] - sn * p[1] + noise * rng.normal());
    pc.xyz[i * 3 + 1] = static_cast<float>(sn * p[0] + cs * p[1] + noise * rng.normal());
    pc.xyz[i * 3 + 2] = static_cast<float>(p[2] + noise * rng.normal());
    if (labels) pc.labels[i] = pieces[k].label;
  }
  io::normalize_unit_sphere(pc);
  return pc;
}

}  // namespace

PointCloud synth_shape(int shape, size_t n, uint64_t seed, float noise) {
  if (shape < 0 || shape >= kSynthShapes) throw std::runtime_error("synthetic shape id out of range");
  Rng rng(seed * 7919 + static_cast<uint64_t>(shape) * 104729 + 17);
  const V3 o{0, 0, 0};
  std::vector<Piece> pieces;
  switch (shape) {
    case 0: {  // sphere / mild ellipsoid: scaled below via the box of random axes
      const double r = rng.uniform(0.4, 0.5), sx = rng.uniform(0.9, 1.1), sy = rng.uniform(0.9, 1.1), sz = rng.uniform(0.9, 1.1);
      Piece p = sphere_piece(r, o, 0);
      auto inner = p.sample;
      p.sample = [=](Rng& g) { V3 v = inner(g); return V3{v[0] * sx, v[1] * sy, v[2] * sz}; };
      pieces.push_back(p);
      break;
    }
    case 1: pieces.push_back(box_piece({rng.uniform(0.35, 0.5), rng.uniform(0.35, 0.5), rng.uniform(0.35, 0.5)}, o, 0)); break;
    case 2: pieces.push_back(cylinder_piece(rng.uniform(0.25, 0.4), rng.uniform(0.7, 1.1), o, 0)); break;
    case 3: pieces.push_back(cone_piece(rng.uniform(0.3, 0.45), rng.uniform(0.7, 1.1), o, 0)); break;
    default: pieces.push_back(torus_piece(rng.uniform(0.4, 0.5), rng.uniform(0.12, 0.2), o, 0)); break;
  }
  return sample_pieces(pieces, n, rng, noise, false);
}

PointCloud synth_composite(size_t n, uint64_t seed, float noise) {
  Rng rng(seed * 6700417 + 31);
  const double base_r = rng.uniform(0.55, 0.8), base_h = rng.uniform(0.06, 0.1);
  const double col_r = rng.uniform(0.07, 0.13), col_h = rng.uniform(0.9, 1.3);
  const double head_kind = rng.uniform();
  std::vector<Piece> pieces;
  pieces.push_back(cylinder_piece(base_r, base_h, {0, 0, base_h / 2}, 0));
  pieces.push_back(cylinder_piece(col_r, col_h, {0, 0, base_h + col_h / 2}, 1, false));
  const double top = base_h + col_h;
  if (head_kind < 1.0 / 3) {
    const double r = rng.uniform(0.22, 0.32);
    pieces.push_back(sphere_piece(r, {0, 0, top + r * 0.8}, 2));
  } else if (head_kind < 2.0 / 3) {
    const double h = rng.uniform(0.18, 0.28);
    pieces.push_back(box_piece({h, h, h}, {0, 0, top + h * 0.8}, 2));
  } else {
    const double h = rng.uniform(0.35, 0.5);
    pieces.push_back(cone_piece(rng.uniform(0.25, 0.35), h, {0, 0, top + h * 0.5}, 2));
  }
  if (rng.uniform() < 0.6) {
    const double rr = rng.uniform(0.04, 0.06);
    pieces.push_back(torus_piece(rng.uniform(0.25, 0.4), rr, {0, 0, base_h + col_h * rng.uniform(0.3, 0.7)}, 3));
  }
  return sample_pieces(pieces, n, rng, noise, true);
}

PointsDataset synth_points_dataset(bool seg, int per_class, int points, uint64_t seed, double test_fraction, float noise) {
  if (per_class < 1 || points < 1) throw std::runtime_error("synthetic dataset: per_class and points must be positive");
  PointsDataset ds;
  ds.seg = seg;
  ds.points = points;
  ds.classes = seg ? kSynthParts : kSynthShapes;
  if (!seg) for (int c = 0; c < kSynthShapes; ++c) ds.class_names.push_back(synth_shape_name(c));
  const int total = seg ? per_class * kSynthShapes : per_class;
  const int groups = seg ? 1 : kSynthShapes;
  for (int g = 0; g < groups; ++g) {
    const int test_n = test_fraction > 0 && total >= 3 ? std::max(1, static_cast<int>(std::llround(test_fraction * total))) : 0;
    for (int i = 0; i < total; ++i) {
      PointsExample e;
      const uint64_t s = seed * 1000003ull + static_cast<uint64_t>(g) * 100003ull + static_cast<uint64_t>(i);
      PointCloud pc = seg ? synth_composite(static_cast<size_t>(points), s, noise) : synth_shape(g, static_cast<size_t>(points), s, noise);
      e.xyz = std::move(pc.xyz);
      e.part = std::move(pc.labels);
      e.label = seg ? -1 : g;
      e.name = std::string(seg ? "composite" : synth_shape_name(g)) + "_" + std::to_string(i);
      (i < total - test_n ? ds.train : ds.test).push_back(std::move(e));
    }
  }
  return ds;
}

size_t write_synthetic_points(const std::string& dir, bool seg, int per_class, int points, uint64_t seed, const std::string& format, const std::string& layout, float noise) {
  if (per_class < 1 || points < 1) throw std::runtime_error("synthetic dataset: per_class and points must be positive");
  const std::vector<std::string> fmts = format == "mix" ? std::vector<std::string>{"xyz", "npy", "ply", "off"} : std::vector<std::string>{format};
  for (const std::string& f : fmts) if (f != "xyz" && f != "npy" && f != "ply" && f != "off") throw std::runtime_error("format must be xyz, npy, ply, off or mix (got \"" + format + "\")");
  if (layout != "shapenet" && layout != "column") throw std::runtime_error("layout must be shapenet or column");
  size_t files = 0;
  auto write_cloud = [&](const fs::path& base, const PointCloud& pc, const std::string& fmt, bool labels) {
    const std::string p = base.string() + "." + (fmt == "xyz" ? "xyz" : fmt);
    if (fmt == "xyz") io::write_xyz(p, pc);
    else if (fmt == "npy") io::write_npy(p, pc, labels);
    else if (fmt == "ply") io::write_ply(p, pc, true);
    else io::write_off(p, pc.xyz, {});
    ++files;
  };
  std::error_code ec;
  if (!seg) {
    for (int c = 0; c < kSynthShapes; ++c) {
      const fs::path cd = fs::path(dir) / synth_shape_name(c);
      fs::create_directories(cd, ec);
      if (ec) throw std::runtime_error(cd.string() + ": cannot create the folder: " + ec.message());
      for (int i = 0; i < per_class; ++i) {
        char name[64];
        std::snprintf(name, sizeof name, "%s_%04d", synth_shape_name(c), i + 1);
        write_cloud(cd / name, synth_shape(c, static_cast<size_t>(points), seed * 1000003ull + static_cast<uint64_t>(c) * 100003ull + static_cast<uint64_t>(i), noise), fmts[static_cast<size_t>(i) % fmts.size()], false);
      }
    }
    return files;
  }
  const bool shapenet = layout == "shapenet";
  const fs::path pd = shapenet ? fs::path(dir) / "points" : fs::path(dir), ld = fs::path(dir) / "points_label";
  fs::create_directories(pd, ec);
  if (shapenet) fs::create_directories(ld, ec);
  if (ec) throw std::runtime_error(dir + ": cannot create the folder: " + ec.message());
  const int total = per_class * kSynthShapes;
  for (int i = 0; i < total; ++i) {
    char name[32];
    std::snprintf(name, sizeof name, "%04d", i + 1);
    PointCloud pc = synth_composite(static_cast<size_t>(points), seed * 1000003ull + static_cast<uint64_t>(i), noise);
    if (shapenet) {
      const std::string fmt = fmts[static_cast<size_t>(i) % fmts.size()];
      std::vector<int32_t> lab = pc.labels;
      PointCloud geo = pc;
      geo.labels.clear();
      write_cloud(pd / name, geo, fmt, false);  // labels travel in the .seg file next to it
      io::write_labels((ld / (std::string(name) + ".seg")).string(), lab);
    } else {
      write_cloud(pd / name, pc, "xyz", true);
    }
  }
  return files;
}

// ---- batches ---------------------------------------------------------------------------------------------------------------------

int fill_points_batch(const std::vector<PointsExample>& set, const std::vector<size_t>& order, size_t first, int B, int N, bool seg,
                      const io::Augment* aug, uint64_t aug_seed, Tensor& points, Tensor& labels) {
  if (set.empty() || order.empty()) throw std::runtime_error("empty data set");
  const std::vector<int64_t> ps{B, 3, 1, N}, ls{seg ? static_cast<int64_t>(B) * N : B};
  if (points.shape() != ps) points = Tensor(ps);
  if (labels.shape() != ls) labels = Tensor(ls);
  io::PointCloud pc;
  for (int b = 0; b < B; ++b) {
    const PointsExample& e = set.at(order[(first + static_cast<size_t>(b)) % order.size()]);
    if (e.xyz.size() != static_cast<size_t>(N) * 3) throw std::runtime_error("example " + e.name + " has " + std::to_string(e.xyz.size() / 3) + " points, the model needs " + std::to_string(N));
    pc.xyz = e.xyz;
    if (aug) io::augment(pc, *aug, aug_seed + static_cast<uint64_t>(b));
    float* dst = points.data() + static_cast<size_t>(b) * 3 * static_cast<size_t>(N);
    for (int n = 0; n < N; ++n)
      for (int c = 0; c < 3; ++c) dst[static_cast<size_t>(c) * static_cast<size_t>(N) + static_cast<size_t>(n)] = pc.xyz[static_cast<size_t>(n) * 3 + static_cast<size_t>(c)];
    if (seg) {
      if (e.part.size() != static_cast<size_t>(N)) throw std::runtime_error("example " + e.name + " has no per-point labels");
      for (int n = 0; n < N; ++n) labels[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(n)] = static_cast<float>(e.part[static_cast<size_t>(n)]);
    } else {
      labels[static_cast<size_t>(b)] = static_cast<float>(e.label);
    }
  }
  return static_cast<int>(std::min<size_t>(static_cast<size_t>(B), order.size()));
}

// ---- metrics ------------------------------------------------------------------------------------------------------------------

double Confusion::accuracy() const {
  int64_t ok = 0, all = 0;
  for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) { const int64_t v = m[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(j)]; all += v; if (i == j) ok += v; }
  return all ? static_cast<double>(ok) / static_cast<double>(all) : std::numeric_limits<double>::quiet_NaN();
}

double Confusion::mean_class_accuracy() const {
  double s = 0;
  int n = 0;
  for (int i = 0; i < k; ++i) {
    int64_t row = 0;
    for (int j = 0; j < k; ++j) row += m[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(j)];
    if (row) { s += static_cast<double>(m[static_cast<size_t>(i) * static_cast<size_t>(k) + static_cast<size_t>(i)]) / static_cast<double>(row); ++n; }
  }
  return n ? s / n : std::numeric_limits<double>::quiet_NaN();
}

double Confusion::iou(int c) const {
  int64_t tp = m[static_cast<size_t>(c) * static_cast<size_t>(k) + static_cast<size_t>(c)], fn = 0, fp = 0;
  for (int j = 0; j < k; ++j) {
    if (j != c) { fn += m[static_cast<size_t>(c) * static_cast<size_t>(k) + static_cast<size_t>(j)]; fp += m[static_cast<size_t>(j) * static_cast<size_t>(k) + static_cast<size_t>(c)]; }
  }
  const int64_t den = tp + fp + fn;
  return den ? static_cast<double>(tp) / static_cast<double>(den) : std::numeric_limits<double>::quiet_NaN();
}

double Confusion::mean_iou() const {
  double s = 0;
  int n = 0;
  for (int c = 0; c < k; ++c) { const double v = iou(c); if (!std::isnan(v)) { s += v; ++n; } }
  return n ? s / n : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace aic::engine
