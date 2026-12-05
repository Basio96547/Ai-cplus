// engine/points_data: the dataset loader and its layouts, the synthetic shape generators, batch assembly and the metrics.
//  * synthetic shapes: unit sphere, deterministic per seed, composites carry part labels (ring in about 60 % of the objects)
//  * write_synthetic_points -> load_points_dataset round trip in every file format and layout (folder per class, ModelNet40 .off
//    train/test folders, modelnet40_normal_resampled lists, path<TAB>label lists, ShapeNet-part points + points_label, nested
//    category folders, a label column, 1-based .seg files with label_offset), caps, splits, and thread-count independence
//  * malformed datasets: missing paths, empty folders, unreadable / garbage / truncated files (up to 20 % are skipped and
//    reported, more is an error), bad lists, label ranges, memory limit
//  * fill_points_batch layout (channels first), wrap-around, seeded augmentation; Confusion (accuracy, mean class accuracy, IoU)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <unistd.h>

#include "engine/points_data.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
}
static std::string err_of(const std::function<void()>& f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); } catch (...) { return "<other>"; }
  return "";
}
static bool says(const std::string& msg, const char* needle) { return msg.find(needle) != std::string::npos; }

static std::string g_root;
static std::string fresh(const std::string& name) {
  const std::string d = g_root + "/" + name;
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}
static void put(const std::string& path, const std::string& text) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream(path, std::ios::binary) << text;
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static PointsLoadOptions opts(bool seg, int points) {
  PointsLoadOptions o;
  o.seg = seg;
  o.points = points;
  o.test_fraction = 0.0;
  return o;
}
static std::vector<std::string> g_log;
static PointsLoadOptions logged(PointsLoadOptions o) {
  g_log.clear();
  o.log = [](const std::string& s) { g_log.push_back(s); };
  return o;
}
static bool logged_has(const char* needle) {
  for (const std::string& s : g_log) if (says(s, needle)) return true;
  return false;
}
static double max_norm(const std::vector<float>& xyz) {
  double m = 0;
  for (size_t i = 0; i + 2 < xyz.size(); i += 3) m = std::max(m, std::sqrt(double(xyz[i]) * xyz[i] + double(xyz[i + 1]) * xyz[i + 1] + double(xyz[i + 2]) * xyz[i + 2]));
  return m;
}
static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - b[i]));
  return m;
}
static const PointsExample* find_example(const PointsDataset& ds, const std::string& name) {
  for (const auto& e : ds.train) if (e.name == name) return &e;
  for (const auto& e : ds.test) if (e.name == name) return &e;
  return nullptr;
}
static int shape_id(const std::string& name) {
  for (int s = 0; s < kSynthShapes; ++s) if (name == synth_shape_name(s)) return s;
  return -1;
}

// ---- synthetic shapes -------------------------------------------------------------------------------------------------------------
static void test_synthetic() {
  for (int s = 0; s < kSynthShapes; ++s) {
    const io::PointCloud a = synth_shape(s, 500, 3), b = synth_shape(s, 500, 3), c = synth_shape(s, 500, 4);
    double cx = 0, cy = 0, cz = 0;
    for (size_t i = 0; i < 500; ++i) { cx += a.xyz[i * 3]; cy += a.xyz[i * 3 + 1]; cz += a.xyz[i * 3 + 2]; }
    check(a.size() == 500 && a.labels.empty(), std::string("synth_shape ") + synth_shape_name(s) + ": 500 points, no labels");
    check(std::fabs(max_norm(a.xyz) - 1.0) < 1e-5 && std::fabs(cx / 500) + std::fabs(cy / 500) + std::fabs(cz / 500) < 1e-4, std::string("synth_shape ") + synth_shape_name(s) + ": centred, farthest point at distance 1");
    check(a.xyz == b.xyz && a.xyz != c.xyz, std::string("synth_shape ") + synth_shape_name(s) + ": same seed same cloud, another seed another cloud");
  }
  check(!err_of([] { synth_shape(kSynthShapes, 10, 1); }).empty() && !err_of([] { synth_shape(-1, 10, 1); }).empty(), "synth_shape: shape id out of range is an error");
  check(std::string(synth_shape_name(3)) == "cone" && std::string(synth_part_name(3)) == "ring" && std::string(synth_part_name(9)) == "?", "shape and part names");

  int rings = 0;
  bool all_labels_ok = true, base_col_head = true;
  const int objects = 60;
  for (int i = 0; i < objects; ++i) {
    const io::PointCloud pc = synth_composite(1024, 100 + i);
    std::vector<int> cnt(kSynthParts, 0);
    all_labels_ok = all_labels_ok && pc.labels.size() == 1024;
    for (int32_t l : pc.labels) { if (l < 0 || l >= kSynthParts) all_labels_ok = false; else ++cnt[static_cast<size_t>(l)]; }
    base_col_head = base_col_head && cnt[0] > 0 && cnt[1] > 0 && cnt[2] > 0;
    rings += cnt[3] > 0;
  }
  check(all_labels_ok, "synth_composite: one label in 0..3 per point");
  check(base_col_head, "synth_composite: base, column and head present in every object (1024 points)");
  check(rings > objects * 35 / 100 && rings < objects * 85 / 100, "synth_composite: ring in about 60 % of the objects (" + std::to_string(rings) + " of " + std::to_string(objects) + ")");
  check(synth_composite(200, 5).xyz == synth_composite(200, 5).xyz && synth_composite(200, 5).labels == synth_composite(200, 5).labels, "synth_composite: deterministic");

  const PointsDataset cls = synth_points_dataset(false, 10, 64, 1);
  std::vector<int> test_per(kSynthShapes, 0), train_per(kSynthShapes, 0);
  for (const auto& e : cls.test) ++test_per[static_cast<size_t>(e.label)];
  for (const auto& e : cls.train) ++train_per[static_cast<size_t>(e.label)];
  check(cls.classes == kSynthShapes && cls.class_names.size() == 5 && cls.class_names[3] == "cone" && cls.train.size() == 40 && cls.test.size() == 10, "synth_points_dataset cls: 5 classes, 40 train + 10 held out");
  check(std::all_of(test_per.begin(), test_per.end(), [](int n) { return n == 2; }) && std::all_of(train_per.begin(), train_per.end(), [](int n) { return n == 8; }), "synth_points_dataset cls: split is stratified (2 held out per shape)");
  check(std::all_of(cls.train.begin(), cls.train.end(), [](const PointsExample& e) { return e.xyz.size() == 64 * 3 && e.part.empty(); }), "synth_points_dataset cls: 64 points each, no part labels");
  const PointsDataset seg = synth_points_dataset(true, 6, 80, 2);
  check(seg.seg && seg.classes == kSynthParts && seg.train.size() + seg.test.size() == 30 && seg.test.size() == 6, "synth_points_dataset seg: 30 objects, 6 held out, 4 parts");
  check(std::all_of(seg.train.begin(), seg.train.end(), [](const PointsExample& e) { return e.part.size() == 80; }), "synth_points_dataset seg: a label per point");
  check(synth_points_dataset(false, 4, 32, 1, 0.0).test.empty(), "synth_points_dataset: test_fraction 0 holds nothing out");
  check(!err_of([] { synth_points_dataset(false, 0, 32, 1); }).empty() && !err_of([] { synth_points_dataset(false, 3, 0, 1); }).empty(), "synth_points_dataset: per_class / points must be positive");
}

// ---- folder per class, every format -----------------------------------------------------------------------------------------------
static void test_class_folders() {
  const std::string d = fresh("cls_mix");
  const size_t files = write_synthetic_points(d, false, 6, 128, 7, "mix");
  check(files == 30, "write_synthetic_points cls: 30 files");
  std::set<std::string> exts;
  for (const auto& e : fs::recursive_directory_iterator(d)) if (e.is_regular_file()) exts.insert(e.path().extension().string());
  check(exts == std::set<std::string>({".xyz", ".npy", ".ply", ".off"}), "format mix writes .xyz .npy .ply .off");

  const PointsDataset ds = load_points_dataset(d, logged(opts(false, 128)));
  check(ds.classes == 5 && ds.train.size() == 30 && ds.test.empty() && !ds.predefined_split && ds.skipped == 0, "load: 5 classes, 30 clouds");
  check(ds.class_names == std::vector<std::string>({"cone", "cube", "cylinder", "sphere", "torus"}), "load: class ids follow the sorted folder names");
  bool ok = true;
  double worst = 0;
  for (const PointsExample& e : ds.train) {
    const std::string stem = e.name.substr(0, e.name.find('_'));
    const int idx = std::stoi(e.name.substr(e.name.find('_') + 1)) - 1;
    const int shape = shape_id(stem);
    const io::PointCloud ref = synth_shape(shape, 128, 7 * 1000003ull + static_cast<uint64_t>(shape) * 100003ull + static_cast<uint64_t>(idx));
    const double dmax = max_abs_diff(e.xyz, ref.xyz);
    worst = std::max(worst, dmax);
    ok = ok && e.xyz.size() == 128 * 3 && ds.class_names[static_cast<size_t>(e.label)] == stem && dmax < 2e-3 && std::fabs(max_norm(e.xyz) - 1.0) < 1e-4;
  }
  check(ok, "load: every file (xyz / npy / ply / off) reproduces its synthetic cloud (worst coordinate difference " + std::to_string(worst) + ")");
  check(logged_has("5 classes") && logged_has("30 point clouds"), "load: logs the class count and the number of clouds");

  PointsLoadOptions cap = opts(false, 64);
  cap.max_per_class = 2;
  const PointsDataset capped = load_points_dataset(d, cap);
  check(capped.train.size() == 10 && capped.classes == 5, "max_per_class 2: 10 clouds (every file resampled from 128 to 64 points)");
  check(std::all_of(capped.train.begin(), capped.train.end(), [](const PointsExample& e) { return e.xyz.size() == 64 * 3 && std::fabs(max_norm(e.xyz) - 1.0) < 1e-4; }), "resampled clouds are normalised again");

  PointsLoadOptions one = opts(false, 96), four = one;
  one.threads = 1;
  four.threads = 4;
  one.test_fraction = four.test_fraction = 0.34;
  const PointsDataset a = load_points_dataset(d, one), b = load_points_dataset(d, four);
  bool same = a.train.size() == b.train.size() && a.test.size() == b.test.size();
  for (size_t i = 0; same && i < a.train.size(); ++i) same = a.train[i].xyz == b.train[i].xyz && a.train[i].label == b.train[i].label && a.train[i].name == b.train[i].name;
  for (size_t i = 0; same && i < a.test.size(); ++i) same = a.test[i].xyz == b.test[i].xyz && a.test[i].name == b.test[i].name;
  check(same, "load: identical for 1 and 4 threads");
  std::vector<int> held(5, 0);
  for (const auto& e : a.test) ++held[static_cast<size_t>(e.label)];
  check(!a.test.empty() && std::all_of(held.begin(), held.end(), [](int n) { return n >= 1; }) && a.train.size() + a.test.size() == 30, "test_fraction 0.34: stratified, every class has held-out clouds");
  PointsLoadOptions seeded = one;
  seeded.seed = 99;
  const PointsDataset c = load_points_dataset(d, seeded);
  bool differs = false;
  for (size_t i = 0; i < std::min(a.test.size(), c.test.size()); ++i) differs = differs || a.test[i].name != c.test[i].name;
  check(differs, "another seed picks another held-out set");
  PointsLoadOptions fps = opts(false, 32);
  fps.resample = io::Resample::Farthest;
  const PointsDataset f = load_points_dataset(d, fps);
  check(f.train.size() == 30 && f.train[0].xyz.size() == 96, "farthest point resampling option");
}

// ---- ModelNet40 layouts -----------------------------------------------------------------------------------------------------------
static void test_modelnet_layouts() {
  const std::string d = fresh("mn_off");
  write_synthetic_points(d, false, 6, 64, 3, "off");
  for (const auto& cd : fs::directory_iterator(d)) {  // DIR/<class>/train + test, as ModelNet40.zip is laid out
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(cd.path())) if (e.is_regular_file()) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    fs::create_directories(cd.path() / "train");
    fs::create_directories(cd.path() / "test");
    for (size_t i = 0; i < files.size(); ++i) fs::rename(files[i], cd.path() / (i < 4 ? "train" : "test") / files[i].filename());
  }
  PointsLoadOptions o = opts(false, 64);
  o.test_fraction = 0.5;  // ignored: the dataset has its own split
  const PointsDataset ds = load_points_dataset(d, logged(o));
  check(ds.predefined_split && ds.classes == 5 && ds.train.size() == 20 && ds.test.size() == 10, "ModelNet40 layout DIR/<class>/train + test: the dataset's own split (20 / 10)");
  check(logged_has("own split"), "the log says the split came from the dataset");

  // modelnet40_normal_resampled: comma separated x,y,z,nx,ny,nz lines + name lists
  const std::string r = fresh("mn_normal");
  const char* classes[] = {"airplane", "bowl", "chair"};
  std::string names, train, test;
  for (const char* c : classes) {
    names += std::string(c) + "\n";
    for (int i = 1; i <= 4; ++i) {
      char nm[64];
      std::snprintf(nm, sizeof nm, "%s_%04d", c, i);
      std::string text;
      const io::PointCloud pc = synth_shape(i, 40, 11 + i);
      for (size_t p = 0; p < 40; ++p) {
        char line[160];
        std::snprintf(line, sizeof line, "%.5f,%.5f,%.5f,0.0,0.0,1.0\n", pc.xyz[p * 3], pc.xyz[p * 3 + 1], pc.xyz[p * 3 + 2]);
        text += line;
      }
      put(r + "/" + c + "/" + nm + ".txt", text);
      (i <= 3 ? train : test) += std::string(nm) + "\n";
    }
  }
  put(r + "/modelnet_shape_names.txt", names);
  put(r + "/modelnet_train.txt", train);
  put(r + "/modelnet_test.txt", test);
  const PointsDataset nr = load_points_dataset(r, logged(opts(false, 32)));
  check(nr.predefined_split && nr.classes == 3 && nr.train.size() == 9 && nr.test.size() == 3 && nr.class_names[1] == "bowl", "modelnet40_normal_resampled layout: lists give classes and split (9 / 3), normals ignored");
  check(logged_has("normal_resampled"), "the log names the layout");
  put(r + "/modelnet_test.txt", test + "table_0001\n");
  check(says(err_of([&] { load_points_dataset(r, opts(false, 32)); }), "belongs to no class"), "a list entry of an unknown class is an error");
  put(r + "/modelnet_test.txt", test);
  fs::remove(r + "/bowl/bowl_0004.txt");
  check(load_points_dataset(r, opts(false, 32)).skipped == 1, "one unreadable file of 12 is skipped and counted");
}

// ---- lists --------------------------------------------------------------------------------------------------------------------------
static void test_lists() {
  const std::string d = fresh("cls_list");
  write_synthetic_points(d, false, 5, 64, 5, "xyz");
  std::string rows;
  const std::pair<const char*, const char*> lab[] = {{"cone", "10"}, {"cube", "2"}, {"cylinder", "3"}};
  for (const auto& [cls, l] : lab)
    for (int i = 1; i <= 5; ++i) {
      char nm[64];
      std::snprintf(nm, sizeof nm, "%s/%s_%04d.xyz\t%s\n", cls, cls, i, l);
      rows += nm;
    }
  put(d + "/list.tsv", "# path<TAB>label\n" + rows);
  const PointsDataset ds = load_points_dataset(d + "/list.tsv", opts(false, 64));
  check(ds.classes == 3 && ds.class_names == std::vector<std::string>({"2", "3", "10"}) && ds.train.size() == 15, "list: integer labels sort numerically (2 3 10), 15 clouds");
  const PointsExample* e = find_example(ds, "cone_0001.xyz");
  check(e && e->label == 2, "list: label \"10\" is class index 2");
  put(d + "/words.tsv", "cone/cone_0001.xyz\tpointy\ncone/cone_0002.xyz\tpointy\ncube/cube_0001.xyz\tboxy\ncube/cube_0002.xyz\tboxy\n");
  const PointsDataset w = load_points_dataset(d + "/words.tsv", opts(false, 64));
  check(w.class_names == std::vector<std::string>({"boxy", "pointy"}) && w.train.size() == 4, "list: string labels sort alphabetically");
  put(d + "/bad.tsv", "cone/cone_0001.xyz\ta\ncone/cone_0002.xyz b\n");
  check(says(err_of([&] { load_points_dataset(d + "/bad.tsv", opts(false, 64)); }), "line 2"), "list: a line without a TAB names its line number");
  put(d + "/one.tsv", "cone/cone_0001.xyz\ta\ncone/cone_0002.xyz\ta\n");
  check(says(err_of([&] { load_points_dataset(d + "/one.tsv", opts(false, 64)); }), "two classes"), "list with a single label: needs two classes");
  std::string miss = rows;
  for (int i = 0; i < 9; ++i) miss += "gone/x" + std::to_string(i) + ".xyz\tspecial\n";  // 9 of 24 files do not exist
  put(d + "/missing.tsv", miss);
  check(says(err_of([&] { load_points_dataset(d + "/missing.tsv", opts(false, 64)); }), "unreadable"), "list: more than 20 % unreadable files is an error");
  put(d + "/some.tsv", rows + "gone/x.xyz\tcube\n");
  PointsLoadOptions lo = logged(opts(false, 64));
  const PointsDataset s = load_points_dataset(d + "/some.tsv", lo);
  check(s.skipped == 1 && s.train.size() == 15 && logged_has("skipped"), "list: one missing file of 16 is skipped, logged and counted");
}

// ---- segmentation layouts ---------------------------------------------------------------------------------------------------------
static void test_seg_layouts() {
  const std::string d = fresh("seg_shapenet");
  check(write_synthetic_points(d, true, 4, 96, 9, "mix") == 20, "write_synthetic_points seg: 20 objects");
  PointsLoadOptions o = opts(true, 96);
  const PointsDataset ds = load_points_dataset(d, logged(o));
  check(ds.seg && ds.classes == 4 && ds.train.size() == 20 && ds.skipped == 0, "seg: points/ + points_label/ pair up (20 clouds, 4 parts)");
  bool ok = true;
  double worst = 0;
  for (int i = 0; i < 20; ++i) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "%04d", i + 1);
    const PointsExample* e = nullptr;
    for (const auto& x : ds.train) if (x.name.rfind(nm, 0) == 0) e = &x;
    const io::PointCloud ref = synth_composite(96, 9 * 1000003ull + static_cast<uint64_t>(i));
    if (!e) { ok = false; continue; }
    worst = std::max(worst, max_abs_diff(e->xyz, ref.xyz));
    ok = ok && e->part == ref.labels;
  }
  check(ok && worst < 2e-3, "seg: clouds and per-point labels match the generator (worst coordinate difference " + std::to_string(worst) + ")");

  // 1-based labels, as the published ShapeNet-part files have
  const std::string one = fresh("seg_1based");
  fs::copy(d, one, fs::copy_options::recursive);
  for (const auto& e : fs::directory_iterator(one + "/points_label")) {
    std::vector<int32_t> v = io::load_labels(e.path().string());
    for (int32_t& l : v) ++l;
    io::write_labels(e.path().string(), v);
  }
  const PointsDataset raw = load_points_dataset(one, logged(opts(true, 96)));
  check(raw.classes == 5 && logged_has("1-based"), "seg: 1-based files without label_offset: 5 classes and the log points at label_offset -1");
  PointsLoadOptions off = opts(true, 96);
  off.label_offset = -1;
  const PointsDataset fixed = load_points_dataset(one, off);
  bool same = fixed.classes == 4 && fixed.train.size() == ds.train.size();
  for (size_t i = 0; same && i < ds.train.size(); ++i) same = ds.train[i].part == fixed.train[i].part;
  check(same, "seg: label_offset -1 gives the 0-based labels back");

  // nested category folders (DIR/<synset>/points + points_label)
  const std::string nest = fresh("seg_nested");
  fs::create_directories(nest + "/02691156");
  fs::copy(d + "/points", nest + "/02691156/points", fs::copy_options::recursive);
  fs::copy(d + "/points_label", nest + "/02691156/points_label", fs::copy_options::recursive);
  check(load_points_dataset(nest, opts(true, 96)).train.size() == 20, "seg: DIR/<category>/points + points_label is found one level down");

  // label column
  const std::string col = fresh("seg_column");
  write_synthetic_points(col, true, 4, 64, 9, "xyz", "column");
  PointsLoadOptions lc = opts(true, 64);
  lc.label_column = true;
  const PointsDataset cd = load_points_dataset(col, lc);
  bool colok = cd.train.size() == 20 && cd.classes == 4;
  for (const auto& e : cd.train) colok = colok && e.part.size() == 64 && *std::max_element(e.part.begin(), e.part.end()) <= 3;
  check(colok, "seg: x y z label per line with label_column (20 clouds)");
  check(says(err_of([&] { load_points_dataset(col, opts(true, 64)); }), "label_column"), "seg: a folder of plain clouds without label_column says what to pass");

  // list: cloud<TAB>labelfile
  std::string rows;
  for (const auto& e : fs::directory_iterator(d + "/points")) {  // the file extensions cycle through the four formats
    const std::string stem = e.path().stem().string();
    if (std::stoi(stem) <= 6) rows += "points/" + e.path().filename().string() + "\tpoints_label/" + stem + ".seg\n";
  }
  put(d + "/pairs.tsv", rows);
  check(load_points_dataset(d + "/pairs.tsv", opts(true, 96)).train.size() == 6, "seg: list lines cloud<TAB>labelfile");

  // damaged label material
  const std::string dm = fresh("seg_damaged");
  fs::copy(d, dm, fs::copy_options::recursive);
  fs::remove(dm + "/points_label/0002.seg");
  PointsLoadOptions lg = logged(opts(true, 96));
  check(load_points_dataset(dm, lg).train.size() == 19 && logged_has("no label file"), "seg: a cloud without a label file is left out and logged");
  put(dm + "/points_label/0003.seg", "1\n2\n3\n");
  PointsLoadOptions lg2 = logged(opts(true, 96));
  const PointsDataset sk = load_points_dataset(dm, lg2);
  check(sk.skipped == 1 && sk.train.size() == 18, "seg: a label file with the wrong number of lines skips that cloud (count mismatch)");
  PointsLoadOptions few = opts(true, 96);
  few.classes = 3;
  check(says(err_of([&] { load_points_dataset(d, few); }), "outside 0..2"), "seg: a label beyond classes is an error naming the range");
  PointsLoadOptions capc = opts(true, 96);
  capc.max_clouds = 7;
  check(load_points_dataset(d, capc).train.size() == 7, "seg: max_clouds 7");
  // ignored (negative) labels stay negative and do not count as classes
  std::vector<int32_t> lab = io::load_labels(d + "/points_label/0001.seg");
  for (size_t i = 0; i < 10; ++i) lab[i] = -1;
  const std::string ig = fresh("seg_ignore");
  fs::copy(d, ig, fs::copy_options::recursive);
  io::write_labels(ig + "/points_label/0001.seg", lab);
  const PointsDataset igd = load_points_dataset(ig, opts(true, 96));
  const PointsExample* e1 = nullptr;
  for (const auto& x : igd.train) if (x.name.rfind("0001", 0) == 0) e1 = &x;
  int neg = 0;
  if (e1) for (int32_t l : e1->part) neg += l < 0;
  check(igd.classes == 4 && e1 && neg == 10, "seg: negative labels are kept as ignored points (10) and do not add classes");
  // a seg split
  PointsLoadOptions sp = opts(true, 96);
  sp.test_fraction = 0.25;
  const PointsDataset sps = load_points_dataset(d, sp);
  check(sps.test.size() == 5 && sps.train.size() == 15, "seg: test_fraction 0.25 of 20 clouds holds out 5");
}

// ---- malformed input --------------------------------------------------------------------------------------------------------------
static void test_malformed() {
  check(says(err_of([] { load_points_dataset("/nonexistent/points", opts(false, 64)); }), "no such file"), "missing path: a readable error");
  const std::string empty = fresh("empty");
  check(says(err_of([&] { load_points_dataset(empty, opts(false, 64)); }), "no class sub-folders"), "empty folder: says what layout is expected");
  check(says(err_of([&] { load_points_dataset(empty, opts(true, 64)); }), "points_label"), "empty folder, segmentation: names points/ and points_label/");
  const std::string onlytxt = fresh("only_notes");
  put(onlytxt + "/cat/readme.md", "not a cloud");
  check(says(err_of([&] { load_points_dataset(onlytxt, opts(false, 64)); }), "none of the class folders"), "class folders without cloud files: an error");
  const std::string d = fresh("cls_for_bad");
  write_synthetic_points(d, false, 6, 64, 2, "mix");
  check(says(err_of([&] { load_points_dataset(d, opts(false, 0)); }), "points must be"), "points = 0 is an error");
  PointsLoadOptions tf = opts(false, 64);
  tf.test_fraction = 1.0;
  check(says(err_of([&] { load_points_dataset(d, tf); }), "test_fraction"), "test_fraction = 1 is an error");
  PointsLoadOptions lim = opts(false, 64);
  lim.max_bytes = 1000;
  check(says(err_of([&] { load_points_dataset(d, lim); }), "above the limit"), "a dataset larger than max_bytes is refused before anything is read");
  const std::string solo = fresh("one_class");
  write_synthetic_points(solo, false, 3, 64, 2, "xyz");
  for (const char* c : {"cube", "cylinder", "cone", "torus"}) fs::remove_all(solo + "/" + c);
  check(says(err_of([&] { load_points_dataset(solo, opts(false, 64)); }), "two classes"), "a single class folder: needs two classes");

  // garbage files in a class folder: a few are skipped, many are an error
  const std::string g = fresh("garbage");
  write_synthetic_points(g, false, 6, 64, 2, "xyz");
  put(g + "/cone/cone_0001.xyz", "this is not a point cloud\n");
  PointsLoadOptions lo = logged(opts(false, 64));
  const PointsDataset ok = load_points_dataset(g, lo);
  check(ok.skipped == 1 && ok.train.size() == 29 && logged_has("skipped:"), "1 garbage file of 30: skipped, logged with the reason");
  for (const char* c : {"cone", "cube"}) for (int i = 1; i <= 6; ++i) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "/%s/%s_%04d.xyz", c, c, i);
    put(g + nm, "1 2\n3 4 5 6 7 8 9\n");
  }
  check(says(err_of([&] { load_points_dataset(g, opts(false, 64)); }), "unreadable"), "12 garbage files of 30: an error naming the first problem");
  // truncated binary files
  const std::string t = fresh("truncated");
  write_synthetic_points(t, false, 6, 64, 2, "npy");
  const std::string npy = slurp(t + "/cone/cone_0001.npy");
  put(t + "/cone/cone_0001.npy", npy.substr(0, npy.size() / 2));
  const PointsDataset tr = load_points_dataset(t, opts(false, 64));
  check(tr.skipped == 1 && tr.train.size() == 29, "a truncated .npy is skipped");
  // every file bad
  const std::string allbad = fresh("all_bad");
  put(allbad + "/a/x.xyz", "nope\n");
  put(allbad + "/b/y.xyz", "nope\n");
  check(says(err_of([&] { load_points_dataset(allbad, opts(false, 64)); }), "none of the 2 files"), "every file unreadable: an error");
}

// ---- batches --------------------------------------------------------------------------------------------------------------------------
static void test_batches() {
  const PointsDataset ds = synth_points_dataset(false, 4, 32, 1, 0.0);  // 20 clouds
  std::vector<size_t> order(ds.train.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = order.size() - 1 - i;  // reversed, to prove `order` is honoured
  Tensor pts, lab;
  const int distinct = fill_points_batch(ds.train, order, 18, 6, 32, false, nullptr, 0, pts, lab);
  check(distinct == 6 && pts.shape() == std::vector<int64_t>({6, 3, 1, 32}) && lab.shape() == std::vector<int64_t>({6}), "batch: points [B,3,1,N], labels [B]");
  bool layout = true, labels = true;
  for (int b = 0; b < 6; ++b) {
    const PointsExample& e = ds.train[order[(18 + static_cast<size_t>(b)) % order.size()]];  // rows 18, 19, then wrap to 0..3
    labels = labels && lab[static_cast<size_t>(b)] == static_cast<float>(e.label);
    for (int n = 0; n < 32; ++n)
      for (int c = 0; c < 3; ++c) layout = layout && pts[(static_cast<size_t>(b) * 3 + static_cast<size_t>(c)) * 32 + static_cast<size_t>(n)] == e.xyz[static_cast<size_t>(n) * 3 + static_cast<size_t>(c)];
  }
  check(layout && labels, "batch: channel-first layout, the order list is honoured, the end wraps around");
  const std::vector<size_t> two{0, 1};
  check(fill_points_batch(ds.train, two, 0, 6, 32, false, nullptr, 0, pts, lab) == 2, "batch: a set smaller than B reports its distinct rows");

  io::Augment aug;
  Tensor p1, p2, p3, l1;
  fill_points_batch(ds.train, order, 0, 4, 32, false, &aug, 77, p1, l1);
  fill_points_batch(ds.train, order, 0, 4, 32, false, &aug, 77, p2, l1);
  fill_points_batch(ds.train, order, 0, 4, 32, false, &aug, 78, p3, l1);
  Tensor plain;
  fill_points_batch(ds.train, order, 0, 4, 32, false, nullptr, 0, plain, l1);
  auto equal = [](const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::equal(a.data(), a.data() + a.numel(), b.data()); };
  check(equal(p1, p2) && !equal(p1, p3) && !equal(p1, plain), "batch: augmentation is deterministic per seed and differs between seeds");
  bool bounded = true;
  for (int b = 0; b < 4; ++b) for (int n = 0; n < 32; ++n) {
    double r = 0;
    for (int c = 0; c < 3; ++c) r += double(p1[(static_cast<size_t>(b) * 3 + static_cast<size_t>(c)) * 32 + static_cast<size_t>(n)]) * p1[(static_cast<size_t>(b) * 3 + static_cast<size_t>(c)) * 32 + static_cast<size_t>(n)];
    bounded = bounded && std::sqrt(r) < 1.25 + 0.1;
  }
  check(bounded, "batch: augmented points stay within scale_hi + jitter of the unit sphere");

  const PointsDataset sg = synth_points_dataset(true, 2, 40, 1, 0.0);  // 10 objects
  std::vector<size_t> ord(sg.train.size());
  for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
  Tensor sp, sl;
  fill_points_batch(sg.train, ord, 3, 3, 40, true, nullptr, 0, sp, sl);
  bool segok = sl.shape() == std::vector<int64_t>({3 * 40});
  for (int b = 0; b < 3; ++b) for (int n = 0; n < 40; ++n) segok = segok && sl[static_cast<size_t>(b) * 40 + static_cast<size_t>(n)] == static_cast<float>(sg.train[static_cast<size_t>(3 + b)].part[static_cast<size_t>(n)]);
  check(segok, "batch (segmentation): labels [B*N], row b*N + n");
  check(says(err_of([&] { fill_points_batch(ds.train, order, 0, 2, 64, false, nullptr, 0, pts, lab); }), "needs 64"), "batch: a cloud with the wrong number of points is an error");
  check(says(err_of([&] { fill_points_batch(ds.train, order, 0, 2, 32, true, nullptr, 0, pts, lab); }), "no per-point labels"), "batch: segmentation without part labels is an error");
  check(!err_of([&] { fill_points_batch({}, order, 0, 2, 32, false, nullptr, 0, pts, lab); }).empty(), "batch: an empty set is an error");
}

// ---- metrics ------------------------------------------------------------------------------------------------------------------------------
static void test_confusion() {
  Confusion c(3);
  check(std::isnan(c.accuracy()) && std::isnan(c.mean_iou()) && std::isnan(c.mean_class_accuracy()), "Confusion: empty -> NaN");
  // class 0: 4 right, 1 -> 1; class 1: 2 right; class 2 never occurs but is predicted twice
  for (int i = 0; i < 4; ++i) c.add(0, 0);
  c.add(0, 1);
  c.add(1, 1);
  c.add(1, 1);
  c.add(1, 2);
  c.add(0, 2);
  c.add(-1, 0);  // ignored
  c.add(0, 3);   // ignored
  c.add(5, 1);   // ignored
  check(c.total() == 9, "Confusion: out-of-range entries are ignored");
  check(std::fabs(c.accuracy() - 6.0 / 9.0) < 1e-12, "Confusion: accuracy 6/9");
  check(std::fabs(c.mean_class_accuracy() - (4.0 / 6.0 + 2.0 / 3.0) / 2) < 1e-12, "Confusion: mean class accuracy skips classes that never occur");
  check(std::fabs(c.iou(0) - 4.0 / 6.0) < 1e-12 && std::fabs(c.iou(1) - 2.0 / 4.0) < 1e-12 && std::fabs(c.iou(2) - 0.0) < 1e-12, "Confusion: IoU = TP / (TP + FP + FN)");
  Confusion d(3);
  d.add(0, 0);
  check(std::isnan(d.iou(2)) && std::fabs(d.mean_iou() - 1.0) < 1e-12, "Confusion: a class that neither occurs nor is predicted has no IoU and is left out of the mean");
}

int main() {
  g_root = (fs::temp_directory_path() / ("aic_points_data_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  try {
    test_synthetic();
    test_class_folders();
    test_modelnet_layouts();
    test_lists();
    test_seg_layouts();
    test_malformed();
    test_batches();
    test_confusion();
  } catch (const std::exception& e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    ++g_failures;
  }
  std::error_code ec;
  fs::remove_all(g_root, ec);
  if (g_failures) { std::printf("%d FAILED\n", g_failures); return 1; }
  std::printf("all passed\n");
  return 0;
}
