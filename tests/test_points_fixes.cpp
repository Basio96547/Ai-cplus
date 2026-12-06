// Regression tests for the review findings on the PointNet engine (CPU; tests/test_points_fixes_gpu.cpp has the device and CLI half).
//  * segmentation prediction gives ONE LABEL PER INPUT POINT, in the input's order (nearest-neighbour propagation from the points the
//    network saw): any input size (fewer / more points than N, a mesh's vertices), equivariance under a permutation of the input, duplicate
//    points get the same label, the accuracy is over all input points; io::nearest_points against brute force (ties, duplicates, speed)
//  * .seg output names are unique within a run (a/x.xyz and b/x.xyz, the same stem in one folder, the same file twice, case clashes)
//  * label_offset leaves the negative "ignored" labels alone (dataset loader and prediction accuracy)
//  * text clouds: a UTF-8 byte-order mark is skipped (clouds, label files, OFF, list files), UTF-16 and decimal commas are errors that say
//    so instead of a silent misparse; the legitimate comma / semicolon / blank layouts still load
//  * batch statistics need 2 clouds only where a BatchNorm acts on [B,C] (T-Nets, classification head): a segmentation model without
//    T-Nets trains at batch 1 (and its gradients are right); freeze_bn trains with the running statistics (batch 1 for any model), keeps the
//    statistics bit for bit and says so
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <unistd.h>

#include "engine/points_data.h"
#include "engine/points_train.h"
#include "io/pointcloud.h"
#include "io/safetensors.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;
namespace pn = aic::test::pn;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
}
static std::string err_of(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); } catch (...) { return "<other>"; }
  return "";
}
static bool says(const std::string& msg, const char* needle) { return msg.find(needle) != std::string::npos; }
static double secs_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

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
static size_t file_lines(const std::string& p) {
  std::ifstream f(p);
  size_t n = 0;
  std::string l;
  while (std::getline(f, l)) ++n;
  return n;
}
static const char* kBom = "\xEF\xBB\xBF";

struct Recorder {
  std::vector<std::string> logs;
  EventSink sink() { return [this](const Event& e) { if (e.kind == Event::Kind::Log) logs.push_back(e.text); }; }
  bool logged(const char* needle) const { for (const std::string& l : logs) if (says(l, needle)) return true; return false; }
};

static PointsSpec base_spec(const std::string& task, const std::string& out) {
  PointsSpec s;
  s.data = "synthetic";
  s.task = task;
  s.size = "tiny";
  s.out_dir = out;
  return s;
}

// ---- io::nearest_points -------------------------------------------------------------------------------------------------------------
static std::vector<uint32_t> brute_nearest(const std::vector<float>& ref, const std::vector<float>& q) {
  std::vector<uint32_t> out(q.size() / 3);
  for (size_t i = 0; i < out.size(); ++i) {
    double best = 1e300;
    uint32_t bi = 0;
    for (size_t j = 0; j < ref.size() / 3; ++j) {
      double d2 = 0;
      for (size_t c = 0; c < 3; ++c) { const double d = double(q[i * 3 + c]) - double(ref[j * 3 + c]); d2 += d * d; }
      if (d2 < best) { best = d2; bi = static_cast<uint32_t>(j); }  // strict: the lowest index wins a tie
    }
    out[i] = bi;
  }
  return out;
}

static void test_nearest() {
  std::mt19937 rng(5);
  std::normal_distribution<float> nd;
  bool exact = true;
  size_t cases = 0;
  for (size_t nr : {1u, 2u, 3u, 17u, 100u, 1000u})
    for (size_t nq : {1u, 40u, 500u}) {
      std::vector<float> ref(nr * 3), q(nq * 3);
      for (float& v : ref) v = nd(rng);
      for (float& v : q) v = nd(rng) * 1.5f;
      exact = exact && io::nearest_points(ref, q) == brute_nearest(ref, q);
      ++cases;
    }
  check(exact, "nearest_points: identical to brute force on " + std::to_string(cases) + " random clouds (1..1000 references)");
  // exact ties: an integer lattice queried at cell centres and edge midpoints (equidistant from several references): the lowest index wins
  std::vector<float> lat, lq;
  for (int x = 0; x < 6; ++x) for (int y = 0; y < 6; ++y) for (int z = 0; z < 6; ++z) lat.insert(lat.end(), {float(x), float(y), float(z)});
  for (int x = 0; x < 6; ++x) for (int y = 0; y < 6; ++y) for (int z = 0; z < 6; ++z) { lq.insert(lq.end(), {x + 0.5f, y + 0.5f, z + 0.5f}); lq.insert(lq.end(), {float(x), y + 0.5f, float(z)}); }
  check(io::nearest_points(lat, lq) == brute_nearest(lat, lq), "nearest_points: exact distance ties go to the lowest reference index (lattice, 432 tie queries)");
  // duplicates, collinear and identical references
  const std::vector<float> dup = {1, 1, 1, 1, 1, 1, 5, 5, 5, 1, 1, 1}, dq = {1, 1, 1, 5, 5, 5, 2, 2, 2};
  const auto dn = io::nearest_points(dup, dq);
  check(dn.size() == 3 && dn[0] == 0 && dn[1] == 2 && dn[2] == 0, "nearest_points: duplicate references (the first copy is reported)");
  std::vector<float> line, lineq;
  for (int i = 0; i < 300; ++i) line.insert(line.end(), {float(i) * 0.01f, 0, 0});
  for (int i = 0; i < 100; ++i) lineq.insert(lineq.end(), {float(i) * 0.037f, 0.3f, -0.2f});
  check(io::nearest_points(line, lineq) == brute_nearest(line, lineq), "nearest_points: collinear references");
  const std::vector<float> same(3 * 50, 0.25f);
  const auto sn = io::nearest_points(same, {0.f, 0.f, 0.f, 9.f, 9.f, 9.f});
  check(sn.size() == 2 && sn[0] == 0 && sn[1] == 0, "nearest_points: 50 identical references");
  check(io::nearest_points({0, 0, 0}, {}).empty() && io::nearest_points({}, {}).empty(), "nearest_points: no queries is an empty result");
  check(says(err_of([] { io::nearest_points({}, {1, 2, 3}); }), "no reference") && says(err_of([] { io::nearest_points({1, 2}, {1, 2, 3}); }), "triples"), "nearest_points: no references / ragged coordinates are errors");
  // speed: a million queries against a few thousand references must not be a brute-force loop
  std::vector<float> ref(3 * 4096), many(3 * 1000000);
  for (float& v : ref) v = nd(rng);
  for (float& v : many) v = nd(rng);
  const auto t0 = std::chrono::steady_clock::now();
  const auto big = io::nearest_points(ref, many);
  const double dt = secs_since(t0);
  bool in_range = big.size() == 1000000;
  for (size_t i = 0; i < 2000 && in_range; ++i) in_range = brute_nearest(ref, {many[i * 3], many[i * 3 + 1], many[i * 3 + 2]})[0] == big[i];
  check(in_range && dt < 20.0, "nearest_points: 1,000,000 queries against 4096 references in " + std::to_string(dt) + " s (2000 of them checked against brute force)");
}

// parse_xyz_text that reports a refusal as an empty cloud (the check on it then fails) instead of ending the whole test
static io::PointCloud parse_or_empty(const std::string& text, const io::PointLoadOptions& o) {
  try { return io::parse_xyz_text(text, o); } catch (const std::exception&) { return io::PointCloud(); }
}

// ---- text clouds: byte-order mark, UTF-16, decimal commas -----------------------------------------------------------------------------
static void test_text() {
  io::PointLoadOptions o;
  auto first_is = [](const io::PointCloud& pc, float x, float y, float z) { return pc.size() >= 1 && pc.xyz[0] == x && pc.xyz[1] == y && pc.xyz[2] == z; };
  io::PointCloud pc = parse_or_empty(std::string(kBom) + "0.1 0.2 0.3\n1 2 3\n4 5 6\n", o);
  check(pc.size() == 3 && first_is(pc, 0.1f, 0.2f, 0.3f), "text: a UTF-8 byte-order mark in front of the first point is skipped (3 points, the first intact)");
  pc = parse_or_empty(std::string(kBom) + "x,y,z\n1,2,3\n4,5,6\n", o);
  check(pc.size() == 2 && first_is(pc, 1, 2, 3), "text: byte-order mark + CSV header: the header is skipped, 2 points");
  pc = parse_or_empty(std::string(kBom) + "2\n1 2 3\n4 5 6\n", o);
  check(pc.size() == 2 && first_is(pc, 1, 2, 3), "text: byte-order mark + .pts point count line");
  io::PointLoadOptions lc;
  lc.label_column = true;
  pc = parse_or_empty(std::string(kBom) + "1 2 3 7\n4 5 6 8\n", lc);
  check(pc.size() == 2 && pc.labels == std::vector<int32_t>({7, 8}), "text: byte-order mark + label column");
  const std::string d = fresh("text");
  bool all_ext = true;
  for (const char* ext : {"xyz", "txt", "pts", "csv"}) {
    put(d + "/bom." + ext, std::string(kBom) + "0.5 0.25 1\n1 2 3\n");
    try { all_ext = all_ext && first_is(io::load_point_cloud(d + "/bom." + ext), 0.5f, 0.25f, 1.0f); } catch (...) { all_ext = false; }
  }
  check(all_ext, "text: the file loader skips the mark for .xyz .txt .pts .csv");
  put(d + "/bom.seg", std::string(kBom) + "1\n2\n3\n");
  std::vector<int32_t> bom_labels;
  try { bom_labels = io::load_labels(d + "/bom.seg", 3); } catch (const std::exception&) {}
  check(bom_labels == std::vector<int32_t>({1, 2, 3}), "labels: a .seg file with a byte-order mark");
  const std::string off = std::string(kBom) + "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
  io::PointLoadOptions vo;
  vo.mesh_points = 0;
  size_t off_points = 0;
  try { off_points = io::parse_off(off, vo).size(); } catch (const std::exception&) {}
  check(off_points == 3, "off: a byte-order mark in front of the OFF magic");
  check(says(err_of([&] { io::parse_xyz_text(std::string("1 2 3\n") + kBom + "4 5 6\n", o, "mid.xyz"); }), "not a number"), "text: a mark in the middle of the file is still an error (only the file start is special)");
  const std::string u16 = std::string("\xFF\xFE") + std::string("1\0 \0" "2\0", 6);
  check(says(err_of([&] { io::parse_xyz_text(u16, o, "u16.xyz"); }), "UTF-16") && says(err_of([&] { io::parse_xyz_text(std::string("\xFE\xFF") + "1 2 3", o, "u16.xyz"); }), "UTF-8"), "text: UTF-16 (either byte order) is refused with a message that says to save as UTF-8");
  // decimal commas: an error naming the line and the token, whatever the column separator
  struct Dc { const char* text; const char* what; };
  const Dc bad[] = {{"0,5 1,25 3,0\n1,5 2,5 3,5\n", "blanks"}, {"0,5;1,25;3,0\n1,5;2,5;3,5\n", "semicolons"}, {"1.0 2.0 3.0\n0,5 1,25 3,0\n", "second line"},
                    {"x y z\n0,5\t1,25\t3,0\n", "tabs after a header"}, {"-0,5 +1,25e2 3,0\n", "signs and exponent"}, {"1,5 2,5 3,5 7\n", "four columns"}};
  bool dc_ok = true;
  std::string dc_msg;
  for (const Dc& c : bad) {
    const std::string m = err_of([&] { io::parse_xyz_text(c.text, o, "dc.xyz"); });
    const bool ok = says(m, "decimal comma") && says(m, "line ") && says(m, "dc.xyz");
    if (!ok) dc_msg += std::string(" [") + c.what + ": " + (m.empty() ? "loaded silently" : m) + "]";
    dc_ok = dc_ok && ok;
  }
  check(dc_ok, "text: decimal commas (blanks, semicolons, tabs, signs, exponents) are an error naming the line and the token" + dc_msg);
  const std::string m = err_of([&] { io::parse_xyz_text("0.1 0.2 0.3\n0,5 1,25 3,0\n", o, "dc.xyz"); });
  check(says(m, "line 2") && says(m, "\"0,5\""), "text: the message names line 2 and the token \"0,5\" (" + m.substr(0, 60) + "...)");
  // layouts that must keep loading
  struct Ok { const char* text; size_t n; const char* what; };
  const Ok good[] = {{"0.5, 1.25, 3.0\n1.5, 2.5, 3.5\n", 2, "comma + blank"}, {"0.5,1.25,3.0\n1.5,2.5,3.5\n", 2, "commas"}, {"0.5;1.25;3.0\n", 1, "semicolons"},
                     {"1,2,3\n4,5,6\n", 2, "integer CSV"}, {"0.5 ,1.25 ,3.0\n", 1, "blank before comma"}, {"x,y,z\n1.5,2.5,3.5\n", 1, "CSV header"},
                     {"1e3 2.5e-1 -3\n", 1, "exponents"}, {"1,000.5 2 3\n", 0, "thousands separator (not our concern)"}};
  bool loads = true;
  std::string bad_what;
  for (const Ok& c : good) {
    if (c.n == 0) continue;
    try { loads = loads && io::parse_xyz_text(c.text, o).size() == c.n; } catch (const std::exception& e) { loads = false; bad_what += std::string(" [") + c.what + ": " + e.what() + "]"; }
  }
  check(loads, "text: comma + blank, plain commas, semicolons, integer CSV, headers and exponents still load" + bad_what);
}

// ---- list files with a byte-order mark -------------------------------------------------------------------------------------------------
static void test_list_bom() {
  const std::string d = fresh("list_bom");
  write_synthetic_points(d + "/clouds", false, 4, 64, 3, "xyz");
  std::string rows;
  for (int c = 0; c < kSynthShapes; ++c)
    for (int i = 1; i <= 4; ++i) {
      char b[160];
      std::snprintf(b, sizeof b, "clouds/%s/%s_%04d.xyz\t%s\n", synth_shape_name(c), synth_shape_name(c), i, synth_shape_name(c));
      rows += b;
    }
  put(d + "/list.tsv", std::string(kBom) + rows);
  PointsLoadOptions lo;
  lo.points = 64;
  lo.test_fraction = 0.0;
  const PointsDataset ds = load_points_dataset(d + "/list.tsv", lo);
  check(ds.skipped == 0 && ds.classes == 5 && ds.train.size() == 20, "list file with a byte-order mark: the first path is read intact (20 clouds, 5 classes, none skipped; got " + std::to_string(ds.train.size()) + " clouds, " + std::to_string(ds.skipped) + " skipped)");
}

// ---- label_offset and the ignored labels ------------------------------------------------------------------------------------------------
static void test_label_offset_data() {
  check(apply_label_offset(-1, 1) == -1 && apply_label_offset(-7, 3) == -7 && apply_label_offset(0, 1) == 1 && apply_label_offset(3, -1) == 2 && apply_label_offset(0, -1) == -1 &&
            apply_label_offset(2147483647, 5) == 2147483647,
        "apply_label_offset: negative labels stay, real labels move, a real label pushed below 0 becomes ignored, no overflow");
  const std::string d = fresh("offset_data");
  std::map<int, size_t> raw_hist;
  for (int i = 0; i < 6; ++i) {
    io::PointCloud pc = synth_composite(40, 100 + static_cast<uint64_t>(i));
    for (size_t k = 0; k < pc.labels.size(); ++k) if ((k + static_cast<size_t>(i)) % 5 == 0) pc.labels[k] = -1;  // a fifth of the points is ignored
    for (int32_t l : pc.labels) ++raw_hist[l];
    char b[64];
    std::snprintf(b, sizeof b, "/%02d.xyz", i);
    io::write_xyz(d + b, pc);
  }
  auto load = [&](int offset) {
    PointsLoadOptions lo;
    lo.seg = true; lo.label_column = true; lo.points = 40; lo.test_fraction = 0.0; lo.label_offset = offset; lo.classes = 8;
    return load_points_dataset(d, lo);
  };
  auto hist = [](const PointsDataset& ds) {
    std::map<int, size_t> h;
    for (const PointsExample& e : ds.train) for (int32_t l : e.part) ++h[l];
    return h;
  };
  const auto h0 = hist(load(0)), h1 = hist(load(1));
  bool shifted = h1.count(-1) && h0.count(-1) && h1.at(-1) == h0.at(-1) && h1.at(-1) == raw_hist[-1];
  for (const auto& kv : h0) if (kv.first >= 0) shifted = shifted && h1.count(kv.first + 1) && h1.at(kv.first + 1) == kv.second;
  check(shifted && !h1.count(0), "label_offset +1: the ignored (-1) labels stay -1 (" + std::to_string(h1.count(-1) ? h1.at(-1) : 0) + " points), every real label moves up by one, nothing lands on class 0");
  const auto hm = hist(load(-1));
  check(hm.count(-1) && hm.at(-1) == raw_hist[-1] + raw_hist[0], "label_offset -1: the ignored labels and the 0 labels (1-based files: 0 = unlabelled) are ignored after the shift");
}

// ---- segmentation prediction -------------------------------------------------------------------------------------------------------------
static std::string g_seg_model;

static std::vector<PointsPrediction> predict_seg(const std::vector<std::string>& inputs, const std::string& out = "", bool label_column = false, int offset = 0, int batch = 4) {
  PointsPredictSpec p;
  p.model_dir = g_seg_model;
  p.inputs = inputs;
  p.out_dir = out;
  p.label_column = label_column;
  p.label_offset = offset;
  p.batch = batch;
  Control ctl;
  return predict_points_cpu(p, nullptr, ctl);
}

static std::set<int32_t> distinct(const std::vector<int32_t>& v) { return std::set<int32_t>(v.begin(), v.end()); }

static void test_predict_per_point() {
  const std::string d = fresh("pp");
  // three clouds of different sizes around the model's N = 128: more points (300), exactly N, fewer (77)
  const size_t sizes[] = {300, 128, 77};
  std::vector<std::string> in;
  std::vector<io::PointCloud> clouds;
  for (size_t k = 0; k < 3; ++k) {
    io::PointCloud pc = synth_composite(sizes[k], 500 + k);
    pc.labels.clear();
    in.push_back(d + "/c" + std::to_string(sizes[k]) + ".xyz");
    io::write_xyz(in.back(), pc);
    clouds.push_back(pc);
  }
  const std::string out = fresh("pp_out");
  const auto preds = predict_seg(in, out);
  bool sizes_ok = preds.size() == 3, files_ok = true, range_ok = true, counts_ok = true;
  std::set<int32_t> seen;
  for (size_t k = 0; k < preds.size() && k < 3; ++k) {
    const PointsPrediction& p = preds[k];
    sizes_ok = sizes_ok && p.part.size() == sizes[k] && p.sampled == 128;
    files_ok = files_ok && !p.seg_file.empty() && file_lines(p.seg_file) == sizes[k] && io::load_labels(p.seg_file, sizes[k]) == p.part;
    range_ok = range_ok && std::all_of(p.part.begin(), p.part.end(), [](int32_t l) { return l >= 0 && l < 4; });
    counts_ok = counts_ok && std::accumulate(p.part_counts.begin(), p.part_counts.end(), 0) == static_cast<int>(sizes[k]);
    for (int32_t l : p.part) seen.insert(l);
  }
  check(sizes_ok, "predict seg: one label per INPUT point whatever the model's N: 300, 128 and 77 input points give 300, 128 and 77 labels (N = 128)");
  check(files_ok, "predict seg: each .seg file holds exactly one line per input point and equals the returned labels");
  check(range_ok && counts_ok, "predict seg: labels in 0..3, part counts add up to the number of input points");
  check(seen.size() >= 3, "predict seg: the labels are not constant (" + std::to_string(seen.size()) + " different parts over the three clouds)");

  // permutation equivariance: shuffling the input shuffles the labels the same way (the order of the output is the order of the input)
  const io::PointCloud& x = clouds[1];  // 128 points = N: the network sees every point
  std::vector<size_t> perm(x.size());
  std::iota(perm.begin(), perm.end(), size_t{0});
  std::mt19937 rng(17);
  std::shuffle(perm.begin(), perm.end(), rng);
  io::PointCloud xp;
  for (size_t i : perm) xp.xyz.insert(xp.xyz.end(), {x.xyz[i * 3], x.xyz[i * 3 + 1], x.xyz[i * 3 + 2]});
  io::write_xyz(d + "/perm.xyz", xp);
  const auto pa = predict_seg({in[1]}), pb = predict_seg({d + "/perm.xyz"});
  bool equivariant = pa.size() == 1 && pb.size() == 1 && pa[0].part.size() == 128 && pb[0].part.size() == 128;
  size_t moved = 0;
  for (size_t i = 0; equivariant && i < perm.size(); ++i) { equivariant = pb[0].part[i] == pa[0].part[perm[i]]; moved += perm[i] != i; }
  check(equivariant && moved > 100 && distinct(pa[0].part).size() >= 2, "predict seg: a shuffled copy of the cloud gets the same labels, shuffled the same way (the order of the labels is the order of the input; " + std::to_string(moved) + " of 128 points moved)");

  // identical coordinates get identical labels, also when the network saw only some of them: 256 points = the cloud twice
  io::PointCloud twice = x;
  twice.xyz.insert(twice.xyz.end(), x.xyz.begin(), x.xyz.end());
  io::write_xyz(d + "/twice.xyz", twice);
  const auto pt = predict_seg({d + "/twice.xyz"});
  bool same = pt.size() == 1 && pt[0].part.size() == 256 && pt[0].sampled == 128;
  for (size_t i = 0; same && i < 128; ++i) same = pt[0].part[i] == pt[0].part[i + 128];
  check(same, "predict seg: 256 points that are one cloud twice: the network sees 128 of them, every point still gets a label and the copies agree");

  // accuracy over ALL input points, against labels in the file
  io::PointCloud lab = synth_composite(300, 900);
  io::write_xyz(d + "/lab.xyz", lab);
  const auto pl = predict_seg({d + "/lab.xyz"}, "", true);
  size_t ok = 0;
  for (size_t i = 0; pl.size() == 1 && i < lab.size(); ++i) ok += pl[0].part[i] == lab.labels[i];
  const double want = static_cast<double>(ok) / 300.0;
  check(pl.size() == 1 && std::fabs(pl[0].accuracy - want) < 1e-12 && want > 0.7, "predict seg: --label-column accuracy is over all 300 input points (" + std::to_string(want) + " from the returned labels and the file, reported " + std::to_string(pl.empty() ? -1.0 : pl[0].accuracy) + ")");

  // label_offset +1 with ignored (-1) labels: the ignored points are not scored. File label = class - 1; class 0 (the base) has no file
  // label below 0 to be written as, so it is the ignored one (-1).
  io::PointCloud sh = lab;
  for (int32_t& l : sh.labels) l = l >= 1 ? l - 1 : -1;
  io::write_xyz(d + "/shifted.xyz", sh);
  const auto ps = predict_seg({d + "/shifted.xyz"}, "", true, 1);
  size_t scored = 0, hit = 0, buggy_hit = 0;
  for (size_t i = 0; ps.size() == 1 && i < sh.size(); ++i) {
    const int32_t t = sh.labels[i] + 1;
    if (sh.labels[i] >= 0) { ++scored; hit += ps[0].part[i] == t; }
    buggy_hit += ps[0].part[i] == t;  // what -1 + 1 = 0 scoring would do: the ignored points count as class 0
  }
  const double want_off = scored ? static_cast<double>(hit) / static_cast<double>(scored) : -1.0, buggy = static_cast<double>(buggy_hit) / 300.0;
  check(ps.size() == 1 && scored > 100 && scored < 290 && std::fabs(ps[0].accuracy - want_off) < 1e-12 && std::fabs(buggy - want_off) > 1e-3,
        "predict seg: label_offset +1 leaves the ignored labels out of the accuracy (" + std::to_string(scored) + " of 300 scored, accuracy " + std::to_string(want_off) + " vs " + std::to_string(buggy) + " if -1 became class 0)");

  // meshes: the labels are for the vertices, a mesh without faces gives the same
  const std::vector<float> cube = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
  const std::vector<int32_t> tri = {0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0};
  io::write_off(d + "/cube.off", cube, tri);
  io::write_off(d + "/cube_vertices.off", cube, {});
  io::PointCloud cp;
  cp.xyz = cube;
  io::write_ply(d + "/cube.ply", cp, true);
  const auto pm = predict_seg({d + "/cube.off", d + "/cube_vertices.off", d + "/cube.ply"});
  bool mesh_ok = pm.size() == 3;
  for (const auto& p : pm) mesh_ok = mesh_ok && p.part.size() == 8 && p.sampled == 128 && std::accumulate(p.part_counts.begin(), p.part_counts.end(), 0) == 8;
  check(mesh_ok, "predict seg: a mesh (.off with faces, .off without, .ply) gets one label per vertex (8), the network sees " + std::to_string(pm.empty() ? 0 : pm[0].sampled) + " points sampled on it");
}

// ---- output names ----------------------------------------------------------------------------------------------------------------------
static void test_output_names() {
  const std::string d = fresh("names");
  auto make = [&](const std::string& rel, size_t n, uint64_t seed) {
    io::PointCloud pc = synth_composite(n, seed);
    pc.labels.clear();
    const std::string p = d + "/" + rel;
    std::error_code ec;
    fs::create_directories(fs::path(p).parent_path(), ec);
    if (fs::path(p).extension() == ".ply") io::write_ply(p, pc, true); else io::write_xyz(p, pc);
    return p;
  };
  // the case of the finding: the same stem in two folders
  const std::string ax = make("a/x.xyz", 300, 1), bx = make("b/x.xyz", 200, 2);
  const std::string o1 = fresh("names_out1");
  auto p1 = predict_seg({ax, bx}, o1);
  std::vector<std::string> listed;
  for (const auto& e : fs::directory_iterator(o1)) listed.push_back(e.path().filename().string());
  std::sort(listed.begin(), listed.end());
  check(listed == std::vector<std::string>({"a_x.seg", "b_x.seg"}) && p1.size() == 2 && file_lines(o1 + "/a_x.seg") == 300 && file_lines(o1 + "/b_x.seg") == 200,
        "output names: a/x.xyz and b/x.xyz write a_x.seg (300 labels) and b_x.seg (200 labels), nothing is overwritten");
  // the plain case keeps the stem
  const std::string u = make("u/solo.xyz", 90, 3), v = make("u/duo.xyz", 95, 4);
  const std::string o2 = fresh("names_out2");
  predict_seg({u, v}, o2);
  check(fs::exists(o2 + "/solo.seg") && fs::exists(o2 + "/duo.seg"), "output names: distinct stems keep <stem>.seg");
  // one folder, one stem, two extensions
  const std::string yx = make("w/y.xyz", 100, 5), yp = make("w/y.ply", 100, 6);
  const std::string o3 = fresh("names_out3");
  predict_seg({yx, yp}, o3);
  std::vector<std::string> l3;
  for (const auto& e : fs::directory_iterator(o3)) l3.push_back(e.path().filename().string());
  std::sort(l3.begin(), l3.end());
  check(l3 == std::vector<std::string>({"y_ply.seg", "y_xyz.seg"}), "output names: y.xyz and y.ply of one folder write y_xyz.seg and y_ply.seg");
  // the same file twice
  const std::string o4 = fresh("names_out4");
  predict_seg({ax, ax}, o4);
  std::vector<std::string> l4;
  for (const auto& e : fs::directory_iterator(o4)) l4.push_back(e.path().filename().string());
  std::sort(l4.begin(), l4.end());
  check(l4.size() == 2 && l4[0] != l4[1], "output names: the same file given twice still writes two files");
  // a mess: a stem that equals another file's prefixed name, case-only differences, nesting
  const std::vector<std::string> mess = {make("m/a/x.xyz", 60, 7), make("m/b/x.xyz", 61, 8), make("m/c/a_x.xyz", 62, 9), make("m/d/Z.xyz", 63, 10), make("m/e/z.xyz", 64, 11),
                                         make("m/f/g/x.xyz", 65, 12), make("m/h/u.xyz", 66, 13)};
  const std::string o5 = fresh("names_out5");
  const auto pm = predict_seg(mess, o5);
  std::set<std::string> low;
  bool lines_ok = pm.size() == mess.size();
  for (size_t i = 0; i < pm.size(); ++i) {
    std::string base = fs::path(pm[i].seg_file).filename().string();
    for (char& c : base) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    low.insert(base);
    lines_ok = lines_ok && file_lines(pm[i].seg_file) == 60 + i;  // input i has 60 + i points
  }
  size_t files = 0;
  for (const auto& e : fs::directory_iterator(o5)) files += e.is_regular_file();
  check(low.size() == mess.size() && files == mess.size() && lines_ok, "output names: 7 inputs with clashing stems, a stem equal to another file's prefixed name and case-only differences write 7 distinct files (" + std::to_string(low.size()) + " names, " + std::to_string(files) + " files)");
}

// ---- batch size, batch statistics and frozen BatchNorm ------------------------------------------------------------------------------------
static void test_min_batch() {
  nn::PointNetConfig c;
  c.points = 16; c.classes = 3; c.batch = 1;
  check(c.min_batch() == 2 && c.has_fc_batchnorm(), "min_batch: classification (FC BatchNorm in the head and the T-Nets) needs 2 clouds");
  c.task = nn::PointNetTask::Seg;
  check(c.min_batch() == 2, "min_batch: segmentation with T-Nets needs 2 (the T-Net FC layers)");
  c.input_transform = false;
  check(c.min_batch() == 2, "min_batch: segmentation with only the feature T-Net still needs 2");
  c.feature_transform = false;
  check(c.min_batch() == 1 && !c.has_fc_batchnorm(), "min_batch: segmentation without T-Nets has only per-point BatchNorm: 1 cloud is enough");
  check(!err_of([&] { nn::build_pointnet(c); }).size(), "build: segmentation without T-Nets builds at batch 1 with batch statistics");
  c.points = 1;
  check(says(err_of([&] { nn::build_pointnet(c); }), "2 values per channel"), "build: batch statistics over a single value (1 cloud, 1 point) are refused");
  c.points = 16;
  nn::PointNetConfig k;
  k.points = 16; k.classes = 3; k.batch = 1; k.input_transform = false; k.feature_transform = false;
  check(k.min_batch() == 2 && says(err_of([&] { nn::build_pointnet(k); }), "at least 2"), "build: classification without T-Nets but with a head still refuses batch 1");
  k.head.clear();
  check(k.min_batch() == 1 && err_of([&] { nn::build_pointnet(k); }).empty(), "build: classification without T-Nets and without hidden head layers (no FC BatchNorm) builds at batch 1");
  k.head = {16};
  k.bn = nn::BnMode::Running;
  check(k.min_batch() == 1 && err_of([&] { nn::build_pointnet(k); }).empty(), "build: frozen BatchNorm needs no minimum batch");
  nn::PointNetConfig t;
  t.points = 16; t.classes = 3; t.batch = 1; t.task = nn::PointNetTask::Seg;
  check(says(err_of([&] { nn::build_pointnet(t); }), "at least 2"), "build: segmentation with T-Nets at batch 1 is still refused (BatchNorm1d over a single row)");
}

static void test_batch1_gradients() {
  // finite differences of the whole batch-statistics network at batch 1: the BatchNorm backward over the points of ONE cloud is right
  nn::PointNetConfig cfg = points_model_config("tiny", true, 1, 24, 3, false, false, 0.001);
  cfg.bn = nn::BnMode::Batch;
  cfg.with_loss = true;
  const nn::PointNetModel m = nn::build_pointnet(cfg);
  nn::PointNetWeights w = nn::init_pointnet_weights(m, 5);
  std::mt19937 rng(9);
  std::normal_distribution<float> nd;
  for (auto& kv : w) if (kv.first.find("bn") != std::string::npos && kv.first.find("running") == std::string::npos) for (size_t i = 0; i < kv.second.numel(); ++i) kv.second[i] += 0.2f * nd(rng);
  Tensor pts({1, 3, 1, 24}), lab({24});
  for (size_t i = 0; i < pts.numel(); ++i) pts[i] = 0.5f * nd(rng);
  for (size_t i = 0; i < lab.numel(); ++i) lab[i] = static_cast<float>(i % 3);
  const pn::Run base = pn::run_cpu(m, w, pts, lab, true);
  const double eps = 3e-3;
  double worst = 0;
  int n = 0;
  std::srand(3);
  for (const char* name : {"feat.conv1.weight", "feat.bn1.weight", "feat.bn2.bias", "feat.conv3.weight", "feat.bn3.weight", "conv1.weight", "bn2.bias", "conv4.weight", "conv4.bias"}) {
    Tensor& t = w.at(name);
    for (int k = 0; k < 4; ++k) {
      const size_t i = static_cast<size_t>(std::rand()) % t.numel();
      const float o = t[i];
      auto loss_at = [&](float v) { t[i] = v; return static_cast<double>(pn::run_cpu(m, w, pts, lab, true).loss); };
      const double num = (loss_at(o + static_cast<float>(eps)) - loss_at(o - static_cast<float>(eps))) / (2 * eps);
      t[i] = o;
      const double ana = base.grads.at(name)[i];
      worst = std::max(worst, std::fabs(num - ana) / std::max(1.0, std::fabs(num) + std::fabs(ana)));
      ++n;
    }
  }
  check(std::isfinite(base.loss) && worst < 2e-2, "batch 1: finite differences vs the analytic gradient on " + std::to_string(n) + " scalars of a segmentation network without T-Nets: " + std::to_string(worst));
}

static bool same_bytes(const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::memcmp(a.data(), b.data(), a.numel() * 4) == 0; }

static void test_batch1_training() {
  PointsSpec s = base_spec("seg", fresh("b1_seg"));
  s.input_transform = false; s.feature_transform = false;
  s.points = 64; s.batch = 1; s.steps = 120; s.synth_per_class = 6; s.lr = 3e-3; s.log_every = 20;
  Control ctl;
  Recorder rec;
  const PointsResult r = train_points_cpu(s, rec.sink(), ctl);
  check(r.batch == 1 && r.steps_done == 120 && std::isfinite(r.loss_last) && !r.cancelled, "train seg without T-Nets at batch 1: 120 steps, finite loss (" + std::to_string(r.loss_first) + " -> " + std::to_string(r.loss_last) + ")");
  check(r.loss_last < r.loss_first && r.accuracy_after > r.accuracy_before, "train seg at batch 1: it learns (loss falls, point accuracy " + std::to_string(r.accuracy_before) + " -> " + std::to_string(r.accuracy_after) + ")");
  const io::SafetensorsFile f(s.out_dir + "/model.safetensors");
  const Tensor rv = f.load("feat.bn1.running_var");
  double moved = 0;
  for (size_t i = 0; i < rv.numel(); ++i) moved = std::max(moved, std::fabs(double(rv[i]) - 1.0));
  check(moved > 1e-3, "train seg at batch 1: the BatchNorm running statistics were updated from the batch statistics (running_var moved by " + std::to_string(moved) + ")");
  PointsPredictSpec p;
  p.model_dir = s.out_dir;
  p.inputs = {g_root + "/pp/c300.xyz"};
  p.batch = 1;
  const auto pr = predict_points_cpu(p, nullptr, ctl);
  check(pr.size() == 1 && pr[0].part.size() == 300, "predict with the batch-1 model: 300 labels");
  // the requirement is still enforced where it holds
  PointsSpec c = base_spec("cls", fresh("b1_cls"));
  c.points = 64; c.batch = 1; c.steps = 2; c.synth_per_class = 4;
  const std::string e1 = err_of([&] { train_points_cpu(c, nullptr, ctl); });
  check(says(e1, "batch must be in [2, 1024]") && says(e1, "freeze_bn"), "train cls at batch 1: refused, and the message names freeze_bn (" + e1.substr(0, 70) + "...)");
  PointsSpec t = base_spec("seg", fresh("b1_segt"));
  t.points = 64; t.batch = 1; t.steps = 2; t.synth_per_class = 4;
  check(says(err_of([&] { train_points_cpu(t, nullptr, ctl); }), "batch must be in [2, 1024]"), "train seg with T-Nets at batch 1: refused");
  t.input_transform = t.feature_transform = false;
  t.batch = 0;
  check(says(err_of([&] { train_points_cpu(t, nullptr, ctl); }), "batch must be in [1, 1024]"), "train seg without T-Nets at batch 0: the range says [1, 1024]");
}

static void test_freeze_bn() {
  Control ctl;
  PointsSpec a = base_spec("cls", fresh("fz_a"));
  a.points = 64; a.batch = 16; a.steps = 100; a.synth_per_class = 20;
  const PointsResult ra = train_points_cpu(a, nullptr, ctl);
  const io::SafetensorsFile fa(a.out_dir + "/model.safetensors");
  // fine-tune with frozen BatchNorm at batch 1
  PointsSpec b = a;
  b.out_dir = fresh("fz_b");
  b.init = a.out_dir + "/model.safetensors";
  b.freeze_bn = true; b.batch = 1; b.steps = 40; b.lr = 1e-4; b.augment = false;
  Recorder rec;
  const PointsResult rb = train_points_cpu(b, rec.sink(), ctl);
  check(rb.batch == 1 && rb.steps_done == 40 && std::isfinite(rb.loss_last) && rec.logged("frozen"), "freeze_bn: a classification fine-tune at batch 1 runs (40 steps, loss " + std::to_string(rb.loss_first) + " -> " + std::to_string(rb.loss_last) + ") and the log says the BatchNorm is frozen");
  const io::SafetensorsFile fb(b.out_dir + "/model.safetensors");
  bool stats_equal = true, weights_moved = false;
  size_t n_stats = 0;
  for (const auto& kv : fa.tensors()) {
    const std::string& name = kv.first;
    const bool is_stat = name.find(".running_mean") != std::string::npos || name.find(".running_var") != std::string::npos;
    if (is_stat) { ++n_stats; stats_equal = stats_equal && same_bytes(fa.load(name), fb.load(name)); }
    else if (name.find("num_batches") == std::string::npos && name.find("conv") != std::string::npos && name.find("weight") != std::string::npos) weights_moved = weights_moved || !same_bytes(fa.load(name), fb.load(name));
  }
  check(n_stats >= 16 && stats_equal, "freeze_bn: all " + std::to_string(n_stats) + " running statistics are bit-identical to the checkpoint's after training");
  check(weights_moved, "freeze_bn: the weights did train");
  check(rb.accuracy_after + 0.15 >= ra.accuracy_after && rb.accuracy_after >= 0.7, "freeze_bn: the fine-tuned model keeps its accuracy (" + std::to_string(ra.accuracy_after) + " before, " + std::to_string(rb.accuracy_after) + " after)");
  // the same fine-tune with batch statistics does move the statistics
  PointsSpec c = b;
  c.freeze_bn = false; c.batch = 4; c.out_dir = fresh("fz_c");
  train_points_cpu(c, nullptr, ctl);
  const io::SafetensorsFile fc(c.out_dir + "/model.safetensors");
  check(!same_bytes(fa.load("feat.bn1.running_var"), fc.load("feat.bn1.running_var")), "contrast: without freeze_bn the same fine-tune changes the running statistics");
  // segmentation with T-Nets, batch 1
  PointsSpec d = base_spec("seg", fresh("fz_d"));
  d.points = 128; d.batch = 1; d.steps = 20; d.synth_per_class = 8; d.freeze_bn = true; d.lr = 1e-4; d.init = g_seg_model + "/model.safetensors";
  const PointsResult rd = train_points_cpu(d, nullptr, ctl);
  const io::SafetensorsFile fs0(g_seg_model + "/model.safetensors"), fd(d.out_dir + "/model.safetensors");
  bool seg_stats = true;
  for (const auto& kv : fs0.tensors()) if (kv.first.find(".running_") != std::string::npos) seg_stats = seg_stats && same_bytes(fs0.load(kv.first), fd.load(kv.first));
  check(rd.batch == 1 && rd.steps_done == 20 && std::isfinite(rd.loss_last) && seg_stats, "freeze_bn: segmentation with both T-Nets fine-tunes at batch 1 and keeps its statistics");
  // from scratch: allowed, but the log warns
  PointsSpec e = base_spec("cls", fresh("fz_e"));
  e.points = 64; e.batch = 2; e.steps = 3; e.synth_per_class = 4; e.freeze_bn = true;
  Recorder rec2;
  train_points_cpu(e, rec2.sink(), ctl);
  check(rec2.logged("warning: freeze_bn without init"), "freeze_bn without init: the log warns that the statistics are the initial ones");
  // a one-cloud dataset only works where one cloud is enough (segmentation without T-Nets)
  const std::string one = fresh("one_cloud");
  write_synthetic_points(one, true, 1, 32, 5, "xyz");
  for (const auto& en : fs::directory_iterator(one + "/points")) if (en.path().stem() != "0001") fs::remove(en.path());
  PointsSpec g = base_spec("seg", fresh("fz_g"));
  g.input_transform = g.feature_transform = false;
  g.points = 32; g.batch = 4; g.steps = 3; g.test_fraction = 0; g.data = one;
  Recorder rec3;
  const std::string eg = err_of([&] { train_points_cpu(g, rec3.sink(), ctl); });
  check(eg.empty() && rec3.logged("batch reduced to 1"), "a single training cloud trains where batch 1 is allowed (seg without T-Nets): " + (eg.empty() ? std::string("batch reduced to 1") : eg.substr(0, 80)));
  g.input_transform = true;
  check(says(err_of([&] { train_points_cpu(g, nullptr, ctl); }), "need at least 2 training clouds"), "a single training cloud with T-Nets: refused (batch statistics need two)");
}

static void section(const char* name, const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { check(false, std::string(name) + ": exception: " + e.what()); }
}

int main() {
  g_root = (fs::temp_directory_path() / ("aic_points_fixes_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  section("nearest", test_nearest);
  section("text", test_text);
  section("list_bom", test_list_bom);
  section("label_offset_data", test_label_offset_data);
  section("setup", [] {  // the segmentation model most tests below predict with: both T-Nets, N = 128, batch 8
    PointsSpec s = base_spec("seg", g_root + "/seg_model");
    s.points = 128; s.batch = 8; s.steps = 250; s.synth_per_class = 10;
    Control ctl;
    const PointsResult r = train_points_cpu(s, nullptr, ctl);
    g_seg_model = s.out_dir;
    check(r.held_out && r.accuracy_after > 0.75, "setup: the synthetic segmentation model (tiny, N = 128, 250 steps) reaches " + std::to_string(r.accuracy_after) + " held-out point accuracy");
  });
  section("predict_per_point", test_predict_per_point);
  section("output_names", test_output_names);
  section("min_batch", test_min_batch);
  section("batch1_gradients", test_batch1_gradients);
  section("batch1_training", test_batch1_training);
  section("freeze_bn", test_freeze_bn);
  std::error_code ec;
  fs::remove_all(g_root, ec);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
