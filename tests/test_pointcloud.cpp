// io/pointcloud: the loaders (.xyz/.txt/.pts/.csv, .npy, .off, .ply), the label files, mesh sampling, resampling (random /
// farthest point), normalisation, augmentation, and a fuzz run over every parser.
//  * .npy: files written by NumPy itself (tests/data/pointcloud, scripts/make_pointcloud_fixture.py): float16/32/64, integer
//    dtypes, C / Fortran order, format versions 1 and 2, a label column; big-endian and 1-D arrays are refused with a message
//  * OFF / PLY: the ModelNet40 flavour ("OFF8 12 0"), quads, CRLF, comments, face colours, binary + ASCII PLY with extra
//    properties / elements; big-endian PLY refused
//  * every writer round-trips through its reader
//  * fuzz: byte flips, truncations, inflated counts and random garbage on every format: only std::runtime_error may come out
//    (run under -fsanitize=address,undefined for the memory-safety half of that claim, see the report)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <array>
#include <cstring>
#include <tuple>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>

#include "io/pointcloud.h"

using namespace aic::io;
namespace fs = std::filesystem;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
}

static std::string root() {
  for (const char* d : {"tests/data/pointcloud", "../tests/data/pointcloud", "../../tests/data/pointcloud"})
    if (fs::is_directory(d)) return d;
  throw std::runtime_error("tests/data/pointcloud not found (run the tests from the repository root)");
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream o;
  o << f.rdbuf();
  return o.str();
}
// the message of the std::runtime_error f throws, "" when it does not throw, "<other>" for any other exception
static std::string err_of(const std::function<void()>& f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); } catch (...) { return "<other>"; }
  return "";
}
static bool says(const std::string& msg, const char* needle) { return msg.find(needle) != std::string::npos; }

static std::map<std::string, std::vector<std::vector<double>>> read_expected() {
  std::map<std::string, std::vector<std::vector<double>>> out;
  std::ifstream f(root() + "/npy_expected.txt");
  std::string line, cur;
  while (std::getline(f, line)) {
    if (line.rfind("# ", 0) == 0) { cur = line.substr(2); continue; }
    std::istringstream is(line);
    std::vector<double> row;
    double v;
    while (is >> v) row.push_back(v);
    if (!row.empty()) out[cur].push_back(row);
  }
  return out;
}

static void test_npy() {
  const auto exp = read_expected();
  int files = 0;
  bool all = true;
  for (const auto& [name, rows] : exp) {
    const bool lab = rows[0].size() == 4 || rows[0].size() == 7;
    PointLoadOptions o;
    o.label_column = lab;
    const PointCloud pc = load_point_cloud(root() + "/" + name, o);
    bool ok = pc.size() == rows.size() && (!lab || pc.labels.size() == pc.size());
    const size_t geo = lab ? rows[0].size() - 1 : rows[0].size();
    ok = ok && (geo == 6) == (pc.normals.size() == pc.xyz.size());
    for (size_t i = 0; ok && i < rows.size(); ++i) {
      for (size_t k = 0; k < 3; ++k) ok = ok && pc.xyz[i * 3 + k] == static_cast<float>(rows[i][k]);
      if (geo == 6) for (size_t k = 0; k < 3; ++k) ok = ok && pc.normals[i * 3 + k] == static_cast<float>(rows[i][3 + k]);
      if (lab) ok = ok && pc.labels[i] == static_cast<int32_t>(rows[i].back());
    }
    if (!ok) check(false, "npy " + name + " differs from the array NumPy wrote");
    all = all && ok;
    ++files;
  }
  check(all && files == 7, "NumPy-written .npy files (" + std::to_string(files) + ": float16/32/64, int32, uint8, C and Fortran order, version 1 and 2, normals, label column) read exactly");
  const std::string be = err_of([&] { load_point_cloud(root() + "/f4_bigendian.npy"); });
  check(says(be, "big-endian") && says(be, "f4_bigendian.npy"), "npy: big-endian is refused, naming the file: " + be);
  const std::string od = err_of([&] { load_point_cloud(root() + "/one_d.npy"); });
  check(says(od, "2-D"), "npy: a 1-D array is refused: " + od);
  PointLoadOptions o;
  o.label_column = true;
  check(says(err_of([&] { load_point_cloud(root() + "/f4_c.npy", o); }), "4 or 7"), "npy: label_column on a 3-column array is refused");
  check(says(err_of([&] { load_point_cloud(root() + "/i4_label.npy"); }), "label_column"), "npy: 4 columns without label_column is refused and mentions the option");
  std::string raw = slurp(root() + "/f4_c.npy");
  check(says(err_of([&] { parse_npy(raw.substr(0, raw.size() - 5), {}); }), "truncated"), "npy: truncated data");
  check(says(err_of([&] { parse_npy(raw + "xx", {}); }), "more than"), "npy: trailing garbage");
  PointLoadOptions small;
  small.max_points = 5;
  check(says(err_of([&] { parse_npy(raw, small); }), "max_points"), "npy: point-count limit");
  // NaN in the data
  std::string nanraw = raw;
  const float nanv = std::nanf("");
  std::memcpy(&nanraw[nanraw.size() - 4], &nanv, 4);
  check(says(err_of([&] { parse_npy(nanraw, {}); }), "finite"), "npy: NaN coordinate is refused");
  // a header claiming 2^40 rows in a tiny file must not allocate
  std::string big = raw;
  const size_t p = big.find("(10, 3)");
  big.replace(p, 7, "(999999999999, 3)");
  check(!err_of([&] { parse_npy(big, {}); }).empty(), "npy: a header claiming 10^12 rows is refused without allocating");
}

static void test_off() {
  const std::string d = root();
  PointLoadOptions v;
  v.mesh_points = 0;
  const PointCloud a = load_point_cloud(d + "/cube_glued.off", v);
  check(a.size() == 8 && a.xyz[3 * 6] == 1.0f && a.xyz[3 * 6 + 1] == 1.0f && a.xyz[3 * 6 + 2] == 1.0f, "off: ModelNet40 'OFF8 12 0' header (counts glued to OFF) reads the 8 vertices");
  const PointCloud b = load_point_cloud(d + "/cube_vertices_only.off");
  check(b.size() == 8, "off: a file without faces gives its vertices");
  PointLoadOptions m;
  m.mesh_points = 6000;
  m.seed = 3;
  const PointCloud s = load_point_cloud(d + "/cube_quads.off", m);  // CRLF, comments, quads with colours
  bool on_surface = s.size() == 6000 && s.normals.size() == s.xyz.size();
  std::array<int, 6> face_count{};
  for (size_t i = 0; i < s.size(); ++i) {
    int touching = 0;
    for (int k = 0; k < 3; ++k) {
      const float x = s.xyz[i * 3 + static_cast<size_t>(k)];
      if (x < -1e-6f || x > 1.0f + 1e-6f) on_surface = false;
      if (std::fabs(x) < 1e-6f) { ++touching; ++face_count[static_cast<size_t>(k) * 2]; }
      if (std::fabs(x - 1.0f) < 1e-6f) { ++touching; ++face_count[static_cast<size_t>(k) * 2 + 1]; }
    }
    on_surface = on_surface && touching >= 1;
  }
  check(on_surface, "off: 6000 points sampled on the quad cube all lie on its surface (CRLF, comments and face colours handled)");
  const int mn = *std::min_element(face_count.begin(), face_count.end()), mx = *std::max_element(face_count.begin(), face_count.end());
  check(mn > 800 && mx < 1250, "off: the six equal faces get about 1000 samples each (" + std::to_string(mn) + ".." + std::to_string(mx) + ")");
  const PointCloud s2 = load_point_cloud(d + "/cube_quads.off", m);
  check(s2.xyz == s.xyz, "off: the same seed gives the same samples");
  m.seed = 4;
  check(load_point_cloud(d + "/cube_quads.off", m).xyz != s.xyz, "off: another seed gives other samples");
  // area proportionality: two triangles of area 0.5 and 4.5
  const std::string two = "OFF\n6 2 0\n0 0 0\n1 0 0\n0 1 0\n10 0 1\n13 0 1\n10 3 1\n3 0 1 2\n3 3 4 5\n";
  PointLoadOptions t;
  t.mesh_points = 20000;
  const PointCloud ts = parse_off(two, t);
  size_t in_big = 0;
  for (size_t i = 0; i < ts.size(); ++i) in_big += ts.xyz[i * 3] > 5.0f;
  const double frac = static_cast<double>(in_big) / static_cast<double>(ts.size());
  check(std::fabs(frac - 0.9) < 0.01, "off: samples are proportional to the triangle area (big triangle gets " + std::to_string(frac) + ", expected 0.9)");
  // uniform inside a triangle: the mean of the samples is the centroid
  double mx_ = 0, my = 0;
  size_t cnt = 0;
  for (size_t i = 0; i < ts.size(); ++i) if (ts.xyz[i * 3] > 5.0f) { mx_ += ts.xyz[i * 3]; my += ts.xyz[i * 3 + 1]; ++cnt; }
  check(std::fabs(mx_ / cnt - 11.0) < 0.05 && std::fabs(my / cnt - 1.0) < 0.05, "off: samples inside a triangle average to its centroid (uniform barycentric coordinates)");
  // errors
  check(says(err_of([&] { parse_off("PLY\n1 0 0\n0 0 0\n", {}); }), "not an OFF"), "off: wrong magic");
  check(says(err_of([&] { parse_off("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 7\n", {}); }), "out of range"), "off: face index out of range");
  check(says(err_of([&] { parse_off("OFF\n3 1 0\n0 0 0\n1 0 0\n", {}); }), "truncated"), "off: truncated vertex list");
  check(says(err_of([&] { parse_off("OFF\n40000000 0 0\n0 0 0\n", {}); }), "size can hold"), "off: 4e7 vertices (under the limit) in a 25 byte file is refused before allocating");
  check(says(err_of([&] { parse_off("OFF\n2000000000 0 0\n0 0 0\n", {}); }), "limit"), "off: 2e9 vertices is over the limit");
  check(says(err_of([&] { parse_off("OFF\n1 0 0\n0 nan 0\n", {}); }), "finite"), "off: NaN vertex");
  check(says(err_of([&] { parse_off("OFF\n1 1 0\n0 0 0\n9999 0\n", {}); }), "corner"), "off: absurd corner count");
  check(says(err_of([&] { parse_off("", {}); }), "empty"), "off: empty file");
  PointLoadOptions lim;
  lim.max_points = 4;
  check(says(err_of([&] { parse_off("OFF\n8 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n", lim); }), "max_points"), "off: vertex limit");
  const PointCloud deg = parse_off("OFF\n3 1 0\n0 0 0\n1 1 1\n2 2 2\n3 0 1 2\n", t);  // zero-area triangle: falls back to the vertices
  check(deg.size() == 3, "off: a degenerate (zero-area) mesh falls back to its vertices");
}

static void test_ply() {
  const std::string d = root();
  PointLoadOptions o;
  o.mesh_points = 0;
  o.label_column = true;
  const PointCloud a = load_point_cloud(d + "/cube_bin.ply", o);
  bool ok = a.size() == 8 && a.normals.size() == 24 && a.labels.size() == 8;
  for (size_t i = 0; ok && i < 8; ++i) ok = a.labels[i] == static_cast<int32_t>(i / 2);
  check(ok, "ply: binary little endian with normals, colours, an int label and an extra edge element; vertices only (mesh_points 0)");
  o.mesh_points = 5000;
  const PointCloud b = load_point_cloud(d + "/cube_bin.ply", o);
  bool surf = b.size() == 5000 && b.labels.size() == 5000;
  for (size_t i = 0; i < b.size(); ++i) surf = surf && b.labels[i] >= 0 && b.labels[i] <= 3;
  check(surf, "ply: the mesh is sampled (5000 points) and every sample carries the label of its nearest corner");
  PointLoadOptions n;
  n.mesh_points = 0;
  const PointCloud asc = load_point_cloud(d + "/cube_ascii.ply", n);
  check(asc.size() == 8 && asc.labels.empty(), "ply: ASCII with double coordinates");
  n.label_column = true;
  check(load_point_cloud(d + "/cube_ascii.ply", n).labels.size() == 8, "ply: ASCII label property");
  n.label_column = false;
  n.mesh_points = 1000;
  check(load_point_cloud(d + "/cube_ascii.ply", n).size() == 1000, "ply: ASCII quads are triangulated and sampled");
  const std::string be = err_of([&] { load_point_cloud(d + "/cube_be.ply"); });
  check(says(be, "big-endian") && says(be, "convert"), "ply: big-endian refused with a hint: " + be);
  PointLoadOptions need;
  need.label_column = true;
  check(says(err_of([&] { load_point_cloud(d + "/cube_ascii.ply", need); }), "") && err_of([&] { parse_ply("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n", need); }).find("no label") != std::string::npos,
        "ply: label_column without a label property is refused");
  check(says(err_of([&] { parse_ply("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nend_header\n0 0\n", {}); }), "x / y / z"), "ply: missing z");
  check(says(err_of([&] { parse_ply("ply\nformat ascii 1.0\nelement vertex 40000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n", {}); }), "size can hold"), "ply: 4e7 vertices (under the limit) in a tiny file refused before allocating");
  check(says(err_of([&] { parse_ply("ply\nformat binary_little_endian 1.0\nelement vertex 40000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n", {}); }), "no data") || says(err_of([&] { parse_ply("ply\nformat binary_little_endian 1.0\nelement vertex 40000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n123456789012", {}); }), "size can hold"), "ply: binary header claiming 4e7 vertices with (almost) no data");
  std::string trunc = slurp(d + "/cube_bin.ply");
  check(says(err_of([&] { parse_ply(trunc.substr(0, trunc.size() - 40), {}); }), "truncated") || says(err_of([&] { parse_ply(trunc.substr(0, trunc.size() - 40), {}); }), "size can hold"), "ply: truncated binary data");
  check(says(err_of([&] { parse_ply("not a ply", {}); }), "not a PLY"), "ply: wrong magic");
  check(says(err_of([&] { parse_ply("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n3 0 1 2\n", {}); }), "out of range"), "ply: face index out of range");
  check(says(err_of([&] { parse_ply("ply\nformat ascii 1.0\nelement vertex 1\nproperty banana x\nend_header\n0\n", {}); }), "unknown type"), "ply: unknown property type");
}

static void test_text() {
  const std::string d = root();
  const PointCloud a = load_point_cloud(d + "/modelnet_normal.txt");
  check(a.size() == 6 && a.normals.size() == 18 && a.normals[2] == 1.0f && std::fabs(a.xyz[3] - 0.1f) < 1e-6f, "txt: ModelNet40 'x,y,z,nx,ny,nz' comma separated");
  PointLoadOptions lab;
  lab.label_column = true;
  const PointCloud b = load_point_cloud(d + "/shapenet_part.txt", lab);
  check(b.size() == 6 && b.labels.size() == 6 && b.labels[0] == 1 && b.labels[2] == 3 && b.normals.size() == 18, "txt: ShapeNet-part 'x y z nx ny nz label'");
  check(says(err_of([&] { load_point_cloud(d + "/shapenet_part.txt"); }), "label_column"), "txt: 7 columns without label_column names the option");
  const PointCloud c = load_point_cloud(d + "/header.csv");
  check(c.size() == 2 && c.xyz[3] == 4.0f, "csv: a header line 'x,y,z' is skipped");
  const PointCloud e = parse_xyz_text("3\n# comment\n// other\n\n1 2 3\n4;5;6\n7\t8\t9\n", {});
  check(e.size() == 3 && e.xyz[7] == 8.0f, "xyz: .pts count line, comments, blank lines, mixed separators, tabs");
  check(parse_xyz_text("1 2 3\r\n4 5 6\r\n", {}).size() == 2 && parse_xyz_text("1 2 3\r4 5 6\r", {}).size() == 2, "xyz: CRLF and lone CR line ends");
  check(says(err_of([&] { parse_xyz_text("1 2 3\n4 5\n", {}); }), "line 2"), "xyz: ragged line names the line number");
  check(says(err_of([&] { parse_xyz_text("1 2 3\n4 5 six\n", {}); }), "not a number"), "xyz: non-numeric token");
  check(says(err_of([&] { parse_xyz_text("1 2 inf\n", {}); }), "finite"), "xyz: infinity");
  check(says(err_of([&] { parse_xyz_text("1 2 1e999\n", {}); }), "finite"), "xyz: a value beyond float range");
  check(says(err_of([&] { parse_xyz_text("", {}); }), "no points"), "xyz: empty file");
  check(says(err_of([&] { parse_xyz_text("1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17\n", {}); }), "columns"), "xyz: too many columns");
  PointLoadOptions lim;
  lim.max_points = 2;
  check(says(err_of([&] { parse_xyz_text("1 2 3\n4 5 6\n7 8 9\n", lim); }), "max_points"), "xyz: point limit");
  PointLoadOptions l2;
  l2.label_column = true;
  check(says(err_of([&] { parse_xyz_text("1 2 3 1.5\n", l2); }), "integer"), "xyz: a fractional label");
  check(parse_xyz_text("1 2 3 2.0\n", l2).labels[0] == 2, "xyz: '2.0' is label 2");
  check(parse_labels("1\n2\n\n# c\n3.0\n", 3).size() == 3, "labels: one integer per line");
  check(says(err_of([&] { parse_labels("1\n2\n", 3); }), "2 labels"), "labels: count mismatch");
  check(says(err_of([&] { parse_labels("1 2\n", 0); }), "one integer"), "labels: two per line");
  check(says(err_of([&] { load_point_cloud(d + "/nope.xyz"); }), "cannot open"), "loader: missing file");
  check(says(err_of([&] { load_point_cloud(d + "/x.stl"); }), "unsupported"), "loader: unknown extension lists the supported ones");
  check(says(err_of([&] { load_point_cloud("a.seg"); }), "label file"), "loader: a .seg file is not a cloud");
  PointLoadOptions tiny;
  tiny.max_file_bytes = 10;
  check(says(err_of([&] { load_point_cloud(d + "/modelnet_normal.txt", tiny); }), "max_file_bytes"), "loader: file size limit");
}

static PointCloud random_cloud(size_t n, uint64_t seed, bool normals = false, bool labels = false) {
  Rng r(seed);
  PointCloud pc;
  for (size_t i = 0; i < n * 3; ++i) pc.xyz.push_back(static_cast<float>(r.normal()));
  if (normals) for (size_t i = 0; i < n * 3; ++i) pc.normals.push_back(static_cast<float>(r.normal()));
  if (labels) for (size_t i = 0; i < n; ++i) pc.labels.push_back(static_cast<int32_t>(r.below(5)));
  return pc;
}

static void test_writers() {
  const std::string tmp = (fs::temp_directory_path() / "aic_pointcloud_test").string();
  fs::create_directories(tmp);
  const PointCloud pc = random_cloud(50, 1, true, true);
  auto same = [&](const PointCloud& q, bool nrm, bool lab) {
    if (q.size() != pc.size() || (nrm && q.normals.size() != pc.normals.size()) || (lab && q.labels != pc.labels)) return false;
    for (size_t i = 0; i < pc.xyz.size(); ++i) if (std::fabs(q.xyz[i] - pc.xyz[i]) > 1e-5f * (1 + std::fabs(pc.xyz[i]))) return false;
    if (nrm) for (size_t i = 0; i < pc.normals.size(); ++i) if (std::fabs(q.normals[i] - pc.normals[i]) > 1e-5f * (1 + std::fabs(pc.normals[i]))) return false;
    return true;
  };
  PointLoadOptions lab;
  lab.label_column = true;
  write_xyz(tmp + "/a.xyz", pc);
  check(same(load_point_cloud(tmp + "/a.xyz", lab), true, true), "round trip: write_xyz (normals + labels)");
  write_npy(tmp + "/a.npy", pc, true);
  PointLoadOptions l4;
  l4.label_column = true;
  check(same(load_point_cloud(tmp + "/a.npy", l4), false, true), "round trip: write_npy with labels (float32 [n,4])");
  write_npy(tmp + "/b.npy", pc, false);
  check(same(load_point_cloud(tmp + "/b.npy"), false, false), "round trip: write_npy");
  write_ply(tmp + "/a.ply", pc, true);
  PointLoadOptions pl;
  pl.label_column = true;
  pl.mesh_points = 0;
  check(same(load_point_cloud(tmp + "/a.ply", pl), true, true), "round trip: write_ply binary (normals + labels)");
  write_ply(tmp + "/b.ply", pc, false);
  check(same(load_point_cloud(tmp + "/b.ply", pl), true, true), "round trip: write_ply ASCII (normals + labels)");
  write_off(tmp + "/a.off", {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 2});
  PointLoadOptions ol;
  ol.mesh_points = 100;
  check(load_point_cloud(tmp + "/a.off", ol).size() == 100, "round trip: write_off");
  write_labels(tmp + "/a.seg", pc.labels);
  check(load_labels(tmp + "/a.seg", 50) == pc.labels, "round trip: write_labels / load_labels");
  fs::remove_all(tmp);
}

static void test_preprocess() {
  const PointCloud pc = random_cloud(5000, 7, true, true);
  // resample: exact count, determinism, normals / labels follow, indices distinct when subsampling
  for (Resample m : {Resample::Random, Resample::Farthest}) {
    const char* nm = m == Resample::Random ? "random" : "farthest";
    const PointCloud a = resample(pc, 256, m, 5), b = resample(pc, 256, m, 5), c = resample(pc, 256, m, 6);
    check(a.size() == 256 && a.normals.size() == 768 && a.labels.size() == 256, std::string(nm) + ": exactly N points, normals and labels follow");
    check(a.xyz == b.xyz && a.labels == b.labels, std::string(nm) + ": deterministic for a seed");
    check(a.xyz != c.xyz, std::string(nm) + ": another seed, another subset");
    // every chosen point is a point of the input, with its own label, and no point twice
    std::map<std::tuple<float, float, float>, int32_t> by;
    for (size_t i = 0; i < pc.size(); ++i) by[{pc.xyz[i * 3], pc.xyz[i * 3 + 1], pc.xyz[i * 3 + 2]}] = pc.labels[i];
    std::set<std::tuple<float, float, float>> seen;
    bool ok = true;
    for (size_t i = 0; i < a.size(); ++i) {
      const std::tuple<float, float, float> k{a.xyz[i * 3], a.xyz[i * 3 + 1], a.xyz[i * 3 + 2]};
      ok = ok && by.count(k) && by[k] == a.labels[i] && seen.insert(k).second;
    }
    check(ok, std::string(nm) + ": a subset of the input without repeats, labels attached to their points");
  }
  // farthest point sampling: every chosen point is the farthest from those chosen before it (greedy definition)
  {
    const PointCloud sm = random_cloud(600, 9);
    const PointCloud f = resample(sm, 40, Resample::Farthest, 3);
    auto d2 = [&](const float* p, const float* q) { double s = 0; for (int k = 0; k < 3; ++k) s += (double(p[k]) - q[k]) * (double(p[k]) - q[k]); return s; };
    bool greedy = true;
    for (size_t i = 1; i < f.size() && greedy; ++i) {
      double best = -1;
      for (size_t j = 0; j < sm.size(); ++j) {
        double md = 1e300;
        for (size_t k = 0; k < i; ++k) md = std::min(md, d2(&sm.xyz[j * 3], &f.xyz[k * 3]));
        best = std::max(best, md);
      }
      double mine = 1e300;
      for (size_t k = 0; k < i; ++k) mine = std::min(mine, d2(&f.xyz[i * 3], &f.xyz[k * 3]));
      greedy = std::fabs(mine - best) <= 1e-9 * (1 + best);
    }
    check(greedy, "farthest: each pick is the point farthest from the previous picks (greedy FPS, 40 of 600)");
    const PointCloud r = resample(sm, 40, Resample::Random, 3);
    auto min_pair = [&](const PointCloud& q) { double m = 1e300; for (size_t i = 0; i < q.size(); ++i) for (size_t j = i + 1; j < q.size(); ++j) m = std::min(m, d2(&q.xyz[i * 3], &q.xyz[j * 3])); return m; };
    check(min_pair(f) > 2.0 * min_pair(r), "farthest: points are better spread than a random subset");
  }
  // oversampling: all points kept, the rest repeats
  {
    const PointCloud sm = random_cloud(30, 2, false, true);
    const PointCloud up = resample(sm, 100, Resample::Random, 1);
    bool kept = up.size() == 100 && up.labels.size() == 100;
    for (size_t i = 0; i < 30 * 3; ++i) kept = kept && up.xyz[i] == sm.xyz[i];
    std::set<std::tuple<float, float, float>> orig;
    for (size_t i = 0; i < 30; ++i) orig.insert({sm.xyz[i * 3], sm.xyz[i * 3 + 1], sm.xyz[i * 3 + 2]});
    for (size_t i = 30; i < 100; ++i) kept = kept && orig.count({up.xyz[i * 3], up.xyz[i * 3 + 1], up.xyz[i * 3 + 2]});
    check(kept, "oversample: every input point kept once, the rest are seeded repeats");
    check(resample(sm, 30, Resample::Farthest, 1).xyz == sm.xyz, "resample to the same count returns the cloud unchanged");
  }
  check(says(err_of([&] { resample(PointCloud{}, 10, Resample::Random, 1); }), "empty") && says(err_of([&] { resample(pc, 0, Resample::Random, 1); }), "[1,"), "resample: empty cloud / zero target refused");
  // a big input is thinned before FPS, still exact count
  {
    const PointCloud big = random_cloud(60000, 4);
    check(resample(big, 128, Resample::Farthest, 2).size() == 128, "farthest: 60000 -> 128 (pre-thinned)");
  }
  // normalisation
  {
    PointCloud q = random_cloud(1000, 3);
    for (size_t i = 0; i < q.size(); ++i) { q.xyz[i * 3] += 50; q.xyz[i * 3 + 1] *= 7; }
    normalize_unit_sphere(q);
    double c[3] = {0, 0, 0}, rmax = 0;
    for (size_t i = 0; i < q.size(); ++i) { double r2 = 0; for (size_t k = 0; k < 3; ++k) { c[k] += q.xyz[i * 3 + k]; r2 += double(q.xyz[i * 3 + k]) * q.xyz[i * 3 + k]; } rmax = std::max(rmax, std::sqrt(r2)); }
    check(std::fabs(c[0] / 1000) < 1e-5 && std::fabs(c[1] / 1000) < 1e-5 && std::fabs(c[2] / 1000) < 1e-5 && std::fabs(rmax - 1.0) < 1e-5, "normalise: centroid at the origin, farthest point at distance 1");
    PointCloud one;
    one.xyz = {3, 4, 5};
    normalize_unit_sphere(one);
    PointCloud same;
    same.xyz = {1, 1, 1, 1, 1, 1};
    normalize_unit_sphere(same);
    check(one.xyz == std::vector<float>({0, 0, 0}) && same.xyz == std::vector<float>(6, 0.0f), "normalise: a single point / coincident points are only centred");
    PointCloud none;
    normalize_unit_sphere(none);
    check(none.size() == 0, "normalise: empty cloud is a no-op");
  }
  // augmentation
  {
    const PointCloud base = random_cloud(500, 11, true);
    Augment only_rot;
    only_rot.scale_lo = only_rot.scale_hi = 1.0f;
    only_rot.jitter_sigma = 0.0f;
    PointCloud r = base;
    augment(r, only_rot, 3);
    bool ok = true;
    double angle_spread = 0;
    for (size_t i = 0; i < r.size(); ++i) {
      ok = ok && r.xyz[i * 3 + 2] == base.xyz[i * 3 + 2];  // up axis (z) untouched
      const double rb = std::hypot(base.xyz[i * 3], base.xyz[i * 3 + 1]), ra = std::hypot(r.xyz[i * 3], r.xyz[i * 3 + 1]);
      ok = ok && std::fabs(rb - ra) < 1e-5;
      const double nb = std::hypot(base.normals[i * 3], base.normals[i * 3 + 1]), na = std::hypot(r.normals[i * 3], r.normals[i * 3 + 1]);
      ok = ok && std::fabs(nb - na) < 1e-5 && r.normals[i * 3 + 2] == base.normals[i * 3 + 2];
      const double a0 = std::atan2(base.xyz[i * 3 + 1], base.xyz[i * 3]), a1 = std::atan2(r.xyz[i * 3 + 1], r.xyz[i * 3]);
      angle_spread = std::max(angle_spread, std::fabs(std::remainder(a1 - a0, 6.283185307179586)));
    }
    check(ok && angle_spread > 0.01, "augment: rotation about the up axis keeps z, the radius and the normals' lengths");
    // the same turn for every point
    double a0 = std::atan2(base.xyz[1], base.xyz[0]), a1 = std::atan2(r.xyz[1], r.xyz[0]), same_turn = 1;
    for (size_t i = 1; i < r.size() && same_turn; ++i) {
      const double d = std::remainder((std::atan2(r.xyz[i * 3 + 1], r.xyz[i * 3]) - std::atan2(base.xyz[i * 3 + 1], base.xyz[i * 3])) - (a1 - a0), 6.283185307179586);
      if (std::fabs(d) > 1e-4) same_turn = 0;
    }
    check(same_turn == 1, "augment: every point turns by the same angle");
    Augment full;
    full.shift = 0.1f;
    PointCloud a = base, b = base, c = base;
    augment(a, full, 5); augment(b, full, 5); augment(c, full, 6);
    check(a.xyz == b.xyz && a.xyz != c.xyz, "augment: determined by the seed");
    Augment sc;
    sc.rotate_max_deg = 0; sc.jitter_sigma = 0; sc.scale_lo = 0.5f; sc.scale_hi = 0.5f;
    PointCloud d = base;
    augment(d, sc, 1);
    check(std::fabs(d.xyz[5] / base.xyz[5] - 0.5f) < 1e-6f, "augment: scale");
    Augment jit;
    jit.rotate_max_deg = 0; jit.scale_lo = jit.scale_hi = 1; jit.jitter_sigma = 1.0f; jit.jitter_clip = 0.05f;
    PointCloud e = base;
    augment(e, jit, 1);
    double mx = 0;
    for (size_t i = 0; i < e.xyz.size(); ++i) mx = std::max(mx, double(std::fabs(e.xyz[i] - base.xyz[i])));
    check(mx <= 0.05 + 1e-6 && mx > 0.04, "augment: jitter is clipped to +-0.05 (largest " + std::to_string(mx) + ")");
    // Rng sanity: normal() has mean 0 / variance 1
    Rng rg(1);
    double s = 0, s2 = 0;
    for (int i = 0; i < 100000; ++i) { const double v = rg.normal(); s += v; s2 += v * v; }
    check(std::fabs(s / 1e5) < 0.02 && std::fabs(s2 / 1e5 - 1) < 0.03, "rng: normal() has mean 0 and variance 1");
  }
}

// ---- fuzz ------------------------------------------------------------------------------------------------------------------

static void fuzz_one(const std::string& label, const std::string& valid, const std::function<void(const std::string&)>& parse, int rounds, uint64_t seed) {
  Rng rng(seed);
  int accepted = 0, rejected = 0;
  bool only_runtime_errors = true;
  std::string last;
  for (int it = 0; it < rounds; ++it) {
    std::string s = valid;
    const int kind = static_cast<int>(rng.below(7));
    if (kind == 0 && !s.empty()) s.resize(rng.below(s.size()));                          // truncate
    else if (kind == 1 && !s.empty()) { for (int k = 0, n = 1 + static_cast<int>(rng.below(8)); k < n; ++k) s[rng.below(s.size())] = static_cast<char>(rng.below(256)); }  // random bytes
    else if (kind == 2 && !s.empty()) { const size_t p = rng.below(s.size()); s[p] = static_cast<char>(s[p] ^ (1 << rng.below(8))); }  // bit flip
    else if (kind == 3 && !s.empty()) { const size_t a = rng.below(s.size()), b = rng.below(s.size()); s.insert(a, s.substr(std::min(a, b), 1 + rng.below(32))); }  // duplicate a piece
    else if (kind == 4) { s.assign(rng.below(300), '\0'); for (char& c : s) c = static_cast<char>(rng.below(256)); }       // garbage
    else if (kind == 5 && !s.empty()) {  // inflate a number in the first 200 bytes
      for (size_t p = 0; p < std::min<size_t>(200, s.size()); ++p) if (s[p] >= '0' && s[p] <= '9' && rng.below(4) == 0) { s.insert(p, std::string(1 + rng.below(9), '9')); break; }
    } else if (!s.empty()) { const size_t a = rng.below(s.size()); s.erase(a, 1 + rng.below(16)); }                      // delete a piece
    try {
      parse(s);
      ++accepted;
    } catch (const std::runtime_error&) {
      ++rejected;
    } catch (const std::exception& e) {
      only_runtime_errors = false;
      last = e.what();
    } catch (...) {
      only_runtime_errors = false;
    }
  }
  check(only_runtime_errors, "fuzz " + label + ": " + std::to_string(rounds) + " mutated inputs (" + std::to_string(accepted) + " still valid, " + std::to_string(rejected) + " refused with a readable error)" + (last.empty() ? "" : " " + last));
}

static void test_fuzz() {
  const std::string d = root();
  PointLoadOptions opt;
  opt.max_points = 100000;
  opt.max_faces = 100000;
  opt.mesh_points = 64;
  PointLoadOptions lab = opt;
  lab.label_column = true;
  const int R = std::getenv("AIC_FUZZ_ROUNDS") ? std::atoi(std::getenv("AIC_FUZZ_ROUNDS")) : 3000;
  fuzz_one("xyz", slurp(d + "/modelnet_normal.txt"), [&](const std::string& s) { parse_xyz_text(s, opt); }, R, 1);
  fuzz_one("xyz+label", slurp(d + "/shapenet_part.txt"), [&](const std::string& s) { parse_xyz_text(s, lab); }, R, 2);
  for (const char* f : {"f4_c.npy", "f8_v2_normals.npy", "f4_fortran.npy", "f2.npy"}) fuzz_one(std::string("npy ") + f, slurp(d + "/" + f), [&](const std::string& s) { parse_npy(s, opt); }, R, 3);
  fuzz_one("npy label", slurp(d + "/i4_label.npy"), [&](const std::string& s) { parse_npy(s, lab); }, R, 4);
  for (const char* f : {"cube_glued.off", "cube_quads.off", "cube_vertices_only.off"}) fuzz_one(std::string("off ") + f, slurp(d + "/" + f), [&](const std::string& s) { parse_off(s, opt); }, R, 5);
  fuzz_one("ply binary", slurp(d + "/cube_bin.ply"), [&](const std::string& s) { parse_ply(s, lab); }, R, 6);
  fuzz_one("ply ascii", slurp(d + "/cube_ascii.ply"), [&](const std::string& s) { parse_ply(s, opt); }, R, 7);
  fuzz_one("labels", "1\n2\n3\n0\n", [&](const std::string& s) { parse_labels(s, 0); }, R, 8);
  // random garbage through every parser, with the default (large) limits: nothing may allocate unboundedly
  Rng rng(99);
  bool ok = true;
  for (int i = 0; i < 2000; ++i) {
    std::string g(rng.below(400), '\0');
    for (char& c : g) c = static_cast<char>(rng.below(256));
    if (i % 3 == 0) g = "\x93NUMPY" + g;
    if (i % 3 == 1) g = "ply\nformat binary_little_endian 1.0\nelement vertex 99999999\nproperty float x\nproperty float y\nproperty float z\nend_header\n" + g;
    if (i % 3 == 2) g = "OFF\n99999999 99999999 0\n" + g;
    for (int p = 0; p < 4; ++p) {
      try {
        if (p == 0) parse_npy(g, {}); else if (p == 1) parse_ply(g, {}); else if (p == 2) parse_off(g, {}); else parse_xyz_text(g, {});
      } catch (const std::runtime_error&) {
      } catch (...) { ok = false; }
    }
  }
  check(ok, "fuzz: 8000 garbage / hostile-header inputs with the default limits end in std::runtime_error, no huge allocation");
}

int main() {
  try {
    test_npy();
    test_off();
    test_ply();
    test_text();
    test_writers();
    test_preprocess();
    test_fuzz();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
