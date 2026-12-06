// aic:cpu-only (no OpenCL: linked into the CPU test suite)
// Model description, feature presets, TSV data sets, host-side augmentation and metrics of the audio classifiers
// (see engine/audio_train.h). Everything that reads text files treats them as untrusted: errors name the line, memory grows
// with the file and never with a number the file merely claims.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

#include "engine/audio_rng.h"
#include "engine/audio_train.h"
#include "engine/json_out.h"
#include "io/json.h"

namespace aic::engine {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

std::string join_path(const std::string& base, const std::string& p) {
  if (p.empty() || p[0] == '/' || base.empty()) return p;
  if (p.size() > 2 && p[1] == ':') return p;  // Windows drive letter
  return base + "/" + p;
}

std::string dir_of(const std::string& file) {
  const size_t slash = file.find_last_of('/');
  return slash == std::string::npos ? std::string() : file.substr(0, slash);
}

std::string read_text(const std::string& path, size_t max_bytes) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  if (n < 0 || static_cast<size_t>(n) > max_bytes) fail(path + " is larger than " + std::to_string(max_bytes >> 20) + " MB");
  f.seekg(0);
  std::string s(static_cast<size_t>(n), '\0');
  f.read(s.data(), n);
  return s;
}

}  // namespace

// ---- model description ------------------------------------------------------------------------------------------------------------

std::string AudioModelSpec::to_json() const {
  JsonOut j;
  j.str("format", "aic-audio-1").str("arch", arch).str("features", features).num("seconds", seconds).str("pad", pad)
      .boolean("multilabel", multilabel).integer("width", width).num("mobile_width", mobile_width).integer("blocks", blocks)
      .integer("repeat", repeat).integer("embedding", embedding).boolean("cosine_head", cosine_head).boolean("final_bn", final_bn)
      .integer("classes", classes).raw("labels", JsonOut::array_of_strings(labels));
  return j.done() + "\n";
}

AudioModelSpec AudioModelSpec::from_json(const std::string& text) {
  const io::Json j = io::parse_json(text);
  if (j.type != io::Json::Type::Obj) fail("audio_model.json: not a JSON object");
  AudioModelSpec m;
  auto str = [&](const char* k, std::string& out) {
    const io::Json* v = j.get(k);
    if (!v) return;
    if (v->type != io::Json::Type::Str) fail(std::string("audio_model.json: \"") + k + "\" must be a string");
    out = v->s;
  };
  auto num = [&](const char* k, double lo, double hi, double& out) {
    const io::Json* v = j.get(k);
    if (!v) return;
    if (v->type != io::Json::Type::Num || !std::isfinite(v->n) || v->n < lo || v->n > hi)
      fail(std::string("audio_model.json: \"") + k + "\" must be a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    out = v->n;
  };
  auto integer = [&](const char* k, int lo, int hi, int& out) {
    double d = out;
    num(k, lo, hi, d);
    out = static_cast<int>(std::lround(d));
  };
  auto boolean = [&](const char* k, bool& out) {
    const io::Json* v = j.get(k);
    if (!v) return;
    if (v->type != io::Json::Type::Bool) fail(std::string("audio_model.json: \"") + k + "\" must be true or false");
    out = v->b;
  };
  str("arch", m.arch); str("features", m.features); str("pad", m.pad);
  num("seconds", 0, 120, m.seconds); num("mobile_width", 0.05, 8, m.mobile_width);
  integer("width", 0, 4096, m.width); integer("blocks", 1, 16, m.blocks); integer("repeat", 1, 8, m.repeat);
  integer("embedding", 1, 4096, m.embedding); integer("classes", 0, 100000, m.classes);
  boolean("multilabel", m.multilabel); boolean("cosine_head", m.cosine_head); boolean("final_bn", m.final_bn);
  if (m.arch != "matchboxnet" && m.arch != "ecapa" && m.arch != "cnn6" && m.arch != "mobilenet")
    fail("audio_model.json: arch \"" + m.arch + "\" is not one of matchboxnet, ecapa, cnn6, mobilenet");
  if (!m.features.empty() && m.features != "kws40" && m.features != "fbank80" && m.features != "panns64" && m.features != "whisper80")
    fail("audio_model.json: features \"" + m.features + "\" is not one of kws40, fbank80, panns64, whisper80");
  if (!m.pad.empty() && m.pad != "zero" && m.pad != "wrap") fail("audio_model.json: pad must be \"zero\" or \"wrap\"");
  if (const io::Json* l = j.get("labels")) {
    if (l->type != io::Json::Type::Arr) fail("audio_model.json: \"labels\" must be an array of strings");
    if (l->a.size() > 100000) fail("audio_model.json: too many labels");
    for (const io::Json& e : l->a) {
      if (e.type != io::Json::Type::Str) fail("audio_model.json: \"labels\" must be an array of strings");
      m.labels.push_back(e.s);
    }
  }
  if (!m.labels.empty() && m.classes != static_cast<int>(m.labels.size())) fail("audio_model.json: \"classes\" does not match the number of labels");
  return m;
}

// ---- features --------------------------------------------------------------------------------------------------------------------

io::MelConfig fbank80_config() {
  io::MelConfig c;
  c.sample_rate = 16000; c.n_fft = 400; c.win_length = 400; c.hop_length = 160; c.n_mels = 80;
  c.f_min = 0; c.f_max = 8000;
  c.mel_scale = io::MelScale::Htk; c.mel_norm = io::MelNorm::None; c.power = 2;
  c.window = io::WindowType::HammingPeriodic; c.pad_mode = io::PadMode::Constant;
  c.log_style = io::LogStyle::PowerToDb; c.amin = 1e-10; c.top_db = 80.0; c.ref_value = 1.0;
  return c;
}

AudioFeatureSpec audio_feature_spec(const AudioModelSpec& m) {
  AudioFeatureSpec f;
  const bool cnn = m.arch == "cnn6" || m.arch == "mobilenet";
  f.name = !m.features.empty() ? m.features : cnn ? "panns64" : m.arch == "ecapa" ? "fbank80" : "kws40";
  if (f.name == "kws40") { f.mel = io::MelConfig::kws40(); f.norm = AudioFeatureSpec::Norm::MeanStd; }
  else if (f.name == "fbank80") { f.mel = fbank80_config(); f.norm = AudioFeatureSpec::Norm::Mean; }
  else if (f.name == "panns64") { f.mel = io::MelConfig::panns64(); f.norm = AudioFeatureSpec::Norm::None; }
  else if (f.name == "whisper80") { f.mel = io::MelConfig::whisper80(); f.norm = AudioFeatureSpec::Norm::None; }
  else fail("unknown feature preset \"" + f.name + "\" (kws40, fbank80, panns64, whisper80)");
  f.sample_rate = f.mel.sample_rate;
  const double seconds = m.seconds > 0 ? m.seconds : cnn ? 10.0 : m.arch == "ecapa" ? 3.0 : 1.0;
  if (!(seconds > 0 && seconds <= 120)) fail("clip length must be in (0, 120] seconds");
  f.samples = static_cast<size_t>(std::llround(seconds * f.sample_rate));
  const io::MelSpectrogram ms(f.mel);
  f.rows = ms.rows();
  f.frames = ms.frame_count(f.samples);
  if (f.frames < 2) fail("clip of " + std::to_string(seconds) + " s is too short for " + f.name + " features");
  f.transpose = cnn;
  f.wrap_pad = m.pad == "wrap" || (m.pad.empty() && m.arch == "ecapa");
  return f;
}

nn::AudioLoss audio_loss_kind(const AudioModelSpec& m, bool mixup) {
  if (m.classes <= 0) return nn::AudioLoss::None;
  if (m.multilabel) return nn::AudioLoss::Bce;
  return mixup ? nn::AudioLoss::SoftCE : nn::AudioLoss::SoftmaxCE;
}

namespace {

nn::AudioNet build_audio_net_unchecked(const AudioModelSpec& m, int batch, bool train, nn::AudioLoss loss) {
  const AudioFeatureSpec fs = audio_feature_spec(m);
  if (m.arch == "matchboxnet") {
    if (m.classes < 1) fail("matchboxnet needs classes >= 1");
    nn::MatchboxConfig c = nn::MatchboxConfig::matchboxnet(m.blocks, m.repeat, m.width > 0 ? m.width : 64, fs.rows, m.classes, fs.frames, batch);
    c.loss = loss;
    return nn::build_matchboxnet(c, train);
  }
  if (m.arch == "ecapa") {
    nn::EcapaConfig c = nn::EcapaConfig::ecapa(m.width > 0 ? m.width : 512, fs.rows, fs.frames, batch, m.classes, m.embedding);
    c.cosine_head = m.cosine_head; c.final_bn = m.final_bn;
    if (m.width > 0 && m.width < 64) { c.se_channels = std::max(8, m.width / 2); c.attention_channels = std::max(8, m.width / 2); }  // the 128-wide SE / attention layers would dwarf a tiny network
    c.loss = loss;
    return nn::build_ecapa(c, train);
  }
  if (m.classes < 1) fail(m.arch + " needs classes >= 1");
  nn::MelCnnConfig c = m.arch == "cnn6" ? nn::MelCnnConfig::cnn6(m.classes, fs.frames, fs.rows, batch, m.width > 0 ? m.width : 64)
                                         : nn::MelCnnConfig::mobilenet_v1(m.classes, fs.frames, fs.rows, batch, m.mobile_width);
  c.loss = loss;
  return nn::build_melcnn(c, train);
}

}  // namespace

nn::AudioNet build_audio_net(const AudioModelSpec& m, int batch, bool train, nn::AudioLoss loss) {
  nn::AudioNet n;
  try {
    n = build_audio_net_unchecked(m, batch, train, loss);
  } catch (const std::invalid_argument& e) {  // the nn builders reject impossible shapes with invalid_argument; callers get one exception type
    fail(e.what());
  }
  // A model description comes from a file (audio_model.json) or from typed options: a width of 40960 or a 120 s clip at batch 4096
  // must end in a message, not in tens of gigabytes of weights and activations. The limits are far above the published networks
  // (ECAPA-TDNN C=1024: 20.8M parameters; CNN6 on 10 s at batch 4: 0.4G forward values).
  constexpr double kMaxParams = 1.5e8, kMaxValues = 2.5e9;
  double params = 0, values = 0;
  for (const Node& nd : n.g.nodes()) {
    const double count = static_cast<double>(numel_of(nd.shape));
    (nd.op == Op::Param ? params : values) += count;
  }
  if (params > kMaxParams || values > kMaxValues)
    fail("the model is too large: " + std::to_string(static_cast<long long>(params / 1e6)) + "M parameters and " + std::to_string(static_cast<long long>(values / 1e6)) +
         "M activation values (limits " + std::to_string(static_cast<long long>(kMaxParams / 1e6)) + "M and " + std::to_string(static_cast<long long>(kMaxValues / 1e6)) +
         "M): lower the width, the clip length or the batch size");
  return n;
}

std::vector<std::string> audio_head_prefixes(const AudioModelSpec& m) {
  if (m.arch == "matchboxnet") return {"decoder.decoder_layers.0."};
  if (m.arch == "ecapa") return {"classifier."};
  return {"fc_audioset."};
}

// ---- data sets --------------------------------------------------------------------------------------------------------------------

AudioDataset parse_audio_tsv(const std::string& text, const std::string& base_dir, bool multilabel, const std::vector<std::string>& fixed) {
  struct Raw { std::string path; std::vector<std::string> labels; };
  std::vector<Raw> raw;
  size_t pos = 0, line_no = 0;
  constexpr size_t kMaxItems = 20000000;
  while (pos <= text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(pos, end - pos);
    pos = end + 1;
    ++line_no;
    if (line_no == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    const size_t tab = line.rfind('\t');
    if (tab == std::string::npos || tab == 0) fail("line " + std::to_string(line_no) + ": expected \"path<TAB>label\"");
    Raw r;
    r.path = trim(line.substr(0, tab));
    const std::string lab = trim(line.substr(tab + 1));
    if (r.path.empty() || r.path.size() > 4096) fail("line " + std::to_string(line_no) + ": empty or overlong path");
    if (lab.empty() || lab.size() > 1024) fail("line " + std::to_string(line_no) + ": empty or overlong label");
    if (multilabel) {
      size_t a = 0;
      while (a <= lab.size()) {
        size_t b = lab.find(',', a);
        if (b == std::string::npos) b = lab.size();
        const std::string one = trim(lab.substr(a, b - a));
        if (!one.empty() && one.size() > 256) fail("line " + std::to_string(line_no) + ": overlong label");
        if (!one.empty()) r.labels.push_back(one);
        a = b + 1;
      }
      if (r.labels.empty()) fail("line " + std::to_string(line_no) + ": no label");
    } else {
      if (lab.size() > 256) fail("line " + std::to_string(line_no) + ": overlong label");
      r.labels.push_back(lab);
    }
    raw.push_back(std::move(r));
    if (raw.size() > kMaxItems) fail("more than 20 million lines");
  }
  if (raw.empty()) fail("the data file has no examples");
  AudioDataset d;
  if (!fixed.empty()) d.classes = fixed;
  else {
    std::set<std::string> names;
    for (const Raw& r : raw) names.insert(r.labels.begin(), r.labels.end());
    d.classes.assign(names.begin(), names.end());
  }
  std::map<std::string, int> index;
  for (size_t i = 0; i < d.classes.size(); ++i) index[d.classes[i]] = static_cast<int>(i);
  d.items.reserve(raw.size());
  for (const Raw& r : raw) {
    AudioItem it;
    it.path = join_path(base_dir, r.path);
    for (const std::string& l : r.labels) {
      const auto f = index.find(l);
      if (f == index.end()) fail("label \"" + l + "\" is not one of the model's classes");
      if (std::find(it.labels.begin(), it.labels.end(), f->second) == it.labels.end()) it.labels.push_back(f->second);
    }
    d.items.push_back(std::move(it));
  }
  return d;
}

AudioDataset load_audio_tsv(const std::string& file, bool multilabel, const std::vector<std::string>& fixed) {
  return parse_audio_tsv(read_text(file, size_t(1) << 31), dir_of(file), multilabel, fixed);
}

void split_dataset(const AudioDataset& d, double val_fraction, uint64_t seed, std::vector<size_t>& train, std::vector<size_t>& val) {
  train.clear();
  val.clear();
  audio::Rng rng(audio::mix(seed, 0x5917));
  auto shuffle = [&](std::vector<size_t>& v) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rng.below(static_cast<uint32_t>(i))]);
  };
  const size_t N = d.items.size();
  if (!(val_fraction > 0) || N < 2) { for (size_t i = 0; i < N; ++i) train.push_back(i); return; }
  const bool multi = std::any_of(d.items.begin(), d.items.end(), [](const AudioItem& it) { return it.labels.size() != 1; });
  std::vector<std::vector<size_t>> groups;
  if (multi) {
    groups.emplace_back();
    for (size_t i = 0; i < N; ++i) groups[0].push_back(i);
  } else {
    groups.resize(d.classes.size());
    for (size_t i = 0; i < N; ++i) groups[static_cast<size_t>(d.items[i].labels[0])].push_back(i);
  }
  for (auto& g : groups) {
    if (g.empty()) continue;
    shuffle(g);
    size_t nv = static_cast<size_t>(std::llround(val_fraction * static_cast<double>(g.size())));
    if (g.size() >= 2) nv = std::min(std::max<size_t>(nv, 1), g.size() - 1);
    else nv = 0;
    val.insert(val.end(), g.begin(), g.begin() + static_cast<std::ptrdiff_t>(nv));
    train.insert(train.end(), g.begin() + static_cast<std::ptrdiff_t>(nv), g.end());
  }
  std::sort(train.begin(), train.end());
  std::sort(val.begin(), val.end());
}

// ---- augmentation ------------------------------------------------------------------------------------------------------------------

size_t spec_augment(io::AudioFeatures& f, const SpecAugment& cfg, uint64_t seed) {
  if (f.rows <= 0 || f.frames <= 0 || f.data.size() != static_cast<size_t>(f.rows) * static_cast<size_t>(f.frames)) return 0;
  audio::Rng rng(seed);
  double mean = 0;
  for (float v : f.data) mean += v;
  mean /= static_cast<double>(f.data.size());
  std::vector<uint8_t> masked(f.data.size(), 0);
  auto draw = [&](int size, double frac, int& start, int& width) {
    width = std::min(size, static_cast<int>(rng.uniform() * (frac * size + 1.0)));
    start = static_cast<int>(rng.below(static_cast<uint32_t>(size - width + 1)));
  };
  int start = 0, width = 0;
  for (int m = 0; m < cfg.time_masks; ++m) {
    draw(f.frames, cfg.time_frac, start, width);
    for (int r = 0; r < f.rows; ++r) for (int t = start; t < start + width; ++t) masked[static_cast<size_t>(r) * f.frames + t] = 1;
  }
  for (int m = 0; m < cfg.freq_masks; ++m) {
    draw(f.rows, cfg.freq_frac, start, width);
    for (int r = start; r < start + width; ++r) for (int t = 0; t < f.frames; ++t) masked[static_cast<size_t>(r) * f.frames + t] = 1;
  }
  size_t count = 0;
  for (size_t i = 0; i < f.data.size(); ++i) if (masked[i]) { f.data[i] = static_cast<float>(mean); ++count; }
  return count;
}

double mixup_lambda(double alpha, uint64_t seed) {
  if (!(alpha > 0)) return 1.0;
  audio::Rng rng(seed);
  const double a = rng.gamma(alpha), b = rng.gamma(alpha);
  return a + b > 0 ? a / (a + b) : 1.0;
}

// ---- metrics -----------------------------------------------------------------------------------------------------------------------

double average_precision(const std::vector<float>& scores, const std::vector<uint8_t>& truth) {
  if (scores.size() != truth.size()) fail("average_precision: scores and truth differ in length");
  size_t P = 0;
  for (uint8_t t : truth) P += t != 0;
  if (P == 0) return 0.0;
  std::vector<size_t> order(scores.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  double ap = 0, prev_recall = 0;
  size_t tp = 0;
  for (size_t k = 0; k < order.size(); ++k) {
    tp += truth[order[k]] != 0;
    if (k + 1 < order.size() && scores[order[k + 1]] == scores[order[k]]) continue;  // one operating point per distinct score
    const double recall = static_cast<double>(tp) / static_cast<double>(P), precision = static_cast<double>(tp) / static_cast<double>(k + 1);
    ap += (recall - prev_recall) * precision;
    prev_recall = recall;
  }
  return ap;
}

double mean_average_precision(const std::vector<float>& scores, const std::vector<uint8_t>& truth, size_t n, size_t classes) {
  if (scores.size() != n * classes || truth.size() != n * classes) fail("mean_average_precision: size mismatch");
  double sum = 0;
  size_t used = 0;
  std::vector<float> s(n);
  std::vector<uint8_t> t(n);
  for (size_t c = 0; c < classes; ++c) {
    bool any = false;
    for (size_t i = 0; i < n; ++i) { s[i] = scores[i * classes + c]; t[i] = truth[i * classes + c]; any = any || t[i]; }
    if (!any) continue;
    sum += average_precision(s, t);
    ++used;
  }
  return used ? sum / static_cast<double>(used) : 0.0;
}

EqualErrorRate equal_error_rate(const std::vector<float>& scores, const std::vector<uint8_t>& target) {
  if (scores.size() != target.size()) fail("equal_error_rate: scores and labels differ in length");
  size_t T = 0;
  for (uint8_t t : target) T += t != 0;
  const size_t N = scores.size() - T;
  if (T == 0 || N == 0) fail("equal_error_rate needs at least one target and one non-target trial");
  std::vector<size_t> order(scores.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
  // operating points from "accept nothing" (FAR 0, FRR 1) down to "accept everything": accept when score >= threshold
  struct Pt { double far, frr, thr; };
  std::vector<Pt> pts{{0.0, 1.0, static_cast<double>(scores[order[0]]) + 1.0}};
  size_t acc_t = 0, acc_n = 0;
  for (size_t k = 0; k < order.size(); ++k) {
    (target[order[k]] ? acc_t : acc_n) += 1;
    if (k + 1 < order.size() && scores[order[k + 1]] == scores[order[k]]) continue;
    pts.push_back({static_cast<double>(acc_n) / static_cast<double>(N), 1.0 - static_cast<double>(acc_t) / static_cast<double>(T), static_cast<double>(scores[order[k]])});
  }
  EqualErrorRate r;
  r.min_dcf = 1e9;
  bool found = false;
  for (size_t i = 0; i < pts.size(); ++i) {
    r.min_dcf = std::min(r.min_dcf, (0.01 * pts[i].frr + 0.99 * pts[i].far) / 0.01);
    if (found) continue;
    if (pts[i].far >= pts[i].frr) {
      if (i == 0 || pts[i].far == pts[i].frr) { r.eer = pts[i].far; }
      else {
        const Pt& a = pts[i - 1];
        const Pt& b = pts[i];
        const double t = (a.frr - a.far) / ((a.frr - a.far) + (b.far - b.frr));
        r.eer = a.far + t * (b.far - a.far);
      }
      r.threshold = pts[i].thr;
      found = true;
    }
  }
  r.min_dcf = std::min(r.min_dcf, 1.0);
  return r;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) fail("cosine_similarity: vectors differ in length");
  double d = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += static_cast<double>(a[i]) * b[i]; na += static_cast<double>(a[i]) * a[i]; nb += static_cast<double>(b[i]) * b[i]; }
  return na > 0 && nb > 0 ? d / std::sqrt(na * nb) : 0.0;
}

std::vector<Trial> parse_trials(const std::string& text, const std::string& base_dir) {
  std::vector<Trial> out;
  size_t pos = 0, line_no = 0;
  while (pos <= text.size()) {
    size_t end = text.find('\n', pos);
    if (end == std::string::npos) end = text.size();
    std::string line = text.substr(pos, end - pos);
    pos = end + 1;
    ++line_no;
    if (line_no == 1 && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> f;
    if (line.find('\t') != std::string::npos) {
      size_t a = 0;
      while (a <= line.size()) { size_t b = line.find('\t', a); if (b == std::string::npos) b = line.size(); f.push_back(trim(line.substr(a, b - a))); a = b + 1; }
    } else {
      size_t a = 0;
      while (a < line.size()) {
        while (a < line.size() && line[a] == ' ') ++a;
        size_t b = line.find(' ', a);
        if (b == std::string::npos) b = line.size();
        if (b > a) f.push_back(line.substr(a, b - a));
        a = b;
      }
    }
    if (f.size() != 3) fail("trials line " + std::to_string(line_no) + ": expected \"label enrol.wav test.wav\"");
    Trial t;
    std::string l = f[0];
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (l == "1" || l == "target" || l == "true" || l == "same") t.target = 1;
    else if (l == "0" || l == "nontarget" || l == "false" || l == "different" || l == "diff") t.target = 0;
    else fail("trials line " + std::to_string(line_no) + ": the label must be 1 / 0 / target / nontarget, got \"" + f[0] + "\"");
    if (f[1].empty() || f[2].empty() || f[1].size() > 4096 || f[2].size() > 4096) fail("trials line " + std::to_string(line_no) + ": empty or overlong path");
    t.enrol = join_path(base_dir, f[1]);
    t.test = join_path(base_dir, f[2]);
    out.push_back(std::move(t));
    if (out.size() > 50000000) fail("trials: more than 50 million lines");
  }
  if (out.empty()) fail("the trials file has no trials");
  return out;
}

std::vector<Trial> load_trials(const std::string& file) { return parse_trials(read_text(file, size_t(1) << 31), dir_of(file)); }

}  // namespace aic::engine
