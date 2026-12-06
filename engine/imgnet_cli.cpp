// Command line of the image-to-image networks (engine/imgnet_cli.h): train-sr / train-denoise / train-seg / apply-sr / apply-denoise / apply-seg.
#include "engine/imgnet_cli.h"

#include <algorithm>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>

#include "engine/imgnet_train.h"
#include "io/image_decode.h"
#include "io/json.h"
#include "io/png_indexed.h"

namespace aic::engine {

namespace {

Control g_control;
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }  // the second Ctrl-C ends the process at once

struct Opts {
  std::string cmd;
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  double num(const std::string& k, double d) const {
    auto it = kv.find(k);
    if (it == kv.end()) return d;
    char* end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v)) throw std::runtime_error("--" + k + " needs a number, got '" + it->second + "'");
    return v;
  }
  int integer(const std::string& k, int d) const {
    const double v = num(k, d);
    if (v != std::floor(v) || std::fabs(v) > 2e9) throw std::runtime_error("--" + k + " needs an integer, got '" + str(k) + "'");
    return static_cast<int>(v);
  }
  bool flag(const std::string& k, bool d) const {
    if (!has(k)) return d;
    const std::string v = str(k);
    if (v == "1" || v == "on" || v == "true" || v == "yes") return true;
    if (v == "0" || v == "off" || v == "false" || v == "no") return false;
    throw std::runtime_error("--" + k + " needs 0 or 1, got '" + v + "'");
  }
};

Opts parse(int argc, char** argv) {
  Opts o;
  if (argc >= 2) o.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || k.size() < 3) throw std::runtime_error("unexpected argument '" + k + "' (options look like --name value)");
    k = k.substr(2);
    const size_t eq = k.find('=');
    if (eq != std::string::npos) { o.kv[k.substr(0, eq)] = k.substr(eq + 1); continue; }
    if (i + 1 >= argc) throw std::runtime_error("--" + k + " needs a value");
    o.kv[k] = argv[++i];
  }
  return o;
}

const char* const kKnown[] = {
    "net", "device", "gpu-share", "slice-ms", "seed", "channels", "residual", "loss", "huber-delta", "wd", "init", "name-map", "val-dir", "eval-patches",
    "eval-every", "save-every", "log", "synthetic-images", "synthetic-size", "max-side", "max-mb", "d", "s", "m", "scale", "f1", "f2", "act", "depth", "features", "base",
    "levels", "classes", "norm", "upsample", "align-corners", "gn-groups", "patch", "batch", "steps", "lr", "lr-final", "warmup", "data", "mask-dir", "out", "sigma",
    "sigma-max", "augment", "model", "weights", "image", "tile", "overlap", "margin", "reference", "downscale", "add-noise", "noisy-out", "labels-out", "overlay-out", "mask",
    "task", "head-bias", "body-bias", "tail-bias"};

void check_known(const Opts& o) {
  for (const auto& kv : o.kv) {
    if (std::find_if(std::begin(kKnown), std::end(kKnown), [&](const char* k) { return kv.first == k; }) == std::end(kKnown))
      throw std::runtime_error("unknown option --" + kv.first + " for " + o.cmd + " (see the header of engine/imgnet_cli.h)");
  }
}

// the network configuration from --net and the architecture flags
nn::ImgNetConfig net_config(const Opts& o, const std::string& default_net) {
  nn::ImgNetConfig c = nn::imgnet_preset(o.str("net", default_net));
  if (o.has("channels")) c.channels = o.integer("channels", c.channels);
  if (o.has("scale")) c.scale = o.integer("scale", c.scale);
  c.d = o.integer("d", c.d); c.s = o.integer("s", c.s); c.m = o.integer("m", c.m);
  c.f1 = o.integer("f1", c.f1); c.f2 = o.integer("f2", c.f2);
  if (o.has("act")) {
    const std::string a = o.str("act");
    if (a != "tanh" && a != "relu") throw std::runtime_error("--act is tanh or relu");
    c.tanh_act = a == "tanh";
  }
  c.depth = o.integer("depth", c.depth); c.features = o.integer("features", c.features);
  c.head_bias = o.flag("head-bias", c.head_bias); c.body_bias = o.flag("body-bias", c.body_bias); c.tail_bias = o.flag("tail-bias", c.tail_bias);
  c.base = o.integer("base", c.base); c.levels = o.integer("levels", c.levels); c.classes = o.integer("classes", c.classes);
  if (o.has("norm")) {
    const std::string n = o.str("norm");
    if (n != "batch" && n != "group") throw std::runtime_error("--norm is batch or group");
    c.norm = n == "group" ? nn::UnetNorm::Group : nn::UnetNorm::Batch;
  }
  if (o.has("upsample")) {
    const std::string n = o.str("upsample");
    if (n != "bilinear" && n != "transposed") throw std::runtime_error("--upsample is bilinear or transposed");
    c.bilinear = n == "bilinear";
  }
  c.align_corners = o.flag("align-corners", c.align_corners);
  c.gn_groups = o.integer("gn-groups", c.gn_groups);
  c.base_input = o.flag("residual", c.base_input);
  if (o.has("loss")) {
    if (!nn::parse_imgloss(o.str("loss"), &c.loss)) throw std::runtime_error("--loss is l2, l1, huber, ce or bce");
  }
  c.huber_delta = static_cast<float>(o.num("huber-delta", c.huber_delta));
  return c;
}

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

struct Dev {
  std::unique_ptr<ImgBackend> be;
  Session session;  // kept alive for the GPU backend
  bool gpu = false;
};

// --device cpu | gpu | auto (the GPU when an OpenCL device opens, else the CPU executor). Throws std::runtime_error(code 2 message) for gpu
// without a device.
struct NoDevice : std::runtime_error { using std::runtime_error::runtime_error; };

Dev open_backend(const Opts& o) {
  const std::string d = o.str("device", "auto");
  if (d != "cpu" && d != "gpu" && d != "auto") throw std::runtime_error("--device is auto, cpu or gpu");
  Dev dev;
  if (d != "cpu") {
    try {
      dev.session = open_session(o.num("gpu-share", 1.0), o.num("slice-ms", 6.0));
      dev.be = make_gpu_backend(dev.session);
      dev.gpu = true;
    } catch (const std::exception& e) {
      if (d == "gpu") throw NoDevice(std::string("no OpenCL device: ") + e.what());
      std::printf("no OpenCL device (%s): using the CPU executor\n", e.what());
    }
  }
  if (!dev.be) dev.be = make_cpu_backend();
  std::printf("backend: %s\n", dev.be->name().c_str());
  return dev;
}

nn::NameMap name_map_of(const Opts& o) {
  const std::string n = o.str("name-map", "none");
  if (n == "none" || n == "kair") return nn::name_map_preset(n);
  return nn::parse_name_map(io::read_file(n));
}

void write_png(const std::string& path, const io::Image& img) {
  const std::vector<uint8_t> bytes = io::encode_png(img);
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!f) throw std::runtime_error("write failed: " + path);
}

io::Image read_image(const std::string& path) {
  io::Image img = io::decode_image_file(path);
  if (img.empty()) throw std::runtime_error("empty image: " + path);
  return img;
}

// ---- training ----------------------------------------------------------------------------------------------------------------------------------

int cmd_train(const Opts& o, const std::string& task) {
  const std::string default_net = task == "sr" ? "fsrcnn-s" : task == "denoise" ? "dncnn" : "unet-small";
  ImgTrainSpec sp;
  sp.net = net_config(o, default_net);
  const int default_patch = task == "sr" ? 24 : task == "denoise" ? 40 : 64;
  sp.net.height = sp.net.width = o.integer("patch", default_patch);
  sp.net.batch = o.integer("batch", task == "seg" ? 4 : 16);
  sp.net.training = true; sp.net.with_loss = true;
  if (task == "seg" && !o.has("classes")) sp.net.classes = 0;  // from the masks of the folder (largest id + 1), 4 for the synthetic data
  if (task == "seg" && !o.has("loss")) sp.net.loss = nn::ImgLoss::CrossEntropy;
  if (task != "seg" && !o.has("loss")) sp.net.loss = nn::ImgLoss::L2;
  sp.data_dir = o.str("data"); sp.mask_dir = o.str("mask-dir"); sp.val_dir = o.str("val-dir"); sp.out_dir = o.str("out", "imgnet_out");
  sp.init_weights = o.str("init"); sp.name_map = name_map_of(o);
  sp.steps = o.integer("steps", 300); sp.lr = o.num("lr", task == "sr" ? 2e-3 : 1e-3); sp.weight_decay = o.num("wd", 0.0); sp.lr_final = o.num("lr-final", 0.05);
  sp.warmup = o.integer("warmup", -1); sp.log_every = o.integer("log", 0); sp.eval_patches = o.integer("eval-patches", 32);
  sp.eval_every = o.integer("eval-every", 0); sp.save_every = o.integer("save-every", 0);
  sp.seed = static_cast<uint64_t>(o.num("seed", 1)); sp.augment = o.flag("augment", true);
  sp.sigma = o.num("sigma", 25); sp.sigma_max = o.num("sigma-max", -1);
  sp.synthetic_images = o.integer("synthetic-images", 48); sp.synthetic_size = o.integer("synthetic-size", 128);
  sp.max_side = o.integer("max-side", 1024); sp.max_mb = o.integer("max-mb", 1024);

  std::signal(SIGINT, on_sigint);
  Dev dev = open_backend(o);
  const EventSink sink = console_sink();
  const ImgTrainResult r = task == "sr" ? train_super_resolution(*dev.be, sp, sink, g_control)
                           : task == "denoise" ? train_denoise(*dev.be, sp, sink, g_control)
                                               : train_segmentation(*dev.be, sp, sink, g_control);
  if (r.cancelled) { std::printf("result: task=%s cancelled steps=%d\n", r.task.c_str(), r.steps_done); return 130; }
  if (task == "seg")
    std::printf("result: task=seg miou_before=%.4f miou_after=%.4f miou_baseline=%.4f pixel_acc=%.4f steps=%d ms_per_step=%.2f peak_mb=%.0f backend=%s\n", r.metric_before, r.metric_after, r.baseline, r.pixel_accuracy, r.steps_done, r.ms_per_step, r.peak_mb, dev.gpu ? "gpu" : "cpu");
  else
    std::printf("result: task=%s psnr_before=%.3f psnr_after=%.3f psnr_baseline=%.3f steps=%d ms_per_step=%.2f peak_mb=%.0f backend=%s\n", r.task.c_str(), r.metric_before, r.metric_after, r.baseline, r.steps_done, r.ms_per_step, r.peak_mb, dev.gpu ? "gpu" : "cpu");
  return 0;
}

// ---- inference -----------------------------------------------------------------------------------------------------------------------------

ImgModel load_model(const Opts& o, const std::string& task) {
  if (o.has("model") == o.has("weights")) throw std::runtime_error("give either --model DIR (a folder written by train-*) or --weights FILE.safetensors with --net NAME");
  if (o.has("model")) {
    ImgModel m = load_imgnet_model(o.str("model"));
    if (m.task != task) throw std::runtime_error("this model was trained for '" + m.task + "', not '" + task + "'");
    return m;
  }
  if (!o.has("net")) throw std::runtime_error("--weights needs --net NAME (and the architecture flags the file was trained with)");
  nn::ImgNetConfig c = net_config(o, o.str("net"));
  ImgModel m = load_imgnet_weights_file(c, o.str("weights"), name_map_of(o), task);
  // A tensor of the file the network did not take (or a default it had to keep) is not harmless: say so before the output is trusted.
  if (!m.report.clean()) std::fprintf(stderr, "warning: %s: %s\n", o.str("weights").c_str(), m.notes.c_str());
  return m;
}

ApplyOptions apply_options(const Opts& o) {
  ApplyOptions a;
  a.tile = o.integer("tile", a.tile); a.overlap = o.integer("overlap", a.overlap); a.margin = o.integer("margin", a.margin);
  return a;
}

void print_stats(const ApplyStats& st, const Dev& dev, const io::Image& in, const io::Image& out) {
  std::printf("%dx%d -> %dx%d in %.2f s on %s (%d tile%s of %dx%d, margin %d)  peak memory %.0f MB\n", in.width, in.height, out.width, out.height, st.seconds, dev.be->name().c_str(), st.tiles, st.tiles == 1 ? "" : "s", st.tile_w, st.tile_h, st.margin, peak_memory_mb());
  if (!st.note.empty()) std::printf("note: %s\n", st.note.c_str());
}

io::Image crop_to(const io::Image& img, int w, int h) {
  if (img.width == w && img.height == h) return img;
  io::Image o; o.width = w; o.height = h; o.channels = img.channels;
  o.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(img.channels));
  for (int y = 0; y < h; ++y) std::copy(img.row(y), img.row(y) + static_cast<size_t>(w) * static_cast<size_t>(img.channels), o.row(y));
  return o;
}

int cmd_apply_sr(const Opts& o) {
  if (!o.has("image") || !o.has("out")) throw std::runtime_error("usage: apply-sr --model DIR --image FILE --out FILE.png [--tile N] [--overlap N] [--reference FILE | --downscale 1]");
  ImgModel m = load_model(o, "sr");
  io::Image in = read_image(o.str("image"));
  const int s = m.cfg.scale;
  io::Image reference;  // the high-resolution truth when one exists
  if (o.flag("downscale", false)) {  // the image IS the high-resolution truth: shrink it with Pillow's bicubic and upscale it back
    const int w = in.width / s * s, h = in.height / s * s;
    if (w < s || h < s) throw std::runtime_error("the image is too small to downscale by " + std::to_string(s));
    reference = crop_to(in.channels == 4 ? io::to_rgb(in) : in, w, h);
    in = io::resize(reference, w / s, h / s, io::Filter::Bicubic);
  } else if (o.has("reference")) {
    reference = read_image(o.str("reference"));
    if (reference.channels == 4) reference = io::to_rgb(reference);
  }
  std::signal(SIGINT, on_sigint);
  Dev dev = open_backend(o);
  ApplyStats st;
  const io::Image out = apply_sr(*dev.be, m, in, apply_options(o), &st);
  write_png(o.str("out"), out);
  print_stats(st, dev, in, out);
  std::printf("wrote %s\n", o.str("out").c_str());
  if (!reference.empty()) {
    if (reference.width != out.width || reference.height != out.height) {
      std::printf("reference is %dx%d, the output %dx%d: no PSNR\n", reference.width, reference.height, out.width, out.height);
    } else {
      const io::Image ref = reference.channels == out.channels ? reference : to_channels(reference, out.channels);
      const io::Image bic = io::resize(in.channels == 4 ? io::to_rgb(in) : in, out.width, out.height, io::Filter::Bicubic);
      const io::Image bic_c = bic.channels == out.channels ? bic : to_channels(bic, out.channels);
      const double p_net = image_psnr(out, ref), p_bic = image_psnr(bic_c, ref);
      std::printf("PSNR vs the reference: network %.2f dB, bicubic %.2f dB (gain %+.2f dB)\n", p_net, p_bic, p_net - p_bic);
      std::printf("result: task=sr psnr_net=%.3f psnr_bicubic=%.3f\n", p_net, p_bic);
    }
  }
  return 0;
}

int cmd_apply_denoise(const Opts& o) {
  if (!o.has("image") || !o.has("out")) throw std::runtime_error("usage: apply-denoise --model DIR --image FILE --out FILE.png [--add-noise SIGMA [--seed N] [--noisy-out FILE.png]] [--reference FILE]");
  ImgModel m = load_model(o, "denoise");
  io::Image in = read_image(o.str("image"));
  if (in.channels == 4) in = io::to_rgb(in);
  io::Image clean;  // truth, when the image was noised here or --reference is given
  if (o.has("add-noise")) {
    clean = in;
    in = add_gaussian_noise(in, o.num("add-noise", 25), static_cast<uint64_t>(o.num("seed", 1)));
    if (o.has("noisy-out")) { write_png(o.str("noisy-out"), in); std::printf("wrote %s\n", o.str("noisy-out").c_str()); }
  } else if (o.has("reference")) {
    clean = read_image(o.str("reference"));
    if (clean.channels == 4) clean = io::to_rgb(clean);
  }
  std::signal(SIGINT, on_sigint);
  Dev dev = open_backend(o);
  ApplyStats st;
  const io::Image out = apply_denoise(*dev.be, m, in, apply_options(o), &st);
  write_png(o.str("out"), out);
  print_stats(st, dev, in, out);
  std::printf("wrote %s\n", o.str("out").c_str());
  if (!clean.empty() && clean.width == out.width && clean.height == out.height) {
    const io::Image ref = clean.channels == out.channels ? clean : to_channels(clean, out.channels);
    const io::Image noisy = in.channels == out.channels ? in : to_channels(in, out.channels);
    const double p_in = image_psnr(noisy, ref), p_out = image_psnr(out, ref);
    std::printf("PSNR vs the clean image: input %.2f dB, denoised %.2f dB (gain %+.2f dB)\n", p_in, p_out, p_out - p_in);
    std::printf("result: task=denoise psnr_input=%.3f psnr_output=%.3f\n", p_in, p_out);
  } else if (!clean.empty()) {
    std::printf("the reference is %dx%d, the output %dx%d: no PSNR\n", clean.width, clean.height, out.width, out.height);
  }
  return 0;
}

int cmd_apply_seg(const Opts& o) {
  if (!o.has("image") || !o.has("out")) throw std::runtime_error("usage: apply-seg --model DIR --image FILE --out FILE.png [--labels-out FILE.png] [--overlay-out FILE.png] [--mask FILE]");
  ImgModel m = load_model(o, "seg");
  const io::Image in = read_image(o.str("image"));
  std::signal(SIGINT, on_sigint);
  Dev dev = open_backend(o);
  ApplyStats st;
  const SegResult r = apply_seg(*dev.be, m, in, apply_options(o), &st);
  const io::Image colour = colorize_labels(r);
  write_png(o.str("out"), colour);
  print_stats(st, dev, in, colour);
  std::printf("wrote %s\n", o.str("out").c_str());
  if (o.has("labels-out")) { write_png(o.str("labels-out"), labels_to_gray(r)); std::printf("wrote %s\n", o.str("labels-out").c_str()); }
  if (o.has("overlay-out")) { write_png(o.str("overlay-out"), overlay_labels(in.channels == 4 ? io::to_rgb(in) : in, r)); std::printf("wrote %s\n", o.str("overlay-out").c_str()); }
  std::string hist;
  const double total = static_cast<double>(r.width) * r.height;
  for (int k = 0; k < r.classes; ++k) { char b[48]; std::snprintf(b, sizeof b, " %d:%.1f%%", k, 100.0 * static_cast<double>(r.histogram[static_cast<size_t>(k)]) / total); hist += b; }
  std::printf("pixels per class:%s\n", hist.c_str());
  if (o.has("mask")) {
    const io::IndexedImage ref = io::read_mask_file(o.str("mask"));
    if (ref.width != r.width || ref.height != r.height) {
      std::printf("the mask is %dx%d, the image %dx%d: no IoU\n", ref.width, ref.height, r.width, r.height);
    } else {
      SegConfusion conf(r.classes);  // the label values of the net (2 for the one-logit binary head)
      size_t not_counted = 0;
      for (size_t i = 0; i < r.labels.size(); ++i) {
        if (ref.index[i] >= r.classes) ++not_counted;
        conf.add(ref.index[i], r.labels[i]);
      }
      if (not_counted) std::printf("note: %zu mask pixels (255 or ids >= %d) are not counted\n", not_counted, r.classes);
      std::printf("vs the mask: mean IoU %.3f, pixel accuracy %.1f%%\n", conf.miou(), 100.0 * conf.pixel_accuracy());
      std::printf("result: task=seg miou=%.4f pixel_acc=%.4f\n", conf.miou(), conf.pixel_accuracy());
    }
  }
  return 0;
}

}  // namespace

bool is_imgnet_command(const std::string& c) {
  return c == "train-sr" || c == "train-denoise" || c == "train-seg" || c == "apply-sr" || c == "apply-denoise" || c == "apply-seg";
}

int imgnet_cli(int argc, char** argv) {
  try {
    const Opts o = parse(argc, argv);
    check_known(o);
    if (o.cmd == "train-sr") return cmd_train(o, "sr");
    if (o.cmd == "train-denoise") return cmd_train(o, "denoise");
    if (o.cmd == "train-seg") return cmd_train(o, "seg");
    if (o.cmd == "apply-sr") return cmd_apply_sr(o);
    if (o.cmd == "apply-denoise") return cmd_apply_denoise(o);
    if (o.cmd == "apply-seg") return cmd_apply_seg(o);
    std::fprintf(stderr, "error: unknown image command '%s'\n", o.cmd.c_str());
    return 1;
  } catch (const NoDevice& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

}  // namespace aic::engine
