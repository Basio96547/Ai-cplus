// scripts/esm_fetch.sh (the download step of scripts/esm_phone.sh) against a stub curl that serves files from a folder: a file that is
// only partly there must be continued, never taken for finished just because it is not empty. Also checks that the script's header and
// its built-in FASTA agree. Needs /bin/sh, awk and wc (Linux, macOS, Termux).
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

static std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_file(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
}
static fs::path find_script(const char* name) {
  for (const char* base : {"scripts/", "../scripts/"})
    if (fs::exists(std::string(base) + name)) return fs::absolute(std::string(base) + name);
  return {};
}

// The stub: GET with -r (the size probe) answers the headers a hub gives for a range request, a plain GET sends the file, -C - appends
// from the size of the -o file, FAKE_CUT=N stops after N bytes with curl's "partial file" exit code 18, FAKE_FAIL=N exits with N
// before doing anything (7 = no connection). A missing file is curl -f's exit code 22 (HTTP 404).
static const char* kStubCurl = R"STUB(#!/bin/sh
range=""; dump=""; out=""; resume=""; url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -r) range="$2"; shift 2 ;;
    -D) dump="$2"; shift 2 ;;
    -o) out="$2"; shift 2 ;;
    -C) resume="$2"; shift 2 ;;
    --retry) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
[ -n "$FAKE_FAIL" ] && exit "$FAKE_FAIL"
path="${url#*://*/}"
file="$FAKE_HUB/$(printf '%s' "$path" | sed 's|/resolve/main/|/|')"
[ -f "$file" ] || exit 22
size=$(wc -c < "$file" | tr -d ' ')
if [ -n "$range" ]; then
  # the real hub redirects first: the redirect hop has its own (unrelated) content-length
  printf 'HTTP/2 302\r\ncontent-length: 1250\r\nlocation: https://cdn.test/x\r\n\r\nHTTP/2 206\r\ncontent-range: bytes 0-0/%s\r\ncontent-length: 1\r\n\r\n' "$size"
  exit 0
fi
start=0
[ "$resume" = "-" ] && [ -f "$out" ] && start=$(wc -c < "$out" | tr -d ' ')
[ "$resume" = "-" ] || : > "$out"
echo "download from $start" >> "$FAKE_LOG"
if [ -n "$FAKE_CUT" ] && [ $((size - start)) -gt "$FAKE_CUT" ]; then
  tail -c +$((start + 1)) "$file" | head -c "$FAKE_CUT" >> "$out"
  exit 18
fi
tail -c +$((start + 1)) "$file" >> "$out"
exit 0
)STUB";

struct Env {
  fs::path root, hub, bin, dest;
  std::string script;
  std::string log() const { return slurp((root / "log").string()); }
  size_t downloads() const {
    std::istringstream in(log());
    std::string l;
    size_t n = 0;
    while (std::getline(in, l)) n += !l.empty();
    return n;
  }
  // Runs esm_fetch in a fresh sh with the stub first on PATH; returns its exit status, the output goes to out.txt.
  int run(const std::string& file, const std::string& extra_env = "") const {
    const std::string cmd = "cd '" + root.string() + "' && " + extra_env + " PATH='" + bin.string() + "':\"$PATH\" ESM_HUB=http://hub.test FAKE_HUB='" + hub.string() + "' FAKE_LOG='" + (root / "log").string() +
                            "' sh -c '. \"" + script + "\"; esm_fetch fake/model " + file + " \"" + (dest / file).string() + "\"' > out.txt 2>&1";
    const int rc = std::system(cmd.c_str());
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
  }
  std::string out() const { return slurp((root / "out.txt").string()); }
};

int main() {
  const fs::path script = find_script("esm_fetch.sh");
  const fs::path phone = find_script("esm_phone.sh");
  if (script.empty() || phone.empty()) { std::cout << "  FAIL scripts/esm_fetch.sh or scripts/esm_phone.sh not found\n"; return 1; }
  Env e;
  e.root = fs::temp_directory_path() / ("aic_esm_fetch_" + std::to_string(static_cast<long>(::getpid())));
  fs::remove_all(e.root);
  e.hub = e.root / "hub" / "fake" / "model";
  e.bin = e.root / "bin";
  e.dest = e.root / "models";
  e.script = script.string();
  fs::create_directories(e.hub);
  fs::create_directories(e.bin);
  fs::create_directories(e.dest);
  write_file((e.bin / "curl").string(), kStubCurl);
  fs::permissions(e.bin / "curl", fs::perms::owner_all);
  e.hub = e.root / "hub";  // FAKE_HUB is the folder that holds fake/model/...
  fs::create_directories(e.root / "hub" / "fake" / "model");
  std::string big(200000, '\0');
  for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<char>((i * 131 + i / 7) & 0xFF);
  write_file((e.root / "hub" / "fake" / "model" / "model.safetensors").string(), big);
  write_file((e.root / "hub" / "fake" / "model" / "config.json").string(), "{\"model_type\": \"esm\"}\n");
  const std::string dest = (e.dest / "model.safetensors").string();

  std::cout << "[esm_fetch against a stub curl]\n";
  check(e.run("model.safetensors") == 0 && slurp(dest) == big && e.downloads() == 1, "a fresh download fetches the whole file once");
  const size_t before = e.downloads();
  check(e.run("model.safetensors") == 0 && e.downloads() == before && e.out().find("have model.safetensors (200000 bytes)") != std::string::npos, "a complete file is recognised by its size and not downloaded again");

  write_file(dest, big.substr(0, 1000));  // the case the review found: a non-empty file that stopped after 1000 bytes
  const int rc_resume = e.run("model.safetensors");
  check(rc_resume == 0 && slurp(dest) == big, "a 1000-byte leftover is completed to the full 200000 bytes (not reported as 'have')");
  check(e.out().find("resuming model.safetensors at 1000 of 200000") != std::string::npos && e.log().find("download from 1000") != std::string::npos, "it says it resumes, and the transfer starts at byte 1000: " + e.out());

  fs::remove(dest);
  check(e.run("model.safetensors", "FAKE_CUT=30000") == 1 && fs::exists(dest) && fs::file_size(dest) == 30000, "an interrupted download fails and KEEPS its 30000 bytes");
  check(e.run("model.safetensors") == 0 && slurp(dest) == big, "running it again continues from the partial file and finishes with identical content");

  write_file(dest, big + "garbage");  // longer than the hub's file: cannot be a prefix
  check(e.run("model.safetensors") == 0 && slurp(dest) == big && e.out().find("downloading it again") != std::string::npos, "a file longer than the hub's is replaced");

  check(e.run("nothing.bin") == 2, "a file the repository does not have gives status 2 (the script then names the conversion hint)");
  fs::remove(dest);
  write_file(dest, big.substr(0, 500));
  check(e.run("model.safetensors", "FAKE_FAIL=7") == 1 && fs::file_size(dest) == 500, "no connection: status 1, the partial file is left alone");
  check(e.run("config.json") == 0 && slurp((e.dest / "config.json").string()) == "{\"model_type\": \"esm\"}\n", "a small file downloads too");

  std::cout << "[scripts/esm_phone.sh]\n";
  const std::string text = slurp(phone.string());
  check(text.find("[ -s \"$MODEL/$f\" ]") == std::string::npos && text.find("esm_fetch \"$GET\" \"$f\" \"$MODEL/$f\"") != std::string::npos, "the download loop no longer treats any non-empty file as complete");
  check(text.find(". scripts/esm_fetch.sh") != std::string::npos, "the script sources the helper");
  size_t records = 0;
  {
    const size_t a = text.find("<<'EOF_FASTA'"), b = text.find("\nEOF_FASTA\n", a);
    std::istringstream in(text.substr(a, b - a));
    std::string l;
    while (std::getline(in, l)) records += !l.empty() && l[0] == '>';
  }
  const bool says_7 = text.find("built-in FASTA of 7 proteins") != std::string::npos;
  check(records == 7 && says_7, "the header says 7 proteins and the built-in FASTA has " + std::to_string(records));
  check(std::system(("sh -n '" + phone.string() + "' && sh -n '" + script.string() + "'").c_str()) == 0, "both scripts parse");
  const int help = std::system(("sh '" + phone.string() + "' --help > '" + (e.root / "help.txt").string() + "' 2>&1").c_str());
  const std::string h = slurp((e.root / "help.txt").string());
  check(help == 0 && h.find("Extra checks on a device") != std::string::npos && h.find("nucleotide-transformer-500m-human-ref") != std::string::npos, "--help prints the whole header, including the conversion note");

  fs::remove_all(e.root);
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
