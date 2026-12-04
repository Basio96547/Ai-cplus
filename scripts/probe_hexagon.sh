#!/bin/sh
# Read-only probe of what a Termux app can reach on the Hexagon NPU/DSP of a Snapdragon phone.
# Prints SoC info, candidate Qualcomm libraries, DSP device nodes, and tries to dlopen the FastRPC libraries.
#   sh scripts/probe_hexagon.sh
cd "$(dirname "$0")/.."
echo "== SoC =="
for p in ro.soc.manufacturer ro.soc.model ro.board.platform ro.hardware ro.product.model ro.build.version.release ro.build.version.sdk; do
  printf "%-28s %s\n" "$p" "$(getprop $p 2>/dev/null)"
done
echo; echo "== Qualcomm DSP / QNN libraries (first 40 hits) =="
for d in /vendor/lib64 /system/lib64 /system_ext/lib64 /vendor/lib/rfsa/adsp /vendor/dsp /vendor/lib64/rfsa/adsp /odm/lib64 /data/local/tmp; do
  [ -d "$d" ] && ls "$d" 2>/dev/null | grep -i -E "cdsprpc|adsprpc|qnn|hexagon|libhta|libOpenCL|snpe|rpcmem|fastrpc|htp|dspqueue" | sed "s|^|$d/|"
done | head -40
echo; echo "== DSP device nodes =="
ls -l /dev/*dsp* /dev/*rpc* /dev/ion /dev/dma_heap 2>&1 | head -20
echo; echo "== can this process open them? =="
for n in /dev/adsprpc-smd /dev/cdsprpc-smd /dev/adsprpc-smd-secure /dev/cdsprpc-smd-secure; do
  if [ -e "$n" ]; then if [ -r "$n" ] && [ -w "$n" ]; then echo "$n: read/write OK"; else echo "$n: exists but not accessible"; fi; else echo "$n: absent"; fi
done
echo; echo "== dlopen test =="
T="${TMPDIR:-/tmp}/aic_hex_probe"; mkdir -p "$T"
cat > "$T/p.c" <<'CEOF'
#include <dlfcn.h>
#include <stdio.h>
int main(void) {
  const char* libs[] = {"libcdsprpc.so", "libadsprpc.so", "libQnnHtp.so", "libQnnSystem.so", "libQnnCpu.so", "libQnnGpu.so", "libhexagon_nn_stub.so", 0};
  const char* syms[] = {"remote_handle_open", "remote_handle64_open", "rpcmem_alloc", "remote_session_control", "QnnInterface_getProviders", 0};
  for (int i = 0; libs[i]; ++i) {
    void* h = dlopen(libs[i], RTLD_NOW);
    if (!h) { printf("%-26s FAIL: %s\n", libs[i], dlerror()); continue; }
    printf("%-26s loaded", libs[i]);
    for (int s = 0; syms[s]; ++s) if (dlsym(h, syms[s])) printf("  [%s]", syms[s]);
    printf("\n");
  }
  return 0;
}
CEOF
CC="${CC:-$(command -v clang || command -v gcc)}"
$CC "$T/p.c" -o "$T/p" -ldl 2>&1 | head -5
for path in "/system/lib64:/vendor/lib64:/system/vendor/lib64:/vendor/lib64/rfsa/adsp"; do
  LD_LIBRARY_PATH="$path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$T/p"
done

echo; echo "== DSP-side skel libraries (what could run on the cDSP) =="
for d in /vendor/lib/rfsa /vendor/lib64/rfsa /vendor/dsp /odm/dsp /vendor/etc/dsp /system/lib/rfsa; do
  [ -d "$d" ] && find "$d" -maxdepth 3 2>/dev/null | grep -i -E "skel|htp|v79|snpe|qnn" | head -12
done
echo; echo "== real FastRPC session test with the cDSP (domain 3) =="
cat > "$T/q.c" <<'CEOF'
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(void) {
  const char* nodes[] = {"/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/fastrpc-adsp", "/dev/cdsprpc-smd", 0};
  for (int i = 0; nodes[i]; ++i) {
    int fd = open(nodes[i], O_RDWR);
    printf("open(%-26s) -> %s\n", nodes[i], fd >= 0 ? "OK" : strerror(errno));
    if (fd >= 0) close(fd);
  }
  void* h = dlopen("libcdsprpc.so", RTLD_NOW);
  if (!h) { printf("libcdsprpc: %s\n", dlerror()); return 0; }
  int (*cap)(uint32_t, uint32_t, uint32_t*) = (int (*)(uint32_t, uint32_t, uint32_t*))dlsym(h, "remote_dsp_capability");
  if (!cap) printf("remote_dsp_capability: not exported\n");
  else for (uint32_t a = 0; a <= 14; ++a) {
    uint32_t v = 0xFFFFFFFFu; int r = cap(3, a, &v);
    printf("cdsp capability[%2u]: rc=%d value=%u (0x%x)\n", a, r, v, v);
  }
  void (*rinit)(void) = (void (*)(void))dlsym(h, "rpcmem_init");
  void* (*ralloc)(int, uint32_t, int) = (void* (*)(int, uint32_t, int))dlsym(h, "rpcmem_alloc");
  if (rinit && ralloc) {
    rinit();
    void* p = ralloc(25, 1, 1 << 20);   // system heap, default flags, 1 MiB
    printf("rpcmem_alloc(1 MiB, system heap) -> %s\n", p ? "OK (shared DSP memory works)" : "NULL");
  }
  return 0;
}
CEOF
$CC "$T/q.c" -o "$T/q" -ldl 2>&1 | head -5
LD_LIBRARY_PATH="/system/lib64:/vendor/lib64:/system/vendor/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$T/q"
echo; echo "done. Please send me this whole output."
