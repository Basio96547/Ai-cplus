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
echo; echo "done. Please send me this whole output."
