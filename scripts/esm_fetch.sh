#!/bin/sh
# Download helper of scripts/esm_phone.sh (sourced; tests/test_esm_phone_script.cpp runs it against a stub curl).
#
#   esm_fetch REPO FILE DEST
#
# Fetches https://huggingface.co/REPO/resolve/main/FILE to DEST and returns
#   0  DEST has exactly the size the hub reports for FILE (it was already complete, or the download finished / resumed),
#   2  the repository has no such file (HTTP error on the size probe),
#   1  anything else (no network, the transfer was cut off, the size is still wrong afterwards).
# A partly downloaded DEST is KEPT on failure and continued by the next call (curl -C -): "a non-empty file exists" does not mean it is
# complete, so the size is compared with the hub's before anything is skipped. ESM_HUB overrides the host (tests).
esm_fetch() {
  _repo="$1"; _file="$2"; _dest="$3"
  _url="${ESM_HUB:-https://huggingface.co}/$_repo/resolve/main/$_file"
  # Size probe: a one-byte range request, so the answer is the same for the redirect to the CDN as for a direct file. Content-Range
  # ("bytes 0-0/TOTAL") is the size; a server that ignores ranges answers 200 with Content-Length instead.
  _rc=0
  _hdr=$(curl -fsL --retry 3 -r 0-0 -D - -o /dev/null "$_url" 2>/dev/null) || _rc=$?
  if [ "$_rc" -ne 0 ]; then
    [ "$_rc" -eq 22 ] && return 2   # curl -f: the server answered 4xx / 5xx for this file
    return 1
  fi
  _want=$(printf '%s\n' "$_hdr" | tr -d '\r' | awk '
    { l = tolower($0) }
    l ~ /^content-range:/ { n = $0; sub(/.*\//, "", n); total = n + 0 }
    l ~ /^content-length:/ { len = $2 + 0 }
    END { print (total > 0 ? total : len) + 0 }')
  _have=0
  [ -f "$_dest" ] && _have=$(wc -c < "$_dest" | tr -d ' ')
  if [ "$_want" -gt 0 ] && [ "$_have" -eq "$_want" ]; then echo "have $_file ($_have bytes)"; return 0; fi
  if [ "$_want" -le 0 ] && [ "$_have" -gt 0 ]; then echo "have $_file ($_have bytes; the hub did not say how large it is)"; return 0; fi
  if [ "$_want" -gt 0 ] && [ "$_have" -gt "$_want" ]; then
    echo "$_file is $_have bytes but the hub has $_want: downloading it again"
    rm -f "$_dest"; _have=0
  fi
  if [ "$_have" -gt 0 ]; then echo "resuming $_file at $_have of $_want bytes ..."; else echo "downloading $_file ($_want bytes) ..."; fi
  curl -fL --retry 3 -C - -o "$_dest" "$_url" || return 1
  _have=$(wc -c < "$_dest" | tr -d ' ')
  if [ "$_want" -gt 0 ] && [ "$_have" -ne "$_want" ]; then
    echo "$_file has $_have of $_want bytes after the download"
    return 1
  fi
  return 0
}
