#!/usr/bin/env bash
# Puts beside the page the files that are not kept in git: ONNX Runtime Web and the model.
#
#   fetch_assets.sh <folder or http(s) address with config.json, model.onnx and stress.bin.gz>
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "usage: $(basename "$0") <folder or http(s) address that holds config.json, model.onnx and stress.bin.gz>" >&2
  exit 2
fi
source="${1%/}"
site="$(cd "$(dirname "$0")" && pwd)"
runtime="$site/vendor/ort-1.20.1"
model="$site/model"
mkdir -p "$runtime" "$model"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d ' ' -f 1; else shasum -a 256 "$1" | cut -d ' ' -f 1; fi
}

# The runtime: downloaded once, checked every time.
while read -r file expected; do
  if [ ! -f "$runtime/$file" ]; then
    curl --fail --location --silent --show-error --output "$runtime/$file" "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/$file"
  fi
  if [ "$(sha256 "$runtime/$file")" != "$expected" ]; then
    echo "$file: the SHA-256 is not the one of onnxruntime-web 1.20.1" >&2
    exit 1
  fi
done <<'FILES'
ort.wasm.min.js e66568724f8848e57cc2a56e4bea3a5b86ce3ff81b2da11eac8ed7ab02b27bd4
ort-wasm-simd-threaded.mjs 745eb7c0ce6f18a6aa521971b2877babc7ffb27eecb58ab3bc6e5ef4692672e8
ort-wasm-simd-threaded.wasm 207d02be4591c156b0a98f024f3d58005b5b04c92274d759fb390338c63559ea
FILES

# The model: always fetched anew.
for file in config.json model.onnx stress.bin.gz; do
  case "$source" in
    http://*|https://*) curl --fail --location --silent --show-error --output "$model/$file" "$source/$file" ;;
    *) cp "$source/$file" "$model/$file" ;;
  esac
done

ls -l "$runtime" "$model"
