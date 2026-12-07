#!/usr/bin/env bash
# Materialize every layer and the head from a T2Z1 container.
#
# Usage:
#   scripts/t2z_extract_layers.sh <container> <out-dir> [jobs] [static-dir]
#
# `static-dir` is the existing runtime `static/` directory (MASK/POS planes).
# Those are runtime constants, not model weights. It is copied once if given.
set -euo pipefail

container=${1:?container}
out=${2:?out-dir}
jobs=${3:-8}
static=${4:-}
bin=${JOTNAR_T2Z_BIN:-target/debug/jotnar-t2z}

mkdir -p "$out"
if [[ -n "$static" && ! -d "$out/static" ]]; then
  cp -a "$static" "$out/static"
fi

export container bin out
seq 0 27 | xargs -P "$jobs" -I{} bash -c '
  i={}
  d="$out/layer$i"
  if [[ -f "$d/.done" ]]; then echo "skip layer$i"; exit 0; fi
  rm -rf "$d"
  echo "start layer$i"
  nice -n 10 "$bin" extract "$container" --layer "$i" --out "$d" --verify
  touch "$d/.done"
  echo "done layer$i"
'

if [[ ! -f "$out/head/.done" ]]; then
  rm -rf "$out/head"
  echo "start head"
  nice -n 10 "$bin" extract "$container" --dir head --out "$out/head" --verify
  touch "$out/head/.done"
  echo "done head"
fi

echo "all layers extracted to $out"
