#!/bin/sh
# Exact projection-weight precomposition: IMATMUL(IMATMUL(X,R),W) -> IMATMUL(X,R*W)
set -e 2>/dev/null || set -e
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
J=${JOTNAR:-}
if [ -z "$J" ]; then
  for c in "$here/../../../../target/release/jotnar" "$here/../../../../target/debug/jotnar"; do
    [ -x "$c" ] && { J=$c; break; }
  done
fi
if [ -z "$J" ] || [ ! -x "$J" ]; then
  echo "jotnar CLI not found. Build it:  cargo build --release -p jotnar" >&2
  exit 2
fi
TMP=${TMPDIR:-/tmp}/jotnar-precompose
mkdir -p "$TMP"

echo "== before: IMATMUL(IMATMUL(X,R),W) =="
"$J" opt "$here/chain.asm" --payload "$here/chain.payload.json" --outputs Y --opt 2 \
  --out "$TMP/chain.opt.asm" --payload-out "$TMP/chain.opt.payload.json" --opt-report
"$J" run "$here/chain.asm" --payload "$here/chain.payload.json" --outputs Y \
  --out "$TMP/before.json" >/dev/null

echo "== after: IMATMUL(X,R*W) =="
cat "$TMP/chain.opt.asm"
"$J" run "$TMP/chain.opt.asm" --payload "$TMP/chain.opt.payload.json" --outputs Y \
  --out "$TMP/after.json" >/dev/null

python3 - "$TMP/before.json" "$TMP/after.json" "$TMP/chain.opt.payload.json" <<'PY'
import json, sys
before = json.load(open(sys.argv[1]))["streams"]["Y"]["data"]
after = json.load(open(sys.argv[2]))["streams"]["Y"]["data"]
payload = json.load(open(sys.argv[3]))["streams"]
print("Y before =", before)
print("Y after  =", after)
print("folded payload streams =", sorted(payload))
if before != after:
    raise SystemExit("MISMATCH: the fold changed the output")
print("identical (exact lane)")
PY
