#!/bin/sh
# Run the geometric-downcast examples with the release CLI.
#   ./demos/geometric-downcast/run.sh            (from repo root)
#   JOTNAR=/path/to/jotnar ./demos/geometric-downcast/run.sh
set -e
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
J=${JOTNAR:-}
if [ -z "$J" ]; then
  for c in ./target/release/jotnar ./target/debug/jotnar; do
    [ -x "$c" ] && { J=$c; break; }
  done
fi
if [ -z "$J" ] || [ ! -x "$J" ]; then
  echo "jotnar CLI not found. Build it:  cargo build --release -p jotnar" >&2
  echo "or point JOTNAR at it. The MCP check/run tools give the same results." >&2
  exit 2
fi
TMP=${TMPDIR:-/tmp}/jotnar-geometric-downcast
mkdir -p "$TMP"

echo "== check =="
for f in phi_block_roundtrip phi_scale_moment seedless_projection_linear; do
  "$J" check "$here/$f.asm"
  echo "  ok $f.asm"
done

echo "== phi-block round-trip (ok payload: R must be zero) =="
"$J" run "$here/phi_block_roundtrip.asm" --payload "$here/payloads/phi_block_ok.json" --outputs R --out "$TMP/phi_block_ok.json"
echo "  -> $TMP/phi_block_ok.json"

echo "== phi-block off-subspace (R must be nonzero) =="
"$J" run "$here/phi_block_roundtrip.asm" --payload "$here/payloads/phi_block_off.json" --outputs R --out "$TMP/phi_block_off.json"
echo "  -> $TMP/phi_block_off.json"

echo "== phi-scale moment (R must be zero) =="
"$J" run "$here/phi_scale_moment.asm" --payload "$here/payloads/phi_scale_moment.json" --outputs R --out "$TMP/phi_scale_moment.json"
echo "  -> $TMP/phi_scale_moment.json"

echo "== seedless projection linearity (D must be zero) =="
"$J" run "$here/seedless_projection_linear.asm" --payload "$here/payloads/seedless_projection.json" --outputs D --out "$TMP/seedless_projection.json"
echo "  -> $TMP/seedless_projection.json"

echo "== compiler slice: downcast + payload gate =="
"$J" downcast "$here/pipeline/phi_chain.asm" --plan "$here/pipeline/phi_chain.plan.json" \
  --out "$TMP/phi_chain.reduced.asm" --provenance "$TMP/phi_chain.prov.json" \
  --payload "$here/pipeline/phi_chain.payload.json"
"$J" downcast "$here/pipeline/roundtrip.asm" --plan "$here/pipeline/roundtrip.plan.json" \
  --out "$TMP/roundtrip.reduced.asm" --provenance "$TMP/roundtrip.prov.json" \
  --payload "$here/pipeline/roundtrip.payload.json"
echo "  -> $TMP/phi_chain.reduced.asm, $TMP/roundtrip.reduced.asm"

echo "== compiler slice: precompose (--opt 2, exact) =="
"$J" opt "$here/pipeline/precompose/chain.asm" --payload "$here/pipeline/precompose/chain.payload.json" \
  --outputs Y --opt 2 --out "$TMP/chain.opt.asm" --payload-out "$TMP/chain.opt.payload.json" --opt-report
