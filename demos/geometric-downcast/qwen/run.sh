#!/bin/sh
# Qwen2.5-1.5B derived case: rank from a measured margin, then fold, gate, and
# run the emitted C artifact.
set -e 2>/dev/null || set -e
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/../../.." && pwd)
PY=${PYTHON:-python3}
J=${JOTNAR:-}
if [ -z "$J" ]; then
  for c in "$repo/target/release/jotnar" "$repo/target/debug/jotnar"; do
    [ -x "$c" ] && { J=$c; break; }
  done
fi
if [ -z "$J" ] || [ ! -x "$J" ]; then
  echo "jotnar CLI not found. Build it:  cargo build --release -p jotnar" >&2
  exit 2
fi
TMP=$repo/target/qwen-case
mkdir -p "$TMP"

"$PY" "$here/make_case.py" --from-cache
BOUND=$("$PY" - "$here/case.reference.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["fold_bound"])
PY
)

echo "== fold =="
"$J" opt "$here/case.asm" --payload "$TMP/case.payload.json" --outputs Y --opt 2 \
  --precompose-bound "$BOUND" --out "$TMP/case.opt.asm" \
  --payload-out "$TMP/case.opt.payload.json" --opt-report
cat "$TMP/case.opt.asm"

echo "== interpreter: folded vs unfolded =="
"$J" run "$here/case.asm" --payload "$TMP/case.payload.json" --outputs Y \
  --out "$TMP/before.json" >/dev/null
"$J" run "$TMP/case.opt.asm" --payload "$TMP/case.opt.payload.json" --outputs Y \
  --out "$TMP/after.json" >/dev/null
"$PY" - "$here/case.reference.json" "$TMP/before.json" "$TMP/after.json" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1]))
before = json.load(open(sys.argv[2]))["streams"]["Y"]["data"]
after = json.load(open(sys.argv[3]))["streams"]["Y"]["data"]
worst = max(abs(a - b) for a, b in zip(before, after))
print(f"rank r={ref['chosen_rank']} (criterion: {ref['criterion']})")
print(f"median NN margin={ref['median_nn_margin']:.3f}")
for row in ref["ranks"]:
    print(f"  r={row['r']:4d} mean={row['mean_distortion']:.3f} "
          f"p99={row['p99_distortion']:.3f} nn={row['nn_preserved']:.2f} "
          f"weight_rel={row['weight_rel_err']:.2f}")
print(f"fold: max|d| = {worst:.3e} (bound {ref['fold_bound']:.3e})")
if worst > ref["fold_bound"]:
    raise SystemExit("fold exceeded the declared bound")
# The design-level error vs the true (unprojected) weight is separate.
import math
yt = ref["y_true"]; yu = ref["y_unfolded"]
rel = math.sqrt(sum((a-b)**2 for a,b in zip(yu,yt)) / max(sum(a*a for a in yt), 1e-30))
print(f"rank approximation vs true X*W_full: rel={rel:.3f} (a design choice, not the fold)")
PY

echo "== emitted C artifact =="
rm -rf "$TMP/build"
"$J" build "$here/case.asm" --payload "$TMP/case.payload.json" --outputs Y --opt 2 \
  --precompose-bound "$BOUND" --workdir "$TMP/build" --name qwen --target c --opt-report
"$PY" "$here/check_artifact.py" "$TMP/build/qwen.manifest.json" \
  "$TMP/case.opt.payload.json" "$TMP/build" "$TMP/after.json"
echo "ok: rank -> fold -> gate -> artifact"
