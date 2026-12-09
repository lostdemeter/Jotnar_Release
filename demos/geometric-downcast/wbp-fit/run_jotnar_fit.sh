#!/usr/bin/env bash
# Train the interaction readout P = a*F + b*S + c*F*S with Jotnar's own reverse-mode + Adam.
# make_payload.py emits an exact-shape listing (interact3_n.asm) -> no zero-padding dilution.
#
#   ./demos/geometric-downcast/wbp-fit/run_jotnar_fit.sh features.json
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
fit=${JOTNAR_FIT:-$root/target/release/jotnar-fit}
if [ ! -x "$fit" ]; then
  (cd "$root" && cargo build --release --bin jotnar-fit)
fi
tmp=$(mktemp -d)
python3 "$here/make_payload.py" "$1" "$tmp"
"$fit" --listing "$tmp/interact3_n.asm" --train "$tmp/train.json" --val "$tmp/val.json" \
  --params A,B,C --steps 400 --lr 0.05 --out "$tmp/out"
echo "params in $tmp/out"
