#!/usr/bin/env bash
# Reproduce the jotnar-fit smoke test: listing forward + interpreter VJP + host Adam.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
fit=${JOTNAR_FIT:-$root/target/release/jotnar-fit}
if [ ! -x "$fit" ]; then
  (cd "$root" && cargo build --release --bin jotnar-fit)
fi
tmp=$(mktemp -d)
python3 "$here/make_payloads.py" "$tmp"
echo "--- linreg ---"
"$fit" --listing "$here/linreg.asm" --train "$tmp/linreg/train.json" \
  --val "$tmp/linreg/val.json" --params W --steps 300 --lr 0.05 \
  --out "$tmp/linreg/out" | tail -3
echo "--- cls ---"
"$fit" --listing "$here/cls.asm" --train "$tmp/cls/train.json" \
  --val "$tmp/cls/val.json" --params W --steps 200 --lr 0.1 \
  --out "$tmp/cls/out" | tail -3
echo "--- block (RMSNORM + ROTARY + attention) ---"
python3 "$here/make_block_payload.py" "$tmp/block" >/dev/null
"$fit" --listing "$here/block.asm" --train "$tmp/block/train.json" \
  --val "$tmp/block/val.json" --params LN,WQ,WK,WV,WO --steps 200 --lr 0.02 \
  --out "$tmp/block/out" | tail -2
python3 "$here/check.py" "$tmp"
