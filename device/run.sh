#!/bin/sh
# aarch64 gate for the f32 NEON lane.
#
# Cross-compiles the emitted Rust for aarch64-musl with rust-lld (no cross gcc),
# copies it to the Frame, and checks two things on real hardware:
#   1. MATMUL with `CONFIG neon on` gives the exact 2x3 * 3x2 product.
#   2. A short input file exits 2 and writes no output.
#
# Environment:
#   JOTNAR_BIN    host `jotnar` binary (default: target/debug/jotnar)
#   FRAME_HOST    ssh host alias (default: frame)
#   FRAME_TARGET  rustc target (default: aarch64-unknown-linux-musl)
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
bin=${JOTNAR_BIN:-$root/target/debug/jotnar}
host=${FRAME_HOST:-frame}
target=${FRAME_TARGET:-aarch64-unknown-linux-musl}
work=$(mktemp -d)
rd=/tmp/jotnar-neon-$$
cleanup() { rm -rf "$work"; ssh "$host" "rm -rf $rd" 2>/dev/null || true; }
trap cleanup EXIT

cat > "$work/neon.asm" <<'EOF'
CONFIG accept f32
CONFIG neon on
IN A AS F:HW
IN B AS F:WK
O = MATMUL(A, B)
EOF
cat > "$work/payload.json" <<'EOF'
{"streams": {
  "A": {"kind": "F64", "shape": [2, 3], "data": [1, 2, 3, 4, 5, 6]},
  "B": {"kind": "F64", "shape": [3, 2], "data": [7, 8, 9, 10, 11, 12]}
}}
EOF

"$bin" emit-rust "$work/neon.asm" --payload "$work/payload.json" \
  --outputs O --out "$work/neon.rs" >/dev/null
grep -q 'matmul_f32_rows' "$work/neon.rs" || {
  echo "emitted source has no NEON matmul" >&2; exit 1; }
grep -q 'NEON_ENABLED: bool = true' "$work/neon.rs" || {
  echo "CONFIG neon on did not set NEON_ENABLED" >&2; exit 1; }

rustc --target "$target" -C linker=rust-lld -O "$work/neon.rs" -o "$work/neon"
file "$work/neon" | grep -q 'ARM aarch64' || {
  echo "cross build is not aarch64" >&2; exit 1; }

python3 - "$work" <<'PY'
import struct, sys
w = sys.argv[1]
open(f"{w}/A.f32", "wb").write(struct.pack("<6f", 1, 2, 3, 4, 5, 6))
open(f"{w}/B.f32", "wb").write(struct.pack("<6f", 7, 8, 9, 10, 11, 12))
open(f"{w}/short.f32", "wb").write(struct.pack("<f", 1.0))
PY

ssh "$host" "mkdir -p $rd"
scp -q "$work/neon" "$work/A.f32" "$work/B.f32" "$work/short.f32" "$host:$rd/"

ssh "$host" "$rd/neon $rd/A.f32 $rd/B.f32 $rd/O.f32"
scp -q "$host:$rd/O.f32" "$work/O.f32"

python3 - "$work" <<'PY'
import struct, sys
w = sys.argv[1]
got = struct.unpack("<4f", open(f"{w}/O.f32", "rb").read())
want = (58.0, 64.0, 139.0, 154.0)
for g, e in zip(got, want):
    if abs(g - e) > 1e-4:
        raise SystemExit(f"device product {got} != {want}")
print(f"device MATMUL ok: {got}")
PY

set +e
ssh "$host" "$rd/neon $rd/short.f32 $rd/B.f32 $rd/O2.f32" >/dev/null 2>"$work/short.err"
rc=$?
set -e
[ "$rc" -eq 2 ] || { echo "short input exit $rc, expected 2" >&2; cat "$work/short.err" >&2; exit 1; }
if ssh "$host" "test -f $rd/O2.f32"; then
  echo "short input wrote an output" >&2; exit 1
fi
echo "device short-input refusal ok (exit 2, no output)"
echo "aarch64 NEON gate: PASS"
