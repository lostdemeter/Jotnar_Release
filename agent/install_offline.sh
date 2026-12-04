#!/usr/bin/env bash
# Offline installer shipped inside a jotnar-agent bundle.
#
# This script must not use the network: no curl, wget, pip, cargo, or apt.
# The bundle is expected to contain `bundle.env`, `SHA256SUMS`, `bin/`,
# `lib/` (optional), and `models/` (optional) next to this file.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"

log() { printf '== %s\n' "$*"; }
fail() { echo "install failed: $*" >&2; exit 1; }

[ -f bundle.env ] || fail "bundle.env is missing"
# shellcheck disable=SC1091
. ./bundle.env

: "${BACKEND:?bundle.env: BACKEND missing}"
: "${VERSION:?bundle.env: VERSION missing}"
MODEL=${MODEL:-}

HOME_DIR=${JOTNAR_HOME:-$HOME/.local/share/jotnar-agent}
BIN_DIR=${JOTNAR_BIN:-$HOME/.local/bin}

log "jotnar-agent-rs $VERSION (offline bundle, backend=$BACKEND)"
log "home: $HOME_DIR"

[ -x bin/jotnar-agent-rs ] || fail "bin/jotnar-agent-rs is missing"
[ -f SHA256SUMS ] || fail "SHA256SUMS is missing"

log "verifying checksums"
sha256sum -c SHA256SUMS --quiet || fail "checksum verification failed"

mkdir -p "$HOME_DIR/bin" "$HOME_DIR/lib/rust-llama" \
         "$HOME_DIR/models" "$BIN_DIR"
cp -f bin/jotnar-agent-rs "$HOME_DIR/bin/jotnar-agent-rs"
chmod +x "$HOME_DIR/bin/jotnar-agent-rs"

if [ -d lib ]; then
  # preserve symlinks so the large CUDA libs are stored once
  cp -af lib/*.so* "$HOME_DIR/lib/rust-llama/" 2>/dev/null || true
fi

GGUF_OUT=""
if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
  GGUF_OUT="$HOME_DIR/models/$(basename "$MODEL")"
  if [ "$(readlink -f "$MODEL")" != "$(readlink -f "$GGUF_OUT" 2>/dev/null || echo)" ]; then
    log "model: $(basename "$MODEL")"
    cp -f "$MODEL" "$GGUF_OUT"
  fi
fi

LD_DIRS="$HOME_DIR/lib/rust-llama"
case "$BACKEND" in
  rocm)
    for d in "${ROCM_LIB:-}" /opt/rocm-7.2.4/lib /opt/rocm/lib; do
      if [ -n "$d" ] && [ -d "$d" ]; then
        LD_DIRS="$LD_DIRS:$d"; break
      fi
    done
    ;;
esac

cat > "$HOME_DIR/rust.env" <<EOF
export JOTNAR_HOME='$HOME_DIR'
export JOTNAR_RUST_BACKEND='$BACKEND'
export JOTNAR_LD_DIRS='$LD_DIRS'
export JOTNAR_GGUF='$GGUF_OUT'
EOF

LAUNCHER="$BIN_DIR/jotnar-agent-rs"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT="\${JOTNAR_HOME:-$HOME_DIR}"
for f in "\$ROOT/config.env" "\$ROOT/rust.env"; do
  if [ -f "\$f" ]; then set -a; . "\$f"; set +a; fi
done
export LD_LIBRARY_PATH="\${JOTNAR_LD_DIRS:-}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "\$ROOT/bin/jotnar-agent-rs" "\$@"
EOF
chmod +x "$LAUNCHER"
log "launcher: $LAUNCHER"

log "doctor"
"$LAUNCHER" doctor

if [ -n "$GGUF_OUT" ]; then
  log "llama selftest"
  OUT=$("$LAUNCHER" run --backend llama --gguf "$GGUF_OUT" \
    --goal "Use calc to compute 2+2." --tools calc --rounds 2 --cycles 1 2>&1)
  echo "$OUT" | tail -6
  echo "$OUT" | grep -q '"result":4' || fail "llama selftest failed"
  log "selftest passed"

  log "throughput"
  BENCH_ARGS=(--gguf "$GGUF_OUT" --tokens 64)
  case "$BACKEND" in
    cuda|rocm) BENCH_ARGS+=(--min-tok-s 40) ;;
  esac
  "$LAUNCHER" bench "${BENCH_ARGS[@]}" || fail "throughput gate failed"
else
  log "no model in bundle; llama selftest skipped"
fi

log "offline install complete"
