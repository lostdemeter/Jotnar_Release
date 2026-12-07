#!/usr/bin/env bash
# Build a self-contained (offline) jotnar-agent bundle.
#
# Build time may use the network to fetch crates/models; the produced bundle
# installs with no network: binary + GGUF + native libs + offline installer.
#
#   ./make_bundle.sh --backend cuda --gguf ~/models/qwen2-7b-instruct-q5_k_m.gguf
#   ./make_bundle.sh --backend rocm --binary <rocm-binary> --gguf model.gguf
#   ./make_bundle.sh --backend cuda --no-gguf --compress none
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)

BACKEND=auto
BINARY=""
LIB_DIR=""
RUNTIME_LIB_DIR=""
GGUF=""
NO_GGUF=0
OUT="$ROOT/dist"
NAME=""
COMPRESS=auto
VERSION=""
NO_AUDIO=0
WHISPER_MODEL=""
TTS_VOICE=""
TTS_CONFIG=""
JOTNAR_BIN=${JOTNAR_JOTNAR_BIN:-}

usage() {
  cat <<'EOF'
Options:
  --backend auto|cuda|rocm|cpu   default: auto-detect this host
  --binary PATH                  prebuilt jotnar-agent-rs
  --lib-dir DIR                  shared llama libs (CUDA)
  --runtime-lib-dir DIR          CUDA runtime libs (cudart/cublas) to bundle
  --gguf PATH                    model to include (default ~/models Q5_K_M)
  --no-gguf                      build a bundle without the model
  --whisper-model PATH           GGML whisper model to include
  --tts-voice PATH               Piper .onnx voice to include
  --tts-config PATH              Piper .onnx.json config to include
  --jotnar-binary PATH           jotnar listing runner to include
  --no-audio                     build a bundle without audio assets
  --out DIR                      output dir (default: ./dist)
  --name NAME                    bundle dir name (default includes version/backend)
  --compress auto|zstd|gzip|none default: zstd if available
  --rocm-lib DIR                 ROCm lib dir recorded for the installer
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND=$2; shift 2 ;;
    --binary) BINARY=$2; shift 2 ;;
    --lib-dir) LIB_DIR=$2; shift 2 ;;
    --runtime-lib-dir) RUNTIME_LIB_DIR=$2; shift 2 ;;
    --gguf) GGUF=$2; shift 2 ;;
    --no-gguf) NO_GGUF=1; shift ;;
    --whisper-model) WHISPER_MODEL=$2; shift 2 ;;
    --tts-voice) TTS_VOICE=$2; shift 2 ;;
    --tts-config) TTS_CONFIG=$2; shift 2 ;;
    --jotnar-binary) JOTNAR_BIN=$2; shift 2 ;;
    --no-audio) NO_AUDIO=1; shift ;;
    --out) OUT=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --compress) COMPRESS=$2; shift 2 ;;
    --rocm-lib) ROCM_LIB=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

log() { printf '== %s\n' "$*"; }
fail() { echo "bundle failed: $*" >&2; exit 1; }

detect_backend() {
  if [ "$BACKEND" != auto ]; then return; fi
  if command -v nvidia-smi >/dev/null 2>&1 \
     && nvidia-smi -L 2>/dev/null | grep -qi gpu; then
    BACKEND=cuda
  elif [ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1; then
    BACKEND=rocm
  else
    BACKEND=cpu
  fi
}
detect_backend

[ -n "$BINARY" ] || BINARY="$ROOT/target/release/jotnar-agent-rs"
[ -x "$BINARY" ] || fail "binary not found: $BINARY (build it first)"

if [ "$BACKEND" = cuda ] && [ -z "$LIB_DIR" ]; then
  LIB_DIR=$(find "$ROOT/target/release/build" \
    -path '*llama-cpp-sys-2*/out/lib' -type d 2>/dev/null | head -1 || true)
  [ -n "$LIB_DIR" ] || fail "CUDA llama libs not found; pass --lib-dir"
fi

find_cuda_runtime() {
  local d
  d=$(find "$HOME/.local/lib" -maxdepth 5 -type d \
    -path '*nvidia/cu*/lib' 2>/dev/null | head -1)
  for d in ${RUNTIME_LIB_DIR:+"$RUNTIME_LIB_DIR"} \
           ${CUDA_LIB:+"$CUDA_LIB"} \
           ${CUDAToolkit_ROOT:+"$CUDAToolkit_ROOT/lib"} \
           ${d:+"$d"} \
           /usr/local/cuda/lib64 /usr/local/cuda/lib; do
    [ -n "$d" ] && [ -d "$d" ] || continue
    if ls "$d"/libcudart.so* >/dev/null 2>&1; then
      echo "$d"; return 0
    fi
  done
  return 1
}

if [ "$BACKEND" = cuda ]; then
  RUNTIME_LIB_DIR=$(find_cuda_runtime || true)
  [ -n "$RUNTIME_LIB_DIR" ] || fail \
    "CUDA runtime libs not found; pass --runtime-lib-dir"
fi

RUN_PATH="${LIB_DIR:-}"
[ -n "${RUNTIME_LIB_DIR:-}" ] && RUN_PATH="$RUN_PATH:$RUNTIME_LIB_DIR"
if [ -n "$RUN_PATH" ]; then
  VERSION=$(LD_LIBRARY_PATH="$RUN_PATH:${LD_LIBRARY_PATH:-}" \
    "$BINARY" version 2>/dev/null | awk '{print $NF}' || true)
fi
if [ -z "$VERSION" ]; then
  VERSION=$(awk -F'"' '/^version/{print $2; exit}' \
    "$ROOT/crates/jotnar-agent-rs/Cargo.toml" 2>/dev/null || true)
fi
[ -n "$VERSION" ] || VERSION=0.0.0

ARCH=$(uname -m)
[ -n "$NAME" ] || NAME="jotnar-agent-v${VERSION}-linux-${ARCH}-${BACKEND}"
STAGE="$OUT/$NAME"

log "backend:  $BACKEND"
log "version:  $VERSION"
log "binary:   $BINARY"
log "stage:    $STAGE"

rm -rf "$STAGE"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/models"

cp -f "$BINARY" "$STAGE/bin/jotnar-agent-rs"
chmod +x "$STAGE/bin/jotnar-agent-rs"

JOTNAR_REL=""
[ -n "$JOTNAR_BIN" ] || JOTNAR_BIN="$ROOT/target/release/jotnar"
if [ -x "$JOTNAR_BIN" ]; then
  cp -f "$JOTNAR_BIN" "$STAGE/bin/jotnar"
  chmod +x "$STAGE/bin/jotnar"
  JOTNAR_REL="bin/jotnar"
  log "jotnar:   $JOTNAR_BIN"
else
  log "jotnar runner not found; workspace_run will be unavailable"
fi

if [ -n "$LIB_DIR" ] && [ -d "$LIB_DIR" ]; then
  cp -Lf "$LIB_DIR"/lib*.so* "$STAGE/lib/" 2>/dev/null || true
fi
if [ -n "${RUNTIME_LIB_DIR:-}" ] && [ -d "$RUNTIME_LIB_DIR" ]; then
  for pat in 'libcudart.so*' 'libcublas.so*' 'libcublasLt.so*'; do
    cp -af "$RUNTIME_LIB_DIR"/$pat "$STAGE/lib/" 2>/dev/null || true
  done
  ls "$STAGE"/lib/libcudart.so* >/dev/null 2>&1 \
    || fail "CUDA runtime (libcudart) was not bundled"
fi
rmdir "$STAGE/lib" 2>/dev/null || true

MODEL_REL=""
if [ "$NO_GGUF" = 0 ]; then
  if [ -z "$GGUF" ]; then
    GGUF="$HOME/models/qwen2-7b-instruct-q5_k_m.gguf"
  fi
  [ -s "$GGUF" ] || fail "model not found: $GGUF (or pass --no-gguf)"
  log "model:    $GGUF"
  cp -f "$GGUF" "$STAGE/models/$(basename "$GGUF")"
  MODEL_REL="models/$(basename "$GGUF")"
fi

WHISPER_REL=""
TTS_VOICE_REL=""
TTS_CONFIG_REL=""
if [ "$NO_AUDIO" = 0 ]; then
  [ -n "$WHISPER_MODEL" ] || WHISPER_MODEL="$HOME/models/ggml-small.bin"
  [ -n "$TTS_VOICE" ] || TTS_VOICE="$HOME/.local/share/jotnar-tts/voices/en_US-lessac-medium.onnx"
  [ -n "$TTS_CONFIG" ] || TTS_CONFIG="$TTS_VOICE.json"
  [ -s "$WHISPER_MODEL" ] || fail "whisper model not found: $WHISPER_MODEL (or pass --no-audio)"
  [ -s "$TTS_VOICE" ] || fail "tts voice not found: $TTS_VOICE (or pass --no-audio)"
  [ -s "$TTS_CONFIG" ] || fail "tts config not found: $TTS_CONFIG"
  mkdir -p "$STAGE/voices"
  log "whisper:  $WHISPER_MODEL"
  log "voice:    $TTS_VOICE"
  cp -f "$WHISPER_MODEL" "$STAGE/models/ggml-small.bin"
  cp -f "$TTS_VOICE" "$STAGE/voices/en_US-lessac-medium.onnx"
  cp -f "$TTS_CONFIG" "$STAGE/voices/en_US-lessac-medium.onnx.json"
  WHISPER_REL="models/ggml-small.bin"
  TTS_VOICE_REL="voices/en_US-lessac-medium.onnx"
  TTS_CONFIG_REL="voices/en_US-lessac-medium.onnx.json"
fi

cp -f "$HERE/install_offline.sh" "$STAGE/install.sh"
chmod +x "$STAGE/install.sh"

ROCM_LIB=${ROCM_LIB:-/opt/rocm-7.2.4/lib}
cat > "$STAGE/bundle.env" <<EOF
BACKEND=$BACKEND
VERSION=$VERSION
MODEL=$MODEL_REL
WHISPER_MODEL=$WHISPER_REL
TTS_VOICE=$TTS_VOICE_REL
TTS_CONFIG=$TTS_CONFIG_REL
JOTNAR_RUNNER=$JOTNAR_REL
ROCM_LIB=$ROCM_LIB
EOF

log "checksums"
( cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 \
  | sort -z | xargs -0 sha256sum > SHA256SUMS )

case "$COMPRESS" in
  auto)
    if command -v zstd >/dev/null 2>&1; then COMPRESS=zstd; else COMPRESS=gzip; fi
    ;;
esac
case "$COMPRESS" in
  zstd)
    command -v zstd >/dev/null 2>&1 || fail "zstd not installed"
    ARCHIVE="$OUT/$NAME.tar.zst"
    log "archive:  $ARCHIVE"
    tar -C "$OUT" --zstd -cf "$ARCHIVE" "$NAME"
    ;;
  gzip)
    ARCHIVE="$OUT/$NAME.tar.gz"
    log "archive:  $ARCHIVE"
    tar -C "$OUT" -czf "$ARCHIVE" "$NAME"
    ;;
  none)
    ARCHIVE="$STAGE"
    log "archive:  none (directory)"
    ;;
  *) fail "bad --compress $COMPRESS" ;;
esac

echo
log "bundle ready"
du -sh "$STAGE" 2>/dev/null || true
[ -f "$ARCHIVE" ] && ls -lh "$ARCHIVE"
[ -f "$ARCHIVE" ] && echo "$ARCHIVE" || echo "$STAGE"
