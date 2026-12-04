#!/usr/bin/env bash
# Deploy jotnar-agent to a remote host over SSH.
#
#   ./deploy_ssh.sh --host mintsession2 --tts --stt
#   ./deploy_ssh.sh --host mintsession2 --backend rocm --no-model
#   ./deploy_ssh.sh --host mintsession2 --dry-run
#   ./deploy_ssh.sh --host mintsession2 --rust --rust-build
#   ./deploy_ssh.sh --host balrog --rust --rust-binary target/release/jotnar-agent-rs
#
# Balrog (or the local machine) is the source of truth. The remote host is
# treated as disposable: the installer recreates the venv/assets as needed.
set -euo pipefail

HOST=""
BACKEND=auto
TTS=0
STT=0
MCP=0
MODEL_PATH=""
DOWNLOAD_MODEL=0
NO_MODEL=0
FORCE=0
DRY=0
RUST=0
RUST_BUILD=0
RUST_BINARY=""
RUST_SRC=""
GGUF_PATH=""
GGUF_DOWNLOAD=0
BUNDLE_PATH=""
JOTNAR_BIN_PATH=""

usage() {
  cat <<'EOF'
Options:
  --host HOST                required
  --backend auto|cuda|rocm|cpu|mps
  --model-path DIR           local model to copy (default: local HF cache)
  --download-model           let the remote install download the model
  --no-model                 skip model setup
  --tts --stt --mcp          optional extras
  --force                    rebuild the remote venv/package
  --dry-run                  probe + print the plan, no remote install

Rust agent (jotnar-agent-rs):
  --rust                     deploy the Rust agent instead of Python
  --rust-build               build from source on the remote host
  --rust-binary PATH         local prebuilt binary (default: target/release)
  --rust-src DIR             crate source (default: crates/jotnar-agent-rs)
  --gguf PATH                local GGUF to copy (default: ~/models Q5_K_M)
  --gguf-download            let the remote install download the GGUF
  --bundle PATH              deploy a self-contained offline bundle instead
  --jotnar-binary PATH       jotnar listing runner for workspace_run
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST=$2; shift 2 ;;
    --backend) BACKEND=$2; shift 2 ;;
    --model-path) MODEL_PATH=$2; shift 2 ;;
    --download-model) DOWNLOAD_MODEL=1; shift ;;
    --no-model) NO_MODEL=1; shift ;;
    --tts) TTS=1; shift ;;
    --stt) STT=1; shift ;;
    --mcp) MCP=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --rust) RUST=1; shift ;;
    --rust-build) RUST=1; RUST_BUILD=1; shift ;;
    --rust-binary) RUST_BINARY=$2; shift 2 ;;
    --rust-src) RUST_SRC=$2; shift 2 ;;
    --gguf) GGUF_PATH=$2; shift 2 ;;
    --gguf-download) GGUF_DOWNLOAD=1; shift ;;
    --bundle) RUST=1; BUNDLE_PATH=$2; shift 2 ;;
    --jotnar-binary) JOTNAR_BIN_PATH=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

[ -n "$HOST" ] || { echo "--host is required" >&2; usage; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
SSH=(ssh -o BatchMode=yes "$HOST")
STAGE=".local/share/jotnar-agent/src"

echo "== probe $HOST =="
REMOTE_HOME=$("${SSH[@]}" 'printf %s "$HOME"')
"${SSH[@]}" 'uname -s; uname -m; python3 -c "import sys; print(sys.version.split()[0])"; command -v nvidia-smi || true; nvidia-smi -L 2>/dev/null | head -1 || true; command -v rocminfo || true; test -e /dev/kfd && echo /dev/kfd || true; sudo -n true 2>/dev/null && echo sudo-ok || echo sudo-no'

if [ "$BACKEND" = auto ]; then
  if "${SSH[@]}" 'command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -qi gpu'; then
    BACKEND=cuda
  elif "${SSH[@]}" '[ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1'; then
    BACKEND=rocm
  elif "${SSH[@]}" 'command -v lspci >/dev/null 2>&1 && lspci 2>/dev/null | grep -qiE "amd/ati.*(vga|3d|display)"'; then
    BACKEND=rocm
  else
    BACKEND=cpu
  fi
fi
echo "== remote backend: $BACKEND =="

if [ "$RUST" = 1 ]; then
  RUST_HOME="$REMOTE_HOME/.local/share/jotnar-agent"
  RUST_STAGE="$RUST_HOME/rust-src"
  RARGS="--backend $BACKEND"
  REMOTE_GGUF="$RUST_HOME/models/qwen2-7b-instruct-q5_k_m.gguf"

  if [ -n "$BUNDLE_PATH" ]; then
    [ -f "$BUNDLE_PATH" ] || {
      echo "bundle not found: $BUNDLE_PATH" >&2; exit 1; }
    BNAME=$(basename "$BUNDLE_PATH")
    RDIR="$RUST_HOME/bundles"
    echo "== bundle: $BNAME (offline) =="
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync $BUNDLE_PATH -> $HOST:$RDIR/$BNAME"
      echo "   [dry] ssh $HOST 'extract + $RDIR/unpacked/install.sh'"
      exit 0
    fi
    "${SSH[@]}" "mkdir -p '$RDIR'"
    rsync -a --info=progress2 "$BUNDLE_PATH" "$HOST:$RDIR/$BNAME"
    "${SSH[@]}" "bash -s" <<REMOTE
set -euo pipefail
RDIR="$RDIR"
BNAME="$BNAME"
rm -rf "\$RDIR/unpacked"
mkdir -p "\$RDIR/unpacked"
case "\$BNAME" in
  *.tar.zst) tar --zstd -xf "\$RDIR/\$BNAME" -C "\$RDIR/unpacked" --strip-components=1 ;;
  *.tar.gz|*.tgz) tar -xzf "\$RDIR/\$BNAME" -C "\$RDIR/unpacked" --strip-components=1 ;;
  *) echo "unsupported bundle archive: \$BNAME" >&2; exit 1 ;;
esac
"\$RDIR/unpacked/install.sh"
REMOTE
    echo "== remote doctor =="
    "${SSH[@]}" '"$HOME/.local/bin/jotnar-agent-rs" doctor' || true
    exit 0
  fi

  JOTNAR_SRC=${JOTNAR_BIN_PATH:-$HERE/../target/release/jotnar}
  if [ -x "$JOTNAR_SRC" ]; then
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync $JOTNAR_SRC -> $HOST:$RUST_STAGE/bin/jotnar"
    else
      "${SSH[@]}" "mkdir -p '$RUST_STAGE/bin'"
      rsync -a "$JOTNAR_SRC" "$HOST:$RUST_STAGE/bin/jotnar"
    fi
    RARGS="$RARGS --jotnar-binary $(printf %q "$RUST_STAGE/bin/jotnar")"
  else
    echo "== note: jotnar runner not found; workspace_run will be unavailable =="
  fi

  copy_gguf() {
    local src=$1
    echo "== gguf: copy $src =="
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync $src -> $HOST:$REMOTE_GGUF"
    else
      "${SSH[@]}" "mkdir -p '$RUST_HOME/models'"
      rsync -a --info=progress2 "$src" "$HOST:$REMOTE_GGUF"
    fi
    RARGS="$RARGS --gguf $(printf %q "$REMOTE_GGUF")"
  }

  if [ "$NO_MODEL" = 1 ]; then
    RARGS="$RARGS --no-gguf"
  elif [ -n "$GGUF_PATH" ]; then
    [ -f "$GGUF_PATH" ] || { echo "gguf not found: $GGUF_PATH" >&2; exit 1; }
    copy_gguf "$GGUF_PATH"
  elif "${SSH[@]}" "test -s '$REMOTE_GGUF'"; then
    echo "== gguf: reusing remote $REMOTE_GGUF =="
    RARGS="$RARGS --gguf $(printf %q "$REMOTE_GGUF")"
  elif [ "$GGUF_DOWNLOAD" = 1 ]; then
    echo "== gguf: remote download =="
  else
    LOCAL_GGUF="$HOME/models/qwen2-7b-instruct-q5_k_m.gguf"
    if [ -s "$LOCAL_GGUF" ]; then
      copy_gguf "$LOCAL_GGUF"
    else
      echo "== gguf: remote download =="
    fi
  fi

  if [ "$RUST_BUILD" = 1 ]; then
    [ -n "$RUST_SRC" ] || RUST_SRC="$HERE/../crates/jotnar-agent-rs"
    echo "== rust: build from source on $HOST =="
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync $HERE/install_rust.sh -> $HOST:$RUST_STAGE/"
      echo "   [dry] rsync $RUST_SRC/ -> $HOST:$RUST_STAGE/crates/jotnar-agent-rs/"
      echo "   [dry] ssh $HOST 'cd $RUST_STAGE && ./install_rust.sh $RARGS --build'"
      exit 0
    fi
    "${SSH[@]}" "mkdir -p '$RUST_STAGE/bin' '$RUST_STAGE/crates/jotnar-agent-rs'"
    rsync -a "$HERE/install_rust.sh" "$HOST:$RUST_STAGE/"
    rsync -a --exclude target --exclude __pycache__ \
      "$RUST_SRC/" "$HOST:$RUST_STAGE/crates/jotnar-agent-rs/"
    "${SSH[@]}" "bash -s" <<REMOTE
set -euo pipefail
cd "$RUST_STAGE"
./install_rust.sh $RARGS --build
REMOTE
  else
    [ -n "$RUST_BINARY" ] || RUST_BINARY="$HERE/../target/release/jotnar-agent-rs"
    [ -x "$RUST_BINARY" ] || {
      echo "rust binary not found: $RUST_BINARY (build it or pass --rust-binary)" >&2
      exit 1; }
    echo "== rust: prebuilt $RUST_BINARY =="
    LIB_DIR=""
    if [ "$BACKEND" = cuda ]; then
      LIB_DIR=$(find "$HERE/../target/release/build" \
        -path '*llama-cpp-sys-2*/out/lib' -type d 2>/dev/null | head -1)
      [ -n "$LIB_DIR" ] || {
        echo "llama shared libs not found; use --rust-build or a CUDA build" >&2
        exit 1; }
    fi
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync $RUST_BINARY -> $HOST:$RUST_STAGE/bin/jotnar-agent-rs"
      [ -n "$LIB_DIR" ] && echo "   [dry] rsync $LIB_DIR/ -> $HOST:$RUST_STAGE/llama-lib/"
      echo "   [dry] ssh $HOST 'cd $RUST_STAGE && ./install_rust.sh $RARGS --binary ...'"
      exit 0
    fi
    "${SSH[@]}" "mkdir -p '$RUST_STAGE/bin'"
    rsync -a "$RUST_BINARY" "$HOST:$RUST_STAGE/bin/jotnar-agent-rs"
    rsync -a "$HERE/install_rust.sh" "$HOST:$RUST_STAGE/"
    if [ -n "$LIB_DIR" ]; then
      "${SSH[@]}" "mkdir -p '$RUST_STAGE/llama-lib'"
      rsync -aL "$LIB_DIR/" "$HOST:$RUST_STAGE/llama-lib/"
      # absolute remote path: the installer cds into the stage before use
      RARGS="$RARGS --lib-dir $(printf %q "$RUST_HOME/rust-src/llama-lib")"
    fi
    "${SSH[@]}" "bash -s" <<REMOTE
set -euo pipefail
cd "$RUST_STAGE"
./install_rust.sh $RARGS --binary "$RUST_STAGE/bin/jotnar-agent-rs"
REMOTE
  fi

  echo "== remote doctor =="
  "${SSH[@]}" '"$HOME/.local/bin/jotnar-agent-rs" doctor' || true
  exit 0
fi

ARGS="--backend $BACKEND"
[ "$TTS" = 1 ] && ARGS="$ARGS --tts"
[ "$STT" = 1 ] && ARGS="$ARGS --stt"
[ "$MCP" = 1 ] && ARGS="$ARGS --mcp"
[ "$FORCE" = 1 ] && ARGS="$ARGS --force"

if [ "$NO_MODEL" = 1 ]; then
  ARGS="$ARGS --no-model"
else
  REMOTE_MODEL="$REMOTE_HOME/.local/share/jotnar-agent/model"
  SRC_MODEL=""
  if [ -n "$MODEL_PATH" ]; then
    SRC_MODEL=$MODEL_PATH
  else
    CACHE="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots"
    SRC_MODEL=$(ls -1d "$CACHE"/*/ 2>/dev/null | head -1 | sed 's:/*$::')
  fi
  if [ -z "$MODEL_PATH" ] && [ "$DOWNLOAD_MODEL" = 0 ] \
     && "${SSH[@]}" "test -s '$REMOTE_MODEL/model-00004-of-00004.safetensors'"; then
    echo "== model: reusing remote $REMOTE_MODEL =="
    ARGS="$ARGS --model-path $(printf %q "$REMOTE_MODEL")"
  elif [ "$DOWNLOAD_MODEL" = 1 ] || [ -z "$SRC_MODEL" ]; then
    echo "== model: remote download =="
    ARGS="$ARGS --download-model"
  else
    [ -d "$SRC_MODEL" ] || { echo "model path not found: $SRC_MODEL" >&2; exit 1; }
    echo "== model: copy from $SRC_MODEL =="
    if [ "$DRY" = 1 ]; then
      echo "   [dry] rsync -aL $SRC_MODEL/ $HOST:.local/share/jotnar-agent/model/"
    else
      "${SSH[@]}" "mkdir -p '.local/share/jotnar-agent/model'"
      rsync -aL --info=progress2 "$SRC_MODEL/" \
        "$HOST:.local/share/jotnar-agent/model/"
    fi
    REMOTE_MODEL="$REMOTE_HOME/.local/share/jotnar-agent/model"
    ARGS="$ARGS --model-path $(printf %q "$REMOTE_MODEL")"
  fi
fi

if [ "$DRY" = 1 ]; then
  echo "== plan =="
  echo "   rsync $HERE/ -> $HOST:$STAGE/"
  echo "   ssh $HOST 'cd $REMOTE_HOME/$STAGE && ./install.sh $ARGS'"
  exit 0
fi

echo "== sync package =="
"${SSH[@]}" "mkdir -p '$STAGE'"
rsync -a --exclude '__pycache__' "$HERE/" "$HOST:$STAGE/"

echo "== remote install =="
"${SSH[@]}" "bash -s" <<REMOTE
set -euo pipefail
cd "\$HOME/$STAGE"
./install.sh $ARGS
REMOTE

echo "== remote doctor =="
"${SSH[@]}" 'if [ -x "$HOME/.local/bin/jotnar-agent" ]; then "$HOME/.local/bin/jotnar-agent" doctor; else "$HOME/.local/share/jotnar-agent/venv/bin/jotnar-agent" doctor; fi'
