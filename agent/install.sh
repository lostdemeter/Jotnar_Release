#!/usr/bin/env bash
# jotnar-agent installer: backend auto-detect, venv, torch, assets, launcher.
#
#   ./install.sh --dry-run
#   ./install.sh --tts --stt
#   ./install.sh --backend rocm
#   ./install.sh --backend cpu --no-model
#
# The installer owns the torch wheel because the backend matters. A constraints
# file pins it so a later `pip install` cannot swap ROCm for CUDA.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
HOME_DIR=${JOTNAR_HOME:-$HOME/.local/share/jotnar-agent}
BIN_DIR=${JOTNAR_BIN:-$HOME/.local/bin}
BACKEND=auto
MODEL_PATH=""
DOWNLOAD_MODEL=0
NO_MODEL=0
TTS=0
STT=0
MCP=0
FORCE=0
DRY=0
VOICE_PATH=""
TORCH_INDEX=""
TORCH_VERSION=""
CUDA_INDEX=""

usage() {
  sed -n 's/^# \{0,1\}//p' "$0" | sed -n '1,12p'
  cat <<'EOF'
Options:
  --backend auto|cuda|rocm|cpu|mps   default: auto
  --home DIR                         install root (default: ~/.local/share/jotnar-agent)
  --bin-dir DIR                      launcher dir (default: ~/.local/bin)
  --model-path DIR                   use this local model
  --download-model                   download Qwen2-7B-Instruct from HF
  --no-model                         skip model setup
  --voice-path FILE                  use this Piper .onnx voice
  --tts                              install Piper + voice
  --stt                              install faster-whisper + warm small
  --mcp                              install the MCP SDK
  --torch-index URL                  override the torch wheel index
  --torch-version VER                override the torch version
  --force                            rebuild the venv/package
  --dry-run                          print the plan and exit
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND=$2; shift 2 ;;
    --home) HOME_DIR=$2; shift 2 ;;
    --bin-dir) BIN_DIR=$2; shift 2 ;;
    --model-path) MODEL_PATH=$2; shift 2 ;;
    --download-model) DOWNLOAD_MODEL=1; shift ;;
    --no-model) NO_MODEL=1; shift ;;
    --voice-path) VOICE_PATH=$2; shift 2 ;;
    --tts) TTS=1; shift ;;
    --stt) STT=1; shift ;;
    --mcp) MCP=1; shift ;;
    --torch-index) TORCH_INDEX=$2; shift 2 ;;
    --torch-version) TORCH_VERSION=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

log() { printf '== %s\n' "$*"; }
run() {
  if [ "$DRY" = 1 ]; then
    printf '   [dry] %s\n' "$*"
  else
    "$@"
  fi
}

detect_backend() {
  if [ "$BACKEND" != auto ]; then return; fi
  if [ "$(uname -s)" = Darwin ]; then
    BACKEND=mps
  elif command -v nvidia-smi >/dev/null 2>&1 \
       && nvidia-smi -L 2>/dev/null | grep -qi gpu; then
    BACKEND=cuda
  elif [ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1; then
    BACKEND=rocm
  elif command -v lspci >/dev/null 2>&1 \
       && lspci 2>/dev/null | grep -qiE 'amd/ati.*(vga|3d|display)'; then
    BACKEND=rocm
  else
    BACKEND=cpu
  fi
}

case "$BACKEND" in
  auto) ;;
  cuda|rocm|cpu|mps) ;;
  *) echo "bad --backend $BACKEND" >&2; exit 2 ;;
esac

PY=$(command -v python3 || true)
[ -n "$PY" ] || { echo "python3 not found" >&2; exit 1; }
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' \
  || { echo "Python >= 3.10 required" >&2; exit 1; }

detect_backend
VENV="$HOME_DIR/venv"
PIP="$VENV/bin/pip"
PYV="$VENV/bin/python"
CONSTRAINTS="$HOME_DIR/constraints.txt"

case "$BACKEND" in
  rocm)
    TORCH_VERSION=${TORCH_VERSION:-2.5.1+rocm6.2}
    TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/rocm6.2}
    ;;
  cuda)
    TORCH_INDEX=${TORCH_INDEX:-$CUDA_INDEX}
    ;;
  cpu)
    TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}
    ;;
  mps)
    TORCH_INDEX=${TORCH_INDEX:-}
    ;;
esac

log "backend: $BACKEND"
log "home:    $HOME_DIR"
log "venv:    $VENV"
log "torch:   ${TORCH_VERSION:-default}${TORCH_INDEX:+  ($TORCH_INDEX)}"
log "extras:  tts=$TTS stt=$STT mcp=$MCP"

if [ "$DRY" = 1 ]; then
  if [ "$NO_MODEL" = 0 ]; then
    log "model:   ${MODEL_PATH:-download-or-existing}"
  else
    log "model:   skipped"
  fi
  [ "$TTS" = 1 ] && log "voice:   ${VOICE_PATH:-download}"
  log "launcher: $BIN_DIR/jotnar-agent"
  exit 0
fi

mkdir -p "$HOME_DIR" "$BIN_DIR"

# --- venv ---------------------------------------------------------------
if [ "$FORCE" = 1 ] && [ -d "$VENV" ]; then
  log "removing existing venv"
  rm -rf "$VENV"
fi
if [ ! -x "$PYV" ]; then
  if ! "$PY" -m venv "$VENV" 2>/dev/null; then
    log "python3-venv missing; trying sudo"
    if command -v apt-get >/dev/null 2>&1; then
      sudo -n apt-get install -y python3-venv >/dev/null 2>&1 \
        || sudo -n apt-get install -y python3.12-venv >/dev/null 2>&1 \
        || true
    elif command -v dnf >/dev/null 2>&1; then
      sudo -n dnf install -y python3 >/dev/null 2>&1 || true
    fi
    "$PY" -m venv "$VENV" || {
      echo "could not create venv; install python3-venv" >&2
      exit 1
    }
  fi
fi

# --- constraints --------------------------------------------------------
{
  echo "# generated by jotnar-agent install.sh"
  echo "numpy==1.26.4"
  echo "accelerate==1.10.1"
  echo "transformers==5.18.0"
  [ -n "$TORCH_VERSION" ] && echo "torch==$TORCH_VERSION"
} > "$CONSTRAINTS"

# --- torch --------------------------------------------------------------
if [ "$FORCE" = 1 ] || ! "$PYV" -c 'import torch' >/dev/null 2>&1; then
  log "installing torch"
  if [ -n "$TORCH_VERSION" ]; then
    TORCH_PKG="torch==$TORCH_VERSION"
  else
    TORCH_PKG="torch"
  fi
  if [ -n "$TORCH_INDEX" ]; then
    run "$PIP" install --quiet "$TORCH_PKG" --index-url "$TORCH_INDEX"
  else
    run "$PIP" install --quiet "$TORCH_PKG"
  fi
fi

"$PYV" - <<'PY'
import torch
print("torch", torch.__version__, "hip", torch.version.hip,
      "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

# --- runtime deps -------------------------------------------------------
log "installing runtime dependencies"
run "$PIP" install --quiet -c "$CONSTRAINTS" \
  "transformers==5.18.0" "accelerate==1.10.1" numpy safetensors Pillow matplotlib \
  huggingface_hub

if [ "$TTS" = 1 ]; then
  log "installing Piper"
  run "$PIP" install --quiet -c "$CONSTRAINTS" "piper-tts>=1.9"
fi
if [ "$STT" = 1 ]; then
  log "installing faster-whisper"
  run "$PIP" install --quiet -c "$CONSTRAINTS" "faster-whisper>=1.2"
fi
if [ "$MCP" = 1 ]; then
  log "installing MCP SDK"
  run "$PIP" install --quiet -c "$CONSTRAINTS" mcp
fi

# --- the package (deps already installed) -------------------------------
log "installing jotnar-agent"
run "$PIP" install --quiet --no-deps "$HERE"

# --- assets -------------------------------------------------------------
CONFIG="$HOME_DIR/config.env"
: > "$CONFIG"
echo "export JOTNAR_HOME='$HOME_DIR'" >> "$CONFIG"

# Triton may compile CUDA utilities and needs Python.h on the include path.
PYINC=$("$PYV" - <<'PY'
import os, sys, sysconfig
paths = []
for key in ("include", "platinclude"):
    p = sysconfig.get_paths().get(key)
    if p and os.path.isdir(p):
        paths.append(p)
venv_inc = os.path.join(sys.prefix, "include",
                        f"python{sys.version_info.major}."
                        f"{sys.version_info.minor}")
if os.path.isdir(venv_inc):
    paths.append(venv_inc)
pydev = os.path.expanduser("~/.local/pydev/include/python3.12")
if os.path.isdir(pydev):
    paths.append(pydev)
print(":".join(dict.fromkeys(paths)))
PY
)
if [ -n "$PYINC" ]; then
  echo "export CPATH='$PYINC'\${CPATH:+:\$CPATH}" >> "$CONFIG"
  echo "export CPLUS_INCLUDE_PATH='$PYINC'\${CPLUS_INCLUDE_PATH:+:\$CPLUS_INCLUDE_PATH}" >> "$CONFIG"
fi

MODEL=""
if [ "$NO_MODEL" = 0 ]; then
  if [ -n "$MODEL_PATH" ]; then
    [ -d "$MODEL_PATH" ] || { echo "model path not found: $MODEL_PATH" >&2; exit 1; }
    MODEL=$(cd "$MODEL_PATH" && pwd)
  elif [ "$DOWNLOAD_MODEL" = 1 ]; then
    log "downloading Qwen2-7B-Instruct"
    MODEL=$("$PYV" - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen2-7B-Instruct"))
PY
)
  else
    CACHE="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots"
    if [ -d "$CACHE" ]; then
      MODEL=$(ls -1d "$CACHE"/*/ 2>/dev/null | head -1 | sed 's:/*$::')
    fi
  fi
  if [ -n "$MODEL" ] && [ -d "$MODEL" ]; then
    echo "export JOTNAR_MODEL='$MODEL'" >> "$CONFIG"
    echo "export QWEN_MODEL='$MODEL'" >> "$CONFIG"
    log "model: $MODEL"
  else
    log "model: not found (pass --model-path or --download-model)"
  fi
fi

VOICE=""
if [ "$TTS" = 1 ]; then
  if [ -n "$VOICE_PATH" ]; then
    [ -f "$VOICE_PATH" ] || { echo "voice not found: $VOICE_PATH" >&2; exit 1; }
    VOICE=$(cd "$(dirname "$VOICE_PATH")" && pwd)/$(basename "$VOICE_PATH")
  elif [ -f "$HOME/.local/share/jotnar-tts/voices/en_US-lessac-medium.onnx" ]; then
    VOICE="$HOME/.local/share/jotnar-tts/voices/en_US-lessac-medium.onnx"
  else
    mkdir -p "$HOME_DIR/voices"
    VOICE="$HOME_DIR/voices/en_US-lessac-medium.onnx"
    if [ ! -s "$VOICE" ]; then
      URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium"
      if command -v curl >/dev/null 2>&1; then
        curl -L --fail --silent --show-error -o "$VOICE" "$URL/en_US-lessac-medium.onnx"
        curl -L --fail --silent --show-error -o "$VOICE.json" "$URL/en_US-lessac-medium.onnx.json"
      else
        wget -q -O "$VOICE" "$URL/en_US-lessac-medium.onnx"
        wget -q -O "$VOICE.json" "$URL/en_US-lessac-medium.onnx.json"
      fi
    fi
  fi
  echo "export JOTNAR_TTS_PIPER='$VENV/bin/piper'" >> "$CONFIG"
  echo "export QWEN_TTS_PIPER='$VENV/bin/piper'" >> "$CONFIG"
  echo "export JOTNAR_TTS_VOICE='$VOICE'" >> "$CONFIG"
  echo "export QWEN_TTS_VOICE='$VOICE'" >> "$CONFIG"
  log "voice: $VOICE"
fi

if [ "$STT" = 1 ]; then
  log "warming faster-whisper small"
  run "$PYV" - <<'PY'
from faster_whisper import WhisperModel
WhisperModel("small", device="cpu", compute_type="int8")
print("whisper small ready")
PY
  echo "export JOTNAR_STT_PYTHON='$VENV/bin/python'" >> "$CONFIG"
  echo "export QWEN_STT_PYTHON='$VENV/bin/python'" >> "$CONFIG"
fi

# --- launcher -----------------------------------------------------------
LAUNCHER="$BIN_DIR/jotnar-agent"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT="\${JOTNAR_HOME:-$HOME_DIR}"
if [ -f "\$ROOT/config.env" ]; then
  set -a
  . "\$ROOT/config.env"
  set +a
fi
exec "\$ROOT/venv/bin/jotnar-agent" "\$@"
EOF
chmod +x "$LAUNCHER"
log "launcher: $LAUNCHER"

# --- smoke --------------------------------------------------------------
log "doctor"
"$LAUNCHER" doctor

cat <<EOF

Installed. Run:
  $LAUNCHER doctor
  $LAUNCHER repl        # next v10 slice

Add this to PATH if needed:
  export PATH="$BIN_DIR:\$PATH"
EOF
