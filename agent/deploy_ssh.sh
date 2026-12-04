#!/usr/bin/env bash
# Deploy jotnar-agent to a remote host over SSH.
#
#   ./deploy_ssh.sh --host mintsession2 --tts --stt
#   ./deploy_ssh.sh --host mintsession2 --backend rocm --no-model
#   ./deploy_ssh.sh --host mintsession2 --dry-run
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
