#!/usr/bin/env bash
# Deploy the agent bridge to mintsession2 (AMD RX 7900 XTX / ROCm).
#
# Balrog is the source of truth. mintsession2 is treated as disposable: this
# script recreates the venv, model copy, voice, and code as needed.
#
#   ./deploy_mintsession2.sh            # provision + sync + smoke
#   PLAY=1 ./deploy_mintsession2.sh     # also play the TTS test
#   FORCE_MODEL=1 ...                   # re-copy the 15 GB snapshot
#   FORCE_VENV=1 ...                    # rebuild the Python env
set -euo pipefail

HOST=${HOST:-mintsession2}
SNAP_HASH=${SNAP_HASH:-f2826a00ceef68f0f2b946d945ecc0477ce4450c}
TORCH=${TORCH:-2.5.1+rocm6.2}
TF=${TF:-5.18.0}
ACC=${ACC:-1.10.1}
NUMPY=${NUMPY:-1.26.4}
FORCE_MODEL=${FORCE_MODEL:-0}
FORCE_VENV=${FORCE_VENV:-0}
PLAY=${PLAY:-0}

HERE=$(cd "$(dirname "$0")" && pwd)
LOCAL_SNAP="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/$SNAP_HASH"
REMOTE_SNAP=".cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/$SNAP_HASH"
REMOTE_BRIDGE="jotnar/bridge/qwen7b-l0-mlp"

ssh -o BatchMode=yes "$HOST" true

# 1. Python env (only when missing or forced).
if [ "$FORCE_VENV" = "1" ] || ! ssh -o BatchMode=yes "$HOST" \
        'test -x "$HOME/jotnar-venv/bin/python"'; then
  echo "== provisioning venv =="
  ssh -o BatchMode=yes "$HOST" 'bash -s' <<REMOTE
set -euo pipefail
sudo -n apt-get install -y python3.12-venv >/tmp/jotnar-apt.log 2>&1
rm -rf "\$HOME/jotnar-venv"
python3 -m venv "\$HOME/jotnar-venv"
"\$HOME/jotnar-venv/bin/pip" install --quiet --upgrade pip
"\$HOME/jotnar-venv/bin/pip" install --quiet "torch==$TORCH" \
  --index-url https://download.pytorch.org/whl/rocm6.2
"\$HOME/jotnar-venv/bin/pip" install --quiet "numpy==$NUMPY" \
  "transformers==$TF" "accelerate==$ACC" safetensors sentencepiece \
  huggingface_hub piper-tts faster-whisper
"\$HOME/jotnar-venv/bin/pip" install --quiet --force-reinstall "numpy==$NUMPY"
REMOTE
fi

# 2. Torch must be the ROCm build. A later pip install can swap in CUDA; repair.
if ! ssh -o BatchMode=yes "$HOST" \
        '"$HOME/jotnar-venv/bin/python" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"' \
        2>/dev/null; then
  echo "== repairing torch: reinstalling ROCm wheel =="
  ssh -o BatchMode=yes "$HOST" 'bash -s' <<REMOTE
set -euo pipefail
"\$HOME/jotnar-venv/bin/pip" install --quiet --force-reinstall "torch==$TORCH" \
  --index-url https://download.pytorch.org/whl/rocm6.2
"\$HOME/jotnar-venv/bin/pip" install --quiet --force-reinstall "numpy==$NUMPY"
REMOTE
fi

# 3. Model snapshot (15 GB), copied with symlinks dereferenced.
ssh -o BatchMode=yes "$HOST" "mkdir -p '$REMOTE_SNAP'"
if [ "$FORCE_MODEL" = "1" ] || ! ssh -o BatchMode=yes "$HOST" \
        "test -s '$REMOTE_SNAP/model-00004-of-00004.safetensors'"; then
  echo "== copying model snapshot (15 GB) =="
  rsync -aL --info=progress2 "$LOCAL_SNAP/" "$HOST:$REMOTE_SNAP/"
fi

# 4. Code + Piper voice.
echo "== syncing bridge =="
ssh -o BatchMode=yes "$HOST" "mkdir -p '$REMOTE_BRIDGE' '.local/share/jotnar-tts/voices'"
rsync -a --exclude '__pycache__' "$HERE/" "$HOST:$REMOTE_BRIDGE/"
rsync -a "$HOME/.local/share/jotnar-tts/voices/" \
  "$HOST:.local/share/jotnar-tts/voices/"
ssh -o BatchMode=yes "$HOST" \
  'ln -sfn "$HOME/jotnar-venv" "$HOME/.local/share/jotnar-tts/venv"'

# 5. Smoke: GPU, TTS, audio devices.
echo "== smoke =="
ssh -o BatchMode=yes "$HOST" "PLAY=$PLAY bash -s" <<REMOTE
set -euo pipefail
export TMPDIR=/tmp/opencode/tmp
mkdir -p "\$TMPDIR"
cd "\$HOME/$REMOTE_BRIDGE"
"\$HOME/jotnar-venv/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
assert torch.cuda.is_available(), "ROCm torch is not seeing the GPU"
PY
if [ "\$PLAY" = "1" ]; then
  "\$HOME/jotnar-venv/bin/python" tts_test.py --play
else
  "\$HOME/jotnar-venv/bin/python" tts_test.py --no-play
fi
"\$HOME/jotnar-venv/bin/python" stt_test.py --limit 1
"\$HOME/jotnar-venv/bin/python" - <<'PY'
from agent_protocol import call_tool
d = call_tool("audio_devices", {})
print("default_sink:", d["default_sink"])
print("cards:", len(d["cards"]))
PY
REMOTE

echo "deployed to $HOST:$REMOTE_BRIDGE"
