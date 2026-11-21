#!/usr/bin/env bash
# One-command Jotnar Wall demo.
#
# Runs the camera wall on the live CUDA/HIP fleet and starts the SDL viewer with
# the wall HUD (tiles, targets, per-tile latency, p50/p95/p99, placement).
#
#   ./scripts/video_wall_demo.sh
#
# Overrides:
#   CUDA=HOST:PORT HIP=HOST:PORT TOKEN=SECRET
#   DESCRIPTOR=demos/video-wall/camera-wall.json
#   RECEIPT=/tmp/opencode/wall-demo-receipt
#   RECORD=/tmp/opencode/wall-demo-clip   # write consumed source frames
#   DURATION=30                            # stop after N seconds (default: live)
#   SLO_P99=40                            # print a pass/fail SLO verdict
#   NO_VIEWER=1                           # serve frames only; run jotnar-doom-view yourself
#   NO_BUILD=1                            # use the existing release binaries
#
# Extra arguments are passed to jotnar-stream.
set -euo pipefail

cd "$(dirname "$0")/.."

CUDA=${CUDA:-192.168.1.116:9997}
HIP=${HIP:-192.168.1.195:9997}
TOKEN=${TOKEN:-test}
DESCRIPTOR=${DESCRIPTOR:-demos/video-wall/camera-wall.json}
RECEIPT=${RECEIPT:-/tmp/opencode/wall-demo-receipt}
RECORD=${RECORD:-}
DURATION=${DURATION:-}
SLO_P99=${SLO_P99:-40}
NO_VIEWER=${NO_VIEWER:-0}
NO_BUILD=${NO_BUILD:-0}

fail() {
  echo "wall demo: $*" >&2
  exit 2
}

check_endpoint() {
  local addr=$1 label=$2 host port
  host=${addr%:*}
  port=${addr##*:}
  if ! timeout 2 bash -c "cat < /dev/null > /dev/tcp/$host/$port" 2>/dev/null; then
    fail "$label GPU runner is not reachable at $addr"
  fi
}

[[ -n "$TOKEN" ]] || fail "TOKEN is empty"
if [[ "$DESCRIPTOR" == *camera-wall.json ]]; then
  [[ -e /dev/video0 ]] || fail "no /dev/video0; set DESCRIPTOR=demos/video-wall/frames-wall.json CLIP=DIR"
  [[ -r /dev/video0 ]] || fail "/dev/video0 is not readable by this user"
fi
if [[ "$NO_VIEWER" != "1" ]]; then
  [[ -n "${DISPLAY:-}" ]] || fail "no DISPLAY; set NO_VIEWER=1 or run in the desktop session"
fi
check_endpoint "$CUDA" CUDA
check_endpoint "$HIP" HIP

if [[ "$NO_BUILD" != "1" ]]; then
  cargo build --release -p jotnar-node-tools --bin jotnar-stream --bin jotnar-doom-view
fi
[[ -x target/release/jotnar-stream ]] || fail "target/release/jotnar-stream is missing; run without NO_BUILD=1"
if [[ "$NO_VIEWER" != "1" ]]; then
  [[ -x target/release/jotnar-doom-view ]] || fail "target/release/jotnar-doom-view is missing"
fi

args=(
  --descriptor "$DESCRIPTOR"
  --cuda "$CUDA"
  --hip "$HIP"
  --token "$TOKEN"
  --receipt "$RECEIPT"
  --warmup-frames 3
)
if [[ -n "$RECORD" ]]; then
  args+=(--record-source "$RECORD")
fi
if [[ -n "$DURATION" ]]; then
  [[ "$DURATION" =~ ^[0-9]+$ ]] || fail "DURATION must be an integer"
  args+=(--frames "$((DURATION * 15))")
fi
if [[ "$NO_VIEWER" != "1" ]]; then
  args+=(--viewer)
else
  echo "NO_VIEWER=1: start ./target/release/jotnar-doom-view --addr 127.0.0.1:9990"
fi

echo "wall demo: CUDA=$CUDA HIP=$HIP receipt=$RECEIPT"
if [[ -n "$RECORD" ]]; then
  echo "wall demo: recording consumed source frames to $RECORD"
fi
./target/release/jotnar-stream "${args[@]}" "$@"

if [[ -f "$RECEIPT/summary.json" ]]; then
  python3 scripts/wall_receipt.py --summary "$RECEIPT/summary.json" --slo-p99 "$SLO_P99" || true
fi
