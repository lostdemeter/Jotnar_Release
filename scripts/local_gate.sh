#!/usr/bin/env bash
# One-command local acceptance runner (not CI).
#
# Runs the workspace tests, then the wall/DOOM/model/runtime gates in order.
# Stops on the first failure, keeps one log directory, and prints the evidence
# paths. Override CUDA/HIP/TOKEN or GATE_DIR as needed.
#
#   ./scripts/local_gate.sh
#   GATE_DIR=/tmp/opencode/my-gate ./scripts/local_gate.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
CUDA=${CUDA:-192.168.1.116:9997}
HIP=${HIP:-192.168.1.195:9997}
TOKEN=${TOKEN:-test}
STAMP=$(date +%Y%m%d-%H%M%S)
GATE_DIR=${GATE_DIR:-/tmp/opencode/local-gate-$STAMP}
mkdir -p "$GATE_DIR"
STATUS=0

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$GATE_DIR/progress.log"; }

run() {
  local name=$1; shift
  log "start $name"
  if "$@" >"$GATE_DIR/$name.log" 2>&1; then
    log "PASS  $name"
  else
    local code=$?
    log "FAIL  $name (exit $code) — see $GATE_DIR/$name.log"
    STATUS=1
    return 1
  fi
}

check_runner() {
  local addr=$1 host port
  host=${addr%:*}; port=${addr##*:}
  timeout 2 bash -c "cat < /dev/null > /dev/tcp/$host/$port" 2>/dev/null
}

log "gate dir $GATE_DIR"
for addr in "$CUDA" "$HIP"; do
  check_runner "$addr" || { log "GPU runner unreachable at $addr"; exit 2; }
done

run build-tests   cargo test --workspace
run build-release cargo build --release --workspace
run build-jotnar  cargo build --bin jotnar

# Wall: deterministic clip + SLO + HUD + failover.
run wall python3 scripts/video_wall_gate.py --no-build --frames 30 \
  --out "$GATE_DIR/wall"

# Wall product gate: live camera, captured-source exactness, HUD, failover.
run wall-live python3 scripts/wall_live_gate.py --no-build --seconds 30 \
  --out "$GATE_DIR/wall-live"

# DOOM acceptance set.
run doom-live python3 scripts/doom_live_gate.py --no-build --frames 100 \
  --out "$GATE_DIR/doom-live"
run doom-export python3 scripts/doom_export_gate.py --no-build --frames 100 \
  --items 24 --clients 2 --size 64x64x3 --out "$GATE_DIR/doom-export"
run doom-blackhole python3 scripts/doom_blackhole_gate.py --no-build --frames 40 \
  --quarantine-frames 20 --request-timeout-ms 500 --out "$GATE_DIR/doom-blackhole"
run doom-stream python3 scripts/doom_stream_gate.py --no-build --frames 20 \
  --out "$GATE_DIR/doom-stream"

# Model: block/sentence/decode on the non-causal fixture and trained checkpoint,
# then the causal KV leg and the serving lease.
run model-block python3 scripts/model_block_gate.py --no-build --blocks 2 \
  --out "$GATE_DIR/model-block"
run model-sentence python3 scripts/model_sentence_gate.py --no-build --blocks 2 \
  --out "$GATE_DIR/model-sentence"
run model-decode python3 scripts/model_decode_gate.py --no-build \
  --checkpoint demos/model-block/trained --decode 8 --placements pipeline,hip \
  --out "$GATE_DIR/model-decode"
run model-kv python3 scripts/model_decode_gate.py --no-build \
  --checkpoint demos/model-block/trained-causal --decode 8 \
  --placements pipeline,hip --kv --kv-placements single-hip,pipeline \
  --out "$GATE_DIR/model-kv"
run model-lease python3 scripts/model_lease_gate.py --no-build \
  --out "$GATE_DIR/model-lease"
run model-serve python3 scripts/model_serve_gate.py --no-build \
  --out "$GATE_DIR/model-serve"
run fleet-audit python3 scripts/fleet_audit_gate.py --no-build \
  --out "$GATE_DIR/fleet-audit"
run fleet-reservation python3 scripts/fleet_reservation_gate.py --no-build \
  --out "$GATE_DIR/fleet-reservation"
run fleet-cpu-lease python3 scripts/fleet_cpu_lease_gate.py --no-build \
  --out "$GATE_DIR/fleet-cpu-lease"
run fleet-deadline python3 scripts/fleet_deadline_gate.py --no-build \
  --out "$GATE_DIR/fleet-deadline"
run model-perf python3 scripts/model_perf_gate.py --no-build \
  --checkpoint demos/model-block/trained --repeats 10 --warmup 2 \
  --decode 8 --clients 1,2,4 --requests 4 --execution both \
  --out "$GATE_DIR/model-perf"

# Cold model builds last: they clear the runner caches.
run model-perf-cold python3 scripts/model_perf_gate.py --no-build --cold \
  --forward-only --checkpoint demos/model-block/trained --repeats 1 --warmup 0 \
  --execution resident --placements single-cuda,pipeline,single-hip \
  --out "$GATE_DIR/model-perf-cold"

# A/B and runtime.
run a-contention python3 scripts/doom_gpu_contention_gate.py --no-build \
  --items 16 --size 128x128x3 --clients 4 --out "$GATE_DIR/a-contention"
run b-descriptor python3 scripts/stage_descriptor_gate.py --no-build \
  --out "$GATE_DIR/b-descriptor"
run alloc ./scripts/alloc_gate.sh
run arena ./scripts/arena_soak.sh
run parity-rust python3 scripts/parity_rust.py --bin target/debug/jotnar

if [[ $STATUS -eq 0 ]]; then
  log "ALL GATES PASSED"
else
  log "GATE FAILURES — see $GATE_DIR/progress.log"
fi
log "evidence: $GATE_DIR"
exit $STATUS
