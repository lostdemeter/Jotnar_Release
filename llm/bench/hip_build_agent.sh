#!/usr/bin/env bash
# Build the three HIP agent artifacts from the generated listings.
#
# Inputs (env):
#   HIP_ASM_DIR   directory with decode.asm, decode_shapes.json,
#                 prefill1024.asm/shapes.json, prefill2048.asm/shapes.json
#                 (default /tmp/opencode/hip_agent)
#   HIP_ARCH      offload arch (default gfx1100)
#   JOTNAR_BIN    compiler binary (default target/release/jotnar)
set -euo pipefail
cd "$(dirname "$0")/../.."
ASM=${HIP_ASM_DIR:-/tmp/opencode/hip_agent}
J=${JOTNAR_BIN:-target/release/jotnar}
RUNS=${JOTNAR_RUN_ROOT:-runs}
export HIP_ARCH=${HIP_ARCH:-gfx1100}
mkdir -p "$RUNS/agent-jotnar" "$RUNS/agent-prefill-1024" "$RUNS/agent-prefill"

$J build "$ASM/decode.asm" --payload "$ASM/decode_shapes.json" \
  --outputs TOK --target hip --shape-only --opt=2 \
  --workdir "$RUNS/agent-jotnar" --name model

$J build "$ASM/prefill1024.asm" --payload "$ASM/prefill1024_shapes.json" \
  --outputs P_TOK --target hip --shape-only --opt=2 \
  --workdir "$RUNS/agent-prefill-1024" --name model

$J build "$ASM/prefill2048.asm" --payload "$ASM/prefill2048_shapes.json" \
  --outputs P_TOK --target hip --shape-only --opt=2 \
  --workdir "$RUNS/agent-prefill" --name model
