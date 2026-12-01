#!/usr/bin/env bash
# Standing laws gate. See laws/laws.json and docs/LAWS.md.
#
#   ./scripts/laws.sh                 # local laws + negative controls; external blocked
#   ./scripts/laws.sh --list          # ids, status, witness, boundary
#   ./scripts/laws.sh --external      # include device laws if available
#   ./scripts/laws.sh --law bounds    # run one law
#   ./scripts/laws.sh --no-self-test  # skip negative controls (not a merge gate)
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 laws/run_laws.py "$@"
