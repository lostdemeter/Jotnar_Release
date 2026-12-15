#!/bin/sh
# Minimal curl interaction. No SDK, no client library.
set -u
BASE=${BASE:-http://127.0.0.1:8099}
LISTING=${LISTING:-/abs/path/listing.asm}
PAYLOAD=${PAYLOAD:-/abs/path/payload.json}

echo "--- health"
curl -s "$BASE/health"; echo

echo "--- models"
curl -s "$BASE/v1/models" | python3 -m json.tool 2>/dev/null || curl -s "$BASE/v1/models"; echo

echo "--- exact: the gate runs and decides"
curl -s -X POST "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"mode\":\"exact\",\"listing_path\":\"$LISTING\",\"payload_path\":\"$PAYLOAD\",\"outputs\":[\"OUT\",\"D\"]}"; echo

echo "--- exact on a listing the gate must reject (expect HTTP 422)"
curl -s -o /dev/null -w 'HTTP %{http_code}\n' -X POST "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"mode\":\"exact\",\"listing_path\":\"$LISTING\",\"gate_tool\":\"verify\"}"
