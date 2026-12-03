#!/usr/bin/env python3
"""Trained checkpoint -> T2 causal attention block vs the numpy reference.

Uses the repo's own checkpoint loader and reference (scripts/model_common.py,
scripts/model_block_gate.py), then runs demos/model-block/attn4-causal-t2.asm
through the Jotnar v2 MCP on the same F32 tensors encoded to T2.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/balrog/Documents/OpenCode/jotnar_staging")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/tmp/opencode")
import model_common as mc
import model_block_gate as mb
from mcp_probe import MCP

PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; KL = 512; MB = 24
CKPT = ROOT / "demos/model-block/trained"
LISTING = (ROOT / "demos/model-block/attn4-causal-t2.asm").read_text()

cp = mc.load_checkpoint(CKPT)
w = mc.block_weights(cp, 0)
X = mc.encode_x(cp, cp["tokens"])                      # [16,64]
ref = mc.reference_block(X, w, causal=True)            # N2, RES, OUT
mask = np.where(mc.causal_mask(len(X)) < 0, np.float32(-60.0), np.float32(0.0))  # T2-safe additive mask (see B-009)

m = MCP(); m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                    "clientInfo": {"name": "ckpt", "version": "0"}})
m.notify("notifications/initialized")
def J(t, **a):
    r = m.request("tools/call", {"name": t, "arguments": a}).get("result", {})
    s = "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
    try: return json.loads(s)
    except Exception: return {"_text": s}

def enc(vals, shape):
    r = J("t2_encode", values=[float(v) for v in np.asarray(vals, dtype=np.float64).reshape(-1)],
          shape=list(shape), m_bits=MB)
    if "s" not in r: raise SystemExit("t2_encode failed: " + json.dumps(r)[:400])
    return r

def S(name, vals, shape):
    e = enc(vals, shape)
    return {"kind": "T", "shape": list(shape), **{k: e[k] for k in ("s", "e", "m", "z")}}

streams = {
    "X": S("X", X, X.shape),
    "WQ": S("WQ", w["WQ"], w["WQ"].shape),
    "WK": S("WK", w["WK"], w["WK"].shape),
    "WV": S("WV", w["WV"], w["WV"].shape),
    "WO": S("WO", w["WO"], w["WO"].shape),
    "R1": S("R1", w["R1"], w["R1"].shape),
    "R2": S("R2", w["R2"], w["R2"].shape),
    "MASK": S("MASK", mask, mask.shape),
}
payload = {"streams": streams}

print("check:", {k: J("check", listing=LISTING).get(k) for k in ("ok", "instructions", "error")})
print("verify:", {k: J("verify", listing=LISTING, target="nonfpu").get(k) for k in ("ok", "representation", "errors")})

rv = J("run_values", listing=LISTING, payload=payload, outputs=["N2", "RES"], max_elements=16 * 64)
N2 = np.asarray(rv["streams"]["N2"]["values"], np.float64).reshape(16, 64)
RES = np.asarray(rv["streams"]["RES"]["values"], np.float64).reshape(16, 64)

def stat(tag, a, b):
    d = np.abs(a - b); print(f"{tag:18s} max_abs={d.max():.6e} mean_abs={d.mean():.6e} rel={d.max()/max(np.abs(b).max(),1e-30):.3e}")
print("--- T2 block vs numpy reference (trained checkpoint, causal) ---")
stat("N2 vs ref N2", N2, ref["N2"].astype(np.float64))
stat("RES vs ref RES", RES, ref["RES"].astype(np.float64))

decl = J("declare", shape="map",
         invariant="N2 = RMSNORM(X + attention(RMSNORM(X,R1)), R2), causal 4-head",
         claims=[], bounds={}, assumptions=["trained tiny-byte checkpoint block 0"])
cert = J("certify", name="t2_ckpt_block0_causal", listing=LISTING, payload=payload,
         outputs=["N2", "RES"], targets=["nonfpu"], parity=True,
         declaration=decl.get("declaration"), declaration_sha256=decl.get("declaration_sha256"))
print("certify:", {k: cert.get(k) for k in ("verdict", "stage", "error", "certificate")})
print("parity_exact:", cert.get("evaluation", {}).get("parity_exact"))
m.close()
