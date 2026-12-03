#!/usr/bin/env python3
"""Full T2 sentence: 2 blocks (attn+MLP) + final norm + head, vs numpy.

Uses the repo's checkpoint loader and reference (scripts/model_common.py).
Each stage runs through the Jotnar v2 MCP on T2 planes; outputs are decoded,
reseam-encoded to T2, and fed to the next stage. The additive causal mask is
-60 (bridge-representable; see B-009).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/balrog/Documents/OpenCode/jotnar_staging")
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, "/tmp/opencode")
import model_common as mc
from mcp_probe import MCP

MB = 24
CKPT = ROOT / "demos/model-block/trained"
ATTN_CAUSAL = (ROOT / "demos/model-block/attn4-causal-t2.asm").read_text()
ATTN_PLAIN = (ROOT / "demos/model-block/attn4-t2.asm").read_text()
MLP = (ROOT / "demos/model-block/mlp-t2.asm").read_text()
HEAD = (ROOT / "demos/model-block/head-t2.asm").read_text()

cp = mc.load_checkpoint(CKPT)
X = mc.encode_x(cp, cp["tokens"])
ref_blocks, ref_logits, _ = mc.reference_from_x(cp, X)
causal = bool(cp["config"].get("causal", False))
ATTN = ATTN_CAUSAL if causal else ATTN_PLAIN
mask = np.where(mc.causal_mask(len(X)) < 0, np.float32(-60.0), np.float32(0.0))

m = MCP(); m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                    "clientInfo": {"name": "sent", "version": "0"}})
m.notify("notifications/initialized")
def J(t, **a):
    r = m.request("tools/call", {"name": t, "arguments": a}).get("result", {})
    s = "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
    try: return json.loads(s)
    except Exception: return {"_text": s}

def enc(vals, shape):
    r = J("t2_encode", values=[float(v) for v in np.asarray(vals, np.float64).reshape(-1)],
          shape=list(shape), m_bits=MB)
    if "s" not in r: raise SystemExit("t2_encode: " + json.dumps(r)[:400])
    return {"kind": "T", "shape": list(shape), **{k: r[k] for k in ("s", "e", "m", "z")}}

def stage(listing, streams, outputs, max_el):
    rv = J("run_values", listing=listing, payload={"streams": streams},
           outputs=list(outputs), max_elements=max_el)
    return {n: np.asarray(rv["streams"][n]["values"], np.float64) for n in outputs}

def stat(tag, a, b):
    d = np.abs(a - b)
    print(f"{tag:26s} max_abs={d.max():.6e} mean_abs={d.mean():.6e} rel={d.max()/max(np.abs(b).max(),1e-30):.3e}")

Xstream = enc(X, X.shape)
mask_stream = enc(mask, mask.shape)
prev = None
for bi in range(cp["config"]["blocks"]):
    w = mc.block_weights(cp, bi)
    attn_streams = {
        "X": Xstream if bi == 0 else prev_out,
        "WQ": enc(w["WQ"], (64, 64)), "WK": enc(w["WK"], (64, 64)),
        "WV": enc(w["WV"], (64, 64)), "WO": enc(w["WO"], (64, 64)),
        "R1": enc(w["R1"], (64,)), "R2": enc(w["R2"], (64,)),
    }
    if causal:
        attn_streams["MASK"] = mask_stream
    a = stage(ATTN, attn_streams, ["N2", "RES"], 16 * 64)
    stat(f"block{bi} N2", a["N2"].reshape(16, 64), ref_blocks[bi]["N2"].astype(np.float64))
    stat(f"block{bi} RES", a["RES"].reshape(16, 64), ref_blocks[bi]["RES"].astype(np.float64))
    mlp_streams = {
        "N2": enc(a["N2"].reshape(16, 64), (16, 64)),
        "RES": enc(a["RES"].reshape(16, 64), (16, 64)),
        "W1": enc(w["W1"], (64, 128)), "WUP": enc(w["WUP"], (64, 128)),
        "W2": enc(w["W2"], (128, 64)),
    }
    o = stage(MLP, mlp_streams, ["OUT"], 16 * 64)
    stat(f"block{bi} OUT", o["OUT"].reshape(16, 64), ref_blocks[bi]["OUT"].astype(np.float64))
    prev_out = enc(o["OUT"].reshape(16, 64), (16, 64))

head_streams = {
    "X": prev_out,
    "R": enc(cp["tensors"]["final_norm"], (64,)),
    "HEAD": enc(cp["tensors"]["head"], (64, 256)),
}
h = stage(HEAD, head_streams, ["LOGITS"], 16 * 256)
stat("final LOGITS", h["LOGITS"].reshape(16, 256), ref_logits.astype(np.float64))
print("argmax match:", int((h["LOGITS"].reshape(16, 256).argmax(-1) == ref_logits.argmax(-1)).sum()), "/", 16)

decl = J("declare", shape="map", invariant="2-block T2 sentence -> logits", claims=[], bounds={},
         assumptions=["trained tiny-byte checkpoint", "mask -60"])
cert = J("certify", name="t2_sentence_head", listing=HEAD, payload={"streams": head_streams},
         outputs=["LOGITS"], targets=["nonfpu"], parity=True,
         declaration=decl.get("declaration"), declaration_sha256=decl.get("declaration_sha256"))
print("head certify:", {k: cert.get(k) for k in ("verdict", "stage", "error", "certificate")},
      "parity_exact:", cert.get("evaluation", {}).get("parity_exact"))
m.close()
