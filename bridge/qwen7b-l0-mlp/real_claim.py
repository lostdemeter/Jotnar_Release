#!/usr/bin/env python3
"""Claim-bearing T2 certificate for the real-weight L0 MLP slice.

Adds CHECK = SUB(Y, REF) where REF is the float64 evaluation of the *same
lattice-decoded inputs* encoded back to T2. The claim gates the engine's
evaluation rounding, not weight quantization.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/tmp/opencode")
from mcp_probe import MCP

N = 128; K_DIM = 3584; TOKEN = 100; M_BITS = 24
PHI = (1 + 5 ** 0.5) / 2; BIAS = 32768; KL = 512
BOUND = 1.0e-4  # <= structural 1.4766e-4 from the parity run (payload-derived, not fitted)

FROZEN = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp.npz"
MANIFEST = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp_manifest.json"
SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")

LISTING = f"""\
CONFIG t2 {M_BITS}
IN X     AS T2:[1,{K_DIM}]
IN WUP   AS T2:[{K_DIM},{N}]
IN WGATE AS T2:[{K_DIM},{N}]
IN WDOWN AS T2:[{N},{K_DIM}]
IN REF   AS T2:[1,{K_DIM}]
UP    = MATMUL(X, WUP)
GATE  = MATMUL(X, WGATE)
GS    = SILU(GATE)
MID   = MUL(GS, UP)
OUT   = MATMUL(MID, WDOWN)
Y     = ADD(X, OUT)
CHECK = SUB(Y, REF)
"""

m = MCP()
m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "realclaim", "version": "0"}})
m.notify("notifications/initialized")
def raw(tool, **a):
    return m.request("tools/call", {"name": tool, "arguments": a}).get("result", {})
def J(res):
    t = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
    try: return json.loads(t)
    except Exception: return {"_text": t}

man = json.load(open(MANIFEST)); npz = np.load(FROZEN)
def plane(n):
    r = man["refs"][n]
    return npz[r["blob"]] if "blob" in r else np.full(r["shape"], r.get("const", 0), dtype=r.get("dtype", "uint8"))
ws, we, wz = plane("wupT_s")[:, :N], plane("wupT_e")[:, :N], plane("wupT_z")[:, :N]
gs_, ge, gz = plane("wgateT_s")[:, :N], plane("wgateT_e")[:, :N], plane("wgateT_z")[:, :N]
ds, de, dz = plane("wdownT_s")[:N, :], plane("wdownT_e")[:N, :], plane("wdownT_z")[:N, :]
def dec(s, e, mm=None):
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / KL)
    return v * (1.0 + mm.astype(np.float64) / (2 ** M_BITS)) if mm is not None else v
WUP = dec(ws, we); WG = dec(gs_, ge); WD = dec(ds, de)
from safetensors import safe_open
with safe_open(os.path.join(SNAP, "model-00001-of-00004.safetensors"), framework="pt") as f:
    X_ref = f.get_tensor("model.embed_tokens.weight")[TOKEN].float().numpy().astype(np.float64).reshape(1, K_DIM)

def enc(vals, shape):
    r = J(raw("t2_encode", values=[float(v) for v in vals], shape=shape, m_bits=M_BITS))
    if "s" not in r: raise SystemExit("t2_encode: " + json.dumps(r)[:500])
    return r
xe = enc(X_ref.reshape(-1), [1, K_DIM])
X_dec = dec(np.asarray(xe["s"]), np.asarray(xe["e"]), np.asarray(xe["m"])).reshape(1, K_DIM)
sig = lambda t: t / (1.0 + np.exp(-t))
ref = X_dec + (sig(X_dec @ WG) * (X_dec @ WUP)) @ WD
re_ = enc(ref.reshape(-1), [1, K_DIM])

def W(s, e, z, shape):
    n = int(np.prod(shape))
    return {"kind": "T", "shape": list(shape), "s": s.reshape(-1).tolist(), "e": e.reshape(-1).tolist(),
            "m": [0] * n, "z": z.reshape(-1).tolist()}
payload = {"streams": {
    "X": {"kind": "T", "shape": [1, K_DIM], **{k: xe[k] for k in ("s", "e", "m", "z")}},
    "WUP": W(ws, we, wz, (K_DIM, N)), "WGATE": W(gs_, ge, gz, (K_DIM, N)),
    "WDOWN": W(ds, de, dz, (N, K_DIM)),
    "REF": {"kind": "T", "shape": [1, K_DIM], **{k: re_[k] for k in ("s", "e", "m", "z")}},
}}

decl = J(raw("declare", shape="map",
    invariant=f"On the declared payload, max|Y - REF| <= {BOUND:g}, where REF is the float64 evaluation of the same lattice-decoded inputs encoded to T2; this gates evaluation rounding only, not weight quantization.",
    claims=["eval_agreement"],
    bounds={"eval_agreement": BOUND},
    assumptions=["post-attention-layernorm MLP input; RMSNorm out of scope",
                 "weights are frozen phi-triples (m=0, z=0)",
                 "REF is an independent float64 reference over the decoded lattice inputs"]))
print("declare:", decl.get("ok"), decl.get("declaration_sha256"))

cert = J(raw("certify", name="qwen7b_l0_mlp_t2_realslice_claim", listing=LISTING, payload=payload,
             outputs=["OUT", "Y", "CHECK"], targets=["nonfpu"], parity=True,
             declaration=decl["declaration"], declaration_sha256=decl["declaration_sha256"],
             claims=[{"id": "eval_agreement", "stream": "CHECK", "predicate": "assert_max_abs",
                      "bound": BOUND,
                      "bound_source": "K=2 * 5 bridge ops * rung_rel 9.403e-4 * output_scale_sum 0.157 = 1.477e-4; declared 1.0e-4 (payload-derived, before the run)"}]))
print("certify:", json.dumps({k: cert.get(k) for k in ("ok", "verdict", "stage", "certified_negative", "certificate", "certificate_sha256")}))
for cl in cert.get("claims", []):
    print("claim:", json.dumps({k: cl.get(k) for k in ("id", "status", "max_abs", "bound", "total", "nonzero")})[:300])
print("assertions:", json.dumps(cert.get("assertions"))[:300])
if cert.get("certificate"):
    vc = J(raw("verify_claims", certificate=cert["certificate"]))
    print("verify_claims:", json.dumps({k: vc.get(k) for k in ("ok", "verdict", "claims")})[:400])
m.close()
