#!/usr/bin/env python3
"""Real-weight L0 MLP slice through Jotnar T2.

Full K=3584, first N=128 intermediate neurons, X = a real Qwen2-7B embedding row.
Weights come from the frozen phi-triple npz (s,e,z; z==0, m==0).
Parity certificate first; float64 agreement is measured for inspection.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/tmp/opencode")
from mcp_probe import MCP

N = 128
K_DIM = 3584
TOKEN = 100
M_BITS = 24
PHI = (1 + 5 ** 0.5) / 2
BIAS = 32768
KL = 512

FROZEN = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp.npz"
MANIFEST = "/home/balrog/Documents/OpenCode/holographic_enhancement_backup/holographic_enhancement/data/qwen7b_l0_mlp_manifest.json"
SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")

LISTING = f"""\
CONFIG t2 {M_BITS}
IN X     AS T2:[1,{K_DIM}]
IN WUP   AS T2:[{K_DIM},{N}]
IN WGATE AS T2:[{K_DIM},{N}]
IN WDOWN AS T2:[{N},{K_DIM}]
UP   = MATMUL(X, WUP)
GATE = MATMUL(X, WGATE)
GS   = SILU(GATE)
MID  = MUL(GS, UP)
OUT  = MATMUL(MID, WDOWN)
Y    = ADD(X, OUT)
"""

m = MCP()
m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "realslice", "version": "0"}})
m.notify("notifications/initialized")

def raw(tool, **a):
    return m.request("tools/call", {"name": tool, "arguments": a}).get("result", {})
def txt(res):
    return "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
def J(res):
    t = txt(res)
    try: return json.loads(t)
    except Exception: return {"_text": t}

# ---- load frozen planes -------------------------------------------------
man = json.load(open(MANIFEST))
npz = np.load(FROZEN)
def plane(name):
    ref = man["refs"][name]
    if "blob" in ref:
        return npz[ref["blob"]]
    return np.full(ref["shape"], ref.get("const", 0), dtype=ref.get("dtype", "uint8"))
wup_s, wup_e, wup_z = plane("wupT_s"), plane("wupT_e"), plane("wupT_z")
wg_s,  wg_e,  wg_z  = plane("wgateT_s"), plane("wgateT_e"), plane("wgateT_z")
wd_s,  wd_e,  wd_z  = plane("wdownT_s"), plane("wdownT_e"), plane("wdownT_z")

# slice: first N output neurons
wup_s, wup_e, wup_z = wup_s[:, :N], wup_e[:, :N], wup_z[:, :N]
wg_s,  wg_e,  wg_z  = wg_s[:, :N],  wg_e[:, :N],  wg_z[:, :N]
wd_s,  wd_e,  wd_z  = wd_s[:N, :],  wd_e[:N, :],  wd_z[:N, :]

def dec(s, e, mm=None):
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / KL)
    if mm is not None:
        v = v * (1.0 + mm.astype(np.float64) / (2 ** M_BITS))
    return v
WUP_ref = dec(wup_s, wup_e); WG_ref = dec(wg_s, wg_e); WD_ref = dec(wd_s, wd_e)

# ---- real X: one embedding row -----------------------------------------
from safetensors import safe_open
shard = os.path.join(SNAP, "model-00001-of-00004.safetensors")
with safe_open(shard, framework="pt") as f:
    row = f.get_tensor("model.embed_tokens.weight")[TOKEN]
X_ref = row.float().numpy().astype(np.float64).reshape(1, K_DIM)
del row

# ---- payload ------------------------------------------------------------
def enc_x(vals):
    r = J(raw("t2_encode", values=[float(v) for v in vals], shape=[1, K_DIM], m_bits=M_BITS))
    if "s" not in r: raise SystemExit("t2_encode failed: " + json.dumps(r)[:600])
    return r

def wstream(s, e, z, shape):
    n = int(np.prod(shape))
    return {"kind": "T", "shape": list(shape),
            "s": s.reshape(-1).tolist(), "e": e.reshape(-1).tolist(),
            "m": [0] * n, "z": z.reshape(-1).tolist()}

xe = enc_x(X_ref.reshape(-1))
Xp = {"kind": "T", "shape": [1, K_DIM], "s": xe["s"], "e": xe["e"], "m": xe["m"], "z": xe["z"]}
payload = {"streams": {
    "X": Xp,
    "WUP": wstream(wup_s, wup_e, wup_z, (K_DIM, N)),
    "WGATE": wstream(wg_s, wg_e, wg_z, (K_DIM, N)),
    "WDOWN": wstream(wd_s, wd_e, wd_z, (N, K_DIM)),
}}
print(f"payload streams: {list(payload['streams'])}; weight elems={(K_DIM*N*2+N*K_DIM)}")

# ---- trust loop ---------------------------------------------------------
print("check:", json.dumps({k: J(raw("check", listing=LISTING)).get(k) for k in ("ok", "instructions", "error")}))
print("verify:", json.dumps({k: J(raw("verify", listing=LISTING, target="nonfpu")).get(k) for k in ("ok", "representation", "errors")}))

run = J(raw("run", listing=LISTING, payload=payload, outputs=["OUT", "Y"]))
print("run:", json.dumps({k: run.get(k) for k in ("ok", "error", "streams")})[:400])

rv = J(raw("run_values", listing=LISTING, payload=payload, outputs=["Y"], max_elements=K_DIM))
Y_mcp = np.asarray(rv["streams"]["Y"]["values"], dtype=np.float64)

# float64 reference of the *same lattice inputs*
X_dec = dec(np.asarray(xe["s"]), np.asarray(xe["e"]), np.asarray(xe["m"])).reshape(1, K_DIM)
sig = lambda t: t / (1.0 + np.exp(-t))
ref = X_dec + (sig(X_dec @ WG_ref) * (X_dec @ WUP_ref)) @ WD_ref
diff = np.abs(Y_mcp - ref)
print(f"AGREEMENT max_abs={diff.max():.6e} mean_abs={diff.mean():.6e} "
      f"ref_max={np.abs(ref).max():.4f}")

# ---- parity certificate -------------------------------------------------
decl = J(raw("declare", shape="map",
    invariant="Y = X + (SILU(X*Wgate) * (X*Wup)) * Wdown on the declared payload; exact lane gates emission parity.",
    claims=[], bounds={},
    assumptions=["post-attention-layernorm MLP input; RMSNorm out of scope",
                 "weights are frozen phi-triples (m=0, z=0)"]))
print("declaration_sha256:", decl.get("declaration_sha256"))
cert = J(raw("certify", name="qwen7b_l0_mlp_t2_realslice", listing=LISTING, payload=payload,
             outputs=["OUT", "Y"], targets=["nonfpu"], parity=True,
             declaration=decl["declaration"], declaration_sha256=decl["declaration_sha256"]))
print("certify:", json.dumps({k: cert.get(k) for k in ("ok", "verdict", "stage", "certified_negative",
      "certificate", "certificate_sha256")}))
print("evaluation.parity_exact:", cert.get("evaluation", {}).get("parity_exact"),
      "rounding:", cert.get("evaluation", {}).get("rounding"),
      "bridge_ops:", cert.get("evaluation", {}).get("bridge_ops"))
print("lane:", json.dumps(cert.get("lane"))[:300])
m.close()
