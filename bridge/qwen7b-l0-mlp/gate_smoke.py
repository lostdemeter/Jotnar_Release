#!/usr/bin/env python3
"""Drive the Qwen2-7B L0 SwiGLU MLP block through the Jotnar v2 trust loop.

Small-scale structural gate first (m=2, k=8, n=16) to validate the listing
dialect against the real MCP, then we scale to the frozen weights.
"""
import json, sys
sys.path.insert(0, "/tmp/opencode")
from mcp_probe import MCP

M_BITS = 24

LISTING = """\
CONFIG t2 24
IN X     AS T2:[2,8]
IN WUP   AS T2:[8,16]
IN WGATE AS T2:[8,16]
IN WDOWN AS T2:[16,8]
UP   = MATMUL(X, WUP)
GATE = MATMUL(X, WGATE)
GS   = SILU(GATE)
MID  = MUL(GS, UP)
OUT  = MATMUL(MID, WDOWN)
Y    = ADD(X, OUT)
"""

m = MCP()
m.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                         "clientInfo": {"name": "l0mlp", "version": "0"}})
m.notify("notifications/initialized")

def call(tool, **args):
    r = m.request("tools/call", {"name": tool, "arguments": args})
    res = r.get("result", {})
    txt = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
    if res.get("isError"):
        return {"_error": txt or json.dumps(res)[:1500]}
    try:
        return json.loads(txt)
    except Exception:
        return {"_text": txt}

def enc(vals, shape):
    r = call("t2_encode", values=vals, shape=shape, m_bits=M_BITS)
    if "_error" in r:
        raise SystemExit("t2_encode failed: " + json.dumps(r)[:800])
    return r

print("== scope ==")
print(json.dumps(call("scope", verdict="jotnar", shape="map",
    request="Qwen2-7B layer-0 SwiGLU MLP block in Jotnar T2"), indent=None)[:300])

print("\n== check ==")
chk = call("check", listing=LISTING)
print(json.dumps({k: chk.get(k) for k in ("ok", "instructions", "error")}, indent=None)[:800])

print("\n== verify (nonfpu) ==")
ver = call("verify", listing=LISTING, target="nonfpu")
print(json.dumps({k: ver.get(k) for k in ("ok", "representation", "errors")}, indent=None)[:1200])

# small synthetic payload
m_, k_, n_ = 2, 8, 16
X    = [1,2,3,4,5,6,7,8, 8,7,6,5,4,3,2,1]
WUP  = [0.01*(i+1) for i in range(k_*n_)]
WG   = [0.02*((i*7) % 11 - 5) for i in range(k_*n_)]
WDN  = [0.03*((i*3) % 9 - 4) for i in range(n_*k_)]
streams = {
    "X":     enc(X, [m_, k_]),
    "WUP":   enc(WUP, [k_, n_]),
    "WGATE": enc(WG, [k_, n_]),
    "WDOWN": enc(WDN, [n_, k_]),
}
payload = {"streams": {name: {"kind": "T", "shape": s["shape"] if "shape" in s else None,
                              "s": s["s"], "e": s["e"], "m": s["m"], "z": s["z"]}
                       for name, s in streams.items()}}
# normalize shape key from t2_encode response
for name, s in streams.items():
    if "shape" not in payload["streams"][name] or payload["streams"][name]["shape"] is None:
        payload["streams"][name]["shape"] = s.get("shape")

print("\n== run ==")
run = call("run", listing=LISTING, payload=payload, outputs=["OUT", "Y"])
print(json.dumps({k: run.get(k) for k in ("ok", "error", "outputs", "streams")}, indent=None)[:1500])

print("\n== run_values (Y, first 8) ==")
rv = call("run_values", listing=LISTING, payload=payload, outputs=["Y"], max_elements=8)
print(json.dumps(rv, indent=None)[:1500])

print("\n== certify (parity, nonfpu) ==")
cert = call("certify", name="qwen7b_l0_mlp_t2_smoke", listing=LISTING, payload=payload,
            outputs=["OUT", "Y"], targets=["nonfpu"], parity=True)
keep = {k: cert.get(k) for k in ("ok", "verdict", "stage", "error", "certificate",
                                 "listing_sha256", "payload_sha256", "stages", "lane")}
print(json.dumps(keep, indent=None)[:2000])
m.close()
