import json,sys
sys.path.insert(0,"/tmp/opencode")
from mcp_probe import MCP
L="""CONFIG t2 24
CONFIG bridge_f 24
CONFIG rope_base 10000
IN X AS T2:[3,4]
IN LNW AS T2:[4]
IN LN2 AS T2:[4]
IN WQ AS T2:[4,4]
IN WK AS T2:[4,4]
IN WV AS T2:[4,4]
IN WO AS T2:[4,4]
IN WUP AS T2:[4,8]
IN WGATE AS T2:[4,8]
IN WDOWN AS T2:[8,4]
IN POS AS I:[3]
H = RMSNORM(X, LNW)
Q = MATMUL(H, WQ)
K = MATMUL(H, WK)
V = MATMUL(H, WV)
QR = ROTARY(Q, POS)
KR = ROTARY(K, POS)
KT = TRANSPOSE(KR)
QB = RESHAPE3(QR, 1, 3, 4)
KB = RESHAPE3(KT, 1, 4, 3)
SCB = BATCH_MATMUL(QB, KB)
SC = RESHAPE2(SCB, 3, 3)
P = SOFTMAX(SC)
CTX = MATMUL(P, V)
O = MATMUL(CTX, WO)
R = ADD(X, O)
HN = RMSNORM(R, LN2)
UP = MATMUL(HN, WUP)
GATE = MATMUL(HN, WGATE)
GS = SILU(GATE)
MID = MUL(GS, UP)
OUT = MATMUL(MID, WDOWN)
Y = ADD(R, OUT)
IDX = ARGMAX(Y, 1)
"""
m=MCP(); m.request("initialize",{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"blk","version":"0"}})
m.notify("notifications/initialized")
def J(t,**a):
    r=m.request("tools/call",{"name":t,"arguments":a}).get("result",{})
    s="\n".join(c.get("text","") for c in r.get("content",[]) if c.get("type")=="text")
    try: return json.loads(s)
    except: return {"_text":s}
print("check:",{k:J("check",listing=L).get(k) for k in ("ok","error","instructions")})
v=J("verify",listing=L,target="nonfpu")
print("verify:",{k:v.get(k) for k in ("ok","representation","errors")})
def enc(v,shape): return J("t2_encode",values=v,shape=shape,m_bits=24)
def S(name,vals,shape): 
    e=enc(vals,shape); return {"kind":"T","shape":shape,**{k:e[k] for k in ("s","e","m","z")}}
import math
pat=lambda n,a: [a*math.sin(i*0.37+1.0) for i in range(n)]
streams={
 "X":S("X",pat(12,0.7),[3,4]),
 "LNW":S("LNW",[1.0,0.9,1.1,0.95],[4]),
 "LN2":S("LN2",[0.95,1.05,0.9,1.0],[4]),
 "WQ":S("WQ",pat(16,0.15),[4,4]),
 "WK":S("WK",pat(16,0.12),[4,4]),
 "WV":S("WV",pat(16,0.11),[4,4]),
 "WO":S("WO",pat(16,0.13),[4,4]),
 "WUP":S("WUP",pat(32,0.09),[4,8]),
 "WGATE":S("WGATE",pat(32,0.08),[4,8]),
 "WDOWN":S("WDOWN",pat(32,0.10),[8,4]),
 "POS":{"kind":"I","shape":[3],"data":[0,1,2]},
}
rv=J("run_values",listing=L,payload={"streams":streams},outputs=["IDX"],max_elements=3)
print("IDX:",rv.get("streams",{}).get("IDX",{}).get("values"))
d=J("declare",shape="map",invariant="one T2 transformer block: X -> Y, IDX=argmax(Y)",
  claims=[],bounds={},assumptions=["toy width 4, 1 head, no causal mask"])
c=J("certify",name="t2_block_compose",listing=L,payload={"streams":streams},outputs=["Y","IDX"],targets=["nonfpu"],parity=True,
    declaration=d.get("declaration"),declaration_sha256=d.get("declaration_sha256"))
print("certify:",{k:c.get(k) for k in ("verdict","stage","error","certificate")})
print("parity_exact:",c.get("evaluation",{}).get("parity_exact"),"rounding:",c.get("evaluation",{}).get("rounding"))
m.close()
