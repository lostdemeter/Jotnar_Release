import json,sys,math
sys.path.insert(0,"/tmp/opencode")
from mcp_probe import MCP

L="""CONFIG t2 24
CONFIG bridge_f 24
CONFIG rope_base 10000
IN X AS T2:[3,16]
IN LNW AS T2:[16]
IN LN2 AS T2:[16]
IN WQ AS T2:[16,16]
IN WK AS T2:[16,8]
IN WV AS T2:[16,8]
IN WO AS T2:[16,16]
IN WUP AS T2:[16,32]
IN WGATE AS T2:[16,32]
IN WDOWN AS T2:[32,16]
IN MASK AS I:[3,3]
IN NEG AS T2:[3,3]
IN POS AS I:[3]
H = RMSNORM(X, LNW)
QP = MATMUL(H, WQ)
KP = MATMUL(H, WK)
VP = MATMUL(H, WV)
QH0 = SLICE(QP, 1, 0, 4)
QH1 = SLICE(QP, 1, 4, 8)
QH2 = SLICE(QP, 1, 8, 12)
QH3 = SLICE(QP, 1, 12, 16)
KH0 = SLICE(KP, 1, 0, 4)
KH1 = SLICE(KP, 1, 4, 8)
VH0 = SLICE(VP, 1, 0, 4)
VH1 = SLICE(VP, 1, 4, 8)
Q0 = ROTARY(QH0, POS)
Q1 = ROTARY(QH1, POS)
Q2 = ROTARY(QH2, POS)
Q3 = ROTARY(QH3, POS)
K0 = ROTARY(KH0, POS)
K1 = ROTARY(KH1, POS)
KT0 = TRANSPOSE(K0)
KT1 = TRANSPOSE(K1)
S0 = MATMUL(Q0, KT0)
S1 = MATMUL(Q1, KT0)
S2 = MATMUL(Q2, KT1)
S3 = MATMUL(Q3, KT1)
M0 = SELECT(MASK, S0, NEG)
M1 = SELECT(MASK, S1, NEG)
M2 = SELECT(MASK, S2, NEG)
M3 = SELECT(MASK, S3, NEG)
P0 = SOFTMAX(M0)
P1 = SOFTMAX(M1)
P2 = SOFTMAX(M2)
P3 = SOFTMAX(M3)
C0 = MATMUL(P0, VH0)
C1 = MATMUL(P1, VH0)
C2 = MATMUL(P2, VH1)
C3 = MATMUL(P3, VH1)
CA = CONCAT(C0, C1, 1)
CB = CONCAT(C2, C3, 1)
CTX = CONCAT(CA, CB, 1)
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
m=MCP(); m.request("initialize",{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"gqa","version":"0"}})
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
def S(vals,shape):
    e=enc(vals,shape); return {"kind":"T","shape":shape,**{k:e[k] for k in ("s","e","m","z")}}
pat=lambda n,a: [a*math.sin(i*0.37+1.0) for i in range(n)]
streams={
 "X":S(pat(48,0.7),[3,16]),
 "LNW":S([1.0]*16,[16]),
 "LN2":S([1.0]*16,[16]),
 "WQ":S(pat(256,0.05),[16,16]),
 "WK":S(pat(128,0.04),[16,8]),
 "WV":S(pat(128,0.04),[16,8]),
 "WO":S(pat(256,0.05),[16,16]),
 "WUP":S(pat(512,0.03),[16,32]),
 "WGATE":S(pat(512,0.03),[16,32]),
 "WDOWN":S(pat(512,0.03),[32,16]),
 "MASK":{"kind":"I","shape":[3,3],"data":[1,0,0,1,1,0,1,1,1]},
 "NEG":S([-30.0]*9,[3,3]),
 "POS":{"kind":"I","shape":[3],"data":[0,1,2]},
}
print("run_values IDX:",J("run_values",listing=L,payload={"streams":streams},outputs=["IDX"],max_elements=3).get("streams",{}).get("IDX",{}).get("values"))
d=J("declare",shape="map",invariant="GQA causal block: 4 Q heads over 2 KV heads, causal mask, X -> Y",claims=[],bounds={},assumptions=["toy width 16, heads 4/2, head_dim 4, seq 3"])
c=J("certify",name="t2_gqa_causal_block",listing=L,payload={"streams":streams},outputs=["Y","IDX"],targets=["nonfpu"],parity=True,
    declaration=d.get("declaration"),declaration_sha256=d.get("declaration_sha256"))
print("certify:",{k:c.get(k) for k in ("verdict","stage","error","certificate")})
print("parity_exact:",c.get("evaluation",{}).get("parity_exact"),"bridge_ops:",c.get("evaluation",{}).get("bridge_ops"))
m.close()
