CONFIG t2 24
CONFIG bridge_f 24
CONFIG eps_ln 1e-5
# T2 version of attn4-causal.asm (trained tiny-byte checkpoint: D=64, N=16, 4 heads x 16).
# MASK is [N, N] additive: 0 where col <= row, large negative above the diagonal.
# T2 constraint (B-009): the negative sentinel must be bridge-representable
# (e.g. -60), not -1e9: an exponent gap beyond FRAC_CAP=13312 is silently
# zeroed by to_fixed, which inverts the mask.
IN X AS T2:[16,64]
IN WQ AS T2:[64,64]
IN WK AS T2:[64,64]
IN WV AS T2:[64,64]
IN WO AS T2:[64,64]
IN R1 AS T2:[64]
IN R2 AS T2:[64]
IN MASK AS T2:[16,16]
N1 = RMSNORM(X, R1)
Q = MATMUL(N1, WQ)
K = MATMUL(N1, WK)
V = MATMUL(N1, WV)
Q0 = SLICE(Q, 1, 0, 16)
K0 = SLICE(K, 1, 0, 16)
V0 = SLICE(V, 1, 0, 16)
Q1 = SLICE(Q, 1, 16, 32)
K1 = SLICE(K, 1, 16, 32)
V1 = SLICE(V, 1, 16, 32)
Q2 = SLICE(Q, 1, 32, 48)
K2 = SLICE(K, 1, 32, 48)
V2 = SLICE(V, 1, 32, 48)
Q3 = SLICE(Q, 1, 48, 64)
K3 = SLICE(K, 1, 48, 64)
V3 = SLICE(V, 1, 48, 64)
KT0 = TRANSPOSE(K0)
KT1 = TRANSPOSE(K1)
KT2 = TRANSPOSE(K2)
KT3 = TRANSPOSE(K3)
S0 = MATMUL(Q0, KT0)
S1 = MATMUL(Q1, KT1)
S2 = MATMUL(Q2, KT2)
S3 = MATMUL(Q3, KT3)
M0 = ADD(S0, MASK)
M1 = ADD(S1, MASK)
M2 = ADD(S2, MASK)
M3 = ADD(S3, MASK)
P0 = SOFTMAX(M0)
P1 = SOFTMAX(M1)
P2 = SOFTMAX(M2)
P3 = SOFTMAX(M3)
A0 = MATMUL(P0, V0)
A1 = MATMUL(P1, V1)
A2 = MATMUL(P2, V2)
A3 = MATMUL(P3, V3)
C0 = CONCAT(A0, A1, 1)
C1 = CONCAT(C0, A2, 1)
C = CONCAT(C1, A3, 1)
O = MATMUL(C, WO)
RES = ADD(X, O)
N2 = RMSNORM(RES, R2)
