CONFIG warm_frame 1
CONFIG eps_rms 1e-5
# One transformer block for cached decode of the last token.
#
# X      [1, 64]   the new token's block input
# KH, VH [15, 64]  controller-owned history cache (zero-padded past the length)
# MASK   [1, 16]   additive mask over the 15 history rows plus the new row
#                  (row 15 of the concatenated cache)
#
# The listing prunes nothing about the model: it computes the same attention,
# MLP, and residual as attn4.asm + mlp.asm, but for one row and with the cache
# supplied as payloads. KNEW/VNEW are returned so the controller can append
# them to its own cache. Executors still see no weights beyond the payloads.
IN X AS F:HW
IN KH AS F:HW
IN VH AS F:HW
IN MASK AS F:HW
IN WQ AS F:HW
IN WK AS F:HW
IN WV AS F:HW
IN WO AS F:HW
IN W1 AS F:HW
IN WUP AS F:HW
IN W2 AS F:HW
IN R1 AS F:SEQ
IN R2 AS F:SEQ
N1 = RMSNORM(X, R1)
Q = MATMUL(N1, WQ)
KNEW = MATMUL(N1, WK)
VNEW = MATMUL(N1, WV)
KC = CONCAT(KH, KNEW, 0)
VC = CONCAT(VH, VNEW, 0)
Q0 = SLICE(Q, 1, 0, 16)
Q1 = SLICE(Q, 1, 16, 32)
Q2 = SLICE(Q, 1, 32, 48)
Q3 = SLICE(Q, 1, 48, 64)
K0 = SLICE(KC, 1, 0, 16)
K1 = SLICE(KC, 1, 16, 32)
K2 = SLICE(KC, 1, 32, 48)
K3 = SLICE(KC, 1, 48, 64)
V0 = SLICE(VC, 1, 0, 16)
V1 = SLICE(VC, 1, 16, 32)
V2 = SLICE(VC, 1, 32, 48)
V3 = SLICE(VC, 1, 48, 64)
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
G = MATMUL(N2, W1)
U = MATMUL(N2, WUP)
SIL = SILU(G)
MID = MUL(SIL, U)
D = MATMUL(MID, W2)
OUT = ADD(RES, D)
