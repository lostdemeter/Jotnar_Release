CONFIG warm_frame 1
CONFIG eps_rms 1e-5
# KV-cache projection: K/V for a block from an activation window.
# X is [rows, 64]; the controller uses rows=16 for prefill and rows=1 for a
# single decode token. Outputs K and V are [rows, 64] in the same order.
IN X AS F:HW
IN WK AS F:HW
IN WV AS F:HW
IN R1 AS F:SEQ
N1 = RMSNORM(X, R1)
K = MATMUL(N1, WK)
V = MATMUL(N1, WV)
