IN X AS F:[64,3]
IN Y AS F:[64,2]
IN W AS F:[3,2]
P = MATMUL(X, W)
D = SUB(P, Y)
L = MUL(D, D)
