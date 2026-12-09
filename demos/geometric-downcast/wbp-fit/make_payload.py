#!/usr/bin/env python3
"""Write train/val payloads + an exact-shape interact listing for jotnar-fit.

Features JSON: {"F":[...], "S":[...], "T":[...]}.
Emits  outdir/interact3_n.asm  with shape [n,1] (no zero padding -> no loss dilution),
then train.json / val.json for that n. Params A,B,C start at 0.

    python make_payload.py features.json outdir
"""
import json
import os
import sys

import numpy as np

feat = json.load(open(sys.argv[1]))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
F = np.asarray(feat["F"], dtype=np.float64).reshape(-1, 1)
S = np.asarray(feat["S"], dtype=np.float64).reshape(-1, 1)
T = np.asarray(feat["T"], dtype=np.float64).reshape(-1, 1)
n = len(F)

listing = f"""IN F AS F:[{n},1]
IN S AS F:[{n},1]
IN T AS F:[{n},1]
IN A AS F:[1,1]
IN B AS F:[1,1]
IN C AS F:[1,1]
FA = MATMUL(F, A)
SB = MATMUL(S, B)
FS = MUL(F, S)
FSC = MATMUL(FS, C)
P = ADD(ADD(FA, SB), FSC)
D = SUB(P, T)
L = MUL(D, D)
"""
open(os.path.join(out, "interact3_n.asm"), "w").write(listing)


def payload(arrays):
    return {"streams": {k: {"kind": "F64", "shape": list(v.shape), "data": v.reshape(-1).tolist()}
                        for k, v in arrays.items()}}


split = max(1, int(round(0.7 * n)))
init = {"A": np.zeros((1, 1)), "B": np.zeros((1, 1)), "C": np.zeros((1, 1))}
json.dump(payload({"F": F[:split], "S": S[:split], "T": T[:split], **init}),
          open(os.path.join(out, "train.json"), "w"))
json.dump(payload({"F": F[split:], "S": S[split:], "T": T[split:], **init}),
          open(os.path.join(out, "val.json"), "w"))
print("wrote", n, "rows ->", out)
