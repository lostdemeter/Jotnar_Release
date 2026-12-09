#!/usr/bin/env python3
"""Write train/val payloads for interact3.asm from a features JSON.

Features JSON: {"F":[...], "S":[...], "T":[...]} (lists, length <= 64).
Pads to 64 rows. Params A,B,C init to 0.0 (a linear-probability readout fit by jotnar-fit).

    python make_payload.py features.json outdir
"""
import json
import os
import sys

import numpy as np

feat = json.load(open(sys.argv[1]))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
n = 64


def col(x):
    a = np.zeros((n, 1), dtype=np.float64)
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    a[:len(v), 0] = v
    return a


def payload(arrays):
    return {"streams": {k: {"kind": "F64", "shape": list(v.shape), "data": v.reshape(-1).tolist()}
                        for k, v in arrays.items()}}


F, S, T = col(feat["F"]), col(feat["S"]), col(feat["T"])
split = max(1, int(round(0.7 * len(feat["F"]))))
init = {"A": np.zeros((1, 1)), "B": np.zeros((1, 1)), "C": np.zeros((1, 1))}
json.dump(payload({"F": F[:split], "S": S[:split], "T": T[:split], **init}),
          open(os.path.join(out, "train.json"), "w"))
json.dump(payload({"F": F[split:], "S": S[split:], "T": T[split:], **init}),
          open(os.path.join(out, "val.json"), "w"))
print("wrote", out)
