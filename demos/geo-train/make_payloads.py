#!/usr/bin/env python3
"""Write F64 payloads for the `jotnar-fit` smoke demo.

Two problems, both trained by the interpreter's VJP + host Adam:

  linreg  recover a known 3x2 matrix from (X, Y) pairs
  cls     two-blob classification through SOFTMAX, targets are one-hot
"""
import json
import os
import sys

import numpy as np

out = sys.argv[1]
os.makedirs(os.path.join(out, "linreg"), exist_ok=True)
os.makedirs(os.path.join(out, "cls"), exist_ok=True)


def payload(arrays):
    return {"streams": {
        k: {"kind": "F64", "shape": list(v.shape), "data": v.reshape(-1).tolist()}
        for k, v in arrays.items()
    }}


# --- linear regression -----------------------------------------------------
W_TRUE = np.array([[1.5, -0.5], [0.25, 2.0], [-1.0, 0.75]])
W_INIT = np.random.default_rng(0).normal(0, 0.1, (3, 2))


def pairs(n, seed):
    r = np.random.default_rng(seed)
    X = r.normal(0, 1, (n, 3))
    return X, X @ W_TRUE


Xt, Yt = pairs(64, 1)
Xv, Yv = pairs(64, 2)
json.dump(payload({"X": Xt, "Y": Yt, "W": W_INIT}),
          open(os.path.join(out, "linreg", "train.json"), "w"))
json.dump(payload({"X": Xv, "Y": Yv, "W": W_INIT}),
          open(os.path.join(out, "linreg", "val.json"), "w"))
np.save(os.path.join(out, "linreg", "W_true.npy"), W_TRUE)

# --- classification --------------------------------------------------------
def blob(n, mean, seed):
    return np.random.default_rng(seed).normal(mean, 0.35, (n, 2))


W = np.random.default_rng(7).normal(0, 0.1, (2, 2))
X = np.vstack([blob(40, (-1, -1), 1), blob(40, (1, 1), 2)])
T = np.vstack([np.tile([1.0, 0.0], (40, 1)), np.tile([0.0, 1.0], (40, 1))])
Xv = np.vstack([blob(20, (-1, -1), 3), blob(20, (1, 1), 4)])
Tv = np.vstack([np.tile([1.0, 0.0], (20, 1)), np.tile([0.0, 1.0], (20, 1))])
json.dump(payload({"X": X, "T": T, "W": W}),
          open(os.path.join(out, "cls", "train.json"), "w"))
json.dump(payload({"X": Xv, "T": Tv, "W": W}),
          open(os.path.join(out, "cls", "val.json"), "w"))
print("wrote payloads to", out)
