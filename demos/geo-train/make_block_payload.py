#!/usr/bin/env python3
"""Payloads for the tiny Qwen-shaped block in `block.asm`.

The target T is a fixed tensor; train and val use different X. The point is
that loss falls through RMSNORM + ROTARY + attention under `jotnar-fit`.
"""
import json
import os
import sys

import numpy as np

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)

SH, H = [3, 4], [4]
M = rng.normal(0, 0.5, (4, 4))
POS = np.array([0, 1, 2], dtype=np.int64)


def target(X):
    """A fixed map the block can realize: broadcast mean(RMSNORM(X)) @ M."""
    n = X / np.sqrt((X * X).mean(axis=1, keepdims=True) + 1e-5)
    row = n.mean(axis=0) @ M
    return np.tile(row, (X.shape[0], 1))


def init_w(seed):
    return np.random.default_rng(seed).normal(0, 0.15, (4, 4))


def payload(X):
    T = target(X)
    return {"streams": {
        "X": {"kind": "F64", "shape": [3, 4], "data": X.reshape(-1).tolist()},
        "LN": {"kind": "F64", "shape": H, "data": [1.0, 1.0, 1.0, 1.0]},
        "WQ": {"kind": "F64", "shape": [4, 4], "data": init_w(1).reshape(-1).tolist()},
        "WK": {"kind": "F64", "shape": [4, 4], "data": init_w(2).reshape(-1).tolist()},
        "WV": {"kind": "F64", "shape": [4, 4], "data": init_w(3).reshape(-1).tolist()},
        "WO": {"kind": "F64", "shape": [4, 4], "data": init_w(4).reshape(-1).tolist()},
        "POS": {"kind": "I64", "shape": [3], "data": POS.tolist()},
        "T": {"kind": "F64", "shape": [3, 4], "data": T.reshape(-1).tolist()},
    }}


json.dump(payload(rng.normal(0, 1, (3, 4))),
          open(os.path.join(out, "train.json"), "w"))
json.dump(payload(rng.normal(0, 1, (3, 4))),
          open(os.path.join(out, "val.json"), "w"))
print("wrote block payloads to", out)
