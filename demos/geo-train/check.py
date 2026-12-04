#!/usr/bin/env python3
"""Assert the two smoke runs learned what they were supposed to."""
import json
import sys

import numpy as np

tmp = sys.argv[1]


def load(name):
    s = json.load(open(f"{tmp}/{name}"))["streams"]
    return {k: np.array(v["data"], dtype=np.float64).reshape(v["shape"])
            for k, v in s.items()}


W = np.fromfile(f"{tmp}/linreg/out/W.f32", dtype=np.float32).reshape(3, 2)
W_true = np.load(f"{tmp}/linreg/W_true.npy")
err = float(np.abs(W - W_true).max())
assert err < 1e-3, f"linreg did not recover W_true: max err {err}"

W = np.fromfile(f"{tmp}/cls/out/W.f32", dtype=np.float32).reshape(2, 2)
accs = []
for split in ("train", "val"):
    d = load(f"cls/{split}.json")
    z = d["X"] @ W
    z -= z.max(axis=1, keepdims=True)
    s = np.exp(z)
    s /= s.sum(axis=1, keepdims=True)
    accs.append(float((s.argmax(1) == d["T"].argmax(1)).mean()))
assert min(accs) == 1.0, f"cls did not separate: acc {accs}"

print(f"PASS linreg max|W-W_true| = {err:.3e}")
print(f"PASS cls acc train/val = {accs[0]:.3f}/{accs[1]:.3f}")
