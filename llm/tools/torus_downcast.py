#!/usr/bin/env python3
"""Downcasting a 4-torus: slice (exact) vs projection (2-D hole count).

T^4 = (S^1)^4. Two different "downcasts":

  - SLICE: fix circles one at a time -> T^3, T^2, S^1, point. This is exact; the
    first Betti number is b1 = 4,3,2,1,0.
  - PROJECT: PCA down to 2-D. A linear projection of a torus is not a torus; it can
    fill in and lose cycles. We count components and holes of the 2-D occupancy.

Only the 2-D projection gets a numerical topology here (no homology library is
installed); the slice chain is exact mathematics.

    python llm/tools/torus_downcast.py
"""
from __future__ import annotations

import json

import numpy as np


def sample_torus(n_circles, n_points, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, size=(n_points, n_circles))
    pts = []
    for k in range(n_circles):
        pts.append(np.cos(th[:, k])); pts.append(np.sin(th[:, k]))
    return np.stack(pts, axis=1), th


def components_and_holes(Y, bins=70, dilate=2):
    x, y = Y[:, 0], Y[:, 1]
    rngx = x.max() - x.min() + 1e-9
    rngy = y.max() - y.min() + 1e-9
    ix = ((x - x.min()) / rngx * (bins - 1)).astype(int)
    iy = ((y - y.min()) / rngy * (bins - 1)).astype(int)
    occ = np.zeros((bins, bins), bool)
    occ[ix, iy] = True
    for _ in range(dilate):
        occ = occ | np.roll(occ, 1, 0) | np.roll(occ, -1, 0) | np.roll(occ, 1, 1) | np.roll(occ, -1, 1)

    # foreground components
    def flood(mask):
        seen = np.zeros_like(mask)
        comps = 0
        for i in range(mask.shape[0]):
            for j in range(mask.shape[1]):
                if mask[i, j] and not seen[i, j]:
                    comps += 1
                    stack = [(i, j)]; seen[i, j] = True
                    while stack:
                        a, b = stack.pop()
                        for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            na, nb = a + da, b + db
                            if 0 <= na < mask.shape[0] and 0 <= nb < mask.shape[1] and mask[na, nb] and not seen[na, nb]:
                                seen[na, nb] = True; stack.append((na, nb))
        return comps

    fg = flood(occ)
    free = ~occ
    # background components not touching the border = holes
    lab = np.zeros_like(free, dtype=int)
    holes = 0
    for i in range(bins):
        for j in range(bins):
            if free[i, j] and lab[i, j] == 0:
                stack = [(i, j)]; lab[i, j] = 1; touch = False; cells = []
                while stack:
                    a, b = stack.pop(); cells.append((a, b))
                    if a in (0, bins - 1) or b in (0, bins - 1):
                        touch = True
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        na, nb = a + da, b + db
                        if 0 <= na < bins and 0 <= nb < bins and free[na, nb] and lab[na, nb] == 0:
                            lab[na, nb] = 1; stack.append((na, nb))
                if not touch and len(cells) > 4:
                    holes += 1
    return {"components": int(fg), "holes": int(holes)}


def main() -> int:
    N = 1500
    X4, th = sample_torus(4, N, seed=0)

    slice_chain = {"T^4": 4, "T^3": 3, "T^2": 2, "S^1": 1, "point": 0}

    Xc = X4 - X4.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    proj2 = Xc @ Vt[:2].T
    p2 = components_and_holes(proj2)
    proj1 = Xc @ Vt[:1].T
    p1 = components_and_holes(np.concatenate([proj1, np.zeros_like(proj1)], axis=1))

    out = {
        "n_points": N,
        "slice_chain_b1": slice_chain,
        "pca_top2_variance": [float(var[0]), float(var[1])],
        "pca_2d": p2,
        "pca_1d": p1,
        "note": "slice b1 is exact; the 2-D projection is a grid estimate (bins=70). A projection is not a slice.",
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
