#!/usr/bin/env python3
"""Horned-sphere bits: a Z2 holonomy register, exactly.

The prior SHAPE_UNTANGLE work measured a Z2 cocycle of isolated diabolical points
("horns"): a 2D frame comes back with a sign (-1) around a loop that encloses an
odd number of horns. The "bit" is that sign; a loop enclosing an even number has
sign +1. This is a register of Z2 holonomy classes, not an encoder of arbitrary
positions.

This toy makes it exact and checks it numerically:

  frame angle  phi(x) = 1/2 * sum_i atan2((x-p_i)_y, (x-p_i)_x)
  e1 = (cos phi, sin phi)

Around a closed loop, phi changes by pi * (number of enclosed horns), so the
frame returns with sign (-1)^(#enclosed). Two independent loops give two bits.

Run: python llm/tools/horned_bits.py
"""
from __future__ import annotations

import json
import numpy as np


def frame_angle(x, horns):
    return 0.5 * sum(np.arctan2(x[1] - p[1], x[0] - p[0]) for p in horns)


def loop_holonomy(center, radius, horns, n=2000):
    ts = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([center[0] + radius * np.cos(ts), center[1] + radius * np.sin(ts)], axis=1)
    phis = np.array([frame_angle(p, horns) for p in pts])
    # unwrap the frame angle along the loop
    d = np.diff(np.concatenate([phis, phis[:1]]))
    d = (d + np.pi / 2) % np.pi - np.pi / 2          # half-twist: mod pi
    total = float(np.sum(d))
    enclosed = int(round(total / np.pi))
    sign = (-1) ** (enclosed % 2)
    return {"total_half_twist": total, "enclosed_parity": enclosed % 2, "frame_sign": int(sign)}


def main() -> int:
    # three horns
    horns = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.5)]
    tests = {
        "loop around 1 horn":  loop_holonomy((1.0, 0.0), 0.4, horns),
        "loop around 2 horns": loop_holonomy((0.0, 0.0), 1.3, horns),
        "loop around 3 horns": loop_holonomy((0.0, 0.3), 1.8, horns),
        "loop around 0 horns": loop_holonomy((4.0, 4.0), 0.5, horns),
    }
    # two independent bits: loops around horn 1 and horn 3
    bits = {
        "bit_1 (loop horn 1)": int(loop_holonomy((1.0, 0.0), 0.3, horns)["frame_sign"] == -1),
        "bit_2 (loop horn 3)": int(loop_holonomy((0.0, 1.5), 0.3, horns)["frame_sign"] == -1),
        "bit_1+2 combined": int(loop_holonomy((0.5, 0.0), 1.0, horns)["frame_sign"] == -1),
    }
    out = {"horns": horns, "loops": tests, "register": bits,
           "note": "bit = parity of enclosed horns (Z2 holonomy); a rotation/loop flips it"}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
