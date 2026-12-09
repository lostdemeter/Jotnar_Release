#!/usr/bin/env python3
"""Readout-sees-the-twist: is the Z2 frame sign behavioral?

Prior work found a Z2 cocycle of diabolical points in the top-2 hidden-state frame.
This asks whether the readout sees it.

Setup (Qwen2.5-Coder-1.5B-Instruct, layer L, one prompt, last token):
  - perturb the last-token input embedding in a 2D plane (u, v) over a grid;
  - collect the final hidden state H and the readout gap (code-vs-prose logits);
  - local top-2 frame from a 3x3 neighborhood; find the horn (min sigma2-sigma3);
  - walk a small loop around the horn; product of frame-overlap signs = Z2 sign;
  - readout parity = parity of gap sign changes around the loop.

If the readout sees the twist, frame sign -1 should co-occur with an odd readout
parity.

    python llm/tools/readout_twist.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HE = "/tmp/opencode/humaneval.jsonl"
CODE_TXT = (" def", "```", " import")
PROSE_TXT = (" The", " To", " Here", " Sure")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--grid", type=int, default=15)
    ap.add_argument("--loop", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "readout-twist"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    emb = model.get_input_embeddings()

    # one held-out task
    task = None
    for line in Path(HE).read_text().splitlines():
        it = json.loads(line)
        m = re.search(r'"""(.*?)"""', it["prompt"], re.S)
        if m and len(m.group(1)) > 20:
            task = m.group(1).strip()[:300]
            break
    prompt = f"Write a Python function for this task:\n{task}\n\nCode:\n"
    ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
    with torch.no_grad():
        E0 = emb(ids)[0].float()                       # (T, d)
    d = E0.shape[-1]
    rng = np.random.default_rng(0)
    u = unit(rng.standard_normal(d)); v = unit(rng.standard_normal(d))
    scale = float(E0.norm(dim=1).mean()) * 0.6

    code_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in CODE_TXT]
    prose_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in PROSE_TXT]

    @torch.no_grad()
    def probe(s, t):
        Emb = E0.clone()
        Emb[-1] = Emb[-1] + scale * (s * torch.tensor(u, device=a.device, dtype=torch.float32)
                                     + t * torch.tensor(v, device=a.device, dtype=torch.float32))
        att = torch.ones((1, Emb.shape[0]), device=a.device, dtype=torch.long)
        o = model(inputs_embeds=Emb[None].to(torch.bfloat16), attention_mask=att, output_hidden_states=True)
        h = o.hidden_states[L][0, -1].float()
        lg = o.logits[0, -1].float()
        gap = float(max(lg[i] for i in code_toks) - max(lg[i] for i in prose_toks))
        return h.cpu().numpy(), gap

    N = a.grid
    xs = np.linspace(-1.0, 1.0, N)
    H = np.zeros((N, N, d)); G = np.zeros((N, N))
    for i, s in enumerate(xs):
        for j, t in enumerate(xs):
            H[i, j], G[i, j] = probe(s, t)

    def frame_at(i, j):
        nb = H[max(0, i - 1):i + 2, max(0, j - 1):j + 2].reshape(-1, d)
        nb = nb - nb.mean(0)
        _, S, Vt = np.linalg.svd(nb, full_matrices=False)
        gap23 = float(S[1] - S[2]) if len(S) > 2 else 0.0
        return Vt[:2], gap23

    # find the horn: smallest sigma2-sigma3
    best = (1e9, 1, 1)
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            _, g = frame_at(i, j)
            if g < best[0]:
                best = (g, i, j)
    horn_gap, hi, hj = best

    # loop around the horn (in grid coordinates)
    cx, cy = xs[hi], xs[hj]
    radius = 1.5 * (xs[1] - xs[0])
    thetas = np.linspace(0, 2 * np.pi, a.loop, endpoint=False)
    loopH, loopG = [], []
    for th in thetas:
        loopH.append(probe(cx + radius * np.cos(th), cy + radius * np.sin(th)))
    loopH = np.array([x[0] for x in loopH]); loopG = np.array([x[1] for x in loopH])

    # moving 2-frame along the loop
    frames = []
    for k in range(a.loop):
        nb = np.stack([loopH[(k - 1) % a.loop], loopH[k], loopH[(k + 1) % a.loop]])
        nb = nb - nb.mean(0)
        _, _, Vt = np.linalg.svd(nb, full_matrices=False)
        frames.append(Vt[:2])
    signs = []
    for k in range(a.loop):
        M = frames[k] @ frames[(k + 1) % a.loop].T
        signs.append(1 if np.linalg.det(M) > 0 else -1)
    frame_sign = int(np.prod(signs))

    # readout parity: sign changes around the loop
    signs_g = np.sign(loopG - np.median(loopG))
    changes = int(np.sum(signs_g != np.roll(signs_g, 1)))
    readout_parity = changes % 2

    result = {
        "model": a.model, "layer": L, "grid": N, "loop": a.loop,
        "horn_gap23": horn_gap, "horn_grid": [int(hi), int(hj)],
        "frame_sign": frame_sign, "readout_parity": readout_parity,
        "gap_range": [float(loopG.min()), float(loopG.max())],
        "note": "frame_sign=-1 means a Z2 twist; readout_parity=1 means it flips. Co-vary if both are the same.",
    }
    (out / f"twist_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
