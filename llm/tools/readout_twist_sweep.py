#!/usr/bin/env python3
"""Sweep: does the readout see the Z2 frame twist?

Repeat the 2D input-plane experiment over several random planes (and optionally
layers); for each plane find the smallest sigma2-sigma3 (the horn), walk a loop
around it, and record (frame_sign, readout_parity). If the readout sees the
twist, frame -1 should co-occur with readout parity 1.

    python llm/tools/readout_twist_sweep.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --trials 8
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
    ap.add_argument("--layers", default="10,14,18")
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--grid", type=int, default=13)
    ap.add_argument("--loop", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "readout-twist"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in a.layers.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    emb = model.get_input_embeddings()

    task = None
    for line in Path(HE).read_text().splitlines():
        it = json.loads(line)
        m = re.search(r'"""(.*?)"""', it["prompt"], re.S)
        if m and len(m.group(1)) > 20:
            task = m.group(1).strip()[:300]; break
    prompt = f"Write a Python function for this task:\n{task}\n\nCode:\n"
    ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
    with torch.no_grad():
        E0 = emb(ids)[0].float()
    d = E0.shape[-1]
    scale = float(E0.norm(dim=1).mean()) * 0.6
    code_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in CODE_TXT]
    prose_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in PROSE_TXT]

    @torch.no_grad()
    def probe(s, t, u, v, L):
        Emb = E0.clone()
        Emb[-1] = Emb[-1] + scale * (s * torch.tensor(u, device=a.device, dtype=torch.float32)
                                     + t * torch.tensor(v, device=a.device, dtype=torch.float32))
        att = torch.ones((1, Emb.shape[0]), device=a.device, dtype=torch.long)
        o = model(inputs_embeds=Emb[None].to(torch.bfloat16), attention_mask=att, output_hidden_states=True)
        h = o.hidden_states[L][0, -1].float().cpu().numpy()
        lg = o.logits[0, -1].float()
        gap = float(max(lg[i] for i in code_toks) - max(lg[i] for i in prose_toks))
        return h, gap

    rng = np.random.default_rng(1)
    rows = []
    for L in layers:
        for trial in range(a.trials):
            u = unit(rng.standard_normal(d)); v = unit(rng.standard_normal(d))
            N = a.grid; xs = np.linspace(-1, 1, N)
            H = np.zeros((N, N, d)); G = np.zeros((N, N))
            for i, s in enumerate(xs):
                for j, t in enumerate(xs):
                    H[i, j], G[i, j] = probe(s, t, u, v, L)

            def gap23(i, j):
                nb = H[max(0, i - 1):i + 2, max(0, j - 1):j + 2].reshape(-1, d)
                nb = nb - nb.mean(0)
                S = np.linalg.svd(nb, full_matrices=False, compute_uv=False)
                return float(S[1] - S[2]) if len(S) > 2 else 0.0

            best = (1e9, 1, 1)
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    g = gap23(i, j)
                    if g < best[0]:
                        best = (g, i, j)
            hg, hi, hj = best
            cx, cy = xs[hi], xs[hj]
            r = 1.5 * (xs[1] - xs[0])
            loopH, loopG = [], []
            for th in np.linspace(0, 2 * np.pi, a.loop, endpoint=False):
                h, g = probe(cx + r * np.cos(th), cy + r * np.sin(th), u, v, L)
                loopH.append(h); loopG.append(g)
            loopH = np.array(loopH); loopG = np.array(loopG)
            frames = []
            for k in range(a.loop):
                nb = np.stack([loopH[(k - 1) % a.loop], loopH[k], loopH[(k + 1) % a.loop]])
                nb = nb - nb.mean(0)
                _, _, Vt = np.linalg.svd(nb, full_matrices=False)
                frames.append(Vt[:2])
            sgn = 1
            for k in range(a.loop):
                M = frames[k] @ frames[(k + 1) % a.loop].T
                sgn *= 1 if np.linalg.det(M) > 0 else -1
            gs = np.sign(loopG - np.median(loopG))
            parity = int(np.sum(gs != np.roll(gs, 1))) % 2
            rows.append({"layer": L, "trial": trial, "horn_gap23": hg, "frame_sign": int(sgn),
                         "readout_parity": parity, "gap_min": float(loopG.min()), "gap_max": float(loopG.max())})

    # contingency
    def frac(sign):
        sub = [r for r in rows if r["frame_sign"] == sign]
        return (len(sub), float(np.mean([r["readout_parity"] == 1 for r in sub])) if sub else None)
    npos, ppos = frac(1); nneg, pneg = frac(-1)
    result = {"model": a.model, "layers": layers, "trials": a.trials, "grid": a.grid,
              "rows": rows,
              "contingency": {"frame_+1": {"n": npos, "readout_parity1_frac": ppos},
                              "frame_-1": {"n": nneg, "readout_parity1_frac": pneg}},
              "note": "readout sees the twist if frame -1 has parity 1 more often than frame +1"}
    (out / f"twist_sweep_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("model", "layers", "trials", "grid", "contingency")}, indent=2))
    print("twists found:", [(r["layer"], r["trial"], round(r["horn_gap23"], 3), r["frame_sign"], r["readout_parity"]) for r in rows if r["frame_sign"] == -1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
