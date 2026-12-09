#!/usr/bin/env python3
"""Micro-LLM frame testbed.

A tiny transformer trained on a synthetic language whose factors are known by
construction: a 2x2 of sentiment (pos/neg) x formality (formal/informal). The
model reads a marker and must predict the 2x2 cell; we then run the frame
battery on its final residual stream and, crucially, *steer* that stream with
the recovered directions to test whether the frame is a causal control knob.

Three data regimes isolate the confound seen on Qwen:

  fixed       one token per cell (the v1 template: no marker diversity)
  fused       many single-token synonyms per cell (marker diversity, but the
              token is entangled: it carries both factors)
  factorized  marker = (prefix carries formality) + (stem carries sentiment),
              many each; cells are compositions (the v2 structure)

For each regime the model is trained to classify the cell from held-out-content
sentences. We report:

  battery    transfer (held-out sign), content same/other, cross-frame sign,
             residual cross after removing the first shared direction
  causal     P(steer v_sent -> sentiment flips and formality stays),
             P(steer v_form -> formality flips and sentiment stays),
             the cross terms, a random-direction control, and the sum steering
             to the both-flipped cell

Everything is a measurement with thresholds declared before the run; the point
is whether the battery's specificity predicts causal specificity.

    python llm/micro/micro_frame.py --regime factorized --out target/micro
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

CELLS = ["PF", "PI", "NF", "NI"]           # cell = 2*sent + form


def cell_of(sent: int, form: int) -> int:
    return 2 * sent + form


def flip_sent(c: int) -> int:
    return c ^ 2


def flip_form(c: int) -> int:
    return c ^ 1


def flip_both(c: int) -> int:
    return c ^ 3


# --- vocabulary -------------------------------------------------------------

BOS, THE, DOT, M = "<bos>", "the", ".", "<m>"
LABELS = ["[PF]", "[PI]", "[NF]", "[NI]"]
NOUNS = ["meeting", "package", "report", "garden", "coffee", "store", "project",
         "room", "soup", "car", "test", "movie", "letter", "phone", "river",
         "plan", "door", "book", "concert", "train"]
VERBS = ["starts", "arrives", "looks", "tastes", "seems", "runs", "feels",
         "sounds", "works", "moves"]
PREPS = ["on", "at", "near", "by", "in"]
PLACES = ["street", "office", "table", "corner", "station", "avenue", "porch"]

# factorized marker: prefix -> formality, stem -> sentiment
FORMAL_PREFIX = ["very", "quite", "rather", "most", "highly", "truly"]
INFORMAL_PREFIX = ["kinda", "pretty", "super", "real", "way", "sorta"]
POS_STEM = ["good", "great", "nice", "fine", "lovely", "pleasant", "wonderful", "decent"]
NEG_STEM = ["bad", "awful", "poor", "dull", "nasty", "grim", "terrible", "lousy"]

# fused marker: one token per cell, synonyms
FUSED = {
    0: ["excellent", "superb", "commendable", "admirable", "splendid", "stellar"],
    1: ["great", "awesome", "cool", "sweet", "lovely", "fun"],
    2: ["deplorable", "unacceptable", "regrettable", "inadequate", "dismal", "sorry"],
    3: ["bad", "awful", "lousy", "terrible", "crappy", "meh"],
}
FIXED = {c: [FUSED[c][0]] for c in range(4)}


def build_vocab():
    words = [BOS, THE, DOT, M] + LABELS
    words += NOUNS + VERBS + PREPS + PLACES
    words += FORMAL_PREFIX + INFORMAL_PREFIX + POS_STEM + NEG_STEM
    for c in range(4):
        words += FUSED[c]
    # stable de-dup, preserve order
    seen, vocab = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            vocab.append(w)
    return vocab


VOCAB = build_vocab()
W2I = {w: i for i, w in enumerate(VOCAB)}
CELL_TO_LABEL = torch.tensor([W2I[l] for l in LABELS])   # cell 0..3 -> label token id


def content_pool(seed: int):
    rng = np.random.default_rng(seed)
    combos = [(n, v, p, pl) for n in NOUNS for v in VERBS for p in PREPS for pl in PLACES]
    rng.shuffle(combos)
    return combos


def marker_for(regime: str, cell: int, rng) -> tuple[str, str]:
    if regime == "factorized":
        form = cell & 1
        sent = cell >> 1
        pref = rng.choice(INFORMAL_PREFIX if form else FORMAL_PREFIX)
        stem = rng.choice(NEG_STEM if sent else POS_STEM)
        return str(pref), str(stem)
    pool = FIXED[cell] if regime == "fixed" else FUSED[cell]
    return str(rng.choice(pool)), M


def make_split(regime: str, n_train_content: int, n_test_content: int, seed: int):
    rng = np.random.default_rng(seed)
    combos = content_pool(seed + 1)
    train_c = combos[:n_train_content]
    test_c = combos[n_train_content:n_train_content + n_test_content]

    def encode(content_list):
        ids, cells, cids = [], [], []
        for ci, (noun, verb, prep, place) in enumerate(content_list):
            for cell in range(4):
                m1, m2 = marker_for(regime, cell, rng)
                seq = [BOS, m1, m2, THE, noun, verb, prep, THE, place, DOT, LABELS[cell]]
                ids.append([W2I[w] for w in seq])
                cells.append(cell)
                cids.append(ci)
        return (torch.tensor(ids, dtype=torch.long), torch.tensor(cells, dtype=torch.long),
                torch.tensor(cids, dtype=torch.long))

    return encode(train_c), encode(test_c)


# --- model ------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, d, nh, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nh, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, d=128, nlayer=3, nh=4, ff=256, ctx=11):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, nh, ff) for _ in range(nlayer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.ctx = ctx

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return x                                  # residual stream (B, T, d)

    def logits_from(self, h):
        return self.head(self.ln_f(h))


READOUT = 9   # index of "."; its residual predicts the label token at index 10


def train(regime, data, steps=1500, batch=256, lr=1e-3, device="cuda", seed=0):
    torch.manual_seed(seed)
    model = TinyGPT(len(VOCAB)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    ids, cells, _ = data
    n = len(ids)
    model.train()
    for step in range(steps):
        sel = torch.randint(0, n, (batch,))
        xb = ids[sel].to(device)
        yb = CELL_TO_LABEL[cells[sel]].to(device)
        h = model(xb)[:, READOUT]
        logits = model.logits_from(h)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def hidden(model, data, device="cuda"):
    ids, cells, cids = data
    hs = []
    for i in range(0, len(ids), 512):
        xb = ids[i:i + 512].to(device)
        hs.append(model(xb)[:, READOUT].cpu())
    return torch.cat(hs), cells, cids


# --- battery ----------------------------------------------------------------

def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def battery(Htr, ctr, Hte, cte, n_tr_content):
    Htr, Hte = Htr.numpy().astype(np.float64), Hte.numpy().astype(np.float64)
    ctr, cte = ctr.numpy(), cte.numpy()
    A = Htr.reshape(n_tr_content, 4, -1)     # content x cell x d
    B = Hte.reshape(len(Hte) // 4, 4, -1)

    # directions marginalising the other factor
    v_sent = unit(((A[:, 0] - A[:, 2]) + (A[:, 1] - A[:, 3])).mean(axis=0))
    v_form = unit(((A[:, 0] - A[:, 1]) + (A[:, 2] - A[:, 3])).mean(axis=0))

    def sign_on(v, diffs):
        return float(np.mean([v @ d > 0 for d in diffs]))

    sent_diffs = list((B[:, 0] - B[:, 2])) + list((B[:, 1] - B[:, 3]))
    form_diffs = list((B[:, 0] - B[:, 1])) + list((B[:, 2] - B[:, 3]))
    transfer_sent = sign_on(v_sent, sent_diffs)
    transfer_form = sign_on(v_form, form_diffs)
    cross_sent_on_form = sign_on(v_sent, form_diffs)
    cross_form_on_sent = sign_on(v_form, sent_diffs)

    def content_stats(v, pairs):
        same, other = [], []
        pos = [p[0] for p in pairs]
        neg = [p[1] for p in pairs]
        for i in range(len(pairs)):
            a = pos[i] - (pos[i] @ v) * v
            b = neg[i] - (neg[i] @ v) * v
            same.append(cos(a, b))
            for j in range(len(pairs)):
                if j != i:
                    c = neg[j] - (neg[j] @ v) * v
                    other.append(cos(a, c))
        return float(np.mean(same)), float(np.mean(other))

    sent_pairs = [(B[i, 0], B[i, 2]) for i in range(len(B))] + [(B[i, 1], B[i, 3]) for i in range(len(B))]
    form_pairs = [(B[i, 0], B[i, 1]) for i in range(len(B))] + [(B[i, 2], B[i, 3]) for i in range(len(B))]
    cs_same, cs_other = content_stats(v_sent, sent_pairs)
    cf_same, cf_other = content_stats(v_form, form_pairs)

    # residual after removing the first shared direction of the two frames
    D = np.stack([v_sent, v_form])
    _, _, Vt = np.linalg.svd(D)
    shared = unit(Vt[0])
    r_sent = unit(v_sent - (v_sent @ shared) * shared)
    r_form = unit(v_form - (v_form @ shared) * shared)
    res_sign_sent = sign_on(r_sent, sent_diffs)
    res_sign_form = sign_on(r_form, form_diffs)
    res_cross_sent = sign_on(r_sent, form_diffs)
    res_cross_form = sign_on(r_form, sent_diffs)

    return {
        "v_sent": v_sent, "v_form": v_form,
        "transfer_sent": transfer_sent, "transfer_form": transfer_form,
        "content_sent": [cs_same, cs_other], "content_form": [cf_same, cf_other],
        "cross_sent_on_form": cross_sent_on_form, "cross_form_on_sent": cross_form_on_sent,
        "residual_sign_sent": res_sign_sent, "residual_sign_form": res_sign_form,
        "residual_cross_sent": res_cross_sent, "residual_cross_form": res_cross_form,
        "cos_v_sent_v_form": cos(v_sent, v_form),
    }


# --- causal steering --------------------------------------------------------

LABEL_IDS = CELL_TO_LABEL


@torch.no_grad()
def steer(model, H, cells, v, alpha_scale, device="cuda"):
    """Add alpha_scale * ||H|| * v to the readout residual and decode the cell."""
    H = H.to(device)
    v = torch.tensor(v, dtype=H.dtype, device=device)
    scale = H.norm(dim=1, keepdim=True).mean()
    h2 = H + alpha_scale * scale * v[None]
    logits = model.logits_from(h2)
    label_logits = logits[:, LABEL_IDS.to(device)]
    return label_logits.argmax(dim=1).cpu()


def causal(model, Hte, cte, bat, alphas=(1.0, 2.0, 4.0, 8.0), seed=0):
    cells = cte
    base = steer(model, Hte, cells, np.zeros(Hte.shape[1]), 0.0)   # no-op
    correct = base == cells
    rng = np.random.default_rng(seed)
    rand = rng.standard_normal(Hte.shape[1])
    rand = rand / np.linalg.norm(rand)
    dirs = {
        "sent": bat["v_sent"], "form": bat["v_form"],
        "sum": unit(bat["v_sent"] + bat["v_form"]), "random": rand,
    }
    out = {"base_accuracy": float(correct.float().mean()), "alphas": list(alphas),
           "sweep": {}, "transitions": {}}
    m = correct
    cm = cells[m].numpy()
    neg = cm >= 2
    pos = ~neg
    inf = (cm & 1) == 1
    form = ~inf
    for alpha in alphas:
        row = {}
        trans = {}
        for name, v in dirs.items():
            pred = steer(model, Hte, cells, v, alpha)
            pn = pred[m].numpy()
            row[name] = {
                "sent_flip": float((pred[m] == torch.tensor([flip_sent(int(c)) for c in cells[m]])).float().mean()),
                "form_flip": float((pred[m] == torch.tensor([flip_form(int(c)) for c in cells[m]])).float().mean()),
                "both_flip": float((pred[m] == torch.tensor([flip_both(int(c)) for c in cells[m]])).float().mean()),
                "unchanged": float((pred[m] == cells[m]).float().mean()),
                # +v_sent: do neg samples cross to a pos cell, and is formality kept?
                "neg_to_pos": float((pn[neg] < 2).mean()) if neg.any() else 0.0,
                "form_kept_under_sent": float((pn[neg] == (cm[neg] ^ 2)).mean()) if neg.any() else 0.0,
                "pos_stayed": float((pn[pos] < 2).mean()) if pos.any() else 0.0,
                # +v_form: do informal samples cross to a formal cell, sentiment kept?
                "inf_to_formal": float(((pn[inf] & 1) == 0).mean()) if inf.any() else 0.0,
                "sent_kept_under_form": float((pn[inf] == (cm[inf] ^ 1)).mean()) if inf.any() else 0.0,
                "formal_stayed": float(((pn[form] & 1) == 0).mean()) if form.any() else 0.0,
            }
            mat = np.zeros((4, 4), dtype=int)
            for t, p in zip(cells[m].tolist(), pred[m].tolist()):
                mat[t, p] += 1
            trans[name] = mat.tolist()
        out["sweep"][str(alpha)] = row
        out["transitions"][str(alpha)] = trans
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regime", choices=["fixed", "fused", "factorized"], default="factorized")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--train-content", type=int, default=1200)
    ap.add_argument("--test-content", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "micro"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tr, te = make_split(a.regime, a.train_content, a.test_content, seed=a.seed)
    model = train(a.regime, tr, steps=a.steps, device=a.device, seed=a.seed)
    Htr, ctr, _ = hidden(model, tr, a.device)
    Hte, cte, _ = hidden(model, te, a.device)

    bat = battery(Htr, ctr, Hte, cte, a.train_content)
    caus = causal(model, Hte, cte, bat, seed=a.seed)
    result = {
        "regime": a.regime, "model": "TinyGPT d128 L3 h4 ff256", "seed": a.seed,
        "train_content": a.train_content, "test_content": a.test_content,
        "steps": a.steps,
        "battery": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bat.items()},
        "causal": caus,
    }
    (out / f"micro_{a.regime}_s{a.seed}.json").write_text(json.dumps(result, indent=2))

    b = bat
    print(f"== {a.regime} ==")
    print(f"base acc            {caus['base_accuracy']:.3f}")
    print(f"transfer sent/form  {b['transfer_sent']:.2f} / {b['transfer_form']:.2f}")
    print(f"content sent        {b['content_sent'][0]:.3f}/{b['content_sent'][1]:.3f}")
    print(f"content form        {b['content_form'][0]:.3f}/{b['content_form'][1]:.3f}")
    print(f"cross sent_on_form  {b['cross_sent_on_form']:.2f}   form_on_sent {b['cross_form_on_sent']:.2f}")
    print(f"cos(v_sent,v_form)  {b['cos_v_sent_v_form']:.3f}")
    print("causal sweep (sent_flip / form_flip), only correctly classified:")
    for alpha, row in caus["sweep"].items():
        print(f"  alpha={alpha:>4s}  sent {row['sent']['sent_flip']:.2f}/{row['sent']['form_flip']:.2f}"
              f"   form {row['form']['sent_flip']:.2f}/{row['form']['form_flip']:.2f}"
              f"   sum-both {row['sum']['both_flip']:.2f}   rand {row['random']['sent_flip']:.2f}/{row['random']['form_flip']:.2f}")
    if "2.0" in caus["transitions"]:
        print("  +v_sent transition at alpha=2 (rows true PF PI NF NI, cols pred):")
        for i, r in enumerate(caus["transitions"]["2.0"]["sent"]):
            print(f"    {CELLS[i]}: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
