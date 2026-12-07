#!/usr/bin/env python3
"""Shape-first corpus capture for Qwen2-7B.

Captures the pre-norm output of every decoder layer for a small mixed corpus,
so the yarn-ball profile (intrinsic dimension, section/gauge, concept
discriminant) can be measured per layer.  Exploratory acceptance lane:
bf16 GPU forward, not a certificate, no contract change.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_ap = argparse.ArgumentParser()
_ap.add_argument("--dtype", default="fp16", choices=["bf16", "fp16"])
_ap.add_argument("--out", default="/tmp/opencode/shape_atlas_fp16")
_a = _ap.parse_args()
OUT = _a.out
DTYPE = torch.float16 if _a.dtype == "fp16" else torch.bfloat16
os.makedirs(OUT, exist_ok=True)

T = 16          # window length for general text
N_WIN = 96      # general windows
SEED = 20261202
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- corpus
def text_files():
    paths = []
    for root in ("manual", "showcase", "certificates"):
        for dp, _, fs in os.walk(os.path.join(REPO, root)):
            for f in fs:
                if f.endswith((".md", ".asm", ".txt")):
                    paths.append(os.path.join(dp, f))
    for dp, _, fs in os.walk(os.path.join(REPO, "src")):
        for f in fs:
            if f.endswith(".rs"):
                paths.append(os.path.join(dp, f))
    return sorted(paths)

SYNTH = [
    "The quick brown fox jumps over the lazy dog.",
    "A journey of a thousand miles begins with a single step.",
    "In the beginning there was a single strand of light.",
    "The river cut through the valley and carried the stones away.",
    "She opened the book and read the first line aloud.",
    "The machine learned to see the shape of the world.",
    "On Tuesday the market was full of fruit and noise.",
    "A small green bird landed on the windowsill.",
    "The theorem states that every bounded sequence has a convergent subsequence.",
    "Let x be a real number greater than zero.",
    "If the matrix is invertible then the map is injective.",
    "The derivative of the composition is the product of the derivatives.",
    "The electric field lines point away from a positive charge.",
    "Entropy increases in an isolated system.",
    "The cell divides and copies its genetic material.",
    "Photosynthesis converts light into chemical energy.",
    "The function returns the sum of the two arguments.",
    "for i in range(n): total += values[i]",
    "def solve(board): return backtrack(board, 0, 0)",
    "SELECT name FROM users WHERE age > 18 ORDER BY name;",
    "The server reads the request and writes a response.",
    "A queue is a first in first out data structure.",
    "The cache stores the encoded weights once.",
    "Determinism means the same input gives the same output.",
    "The discriminant is the determinant of the Gram matrix.",
    "Two strands are independent exactly when the discriminant is positive.",
    "When the discriminant vanishes the representation has a gauge line.",
    "The section is the part of the edit orthogonal to the stream.",
    "A frame supplies both the metric and the readout.",
    "The test compares the artifact against the reference byte by byte.",
    "The certificate names what it does not prove.",
    "The exponent is a rung on a logarithmic ladder.",
    "The mantissa is a binary residual inside the rung.",
    "The root of the quadratic is the kernel of the linear map.",
    "The null cone has two real lightlike directions.",
    "The atlas has one row for each frame and one column for each concept.",
    "Paris is the capital of France.",
    "Tokyo is the capital of Japan.",
    "The Pacific is the largest ocean on Earth.",
    "Mount Everest is the highest mountain above sea level.",
    "The human heart has four chambers.",
    "Gold is a soft dense metal with a yellow color.",
    "The violin is a string instrument played with a bow.",
    "The novel begins in a small town by the sea.",
    "He walked into the room and closed the door behind him.",
    "The light faded and the stars appeared one by one.",
]

PAIRS = [
    ("The capital of France is", "The capital of Japan is"),
    ("The capital of Italy is", "The capital of Spain is"),
    ("The capital of Germany is", "The capital of Poland is"),
    ("The largest planet is", "The smallest planet is"),
    ("The color of the sky is", "The color of the grass is"),
    ("The opposite of hot is", "The opposite of cold is"),
    ("One plus one equals", "Two plus two equals"),
    ("The first letter is A", "The first letter is B"),
    ("The cat sat on the", "The dog sat on the"),
    ("Rome is in the country of", "Paris is in the country of"),
    ("Water is a liquid at", "Iron is a solid at"),
    ("The sun rises in the", "The sun sets in the"),
    ("A square has four", "A triangle has three"),
    ("The author of Hamlet is", "The author of Macbeth is"),
    ("The chemical symbol for gold is", "The chemical symbol for silver is"),
    ("The largest mammal is the", "The largest bird is the"),
    ("The freezing point of water is", "The boiling point of water is"),
    ("The first month of the year is", "The last month of the year is"),
    ("The square root of nine is", "The square root of sixteen is"),
    ("The opposite of north is", "The opposite of east is"),
    ("The currency of France is the", "The currency of Japan is the"),
    ("The longest river in Africa is the", "The longest river in Europe is the"),
    ("The light travels faster than", "The sound travels faster than"),
    ("A dozen contains twelve", "A score contains twenty"),
]

tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
tok.padding_side = "right"

seqs = []   # dicts: ids (list), source, seq_id, pair_id, side, diff_pos

def add_ids(ids, source, sid, pair_id=-1, side=-1, diff_pos=-1):
    seqs.append(dict(ids=ids, source=source, seq_id=sid, pair_id=pair_id,
                     side=side, diff_pos=diff_pos))

# general windows
files = text_files()
rng = random.Random(SEED)
wins = 0
for path in files:
    if wins >= N_WIN:
        break
    try:
        text = open(path, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < T + 1:
        continue
    starts = sorted(rng.sample(range(0, len(ids) - T), min(2, len(ids) - T)))
    for s in starts:
        add_ids(ids[s:s + T], "repo", wins)
        wins += 1
        if wins >= N_WIN:
            break

# synthetic prompts
for k, text in enumerate(SYNTH):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if 2 <= len(ids) <= 32:
        add_ids(ids, "synth", k)

# paired concept prompts (aligned length, one differing token)
pair_ok = 0
for k, (a, b) in enumerate(PAIRS):
    ia = tok(a, add_special_tokens=False)["input_ids"]
    ib = tok(b, add_special_tokens=False)["input_ids"]
    if len(ia) != len(ib) or len(ia) < 2:
        print(f"skip pair {k}: lengths {len(ia)}/{len(ib)}")
        continue
    diff = next((j for j in range(len(ia)) if ia[j] != ib[j]), -1)
    if diff < 0:
        print(f"skip pair {k}: identical")
        continue
    add_ids(ia, "pair", k, pair_id=pair_ok, side=0, diff_pos=diff)
    add_ids(ib, "pair", k, pair_id=pair_ok, side=1, diff_pos=diff)
    pair_ok += 1

print(f"sequences: {len(seqs)} (repo windows {wins}, synth {len(SYNTH)}, pairs {pair_ok})", flush=True)
maxlen = max(len(s["ids"]) for s in seqs)
print(f"max length {maxlen}", flush=True)

# ---------------------------------------------------------------- model
model = AutoModelForCausalLM.from_pretrained(
    SNAP, dtype=DTYPE, device_map="cuda", local_files_only=True
)
model.eval()

nl = len(model.model.layers)
pre = {}
model.model.norm.register_forward_pre_hook(
    lambda _m, inp: pre.__setitem__("x", inp[0].detach())
)

# ---------------------------------------------------------------- forward
B = 8
rows = []          # (layer arrays appended per batch)
meta = []
X0 = []
feats = [ [] for _ in range(nl) ]   # per-layer list of (n_tok, d) f32 numpy

with torch.no_grad():
    for st in range(0, len(seqs), B):
        batch = seqs[st:st + B]
        L = max(len(s["ids"]) for s in batch)
        input_ids = torch.zeros((len(batch), L), dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for r, s in enumerate(batch):
            input_ids[r, :len(s["ids"])] = torch.tensor(s["ids"])
            attn[r, :len(s["ids"])] = 1
        input_ids = input_ids.cuda(); attn = attn.cuda()
        out = model(input_ids=input_ids, attention_mask=attn,
                    output_hidden_states=True, use_cache=False)
        # hidden_states = [emb, layer0..layer26, post-norm]; layer27 pre-norm is pre["x"]
        hs = out.hidden_states
        if len(hs) != nl + 1:
            raise RuntimeError(f"expected {nl+1} hidden states, got {len(hs)}")
        for r, s in enumerate(batch):
            n = len(s["ids"])
            for p in range(n):
                meta.append(dict(source=s["source"], seq_id=s["seq_id"], pos=p,
                                 pair_id=s["pair_id"], side=s["side"],
                                 diff_pos=s["diff_pos"], tok=int(s["ids"][p])))
            X0.append(hs[0][r, :n].float().cpu().numpy())
            for i in range(nl - 1):
                feats[i].append(hs[i + 1][r, :n].float().cpu().numpy())
            feats[nl - 1].append(pre["x"][r, :n].float().cpu().numpy())
        del out, hs
        if (st // B) % 4 == 0:
            print(f"batch {st//B+1}/{(len(seqs)+B-1)//B}", flush=True)

N = sum(x.shape[0] for x in X0)
d = X0[0].shape[1]
print(f"tokens: {N}, d={d}, layers={nl}", flush=True)

X0a = np.concatenate(X0, 0).astype(np.float32)
H = np.empty((nl, N, d), dtype=np.float32)
for i in range(nl):
    H[i] = np.concatenate(feats[i], 0).astype(np.float32)

np.save(os.path.join(OUT, "X0.npy"), X0a)
np.save(os.path.join(OUT, "H.npy"), H)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"))
json.dump({"n_tokens": N, "d": d, "layers": nl, "dtype": f"{_a.dtype}->f32",
           "lane": "exploratory acceptance", "corpus": {
               "repo_windows": wins, "synthetic": len(SYNTH), "pairs": pair_ok}},
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(f"wrote {OUT}/H.npy {H.shape} ({H.nbytes/1e9:.2f} GB)", flush=True)
