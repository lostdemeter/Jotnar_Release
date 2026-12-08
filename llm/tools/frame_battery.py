#!/usr/bin/env python3
"""Frame battery: which contrasts are real frames on Qwen2.5-1.5B?

For each contrast (positive/negative pairs) estimate
    v = mean( h(positive) - h(negative) )
on a train split and test on HELD-OUT pairs:

  transfer  sign(v . (h+ - h-)) >= P0
  content   same-pair residual cosine >= C0 and > other-pair
  specific  cross-frame sign (v_f on frame g) <= P1

Sentence frames: sentiment, formality, politeness, tense, number, style
(Austen/terse vs plain, from the committed style run).
Word frames: EN/ZH gender/size/sentiment/plural (the TruthSpace pairs), with a
cross-lingual cosine as a measurement.

Outputs atlas.json, pairs.json, directions.npz and a markdown table.
Measurement, gated; no exact lane.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
P0, P1, C0 = 0.90, 0.60, 0.90
LAYERS = [8, 12, 14, 18, 22]
PRIMARY = 14

BASES = [
    "the meeting starts on time", "the package arrives tomorrow",
    "the train leaves at noon", "the report is ready",
    "the garden looks beautiful", "the children are playing outside",
    "the coffee is too hot", "the road is closed",
    "the letter arrived yesterday", "the concert begins at eight",
    "the store is open", "the weather is changing",
    "the book is on the table", "the phone is ringing",
    "the project is finished", "the river is rising",
    "the lights are on", "the door is open",
    "the soup is ready", "the car is parked outside",
    "the movie was long", "the test was difficult",
    "the room is quiet", "the plan is simple",
]
FORMAL_VERBS = [
    "send the report", "call the office", "review the draft",
    "confirm the booking", "join the meeting", "submit the form",
    "check the figures", "book the room", "sign the letter",
    "update the list", "print the pages", "arrange the chairs",
    "prepare the notes", "collect the keys", "return the call",
    "share the file", "fix the error", "order the supplies",
    "plan the schedule", "contact the client", "open the envelope",
    "close the account", "file the papers", "post the notice",
]
TENSE = [
    ("walk", "walked"), ("talk", "talked"), ("work", "worked"),
    ("look", "looked"), ("wait", "waited"), ("call", "called"),
    ("help", "helped"), ("play", "played"), ("watch", "watched"),
    ("listen", "listened"), ("clean", "cleaned"), ("cook", "cooked"),
    ("study", "studied"), ("visit", "visited"), ("ask", "asked"),
    ("answer", "answered"), ("open", "opened"), ("close", "closed"),
    ("start", "started"), ("finish", "finished"), ("carry", "carried"),
    ("follow", "followed"), ("return", "returned"), ("arrive", "arrived"),
]
NUMBER = [
    ("cat", "cats"), ("dog", "dogs"), ("book", "books"), ("cup", "cups"),
    ("chair", "chairs"), ("table", "tables"), ("key", "keys"),
    ("lamp", "lamps"), ("plate", "plates"), ("glass", "glasses"),
    ("box", "boxes"), ("hat", "hats"), ("pen", "pens"), ("bag", "bags"),
    ("shoe", "shoes"), ("door", "doors"), ("window", "windows"),
    ("flower", "flowers"), ("tree", "trees"), ("bird", "birds"),
    ("car", "cars"), ("bike", "bikes"), ("phone", "phones"),
    ("clock", "clocks"),
]

EN_GENDER = [("man", "woman"), ("king", "queen"), ("father", "mother"),
             ("son", "daughter"), ("boy", "girl"), ("husband", "wife"),
             ("uncle", "aunt"), ("prince", "princess"), ("brother", "sister"),
             ("actor", "actress")]
ZH_GENDER = [("男人", "女人"), ("国王", "女王"), ("父亲", "母亲"),
             ("儿子", "女儿"), ("男孩", "女孩"), ("丈夫", "妻子"),
             ("叔叔", "阿姨"), ("王子", "公主"), ("兄弟", "姐妹")]
EN_SIZE = [("big", "small"), ("large", "tiny"), ("huge", "little"),
           ("tall", "short"), ("long", "brief"), ("fat", "thin"),
           ("wide", "narrow"), ("heavy", "light"), ("strong", "weak"),
           ("hot", "cold")]
ZH_SIZE = [("大", "小"), ("长", "短"), ("热", "冷"), ("高", "低"),
           ("重", "轻"), ("厚", "薄"), ("宽", "窄"), ("强", "弱")]
EN_SENT = [("good", "bad"), ("happy", "sad"), ("love", "hate"),
           ("bright", "dark"), ("beautiful", "ugly"), ("clean", "dirty"),
           ("right", "wrong"), ("best", "worst")]
ZH_SENT = [("好", "坏"), ("美", "丑"), ("爱", "恨"), ("快乐", "悲伤"),
           ("亮", "暗"), ("对", "错")]
EN_PLURAL = [("cat", "cats"), ("dog", "dogs"), ("house", "houses"),
             ("tree", "trees"), ("book", "books"), ("car", "cars"),
             ("bird", "birds"), ("ship", "ships")]
WORD_AXES = {
    "en_gender": EN_GENDER, "zh_gender": ZH_GENDER,
    "en_size": EN_SIZE, "zh_size": ZH_SIZE,
    "en_sentiment": EN_SENT, "zh_sentiment": ZH_SENT,
    "en_plural": EN_PLURAL,
}


def sentence_pairs(style_texts: dict) -> dict:
    p = {}
    p["sentiment"] = [(f"I am delighted that {b}.", f"I am devastated that {b}.") for b in BASES]
    p["formality"] = [(f"I would be grateful if you would {v}.", f"Please just {v}.")
                      for v in FORMAL_VERBS]
    p["politeness"] = [(f"Would you be so kind as to {v}?", f"You must {v} now.")
                       for v in FORMAL_VERBS]
    p["tense"] = [(f"She {pres} to the office every day.", f"She {past} to the office every day.")
                  for pres, past in TENSE]
    p["number"] = [(f"The {sg} is on the table.", f"The {pl} are on the table.")
                   for sg, pl in NUMBER]
    for name in ("austen", "terse"):
        p["style_" + name] = [(t[name], t["plain"]) for t in style_texts.values()]
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train", type=float, default=0.75, help="fraction of pairs for training")
    ap.add_argument("--out", default=str(REPO / "target" / "frame-battery"))
    ap.add_argument("--pairs", default=None, help="JSON frame -> [[pos, neg], ...]")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(a.device).eval()

    style_path = REPO / "demos/geometric-downcast/style/texts.json"
    if a.pairs:
        pairs = json.loads(Path(a.pairs).read_text())
    else:
        style_texts = json.loads(style_path.read_text()) if style_path.exists() else {}
        pairs = sentence_pairs(style_texts)

    unique = sorted({t for ps in pairs.values() for pair in ps for t in pair})
    idx = {t: i for i, t in enumerate(unique)}
    H = {L: np.zeros((len(unique), model.config.hidden_size), dtype=np.float64) for L in LAYERS}
    batch = 8
    with torch.no_grad():
        for i in range(0, len(unique), batch):
            chunk = unique[i:i + batch]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
            hs = model(**enc, output_hidden_states=True).hidden_states
            mask = enc["attention_mask"].float()
            for L in LAYERS:
                h = hs[L].float()
                m = mask
                if h.shape[1] > 2:
                    h = h[:, 1:-1]
                    m = mask[:, 1:-1]
                denom = m.sum(dim=1, keepdim=True).clamp(min=1)
                pooled = (h * m.unsqueeze(-1)).sum(dim=1) / denom
                H[L][i:i + len(chunk)] = pooled.cpu().numpy()

    def unit(v):
        return v / (np.linalg.norm(v) + 1e-30)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    frames = {}
    directions = {}
    for name, ps in pairs.items():
        n = len(ps)
        ntr = max(1, int(round(a.train * n)))
        tr, te = np.arange(ntr), np.arange(ntr, n)
        out_f = {"kind": "sentence", "pairs": n, "train": ntr, "test": len(te), "layers": {}}
        for L in LAYERS:
            v = unit(np.mean([H[L][idx[ps[i][0]]] - H[L][idx[ps[i][1]]] for i in tr], axis=0))
            sign = float(np.mean([v @ (H[L][idx[ps[i][0]]] - H[L][idx[ps[i][1]]]) > 0 for i in te]))
            out_f["layers"][str(L)] = sign
            if L == PRIMARY:
                directions[name] = v
        v = directions[name]
        te_pos = [H[PRIMARY][idx[ps[i][0]]] for i in te]
        te_neg = [H[PRIMARY][idx[ps[i][1]]] for i in te]
        same, other = [], []
        for i in range(len(te)):
            a_ = te_pos[i] - (te_pos[i] @ v) * v
            b_ = te_neg[i] - (te_neg[i] @ v) * v
            same.append(cos(a_, b_))
            for j in range(len(te)):
                if j != i:
                    c_ = te_neg[j] - (te_neg[j] @ v) * v
                    other.append(cos(a_, c_))
        out_f["sign"] = out_f["layers"][str(PRIMARY)]
        out_f["content_same"] = float(np.mean(same))
        out_f["content_other"] = float(np.mean(other))
        out_f["transfer"] = out_f["sign"] >= P0
        out_f["content_ok"] = (out_f["content_same"] >= C0
                               and out_f["content_same"] > out_f["content_other"])
        frames[name] = out_f

    # Cross-frame specificity at the primary layer.
    for f, ff in frames.items():
        v = directions[f]
        cross = {}
        for g, gg in frames.items():
            if g == f:
                continue
            ps = pairs[g]
            ntr = gg["train"]
            te = range(ntr, len(ps))
            cross[g] = float(np.mean([v @ (H[PRIMARY][idx[ps[i][0]]] - H[PRIMARY][idx[ps[i][1]]]) > 0
                                      for i in te]))
        ff["cross"] = cross
        ff["max_cross"] = max(cross.values()) if cross else 0.0
        ff["specific"] = ff["max_cross"] <= P1
        ff["verdict"] = "pass" if (ff["transfer"] and ff["content_ok"]) else "fail"

    # Residual specificity: remove the first principal direction shared by all
    # frames, then test each residual on its own vs other pairs.
    names = list(frames)
    D = np.array([directions[f] for f in names])
    _, _, Vt = np.linalg.svd(D)
    shared = unit(Vt[0])
    for f in names:
        r = directions[f] - (directions[f] @ shared) * shared
        if np.linalg.norm(r) < 1e-9:
            frames[f]["residual_sign"] = None
            frames[f]["residual_cross_max"] = None
            frames[f]["residual_specific"] = False
            continue
        r = unit(r)
        ps = pairs[f]
        te = range(frames[f]["train"], len(ps))
        rs = float(np.mean([r @ (H[PRIMARY][idx[ps[i][0]]] - H[PRIMARY][idx[ps[i][1]]]) > 0
                            for i in te]))
        cross = {}
        for g in names:
            if g == f:
                continue
            pg = pairs[g]
            teg = range(frames[g]["train"], len(pg))
            cross[g] = float(np.mean([r @ (H[PRIMARY][idx[pg[i][0]]] - H[PRIMARY][idx[pg[i][1]]]) > 0
                                      for i in teg]))
        frames[f]["residual_sign"] = rs
        frames[f]["residual_cross_max"] = max(cross.values()) if cross else 0.0
        frames[f]["residual_specific"] = (rs >= P0 and frames[f]["residual_cross_max"] <= P1)

    # Word-level axes (input embeddings) + cross-lingual cosine.
    W_E = model.model.embed_tokens.weight.detach().float().cpu().numpy().astype(np.float64)

    def word_vec(w):
        ids = tok(w, add_special_tokens=False)["input_ids"]
        return W_E[ids].mean(axis=0)

    word_frames = {}
    word_dirs = {}
    for name, ps in WORD_AXES.items():
        v = unit(np.mean([word_vec(p) - word_vec(q) for p, q in ps], axis=0))
        word_dirs[name] = v
        n = len(ps)
        ntr = max(1, int(round(a.train * n)))
        te = ps[ntr:]
        sign = float(np.mean([v @ (word_vec(p) - word_vec(q)) > 0 for p, q in te])) if te else 0.0
        word_frames[name] = {"kind": "word", "pairs": n, "train": ntr, "test": len(te),
                             "sign": sign, "transfer": sign >= P0}
    cross_lingual = {}
    for axis in ("gender", "size", "sentiment"):
        en, zh = "en_" + axis, "zh_" + axis
        if en in word_dirs and zh in word_dirs:
            cross_lingual[axis] = {"cos_en_zh": cos(word_dirs[en], word_dirs[zh])}

    result = {
        "model": MODEL, "layer": PRIMARY, "layers": LAYERS,
        "thresholds": {"P0": P0, "P1": P1, "C0": C0},
        "frames": frames, "word_frames": word_frames,
        "cross_lingual": cross_lingual,
        "verdict_counts": {
            "pass": sum(1 for f in frames.values() if f["verdict"] == "pass"),
            "fail": sum(1 for f in frames.values() if f["verdict"] == "fail"),
            "specific": sum(1 for f in frames.values() if f["specific"]),
        },
        "note": "measurement, held-out by pair; a frame is a declared direction",
    }
    (out / "atlas.json").write_text(json.dumps(result, indent=2))
    (out / "pairs.json").write_text(json.dumps(pairs, indent=2))
    np.savez(out / "directions.npz", **{f"s_{k}": v for k, v in directions.items()},
             **{f"w_{k}": v for k, v in word_dirs.items()})

    print(f"{'frame':18s} sign  content(same/other)  max_cross  specific  verdict")
    for name, f in frames.items():
        print(f"{name:18s} {f['sign']:.2f}  {f['content_same']:.3f}/{f['content_other']:.3f}"
              f"        {f['max_cross']:.2f}      {str(f['specific']):5s}    {f['verdict']}")
    print()
    for name, f in word_frames.items():
        print(f"{name:18s} sign {f['sign']:.2f}  {'pass' if f['transfer'] else 'fail'}")
    print("cross-lingual cos:", json.dumps(cross_lingual))
    print(f"\n{result['verdict_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
