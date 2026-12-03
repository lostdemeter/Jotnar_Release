#!/usr/bin/env python3
"""Decision-ordered SVD vs variance-ordered SVD at a fixed rank, one layer.

The hypothesis: an SVD term should be kept by its effect on the model's own
decision (the argmax logit), not by its average Frobenius energy.  This script
scores each singular term by the first-order decision effect

    score_i = S_i * mean_n( |g_out[n] . U_i| * |X[n] . V_i| )

where g_out is d(sum of exact argmax logits)/d(layer matrix output) on a
held-out calibration corpus, and X is the matrix input on the same rows.

Both selectors use the *same* full SVD basis at the same rank; only the
ordering differs.  The admission gate is the held-out p1-p4 8-token greedy
generation against the HF f32 reference.  Exactness is the unmodified fp16
model, which the project has already shown matches HF token-for-token.

This is an acceptance-lane measurement.  It does not change the T2 contract.
"""
import argparse
import ast
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEC = "/tmp/opencode/bigsec"
DEFAULT_OUT = "/tmp/opencode/jobs/decision_ordered"

PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
}
HELD = set(PROMPTS.values())

# short name -> (module path under the decoder layer, weight name, X stream, Y stream)
MATS = {
    "q": ("self_attn.q_proj", "self_attn.q_proj.weight", "n1", "q"),
    "o": ("self_attn.o_proj", "self_attn.o_proj.weight", "attn_in", "o_out"),
    "gate": ("mlp.gate_proj", "mlp.gate_proj.weight", "n2", "gate"),
    "up": ("mlp.up_proj", "mlp.up_proj.weight", "n2", "up"),
    "down": ("mlp.down_proj", "mlp.down_proj.weight", "act", "down_out"),
}
N_GEN = 8


# ------------------------------------------------------------------ corpus
def text_files():
    out = []
    for root in ("manual", "showcase", "certificates"):
        for dp, _, fs in os.walk(os.path.join(REPO, root)):
            for f in fs:
                if f.endswith((".md", ".asm", ".txt")):
                    out.append(os.path.join(dp, f))
    for dp, _, fs in os.walk(os.path.join(REPO, "src")):
        for f in fs:
            if f.endswith(".rs"):
                out.append(os.path.join(dp, f))
    return sorted(out)


def synthetic_lists():
    src = open(os.path.join(REPO, "bridge/qwen7b-l0-mlp/shape_corpus_capture.py")).read()
    tree = ast.parse(src)
    synth, pairs = [], []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("SYNTH", "PAIRS"):
                val = ast.literal_eval(node.value)
                if node.targets[0].id == "SYNTH":
                    synth = val
                else:
                    pairs = val
    synth = [t for t in synth if t not in HELD]
    pairs = [(a, b) for (a, b) in pairs if a not in HELD and b not in HELD]
    return synth, pairs


def build_corpus(tok):
    """Reproduce big_corpus_capture.py exactly (same order, same seed)."""
    synth, pairs = synthetic_lists()
    T = 16
    rng = random.Random(20261203)
    seqs = []
    wins = 0
    for path in text_files():
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) < T + 1:
            continue
        for s in sorted(rng.sample(range(0, len(ids) - T), min(2, len(ids) - T))):
            seqs.append(ids[s:s + T])
            wins += 1
    for text in synth:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if 2 <= len(ids) <= 32:
            seqs.append(ids)
    npair = 0
    for a, b in pairs:
        ia = tok(a, add_special_tokens=False)["input_ids"]
        ib = tok(b, add_special_tokens=False)["input_ids"]
        if len(ia) == len(ib) and len(ia) >= 2:
            seqs.append(ia)
            seqs.append(ib)
            npair += 1
    return seqs, dict(repo_windows=wins, synth=len(synth), pairs=npair,
                      sequences=len(seqs),
                      tokens=int(sum(len(s) for s in seqs)))


# ------------------------------------------------------------------ model
def get_module(layer, path):
    obj = layer
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def load_model():
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()
    return tok, model


def capture_calibration(model, seqs, layer_idx):
    """Capture matrix inputs X and output gradients g_out at one layer.

    g_out = d(sum_t logit_t[argmax]) / d(matrix output).
    Returns dict name -> (X [N,in] fp16, G [N,out] fp16) in corpus order.
    """
    layer = model.model.layers[layer_idx]
    for p in model.parameters():
        p.requires_grad_(False)
    # A differentiable entry point so the forward graph is retained.
    model.model.embed_tokens.weight.requires_grad_(True)

    xs, outs = {}, {}
    hooks = []

    def make_pre(name):
        def h(_m, args):
            xs[name] = args[0].detach()
        return h

    def make_post(name):
        def h(_m, _args, out):
            outs[name] = out if torch.is_tensor(out) else out[0]
        return h

    for name, (modpath, _wname, _xin, _yout) in MATS.items():
        mod = get_module(layer, modpath)
        hooks.append(mod.register_forward_pre_hook(make_pre(name)))
        hooks.append(mod.register_forward_hook(make_post(name)))

    xbuf = {n: [] for n in MATS}
    gbuf = {n: [] for n in MATS}
    order = list(MATS)
    t0 = time.time()
    for i, ids in enumerate(seqs):
        ii = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
        logits = model(input_ids=ii, use_cache=False).logits
        am = logits.argmax(dim=-1)                         # [1, T]
        total = logits.gather(-1, am.unsqueeze(-1)).sum()  # sum of argmax logits
        grads = torch.autograd.grad(total, [outs[n] for n in order])
        for n, g in zip(order, grads):
            xbuf[n].append(xs[n][0].detach().to(torch.float16).cpu().numpy())
            gbuf[n].append(g[0].detach().to(torch.float16).cpu().numpy())
        if (i + 1) % 50 == 0 or i + 1 == len(seqs):
            print(f"  calibration {i+1}/{len(seqs)} seqs "
                  f"({time.time()-t0:.1f}s)", flush=True)
    for h in hooks:
        h.remove()
    out = {}
    for n in MATS:
        out[n] = (np.concatenate(xbuf[n], 0), np.concatenate(gbuf[n], 0))
        print(f"  {n}: X{out[n][0].shape} G{out[n][1].shape}", flush=True)
    return out


# ------------------------------------------------------------------ rank
def svd_terms(W):
    """Full SVD, descending. W is [out,in] fp32 on cuda."""
    return torch.linalg.svd(W, full_matrices=False)


def term_scores(U, S, Vh, X, G, mode="abs", chunk=1024):
    """First-order decision effect of each singular term.

    abs:    S_i * mean_n( |G@U_i| * |X@V_i| )   (handoff formula, an upper bound)
    signed: S_i * |mean_n( (G@U_i) * (X@V_i) )| (true signed first-order effect)
    """
    V = Vh.T.contiguous()
    acc = torch.zeros(U.shape[1], dtype=torch.float32, device=U.device)
    n = 0
    for s in range(0, X.shape[0], chunk):
        xb = X[s:s + chunk]
        gb = G[s:s + chunk]
        prod = (gb @ U) * (xb @ V)
        if mode == "abs":
            acc += prod.abs().sum(0)
        elif mode == "signed":
            acc += prod.sum(0)
        else:
            raise ValueError(mode)
        n += xb.shape[0]
    if mode == "abs":
        return S * (acc / max(n, 1))
    return S * (acc / max(n, 1)).abs()


def reconstruct(U, S, Vh, sel):
    return (U[:, sel] * S[sel]) @ Vh[sel, :]


def variance_summary(name, W, S, r):
    sel = torch.arange(r, device=S.device)
    return dict(
        mat=name,
        shape=list(W.shape),
        singular_values_top5=[float(x) for x in S[:5].cpu()],
        rank_r_value=float(S[r - 1]),
        energy_captured=float(S[sel].pow(2).sum() / S.pow(2).sum()),
    )


def decision_summary(name, W, U, S, Vh, sc, r, sel_dec):
    Wd = reconstruct(U, S, Vh, sel_dec)
    promoted = int((sel_dec >= r).sum().item())
    return dict(
        mat=name,
        shape=list(W.shape),
        singular_values_top5=[float(x) for x in S[:5].cpu()],
        rank_r_value=float(S[r - 1]),
        selected_min_rank=int(sel_dec.min().item()) + 1,
        selected_max_rank=int(sel_dec.max().item()) + 1,
        promoted_from_below_r=promoted,
        promoted_fraction=promoted / r,
        energy_captured=float(S[sel_dec].pow(2).sum() / S.pow(2).sum()),
        weight_rel_err=float((W - Wd).norm() / W.norm()),
        top20=[dict(rank=int(i) + 1, score=float(sc[i]), sv=float(S[i]))
               for i in torch.argsort(sc, descending=True)[:20].cpu()],
    )


# ------------------------------------------------------------------ gate
def run_prompt(model, tok, text):
    ids = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = model(**ids, use_cache=False).logits[0, -1].float().cpu().numpy()
        out = model.generate(**ids, max_new_tokens=N_GEN, do_sample=False)
    gen = out[0, ids["input_ids"].shape[1]:].tolist()
    return logits, gen


def hf_ref(pid):
    d = json.load(open(f"/tmp/opencode/hf_greedy_{pid}.json"))
    return d["generated"][len(d["prompt"]):]


def gate(model, tok, exact, weights, selections, layer_idx):
    """Install each selection, gate, restore. weights: name->(U,S,Vh,orig)."""
    layer = model.model.layers[layer_idx]
    results = {}
    for criterion, selmap in selections.items():
        with torch.no_grad():
            for name, (modpath, _w, _x, _y) in MATS.items():
                U, S, Vh, _orig = weights[name]
                Wr = reconstruct(U, S, Vh, selmap[name]).to(torch.float16)
                get_module(layer, modpath).weight.data.copy_(Wr)
        res = {}
        for pid, text in PROMPTS.items():
            lg, gen = run_prompt(model, tok, text)
            ex_lg, _ = exact[pid]
            hf = hf_ref(pid)
            d = lg - ex_lg
            rel = float(np.linalg.norm(d) / (np.linalg.norm(ex_lg) + 1e-30))
            top5 = set(np.argsort(lg)[-5:].tolist())
            ex_top5 = set(np.argsort(ex_lg)[-5:].tolist())
            fd = next((i for i, (a, b) in enumerate(zip(gen, hf)) if a != b), None)
            res[pid] = dict(
                logits_rel=rel,
                argmax_ok=bool(int(lg.argmax()) == int(ex_lg.argmax())),
                top5_overlap=len(top5 & ex_top5),
                gen=gen, hf=hf,
                gen_ok=bool(gen == hf),
                first_div=fd,
            )
            print(f"  {criterion:>18} {pid}: rel={rel:.4e} "
                  f"argmax_ok={res[pid]['argmax_ok']} gen_ok={res[pid]['gen_ok']} "
                  f"first_div={fd}", flush=True)
        res["all_match_hf"] = all(res[p]["gen_ok"] for p in PROMPTS)
        results[criterion] = res
        with torch.no_grad():
            for name, (modpath, _w, _x, _y) in MATS.items():
                get_module(layer, modpath).weight.data.copy_(weights[name][3])
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--rank", type=int, default=1024)
    ap.add_argument("--calib-sizes", default="2048,0",
                    help="comma list; 0 means all captured tokens")
    ap.add_argument("--score-modes", default="abs,signed",
                    help="abs = handoff formula; signed = cancellation-aware")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--max-seqs", type=int, default=0, help="smoke-test cap; 0 = all")
    ap.add_argument("--skip-gate", action="store_true", help="smoke: stop before generation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L, r = a.layer, a.rank
    calib_sizes = sorted({int(x) for x in a.calib_sizes.split(",") if x != ""})
    score_modes = [x for x in a.score_modes.split(",") if x]
    print(f"layer {L} rank {r} calib_sizes {calib_sizes} "
          f"score_modes {score_modes}", flush=True)

    tok, model = load_model()
    seqs, corpus = build_corpus(tok)
    if a.max_seqs:
        seqs = seqs[:a.max_seqs]
        corpus = dict(corpus, sequences=len(seqs),
                      tokens=int(sum(len(s) for s in seqs)), truncated=True)
    print("corpus", corpus, flush=True)
    total_tokens = corpus["tokens"]

    print("capturing decision gradients ...", flush=True)
    cap = capture_calibration(model, seqs, L)

    # sanity: captured X should be the same rows as /tmp/opencode/bigsec
    checks = {}
    for name, (_mp, _wn, xin, _yo) in MATS.items():
        p = os.path.join(SEC, f"l{L}_{xin}.npy")
        if os.path.exists(p):
            big = np.load(p, mmap_mode="r")
            n = min(big.shape[0], cap[name][0].shape[0])
            idx = np.linspace(0, n - 1, min(256, n)).astype(int)
            d = np.abs(big[idx].astype(np.float32) -
                       cap[name][0][idx].astype(np.float32))
            checks[name] = dict(x_stream=xin, rows=int(n),
                                max_abs_diff=float(d.max()),
                                mean_abs_diff=float(d.mean()))
    print("bigsec X check", {k: round(v["max_abs_diff"], 5)
                             for k, v in checks.items()}, flush=True)

    # SVD of the actual model weights, once
    layer = model.model.layers[L]
    weights = {}
    print("computing full SVDs ...", flush=True)
    for name, (modpath, _w, _x, _y) in MATS.items():
        mod = get_module(layer, modpath)
        orig = mod.weight.detach().clone()
        W = orig.float()
        U, S, Vh = svd_terms(W)
        weights[name] = (U, S, Vh, orig)
        print(f"  {name}: {tuple(W.shape)} k={S.numel()} "
              f"S[{r-1}]={float(S[r-1]):.4e}", flush=True)
        del W
        torch.cuda.empty_cache()

    # calibration row subsets (deterministic)
    rng = np.random.default_rng(a.seed)
    subs = {}
    for c in calib_sizes:
        c_eff = total_tokens if c == 0 else min(c, total_tokens)
        idx = np.sort(rng.choice(total_tokens, c_eff, replace=False))
        subs[c_eff] = idx

    # selections and rank data
    selections = {}
    ranks = {}
    var_tag = f"variance_r{r}"
    selections[var_tag] = {}
    ranks[var_tag] = {}
    for name in MATS:
        U, S, Vh, orig = weights[name]
        W = orig.float()
        selections[var_tag][name] = torch.arange(r, device="cuda")
        ranks[var_tag][name] = variance_summary(name, W, S, r)
        # exact truncated-SVD reconstruction error
        Wv = reconstruct(U, S, Vh, selections[var_tag][name])
        ranks[var_tag][name]["weight_rel_err"] = float((W - Wv).norm() / W.norm())
        del W, Wv
    for c_eff, idx in subs.items():
        for mode in score_modes:
            tag = f"decision_{mode}_c{c_eff}_r{r}"
            selections[tag] = {}
            ranks[tag] = {}
            for name in MATS:
                U, S, Vh, orig = weights[name]
                W = orig.float()
                X = torch.tensor(cap[name][0][idx].astype(np.float32), device="cuda")
                G = torch.tensor(cap[name][1][idx].astype(np.float32), device="cuda")
                sc = term_scores(U, S, Vh, X, G, mode=mode)
                sel = torch.argsort(sc, descending=True)[:r]
                selections[tag][name] = sel
                ranks[tag][name] = decision_summary(name, W, U, S, Vh, sc, r, sel)
                print(f"  {tag} {name}: promoted="
                      f"{ranks[tag][name]['promoted_from_below_r']} "
                      f"max_rank={ranks[tag][name]['selected_max_rank']} "
                      f"werr={ranks[tag][name]['weight_rel_err']:.4f}", flush=True)
                del W, X, G, sc
                torch.cuda.empty_cache()

    if a.skip_gate:
        partial = dict(job="decision-ordered-svd-vs-variance", state="smoke",
                       layer=L, rank=r, calibration=corpus,
                       bigsec_x_check=checks, selection=ranks)
        json.dump(partial, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
        print("SMOKE OK", flush=True)
        return

    # exact baseline (unmodified fp16)
    print("exact baseline ...", flush=True)
    exact = {pid: run_prompt(model, tok, text) for pid, text in PROMPTS.items()}
    exact_match_hf = {pid: exact[pid][1] == hf_ref(pid) for pid in PROMPTS}
    print("exact fp16 matches HF:", exact_match_hf, flush=True)

    # gate in a fixed order: variance first, then decision
    print("generation gate ...", flush=True)
    gate_results = gate(model, tok, exact, weights, selections, L)

    decision_tags = [t for t in gate_results if t.startswith("decision")]
    decision_pass = any(gate_results[t]["all_match_hf"] for t in decision_tags)
    manifest = dict(
        job="decision-ordered-svd-vs-variance",
        state="done",
        verdict="pass" if decision_pass else "fail",
        completion_rule="complete iff state=done and verdict=pass",
        layer=L, rank=r, horizon=N_GEN,
        reference="unmodified fp16 model (HF f32 match)",
        calibration=dict(corpus=corpus, sizes=list(subs),
                         unit="tokens", seed=a.seed),
        bigsec_x_check=checks,
        exact_matches_hf=exact_match_hf,
        gate=gate_results,
        selection=ranks,
        note=("Decision ordering is admitted only if the decision lane passes "
              "the held-out 8-token generation gate; energy/rank is a "
              "description, not a certificate."),
    )
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    json.dump(manifest, open(os.path.join(a.out, "status.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, "selections.npz"),
             **{f"{tag}__{n}": s.cpu().numpy()
                for tag, sm in selections.items() for n, s in sm.items()})
    print("VERDICT", manifest["verdict"], flush=True)
    print("wrote", os.path.join(a.out, "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
