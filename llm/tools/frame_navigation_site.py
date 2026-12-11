#!/usr/bin/env python3
"""Where is the operand read implemented? Embedding vs attention block vs MLP vs residual.

`navigation-v1` showed that zeroing an operand token's residual flips the answer 0.55-0.77, while
the distractor flips it 0.00 and attention mass is flat. `navigation-heads-v1` showed head ablation
is non-specific. This localises the causal read to a *component* at the operand token.

For each used / distractor token, at layer L, zero one component:

    resid   the layer input  (positive control; everything up to L, incl. the embedding)
    embed   the token embedding (token content, all layers)
    attn    the attention-block output at the token (self_attn.o_proj)
    mlp     the MLP output at the token (mlp.down_proj)
    both    attn + mlp at layer L (leaves the embedding and prior layers)

Pre-registered (written before the run):

    resid_used mean >= 0.30          (reproduce the positive control)
    embed_used >= 0.30               -> the read uses the token's content
    attn_used  >= 0.30               -> attention-block contribution carries it
    mlp_used   >= 0.30               -> MLP carries it
    both_used  >= 0.30               -> the processed representation carries it
    every distractor ablation <= 0.05

If embed passes but attn/mlp do not, the read is a residual copy of token identity, not a contextual
attention/MLP computation. If resid passes and none of embed/attn/mlp does, the read is distributed
across layers and not one component.

Lanes: acceptance / measurement. One model; single-token, single-layer ablations. No certificate.

    python llm/tools/frame_navigation_site.py --model qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402
import frame_navigation as fn  # noqa: E402
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
COMPS = ["resid", "attn", "mlp", "both"]
PRED = {"used_min": 0.30, "dist_max": 0.05}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-items", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chat", action="store_true",
                    help="render through the tokenizer chat template (instruction-following)")
    ap.add_argument("--out", default=str(REPO / "target" / "navigation"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="eager").to(a.device).eval()
    nl = len(model.model.layers)
    knock_layers = sorted({max(1, min(nl - 1, int(round(nl * f))))
                           for f in (0.2, 0.35, 0.5, 0.65, 0.8)})

    rng = random.Random(3)
    items = []
    while len(items) < a.n_items:
        shape = rng.choice(fn.SHAPES)
        q, e, used, dist = fn.make_item(shape, rng)
        v = fcr.safe_eval(e)
        if v == int(v):
            items.append({"shape": shape, "q": q, "expr": e, "ans": int(v),
                          "used": used, "dist": dist})

    def encode(qq):
        prompt = fc.render(tok, fc.direct_user(qq), True) if a.chat else sm.make_prompt(qq)
        enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
        return prompt, enc["input_ids"]

    def value_of(text):
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text)))))
        except Exception:
            return None

    def register(component, L, p):
        hs = []
        if component == "resid":
            def pre(module, args):
                args[0][:, p, :] = 0
            hs.append(model.model.layers[L].register_forward_pre_hook(pre))
        if component in ("attn", "both"):
            def fh(module, args, output):
                output[:, p, :] = 0
            hs.append(model.model.layers[L].self_attn.o_proj.register_forward_hook(fh))
        if component in ("mlp", "both"):
            def fh(module, args, output):
                output[:, p, :] = 0
            hs.append(model.model.layers[L].mlp.down_proj.register_forward_hook(fh))
        if component == "embed":
            def fh(module, args, output):
                output[:, p, :] = 0
            hs.append(model.model.embed_tokens.register_forward_hook(fh))
        return hs

    def generate(ids, component=None, L=None, pos=None):
        handles = register(component, L, pos) if component else []
        cur = torch.tensor([ids], device=a.device)
        n_in = len(ids)
        try:
            with torch.no_grad():
                for _ in range(a.max_new):
                    o = model(input_ids=cur)
                    nxt = int(o.logits[0, -1].argmax())
                    if nxt == tok.eos_token_id:
                        break
                    cur = torch.cat([cur, torch.tensor([[nxt]], device=a.device)], dim=1)
        finally:
            for h in handles:
                h.remove()
        return tok.decode(cur[0, n_in:], skip_special_tokens=True)

    base = {}
    for it in items:
        _, ids = encode(it["q"])
        base[it["q"]] = value_of(generate(ids))

    flip = {c: {"used": [], "dist": []} for c in COMPS + ["embed"]}
    for k, it in enumerate(items):
        prompt, ids = encode(it["q"])
        U = sorted(fn.token_positions(tok, prompt, it["used"]))
        D = sorted(fn.token_positions(tok, prompt, it["dist"]))
        bv = base[it["q"]]
        for kind, poss in (("used", U), ("dist", D)):
            for p in poss:
                flip["embed"][kind].append(value_of(generate(ids, "embed", None, p)) != bv)
                for L in knock_layers:
                    for c in COMPS:
                        flip[c][kind].append(value_of(generate(ids, c, L, p)) != bv)
        print(f"  {k+1}/{len(items)}", flush=True)

    means = {c: {k: (float(np.mean(v)) if v else float("nan")) for k, v in d.items()}
             for c, d in flip.items()}
    # per-layer breakdown for the layer-specific components
    per_layer = {}
    for c in COMPS:
        per_layer[c] = {}
        for L in knock_layers:
            vals_u = flip[c]["used"][(knock_layers.index(L))::len(knock_layers)]
            per_layer[c][L] = float(np.mean(vals_u)) if vals_u else float("nan")

    print("\n== site profile (used / distractor) ==", flush=True)
    for c in ["resid", "embed", "attn", "mlp", "both"]:
        print(f"  {c:<6} {means[c]['used']:.2f} / {means[c]['dist']:.2f}", flush=True)
    print("  per-layer resid used:", {L: round(per_layer['resid'][L], 2) for L in knock_layers},
          flush=True)

    checks = {
        "resid used >= 0.30": means["resid"]["used"] >= PRED["used_min"],
        "embed used >= 0.30": means["embed"]["used"] >= PRED["used_min"],
        "attn used >= 0.30": means["attn"]["used"] >= PRED["used_min"],
        "mlp used >= 0.30": means["mlp"]["used"] >= PRED["used_min"],
        "both used >= 0.30": means["both"]["used"] >= PRED["used_min"],
        "dist <= 0.05 (all)": all(means[c]["dist"] <= PRED["dist_max"] for c in COMPS + ["embed"]),
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "chat": bool(a.chat), "n_layers": nl, "knock_layers": knock_layers,
           "pred": PRED,
           "n_items": len(items), "means": means, "per_layer_resid": per_layer,
           "checks": checks}
    tag = "_chat" if a.chat else ""
    (out / f"navigation_site_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_site_{a.model}{tag}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
