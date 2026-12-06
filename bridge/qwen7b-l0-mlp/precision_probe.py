#!/usr/bin/env python3
"""Precision probes for the cache lane, no fallback.

Variants:
  baseline     -- stock HF fp16 layers, fp16 residual, fp32 head
  fp32_resid   -- fp16 matmuls, fp32 residual add + fp32 RMSNorm, fp32 head
  fp32_kv      -- custom attention with fp32 Q/K/V, fp32 cache, fp32 attention
  both         -- fp32_resid + fp32_kv

Teacher-forces the cache at the f32 gold prefix and reports the next token and
top-2 margin at the known flips (p5:2, p6:98, p6:122, p7:32).
"""
import argparse
import json
import os
import types

import torch
from transformers.models.qwen2 import modeling_qwen2 as qm
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
PROMPTS = {
    "p1": "The capital of France is",
    "p2": "The capital of Japan is",
    "p3": "The capital of Italy is",
    "p4": "The opposite of hot is",
    "p5": "The capital of Norway is",
    "p6": "The capital of Peru is",
    "p7": "The capital of Kenya is",
    "p8": "The capital of Egypt is",
}


def pos_ids(mask):
    pos = mask.long().cumsum(-1) - 1
    pos.masked_fill_(mask == 0, 1)
    return pos


def layer_fp32_residual(self, hidden_states, attention_mask=None,
                        position_ids=None, past_key_values=None,
                        use_cache=False, position_embeddings=None, **kwargs):
    h32 = hidden_states.float()
    x = self.input_layernorm(h32).half()
    attn, _ = self.self_attn(
        hidden_states=x, attention_mask=attention_mask,
        position_ids=position_ids, past_key_values=past_key_values,
        use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
    h32 = h32 + attn.float()
    x = self.post_attention_layernorm(h32).half()
    mlp = self.mlp(x)
    h32 = h32 + mlp.float()
    return h32


def repeat_kv(hidden_states, n_rep):
    b, n_kv, s, d = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return hidden_states[:, :, None].expand(b, n_kv, n_rep, s, d).reshape(
        b, n_kv * n_rep, s, d)


def attn_fp32_kv(self, hidden_states, position_embeddings, attention_mask,
                 past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
    k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2).float()
    cos, sin = position_embeddings
    cos, sin = cos.float(), sin.float()
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    q, k = qm.apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)
    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)
    scores = (q @ k.transpose(-2, -1)) * self.scaling
    if attention_mask is not None:
        scores = scores + attention_mask.float()
    elif q.shape[2] > 1:
        # transformers 5.x can hand back attention_mask=None and rely on
        # is_causal; rebuild the causal mask for a multi-token prefill.
        s = q.shape[2]
        causal = torch.triu(
            torch.full((s, s), torch.finfo(scores.dtype).min,
                       device=scores.device, dtype=scores.dtype), 1)
        scores = scores + causal[None, None]
    probs = torch.softmax(scores, dim=-1)
    out = (probs @ v).transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return self.o_proj(out.half()), None


def install(model, mode):
    saved = []
    for layer in model.model.layers:
        saved.append((layer, layer.forward, layer.self_attn,
                      layer.self_attn.forward))
        if mode in ("fp32_resid", "both"):
            layer.forward = types.MethodType(layer_fp32_residual, layer)
        if mode in ("fp32_kv", "both"):
            layer.self_attn.forward = types.MethodType(
                attn_fp32_kv, layer.self_attn)
    return saved


def restore(saved):
    for layer, fwd, attn, attn_fwd in saved:
        layer.forward = fwd
        attn.forward = attn_fwd


def cache_probe(model, W32, pid, plen, gold):
    tok_ids = {p: 0 for p in ()}
    enc = model._probe_tok(PROMPTS[pid], return_tensors="pt")
    pids0 = enc["input_ids"].cuda()
    mask = torch.ones(1, pids0.shape[1], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        out = model.model(pids0, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(plen):
            tok = torch.tensor([[gold[k]]], device="cuda")
            ids = torch.cat([pids0, torch.tensor([gold[:k + 1]],
                                                 device="cuda")], dim=1)
            mask = torch.ones(1, ids.shape[1], dtype=torch.long, device="cuda")
            pos = torch.tensor([[pids0.shape[1] + k]], device="cuda")
            out = model.model(tok, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
        lg = h.float() @ W32.T
    top = torch.topk(lg, 2, dim=-1)
    return dict(top1=int(top.indices[0, 0]), top2=int(top.indices[0, 1]),
                margin=round(float(top.values[0, 0] - top.values[0, 1]), 6),
                text_top1=model._probe_tok.decode([int(top.indices[0, 0])]),
                text_top2=model._probe_tok.decode([int(top.indices[0, 1])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="baseline",
                    choices=("baseline", "fp32_resid", "fp32_kv", "both"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True,
        attn_implementation=os.environ.get("QWEN_ATTN_IMPL", "sdpa"))
    model.eval()
    model._probe_tok = tok
    W32 = model.lm_head.weight.detach().float()
    saved = install(model, a.mode)
    tests = [("p5", 2), ("p6", 98), ("p6", 122), ("p7", 32)]
    out = []
    try:
        for pid, plen in tests:
            gold = drift["results"][pid]["gold"]
            r = cache_probe(model, W32, pid, plen, gold)
            gold_tok = gold[plen]
            r.update(prompt=pid, prefix_len=plen, gold=gold_tok,
                     gold_text=tok.decode([gold_tok]),
                     ok=r["top1"] == gold_tok)
            out.append(r)
            print(f"{pid}:{plen} gold={gold_tok}({r['gold_text']!r}) "
                  f"-> {r['top1']}({r['text_top1']!r}) "
                  f"margin={r['margin']:.6f} ok={r['ok']}", flush=True)
    finally:
        restore(saved)
    print("mode", a.mode, "ok", sum(r["ok"] for r in out), "/", len(out))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(dict(mode=a.mode, rows=out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
