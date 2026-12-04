"""Model load and greedy generation for the packaged agent."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import runtime
from .model_lane import install, pos_ids, restore

STOPS = ["\nassistant", "\nHuman:", "\nUser:", "\nSystem:", "\n###"]


def load(model_path=None):
    """Load Qwen and return (model, tok, W, bias, saved).

    GPU uses fp16 + the fp32 residual lane; CPU uses stock fp32.
    """
    path = runtime.model_path(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    local = os.path.isdir(path)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=local)
    kwargs = {"dtype": dtype, "local_files_only": local}
    if device == "cuda":
        kwargs["device_map"] = "cuda"
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if device == "cpu":
        model = model.to("cpu")
    saved = install(model, "fp32_resid") if device == "cuda" else []
    model.eval()
    W = model.lm_head.weight.detach().float()
    bias = (model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None else None)
    return model, tok, W, bias, saved


def clean_text(tok, toks, stops=STOPS):
    text = tok.decode(toks, skip_special_tokens=True)
    for s in stops:
        if s in text:
            text = text.split(s)[0]
    return text


def generate_stream(model, W, bias, tok, text, n, stream=True, stops=STOPS):
    device = next(model.parameters()).device
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048)
    ids = enc["input_ids"].to(device)
    mask = torch.ones_like(ids)
    toks, prev = [], ""
    with torch.inference_mode():
        out = model.model(ids, attention_mask=mask,
                          position_ids=pos_ids(mask), use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
        for k in range(n):
            lg = h.float() @ W.T
            if bias is not None:
                lg = lg + bias
            nxt = int(lg.argmax(dim=-1)[0])
            toks.append(nxt)
            now = tok.decode(toks, skip_special_tokens=True)
            hit = next((s for s in stops if s in now), None)
            if hit:
                if stream:
                    cut = now.find(hit)
                    print(now[len(prev):cut], end="", flush=True)
                break
            if stream:
                print(now[len(prev):], end="", flush=True)
                prev = now
            if k == n - 1:
                break
            t = torch.tensor([[nxt]], device=device)
            ids = torch.cat([ids, t], dim=1)
            mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype,
                                              device=mask.device)], dim=1)
            pos = (mask.sum(-1, keepdim=True) - 1)
            out = model.model(t, attention_mask=mask, position_ids=pos,
                              past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[:, -1]
    if stream:
        print()
    return toks
