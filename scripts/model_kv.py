#!/usr/bin/env python3
"""Controller-owned KV cache for the tiny transformer decode.

The checkpoint uses learned *absolute* position embeddings and no causal mask.
A sliding window therefore changes every token's position, which invalidates a
reused K/V cache. This module implements the honest case: append-only positions
for a prefix that grows up to the checkpoint's max context. Once the window
would slide, the cache must be recomputed; the gate stops at max context and
says so instead of faking a cache.

The controller owns:
  - the K/V history per block (15 rows; the new token is the 16th row);
  - the length and additive mask;
  - the decode policy and tokenizer.

The executors see one listing and payloads. No weights, cache, or decode policy
move into a runner.

Layout:
  prefill  attn-0 -> mlp-0 -> attn-1 -> mlp-1 -> head
           kv-project-0 (X0) and kv-project-1 (mlp-0 OUT) fill the caches
  step     block-0 -> block-1 -> head
           block-kv fuses attention + MLP for one new token and returns KNEW/VNEW
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

import model_block_gate as mb
import model_common as mc
import model_sentence_gate as msg

ROOT = Path(__file__).resolve().parent.parent
BLOCK_KV = ROOT / "demos" / "model-block" / "block-kv.asm"
KV_PROJECT = ROOT / "demos" / "model-block" / "kv-project.asm"
MLP = msg.MLP
HEAD = msg.HEAD
NEG = -1.0e9


def context(checkpoint: dict) -> int:
    return int(checkpoint["config"]["context"])


def dim(checkpoint: dict) -> int:
    return int(checkpoint["config"]["d_model"])


def mask(history_len: int, cap: int) -> np.ndarray:
    """Additive mask over `cap` rows: history rows [0,history_len), plus the
    new row at cap-1, are valid; the unused history rows are -1e9."""
    value = np.full((1, cap), NEG, dtype=np.float32)
    if history_len:
        value[0, :history_len] = 0.0
    value[0, cap - 1] = 0.0
    return value


def empty_history(checkpoint: dict) -> np.ndarray:
    return np.zeros((context(checkpoint) - 1, dim(checkpoint)), dtype=np.float32)


def load_history(values: np.ndarray, checkpoint: dict) -> np.ndarray:
    out = empty_history(checkpoint)
    rows = min(len(values), len(out))
    out[:rows] = values[:rows]
    return out


def attn_payload(
    checkpoint: dict,
    block: int,
    x: np.ndarray | None = None,
    m: np.ndarray | None = None,
) -> bytes:
    tensors = checkpoint["tensors"]
    prefix = f"block{block}."
    arrays = {key: tensors[prefix + key] for key in ("WQ", "WK", "WV", "WO", "R1", "R2")}
    if x is not None:
        arrays["X"] = x
    if m is not None:
        arrays["MASK"] = m
    return mb.payload(arrays)


def mlp_payload(checkpoint: dict, block: int) -> bytes:
    tensors = checkpoint["tensors"]
    prefix = f"block{block}."
    return mb.payload({key: tensors[prefix + key] for key in ("W1", "WUP", "W2")})


def kv_project_payload(checkpoint: dict, block: int, x: np.ndarray | None = None) -> bytes:
    tensors = checkpoint["tensors"]
    prefix = f"block{block}."
    arrays = {
        "WK": tensors[prefix + "WK"],
        "WV": tensors[prefix + "WV"],
        "R1": tensors[prefix + "R1"],
    }
    if x is not None:
        arrays["X"] = x
    return mb.payload(arrays)


def head_payload(checkpoint: dict) -> bytes:
    return mb.payload(
        {"R": checkpoint["tensors"]["final_norm"], "HEAD": checkpoint["tensors"]["head"]}
    )


def block_payload(
    checkpoint: dict,
    block: int,
    kh: np.ndarray | None = None,
    vh: np.ndarray | None = None,
    m: np.ndarray | None = None,
    x: np.ndarray | None = None,
) -> bytes:
    tensors = checkpoint["tensors"]
    prefix = f"block{block}."
    arrays = {
        key: tensors[prefix + key]
        for key in ("WQ", "WK", "WV", "WO", "W1", "WUP", "W2", "R1", "R2")
    }
    if kh is not None:
        arrays["KH"] = kh
    if vh is not None:
        arrays["VH"] = vh
    if m is not None:
        arrays["MASK"] = m
    if x is not None:
        arrays["X"] = x
    return mb.payload(arrays)


def add_stage(
    stages: list[dict],
    name: str,
    listing: str,
    payloads: list[dict],
    outputs: list[str],
    depends_on: list[str] | None = None,
) -> None:
    stages.append(
        {
            "name": name,
            "depends_on": depends_on or [],
            "executor": {"kind": "gpu", "target": "any"},
            "command": [],
            "inputs": {},
            "outputs": outputs,
            "timeout_ms": 120000,
            "gpu": {
                "listing": {"artifact": listing},
                "payloads": payloads,
                "frames": 1,
                "count": 1,
            },
        }
    )


def write_bundle(bundle: Path, artifacts: dict, stages: list[dict], name: str) -> Path:
    bundle.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "jotnar.workload/1",
        "name": name,
        "version": "1",
        "description": "controller-owned KV decode",
        "artifacts": artifacts,
        "stages": stages,
    }
    path = bundle / "bundle.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def run_placed(
    bundle: Path,
    ledger: Path,
    cuda: str,
    hip: str,
    token: str,
    places: dict[str, str],
) -> dict:
    if ledger.exists():
        shutil.rmtree(ledger)
    cmd = [
        str(mc.CONTROLLER),
        "--token",
        token,
        "run",
        "--bundle",
        str(bundle),
        "--ledger",
        str(ledger),
        "--gpu-executor",
        f"cuda={cuda}",
        "--gpu-executor",
        f"hip={hip}",
    ]
    for stage, addr in places.items():
        cmd += ["--place", f"{stage}={addr}"]
    mb.run(cmd)
    return json.loads((ledger / "receipt.json").read_text())


def placement(kind: str, cuda: str, hip: str) -> dict[str, str]:
    if kind in ("single-hip", "hip"):
        return {
            "attn-0": hip,
            "mlp-0": hip,
            "attn-1": hip,
            "mlp-1": hip,
            "head": hip,
            "kv-project-0": hip,
            "kv-project-1": hip,
            "block-0": hip,
            "block-1": hip,
        }
    if kind in ("single-cuda", "cuda"):
        return {
            "attn-0": cuda,
            "mlp-0": cuda,
            "attn-1": cuda,
            "mlp-1": cuda,
            "head": cuda,
            "kv-project-0": cuda,
            "kv-project-1": cuda,
            "block-0": cuda,
            "block-1": cuda,
        }
    if kind == "pipeline":
        return {
            "attn-0": cuda,
            "mlp-0": hip,
            "attn-1": cuda,
            "mlp-1": hip,
            "head": cuda,
            "kv-project-0": cuda,
            "kv-project-1": hip,
            "block-0": cuda,
            "block-1": hip,
        }
    raise ValueError(f"unknown placement {kind!r}")


def prefill_bundle(bundle: Path, checkpoint: dict, x0: np.ndarray) -> Path:
    causal = bool(checkpoint["config"].get("causal", False))
    m = msg.causal_mask(len(x0)) if causal else None
    attn_listing = msg.ATTN4_CAUSAL if causal else msg.ATTN4
    artifacts = {
        "attn4-listing": mb.add_blob(bundle, attn_listing.read_bytes()),
        "mlp-listing": mb.add_blob(bundle, MLP.read_bytes()),
        "head-listing": mb.add_blob(bundle, HEAD.read_bytes()),
        "kv-listing": mb.add_blob(bundle, KV_PROJECT.read_bytes()),
        "attn-0": mb.add_blob(bundle, attn_payload(checkpoint, 0, x0, m)),
        "mlp-0": mb.add_blob(bundle, mlp_payload(checkpoint, 0)),
        "kv-0": mb.add_blob(bundle, kv_project_payload(checkpoint, 0, x0)),
        "attn-1": mb.add_blob(bundle, attn_payload(checkpoint, 1, m=m)),
        "mlp-1": mb.add_blob(bundle, mlp_payload(checkpoint, 1)),
        "kv-1": mb.add_blob(bundle, kv_project_payload(checkpoint, 1)),
        "head": mb.add_blob(bundle, head_payload(checkpoint)),
    }
    # kv-1 consumes mlp-0 OUT; the placeholder above is replaced by a stage ref.
    stages: list[dict] = []
    add_stage(stages, "attn-0", "attn4-listing", [{"artifact": "attn-0"}], ["N2", "RES"])
    add_stage(
        stages,
        "mlp-0",
        "mlp-listing",
        [
            {"artifact": "mlp-0"},
            {"stage": "attn-0", "output": "N2", "stream": "N2"},
            {"stage": "attn-0", "output": "RES", "stream": "RES"},
        ],
        ["OUT"],
        ["attn-0"],
    )
    add_stage(stages, "kv-project-0", "kv-listing", [{"artifact": "kv-0"}], ["K", "V"])
    add_stage(
        stages,
        "attn-1",
        "attn4-listing",
        [
            {"artifact": "attn-1"},
            {"stage": "mlp-0", "output": "OUT", "stream": "X"},
        ],
        ["N2", "RES"],
        ["mlp-0"],
    )
    add_stage(
        stages,
        "mlp-1",
        "mlp-listing",
        [
            {"artifact": "mlp-1"},
            {"stage": "attn-1", "output": "N2", "stream": "N2"},
            {"stage": "attn-1", "output": "RES", "stream": "RES"},
        ],
        ["OUT"],
        ["attn-1"],
    )
    add_stage(
        stages,
        "kv-project-1",
        "kv-listing",
        [
            {"artifact": "kv-1"},
            {"stage": "mlp-0", "output": "OUT", "stream": "X"},
        ],
        ["K", "V"],
        ["mlp-0"],
    )
    add_stage(
        stages,
        "head",
        "head-listing",
        [
            {"artifact": "head"},
            {"stage": "mlp-1", "output": "OUT", "stream": "X"},
        ],
        ["LOGITS"],
        ["mlp-1"],
    )
    return write_bundle(bundle, artifacts, stages, "kv-prefill")


def step_bundle(
    bundle: Path,
    checkpoint: dict,
    x: np.ndarray,
    kh0: np.ndarray,
    vh0: np.ndarray,
    kh1: np.ndarray,
    vh1: np.ndarray,
    m: np.ndarray,
) -> Path:
    artifacts = {
        "block-listing": mb.add_blob(bundle, BLOCK_KV.read_bytes()),
        "head-listing": mb.add_blob(bundle, HEAD.read_bytes()),
        "block-0": mb.add_blob(
            bundle, block_payload(checkpoint, 0, kh0, vh0, m, x=x)
        ),
        "block-1": mb.add_blob(bundle, block_payload(checkpoint, 1, kh1, vh1, m)),
        "head": mb.add_blob(bundle, head_payload(checkpoint)),
    }
    stages: list[dict] = []
    add_stage(
        stages,
        "block-0",
        "block-listing",
        [{"artifact": "block-0"}],
        ["KNEW", "VNEW", "N2", "RES", "OUT"],
    )
    add_stage(
        stages,
        "block-1",
        "block-listing",
        [
            {"artifact": "block-1"},
            {"stage": "block-0", "output": "OUT", "stream": "X"},
        ],
        ["KNEW", "VNEW", "N2", "RES", "OUT"],
        ["block-0"],
    )
    add_stage(
        stages,
        "head",
        "head-listing",
        [
            {"artifact": "head"},
            {"stage": "block-1", "output": "OUT", "stream": "X"},
        ],
        ["LOGITS"],
        ["block-1"],
    )
    return write_bundle(bundle, artifacts, stages, "kv-step")


def select_places(places: dict[str, str], names: list[str]) -> dict[str, str]:
    return {name: places[name] for name in names if name in places}


def run_prefill(
    checkpoint: dict,
    prompt: list[int],
    root: Path,
    cuda: str,
    hip: str,
    token: str,
    kind: str,
) -> dict:
    if not checkpoint["config"].get("causal"):
        raise ValueError(
            "the KV cache needs a causal checkpoint: a non-causal prefix changes "
            "when a token is appended, so the cache cannot be exact"
        )
    blocks = int(checkpoint["config"]["blocks"])
    ctx = context(checkpoint)
    d = dim(checkpoint)
    vocab = int(checkpoint["config"]["vocab"])
    x0 = mc.encode_x(checkpoint, prompt)
    bundle = root / "prefill" / "bundle"
    ledger = root / "prefill" / "run"
    prefill_bundle(bundle, checkpoint, x0)
    places = select_places(
        placement(kind, cuda, hip),
        ["attn-0", "mlp-0", "attn-1", "mlp-1", "head", "kv-project-0", "kv-project-1"],
    )
    started = time.perf_counter()
    receipt = run_placed(bundle, ledger, cuda, hip, token, places)
    wall_ms = (time.perf_counter() - started) * 1000.0
    out0 = mb.read_output(ledger, "mlp-0", "OUT", (len(prompt), d))
    logits = mb.read_output(ledger, "head", "LOGITS", (len(prompt), vocab))
    k0 = mb.read_output(ledger, "kv-project-0", "K", (len(prompt), d))
    v0 = mb.read_output(ledger, "kv-project-0", "V", (len(prompt), d))
    k1 = mb.read_output(ledger, "kv-project-1", "K", (len(prompt), d))
    v1 = mb.read_output(ledger, "kv-project-1", "V", (len(prompt), d))
    return {
        "x0": x0,
        "out0": out0,
        "logits": logits,
        "kh0": load_history(k0, checkpoint),
        "vh0": load_history(v0, checkpoint),
        "kh1": load_history(k1, checkpoint),
        "vh1": load_history(v1, checkpoint),
        "receipt": receipt,
        "places": places,
        "stages": blocks,
        "context": ctx,
        "wall_ms": wall_ms,
    }


def run_step(
    checkpoint: dict,
    token_id: int,
    history_len: int,
    kh0: np.ndarray,
    vh0: np.ndarray,
    kh1: np.ndarray,
    vh1: np.ndarray,
    root: Path,
    index: int,
    cuda: str,
    hip: str,
    token: str,
    kind: str,
) -> dict:
    ctx = context(checkpoint)
    d = dim(checkpoint)
    vocab = int(checkpoint["config"]["vocab"])
    if history_len >= ctx - 1:
        raise ValueError(
            f"KV history is full ({history_len}); a sliding window changes the "
            "absolute position embeddings, so this cache cannot continue"
        )
    x = (
        checkpoint["tensors"]["embedding"][token_id]
        + checkpoint["tensors"]["position_embedding"][history_len]
    ).astype(np.float32).reshape(1, d)
    m = mask(history_len, ctx)
    bundle = root / f"step-{index:02d}" / "bundle"
    ledger = root / f"step-{index:02d}" / "run"
    step_bundle(bundle, checkpoint, x, kh0, vh0, kh1, vh1, m)
    places = select_places(placement(kind, cuda, hip), ["block-0", "block-1", "head"])
    receipt = run_placed(bundle, ledger, cuda, hip, token, places)
    knew0 = mb.read_output(ledger, "block-0", "KNEW", (1, d))
    vnew0 = mb.read_output(ledger, "block-0", "VNEW", (1, d))
    knew1 = mb.read_output(ledger, "block-1", "KNEW", (1, d))
    vnew1 = mb.read_output(ledger, "block-1", "VNEW", (1, d))
    logits = mb.read_output(ledger, "head", "LOGITS", (1, vocab))
    kh0 = kh0.copy()
    vh0 = vh0.copy()
    kh1 = kh1.copy()
    vh1 = vh1.copy()
    kh0[history_len] = knew0[0]
    vh0[history_len] = vnew0[0]
    kh1[history_len] = knew1[0]
    vh1[history_len] = vnew1[0]
    return {
        "logits": logits,
        "kh0": kh0,
        "vh0": vh0,
        "kh1": kh1,
        "vh1": vh1,
        "history_len": history_len + 1,
        "receipt": receipt,
        "places": places,
    }


def serving_bundle(
    bundle: Path,
    checkpoint: dict,
    x: np.ndarray,
    kh0: np.ndarray,
    vh0: np.ndarray,
    kh1: np.ndarray,
    vh1: np.ndarray,
    m: np.ndarray,
    copies: int,
) -> Path:
    """N independent cached decode steps in one controller run.

    This is a serving batch, not a decode loop: every copy uses the same input
    and cache and produces the same logits. It exists to hold one interactive
    lease while a concurrent batch export defers.
    """
    if not checkpoint["config"].get("causal"):
        raise ValueError("the KV serving batch needs a causal checkpoint")
    artifacts = {
        "block-listing": mb.add_blob(bundle, BLOCK_KV.read_bytes()),
        "head-listing": mb.add_blob(bundle, HEAD.read_bytes()),
        "block-0": mb.add_blob(bundle, block_payload(checkpoint, 0, kh0, vh0, m, x=x)),
        "block-1": mb.add_blob(bundle, block_payload(checkpoint, 1, kh1, vh1, m)),
        "head": mb.add_blob(bundle, head_payload(checkpoint)),
    }
    stages: list[dict] = []
    for index in range(copies):
        block0 = f"block-0-{index:02d}"
        block1 = f"block-1-{index:02d}"
        head = f"head-{index:02d}"
        add_stage(
            stages,
            block0,
            "block-listing",
            [{"artifact": "block-0"}],
            ["KNEW", "VNEW", "N2", "RES", "OUT"],
        )
        add_stage(
            stages,
            block1,
            "block-listing",
            [
                {"artifact": "block-1"},
                {"stage": block0, "output": "OUT", "stream": "X"},
            ],
            ["KNEW", "VNEW", "N2", "RES", "OUT"],
            [block0],
        )
        add_stage(
            stages,
            head,
            "head-listing",
            [
                {"artifact": "head"},
                {"stage": block1, "output": "OUT", "stream": "X"},
            ],
            ["LOGITS"],
            [block1],
        )
    return write_bundle(bundle, artifacts, stages, "kv-serving-batch")


def decode(
    checkpoint: dict,
    prompt: list[int],
    steps: int,
    root: Path,
    cuda: str,
    hip: str,
    token: str,
    kind: str,
) -> dict:
    ctx = context(checkpoint)
    if len(prompt) + steps > ctx:
        raise ValueError(
            f"prompt {len(prompt)} + decode {steps} exceeds context {ctx}; "
            "the cache is append-only up to max context"
        )
    prefill = run_prefill(checkpoint, prompt, root, cuda, hip, token, kind)
    seq = list(prompt)
    steps_out = []
    token_id = int(np.argmax(prefill["logits"][-1]))
    steps_out.append(
        {
            "step": 0,
            "source": "prefill",
            "logits": prefill["logits"][-1].copy(),
            "argmax": token_id,
            "history_len": len(prompt) - 1,
            "receipt": prefill["receipt"],
            "places": prefill["places"],
            "wall_ms": prefill["wall_ms"],
            "stage_count": 7,
        }
    )
    seq.append(token_id)
    kh0, vh0, kh1, vh1 = prefill["kh0"], prefill["vh0"], prefill["kh1"], prefill["vh1"]
    history_len = len(prompt)
    for step in range(1, steps):
        started = time.perf_counter()
        out = run_step(
            checkpoint,
            seq[-1],
            history_len,
            kh0,
            vh0,
            kh1,
            vh1,
            root,
            step,
            cuda,
            hip,
            token,
            kind,
        )
        wall_ms = (time.perf_counter() - started) * 1000.0
        kh0, vh0, kh1, vh1 = out["kh0"], out["vh0"], out["kh1"], out["vh1"]
        history_len = out["history_len"]
        token_id = int(np.argmax(out["logits"][-1]))
        steps_out.append(
            {
                "step": step,
                "source": "cache",
                "logits": out["logits"][-1].copy(),
                "argmax": token_id,
                "history_len": history_len - 1,
                "receipt": out["receipt"],
                "places": out["places"],
                "wall_ms": wall_ms,
                "stage_count": 3,
            }
        )
        seq.append(token_id)
    return {
        "sequence": seq,
        "steps": steps_out,
        "prefill": prefill,
        "placement": kind,
        "cache_bytes": int(kh0.nbytes + vh0.nbytes + kh1.nbytes + vh1.nbytes),
        "stage_count": 7 + 3 * (steps - 1),
        "total_ms": sum(step["wall_ms"] for step in steps_out),
    }


def decode_full(
    checkpoint: dict,
    prompt: list[int],
    steps: int,
    root: Path,
    cuda: str,
    hip: str,
    token: str,
    kind: str,
) -> dict:
    """Cache-off control: rerun the full causal window at every step."""
    ctx = context(checkpoint)
    vocab = int(checkpoint["config"]["vocab"])
    blocks = int(checkpoint["config"]["blocks"])
    seq = list(prompt)
    steps_out = []
    d = dim(checkpoint)
    for index in range(steps):
        window = seq[-ctx:]
        length = len(window)
        x = mc.encode_x(checkpoint, window)
        # Keep the full-window control at the fixed max-context shape so the
        # compiled artifact is reused across steps. Rows past `length` are
        # zero-padded and masked by the causal attention.
        if length < ctx:
            padded = np.zeros((ctx, d), dtype=np.float32)
            padded[:length] = x
            x = padded
        bundle = root / f"full-{index:02d}" / "bundle"
        ledger = root / f"full-{index:02d}" / "run"
        msg.write_bundle(bundle, checkpoint, x=x)
        started = time.perf_counter()
        receipt = mc.run_placed(bundle, ledger, cuda, hip, token, blocks, kind)
        wall_ms = (time.perf_counter() - started) * 1000.0
        logits = mc.read_output(ledger, "head", "LOGITS", (ctx, vocab))
        token_id = int(np.argmax(logits[length - 1]))
        seq.append(token_id)
        steps_out.append(
            {
                "step": index,
                "source": "full",
                "logits": logits[length - 1].copy(),
                "argmax": token_id,
                "wall_ms": wall_ms,
                "stage_count": 5,
                "receipt": receipt,
            }
        )
    return {
        "sequence": seq,
        "steps": steps_out,
        "placement": kind,
        "stage_count": 5 * steps,
        "total_ms": sum(step["wall_ms"] for step in steps_out),
    }
