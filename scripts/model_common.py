#!/usr/bin/env python3
"""Shared helpers for the model gates.

This is the single home for the checkpoint loader, the numpy reference block
and full sentence, the causal mask, the bundle writer, the controller-side
embedding, the placement policies, and the runner wrapper. The decode, perf,
sentence, KV, and lease gates import this module instead of forking or
aliasing the helpers.

Executors still receive one listing plus payloads; the checkpoint, tokenizer,
decode policy, KV cache, and position embedding stay in the controller.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import model_block_gate as mb

ROOT = Path(__file__).resolve().parent.parent
CONTROLLER = ROOT / "target" / "release" / "jotnar-workload"
JOTNAR = ROOT / "target" / "release" / "jotnar"
ATTN4 = ROOT / "demos" / "model-block" / "attn4.asm"
ATTN4_CAUSAL = ROOT / "demos" / "model-block" / "attn4-causal.asm"
MLP = ROOT / "demos" / "model-block" / "mlp.asm"
HEAD = ROOT / "demos" / "model-block" / "head.asm"
DEFAULT_CUDA = "192.168.1.116:9997"
DEFAULT_HIP = "192.168.1.195:9997"

D = 64
N = 8
HEADS = 4
DH = 16
INTER = 128
VOCAB = 32
EPS = 1e-5
TOKENS = [1, 4, 2, 8, 5, 3, 7, 6]

payload = mb.payload
compare = mb.compare
read_output = mb.read_output
reachable = mb.reachable
run = mb.run
build = mb.build


def load_checkpoint(directory: Path) -> dict:
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "jotnar.model.checkpoint/1":
        raise SystemExit("checkpoint schema is not jotnar.model.checkpoint/1")
    fmt = manifest.get("format") or {"version": 1, "dtype": "F32"}
    if int(fmt.get("version", 1)) != 1:
        raise SystemExit(f"checkpoint format version {fmt.get('version')} is not supported")
    if fmt.get("dtype", "F32") != "F32":
        raise SystemExit(f"checkpoint dtype {fmt.get('dtype')} is not supported (need F32)")
    tensors = {}
    for name, entry in manifest["tensors"].items():
        path = directory / entry["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"checkpoint tensor {name} hash mismatch")
        if entry["dtype"] != "F32":
            raise SystemExit(f"checkpoint tensor {name} is not F32")
        values = np.frombuffer(data, dtype="<f4")
        shape = tuple(int(x) for x in entry["shape"])
        if values.size != int(np.prod(shape)):
            raise SystemExit(f"checkpoint tensor {name} size mismatch")
        tensors[name] = values.reshape(shape).copy()
    return {
        "config": manifest["config"],
        "tokens": manifest["tokens"],
        "tensors": tensors,
        "name": manifest.get("name"),
        "tokenizer": manifest.get("tokenizer"),
        "training": manifest.get("training"),
        "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def block_weights(checkpoint: dict, index: int) -> dict[str, np.ndarray]:
    prefix = f"block{index}."
    return {
        key: checkpoint["tensors"][prefix + key]
        for key in ("WQ", "WK", "WV", "WO", "W1", "WUP", "W2", "R1", "R2")
    }


def causal_mask(rows: int) -> np.ndarray:
    """Additive causal mask: 0 on/below the diagonal, -1e9 above it."""
    value = np.triu(np.full((rows, rows), -1.0e9, dtype=np.float32), k=1)
    return value


def reference_block(
    x: np.ndarray, w: dict[str, np.ndarray], causal: bool = False
) -> dict[str, np.ndarray]:
    n1 = mb.rmsnorm(x, w["R1"])
    q = n1 @ w["WQ"]
    k = n1 @ w["WK"]
    v = n1 @ w["WV"]
    heads = []
    mask = causal_mask(len(x)) if causal else None
    for head in range(HEADS):
        start = head * DH
        stop = start + DH
        scores = q[:, start:stop] @ k[:, start:stop].T
        if mask is not None:
            scores = scores + mask
        probs = mb.softmax(scores)
        heads.append(probs @ v[:, start:stop])
    o = np.concatenate(heads, axis=1) @ w["WO"]
    res = (x + o).astype(np.float32)
    n2 = mb.rmsnorm(res, w["R2"])
    g = n2 @ w["W1"]
    u = n2 @ w["WUP"]
    m = ((g * (1.0 / (1.0 + np.exp(-g)))) * u).astype(np.float32)
    d = m @ w["W2"]
    out = (res + d).astype(np.float32)
    return {"N2": n2, "RES": res, "OUT": out}


def reference_from_x(
    checkpoint: dict, x: np.ndarray
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Run the blocks, final norm, and head from an explicit activation."""
    x = x.astype(np.float32)
    causal = bool(checkpoint["config"].get("causal", False))
    outputs = []
    for index in range(checkpoint["config"]["blocks"]):
        block = reference_block(x, block_weights(checkpoint, index), causal=causal)
        outputs.append(block)
        x = block["OUT"]
    final = mb.rmsnorm(x, checkpoint["tensors"]["final_norm"])
    logits = (final @ checkpoint["tensors"]["head"]).astype(np.float32)
    return outputs, logits, x


def reference(checkpoint: dict) -> tuple[list[dict], np.ndarray, np.ndarray]:
    tokens = checkpoint["tokens"]
    x = checkpoint["tensors"]["embedding"][tokens].astype(np.float32)
    return reference_from_x(checkpoint, x)


def add_blob(bundle: Path, data: bytes) -> dict:
    digest = hashlib.sha256(data).hexdigest()
    rel = f"blobs/{digest}"
    dest = bundle / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(data)
    return {"sha256": digest, "bytes": len(data), "path": rel}


def write_bundle(bundle: Path, checkpoint: dict, x: np.ndarray | None = None) -> Path:
    bundle.mkdir(parents=True, exist_ok=True)
    blocks = checkpoint["config"]["blocks"]
    tokens = checkpoint["tokens"]
    causal = bool(checkpoint["config"].get("causal", False))
    if x is None:
        x = checkpoint["tensors"]["embedding"][tokens].astype(np.float32)
    else:
        x = x.astype(np.float32)
    rows = len(x)
    mask = causal_mask(rows) if causal else None
    listing = ATTN4_CAUSAL if causal else ATTN4
    artifacts = {
        "attn4-listing": add_blob(bundle, listing.read_bytes()),
        "mlp-listing": add_blob(bundle, MLP.read_bytes()),
        "head-listing": add_blob(bundle, HEAD.read_bytes()),
    }
    stages = []
    for index in range(blocks):
        prefix = f"block{index}."
        tensors = checkpoint["tensors"]
        attn_payload = {
            key: tensors[prefix + key]
            for key in ("WQ", "WK", "WV", "WO", "R1", "R2")
        }
        if index == 0:
            attn_payload["X"] = x
        if mask is not None:
            attn_payload["MASK"] = mask
        mlp_payload = {
            key: tensors[prefix + key] for key in ("W1", "WUP", "W2")
        }
        artifacts[f"attn-weights-{index}"] = add_blob(
            bundle, mb.payload(attn_payload)
        )
        artifacts[f"mlp-weights-{index}"] = add_blob(
            bundle, mb.payload(mlp_payload)
        )
        attn_name = f"attn-{index}"
        mlp_name = f"mlp-{index}"
        attn_payloads = [{"artifact": f"attn-weights-{index}"}]
        depends = []
        if index > 0:
            depends = [f"mlp-{index - 1}"]
            attn_payloads.append(
                {"stage": f"mlp-{index - 1}", "output": "OUT", "stream": "X"}
            )
        stages.append(
            {
                "name": attn_name,
                "depends_on": depends,
                "executor": {"kind": "gpu", "target": "any"},
                "command": [],
                "inputs": {},
                "outputs": ["N2", "RES"],
                "timeout_ms": 120000,
                "gpu": {
                    "listing": {"artifact": "attn4-listing"},
                    "payloads": attn_payloads,
                    "frames": 1,
                    "count": 1,
                },
            }
        )
        stages.append(
            {
                "name": mlp_name,
                "depends_on": [attn_name],
                "executor": {"kind": "gpu", "target": "any"},
                "command": [],
                "inputs": {},
                "outputs": ["OUT"],
                "timeout_ms": 120000,
                "gpu": {
                    "listing": {"artifact": "mlp-listing"},
                    "payloads": [
                        {"artifact": f"mlp-weights-{index}"},
                        {"stage": attn_name, "output": "N2", "stream": "N2"},
                        {"stage": attn_name, "output": "RES", "stream": "RES"},
                    ],
                    "frames": 1,
                    "count": 1,
                },
            }
        )
    head_payload = {
        "R": checkpoint["tensors"]["final_norm"],
        "HEAD": checkpoint["tensors"]["head"],
    }
    artifacts["head-weights"] = add_blob(bundle, mb.payload(head_payload))
    stages.append(
        {
            "name": "head",
            "depends_on": [f"mlp-{blocks - 1}"],
            "executor": {"kind": "gpu", "target": "any"},
            "command": [],
            "inputs": {},
            "outputs": ["LOGITS"],
            "timeout_ms": 120000,
            "gpu": {
                "listing": {"artifact": "head-listing"},
                "payloads": [
                    {"artifact": "head-weights"},
                    {
                        "stage": f"mlp-{blocks - 1}",
                        "output": "OUT",
                        "stream": "X",
                    },
                ],
                "frames": 1,
                "count": 1,
            },
        }
    )
    manifest = {
        "schema": "jotnar.workload/1",
        "name": "model-sentence",
        "version": "1",
        "description": "four-head transformer sentence: attention/head on CUDA, MLP on HIP",
        "artifacts": artifacts,
        "stages": stages,
    }
    path = bundle / "bundle.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def encode_x(checkpoint: dict, tokens: list[int]) -> np.ndarray:
    """Controller-side embedding: token table plus learned position table."""
    x = checkpoint["tensors"]["embedding"][tokens].astype(np.float32)
    pos = checkpoint["tensors"].get("position_embedding")
    if pos is not None:
        x = (x + pos[: len(tokens)]).astype(np.float32)
    return x


def is_trained(checkpoint: dict) -> bool:
    return bool(checkpoint.get("training")) if "training" in checkpoint else False


def placement(kind: str, cuda: str, hip: str, blocks: int) -> dict[str, str]:
    """Return stage -> address for a named placement policy."""
    places = {}
    if kind == "pipeline":
        for index in range(blocks):
            places[f"attn-{index}"] = cuda
            places[f"mlp-{index}"] = hip
        places["head"] = cuda
    elif kind in ("single-cuda", "cuda"):
        for index in range(blocks):
            places[f"attn-{index}"] = cuda
            places[f"mlp-{index}"] = cuda
        places["head"] = cuda
    elif kind in ("single-hip", "hip"):
        for index in range(blocks):
            places[f"attn-{index}"] = hip
            places[f"mlp-{index}"] = hip
        places["head"] = hip
    elif kind == "cuda-client" or kind == "hip-client":
        addr = cuda if kind == "cuda-client" else hip
        for index in range(blocks):
            places[f"attn-{index}"] = addr
            places[f"mlp-{index}"] = addr
        places["head"] = addr
    else:
        raise ValueError(f"unknown placement {kind!r}")
    return places


def run_placed(
    bundle: Path,
    ledger: Path,
    cuda: str,
    hip: str,
    token: str,
    blocks: int,
    kind: str,
) -> dict:
    if ledger.exists():
        shutil.rmtree(ledger)
    cmd = [
        str(CONTROLLER),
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
    for stage, addr in placement(kind, cuda, hip, blocks).items():
        cmd += ["--place", f"{stage}={addr}"]
    run(cmd)
    return json.loads((ledger / "receipt.json").read_text())


def stage_intervals(receipt: dict) -> dict[str, dict]:
    stages = receipt.get("stages") or {}
    return {
        name: {
            "start": int(record.get("started_ms") or 0),
            "finish": int(record.get("finished_ms") or 0),
            "executor": record.get("executor"),
            "state": record.get("state"),
            "timing": record.get("timing"),
        }
        for name, record in stages.items()
    }


def utilization(receipt: dict) -> dict:
    """Busy time per executor and makespan from the receipt's stage clocks."""
    intervals = stage_intervals(receipt)
    if not intervals:
        return {"makespan_ms": 0, "executors": {}, "critical_path_ms": 0}
    start = min(item["start"] for item in intervals.values() if item["start"])
    finish = max(item["finish"] for item in intervals.values())
    makespan = max(0, finish - start)
    per_exec: dict[str, int] = {}
    for item in intervals.values():
        if not item["start"] or not item["finish"]:
            continue
        per_exec[item["executor"]] = per_exec.get(item["executor"], 0) + (
            item["finish"] - item["start"]
        )
    critical = sum(
        item["finish"] - item["start"]
        for item in intervals.values()
        if item["start"] and item["finish"]
    )
    return {
        "start_ms": start,
        "finish_ms": finish,
        "makespan_ms": makespan,
        "critical_path_ms": critical,
        "executors": {
            addr: {
                "busy_ms": busy,
                "utilization": (busy / makespan) if makespan else 0.0,
            }
            for addr, busy in per_exec.items()
        },
    }


def timing_classes(receipt: dict) -> dict[str, int]:
    """How many stages reported a compile/build or a warm cache hit."""
    build = warm = 0
    for record in (receipt.get("stages") or {}).values():
        timing = record.get("timing") or {}
        if (timing.get("compile_ms") or 0) or (timing.get("build_ms") or 0):
            build += 1
        if timing.get("cache_hit"):
            warm += 1
    return {"stages": len(receipt.get("stages") or {}), "built": build, "cache_hit": warm}
