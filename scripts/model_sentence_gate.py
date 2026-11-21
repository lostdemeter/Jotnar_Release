#!/usr/bin/env python3
"""Model flagship slice 2: checkpoint + multi-head + full sentence.

A two-block, four-head pre-norm transformer sentence:

  tokens -> embedding (controller) -> X
  X -> attn-0 (CUDA) -> mlp-0 (HIP) -> attn-1 (CUDA) -> mlp-1 (HIP)
    -> final RMSNorm + head (CUDA) -> logits [8,32]

The controller loads a `jotnar.model.checkpoint/1` manifest and F32 tensor
blobs, materializes the token embedding, and sends each stage one listing plus
payloads. The executors see no model manifest or weights.

The checkpoint here is a deterministic F32 fixture (the tree has no trained F32
transformer checkpoint); the container, loader, placement, and reference paths
are real. A trained checkpoint can replace the fixture without changing the
graph. The reference is numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import model_block_gate as mb  # noqa: E402
import model_common as mc  # noqa: E402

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


def make_checkpoint(seed: int, blocks: int) -> dict:
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(DH)
    tensors = {
        "embedding": rng.uniform(-0.3, 0.3, (VOCAB, D)).astype(np.float32),
        "final_norm": np.ones(D, dtype=np.float32),
        "head": rng.uniform(-0.05, 0.05, (D, VOCAB)).astype(np.float32),
    }
    for index in range(blocks):
        prefix = f"block{index}."
        tensors[prefix + "WQ"] = (
            rng.uniform(-0.02, 0.02, (D, D)) * scale
        ).astype(np.float32)
        for name in ("WK", "WV", "WO"):
            tensors[prefix + name] = rng.uniform(-0.02, 0.02, (D, D)).astype(
                np.float32
            )
        tensors[prefix + "W1"] = rng.uniform(-0.02, 0.02, (D, INTER)).astype(
            np.float32
        )
        tensors[prefix + "WUP"] = rng.uniform(-0.02, 0.02, (D, INTER)).astype(
            np.float32
        )
        tensors[prefix + "W2"] = rng.uniform(-0.02, 0.02, (INTER, D)).astype(
            np.float32
        )
        tensors[prefix + "R1"] = np.ones(D, dtype=np.float32)
        tensors[prefix + "R2"] = np.ones(D, dtype=np.float32)
    return {
        "config": {
            "blocks": blocks,
            "d_model": D,
            "tokens": N,
            "heads": HEADS,
            "head_dim": DH,
            "inter": INTER,
            "vocab": VOCAB,
            "eps": EPS,
            "seed": seed,
        },
        "tokens": TOKENS,
        "tensors": tensors,
    }


def write_checkpoint(directory: Path, checkpoint: dict) -> Path:
    if directory.exists():
        shutil.rmtree(directory)
    (directory / "tensors").mkdir(parents=True)
    manifest_tensors = {}
    for name, value in checkpoint["tensors"].items():
        data = value.astype("<f4").tobytes()
        rel = f"tensors/{name}.bin"
        (directory / rel).write_bytes(data)
        manifest_tensors[name] = {
            "dtype": "F32",
            "shape": list(value.shape),
            "sha256": hashlib.sha256(data).hexdigest(),
            "path": rel,
        }
    manifest = {
        "schema": "jotnar.model.checkpoint/1",
        "name": "tiny-transformer-fixture",
        "config": checkpoint["config"],
        "tokens": checkpoint["tokens"],
        "tensors": manifest_tensors,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path



def run_bundle(
    bundle: Path,
    ledger: Path,
    cuda: str,
    hip: str,
    token: str,
    blocks: int,
    places: dict[str, str] | None = None,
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
    if places is None:
        places = {}
        for index in range(blocks):
            places[f"attn-{index}"] = cuda
            places[f"mlp-{index}"] = hip
        places["head"] = cuda
    for stage, addr in places.items():
        cmd += ["--place", f"{stage}={addr}"]
    mb.run(cmd)
    return json.loads((ledger / "receipt.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", default=DEFAULT_CUDA)
    ap.add_argument("--hip", default=DEFAULT_HIP)
    ap.add_argument("--token", default="test")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/tmp/opencode/model-sentence-gate")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    for addr in (args.cuda, args.hip):
        if not mb.reachable(addr):
            print(f"GPU runner is not reachable at {addr}")
            return 2
    for path in (ATTN4, MLP, HEAD):
        if not path.exists():
            print(f"missing {path}")
            return 2
    if args.blocks < 1:
        print("--blocks must be >= 1")
        return 2
    if not args.no_build:
        mb.build()
    for path in (CONTROLLER, JOTNAR):
        if not path.exists():
            print(f"missing {path}; run without --no-build")
            return 2

    out = Path(args.out).absolute()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    fixture = make_checkpoint(args.seed, args.blocks)
    checkpoint_path = write_checkpoint(out / "checkpoint", fixture)
    checkpoint = mc.load_checkpoint(out / "checkpoint")
    expected_blocks, expected_logits, _ = mc.reference(checkpoint)
    bundle = mc.write_bundle(out / "bundle", checkpoint)

    ledger = out / "run"
    receipt = run_bundle(
        bundle, ledger, args.cuda, args.hip, args.token, args.blocks
    )
    stages = receipt.get("stages") or {}
    logits = mb.read_output(ledger, "head", "LOGITS", (N, VOCAB))
    block_checks = {
        f"block{index}": mb.compare(
            mb.read_output(ledger, f"mlp-{index}", "OUT", (N, D)),
            expected_blocks[index]["OUT"],
        )
        for index in range(args.blocks)
    }
    logits_check = mb.compare(logits, expected_logits)
    checks = dict(block_checks)
    checks["logits"] = logits_check
    exact = all(item["max_abs"] <= args.atol for item in checks.values())

    ledger2 = out / "run-repeat"
    receipt2 = run_bundle(
        bundle, ledger2, args.cuda, args.hip, args.token, args.blocks
    )
    repeated = (
        (ledger / "stages" / "head" / "LOGITS").read_bytes()
        == (ledger2 / "stages" / "head" / "LOGITS").read_bytes()
    )
    blocks_repeated = all(
        (ledger / "stages" / f"mlp-{index}" / "OUT").read_bytes()
        == (ledger2 / "stages" / f"mlp-{index}" / "OUT").read_bytes()
        for index in range(args.blocks)
    )

    control = json.loads(json.dumps(fixture, default=lambda x: x.tolist()))
    control["tensors"]["head"] = (
        np.asarray(control["tensors"]["head"], dtype=np.float32) + 0.5
    ).tolist()
    control_tensors = {
        name: np.asarray(value, dtype=np.float32)
        for name, value in control["tensors"].items()
    }
    control_checkpoint = {
        "config": control["config"],
        "tokens": control["tokens"],
        "tensors": control_tensors,
        "sha256": "control",
    }
    _, control_expected_logits, _ = mc.reference(control_checkpoint)
    control_bundle = mc.write_bundle(out / "control-bundle", control_checkpoint)
    control_ledger = out / "control"
    control_receipt = run_bundle(
        control_bundle, control_ledger, args.cuda, args.hip, args.token, args.blocks
    )
    control_logits = mb.read_output(control_ledger, "head", "LOGITS", (N, VOCAB))
    control_vs_perturbed = mb.compare(control_logits, control_expected_logits)
    control_vs_original = mb.compare(control_logits, expected_logits)
    control_ok = bool(
        control_vs_perturbed["max_abs"] <= args.atol
        and control_vs_original["max_abs"] > 1e-2
    )

    attn_targets = [
        (stages.get(f"attn-{index}") or {}).get("executor")
        for index in range(args.blocks)
    ]
    mlp_targets = [
        (stages.get(f"mlp-{index}") or {}).get("executor")
        for index in range(args.blocks)
    ]
    head_target = (stages.get("head") or {}).get("executor")
    both_targets = bool(
        all(target == args.cuda for target in attn_targets)
        and all(target == args.hip for target in mlp_targets)
        and head_target == args.cuda
    )
    done = bool(stages) and all(
        (record or {}).get("state") == "done" for record in stages.values()
    )
    deterministic = bool(repeated and blocks_repeated)
    ok = bool(
        receipt.get("ok")
        and done
        and exact
        and deterministic
        and control_ok
        and both_targets
    )

    summary = {
        "schema": "jotnar.model.sentence_gate/1",
        "ok": ok,
        "cuda": args.cuda,
        "hip": args.hip,
        "checkpoint": {
            "schema": "jotnar.model.checkpoint/1",
            "manifest": str(checkpoint_path),
            "sha256": checkpoint["sha256"],
            "config": checkpoint["config"],
            "tokens": checkpoint["tokens"],
            "note": "deterministic F32 fixture; replace with a trained checkpoint",
        },
        "atol": args.atol,
        "receipt": str(ledger / "receipt.json"),
        "stages": {
            name: {
                "state": (stages.get(name) or {}).get("state"),
                "executor": (stages.get(name) or {}).get("executor"),
                "job_id": (stages.get(name) or {}).get("job_id"),
                "outputs": (stages.get(name) or {}).get("outputs"),
            }
            for name in [f"{kind}-{index}" for index in range(args.blocks) for kind in ("attn", "mlp")]
            + ["head"]
        },
        "checks": checks,
        "exact": exact,
        "determinism": {"ok": deterministic, "logits": repeated, "blocks": blocks_repeated},
        "control": {
            "ok": control_ok,
            "vs_perturbed": control_vs_perturbed,
            "vs_original": control_vs_original,
        },
        "placement": receipt.get("placement"),
        "both_targets": both_targets,
        "evidence": {
            "checkpoint": str(out / "checkpoint"),
            "bundle": str(bundle),
            "ledger": str(ledger),
            "repeat_ledger": str(ledger2),
            "control_bundle": str(control_bundle),
            "control_ledger": str(control_ledger),
            "summary": str(out / "model-sentence-gate.json"),
        },
    }
    (out / "model-sentence-gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
