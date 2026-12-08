#!/usr/bin/env python3
"""Download (if needed), convert, build, and test the Jotnar Qwen2-7B lane.

Everything is written under --work (default ~/.cache/jotnar/llm); no model data
enters the repository.

Steps:
  1. resolve the model: an HF safetensors snapshot or a .gguf file
  2. convert it with llm/tools/convert_model.py
  3. generate the decode/prefill listings with llm/gen/*.py
  4. build the Jotnar artifacts with `jotnar build --target cuda|hip`
  5. run the calc_explain agent task through the resident service

Examples:
  python llm/tools/setup_model.py --work ~/.cache/jotnar/llm
  python llm/tools/setup_model.py --target hip --download
  python llm/tools/setup_model.py --model ~/models/q2.gguf --source gguf
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_probe import qk_permute_for  # one Q/K layout rule

REPO = Path(__file__).resolve().parents[2]
HF_REPO = "Qwen/Qwen2-7B-Instruct"
GGUF_REPO = "Qwen/Qwen2-7B-Instruct-GGUF"
GGUF_FILE = "qwen2-7b-instruct-q5_k_m.gguf"
DEFAULT_SNAP = Path(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"))


def run(cmd, env=None, cwd=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    r = subprocess.run([str(x) for x in cmd], env=env, cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f"command failed rc={r.returncode}")


def default_target():
    if shutil.which("hipcc") or Path("/opt/rocm/bin/hipcc").exists():
        return "hip"
    if shutil.which("nvcc"):
        return "cuda"
    return "cuda"


def resolve_model(a, work):
    if a.model:
        return Path(a.model).expanduser()
    if a.source == "gguf" or (a.source == "auto" and (work / "model.gguf").exists()):
        p = work / "model.gguf"
        if p.exists():
            return p
        if not a.download:
            raise SystemExit("no GGUF; pass --model or --download")
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(GGUF_REPO, GGUF_FILE,
                                    local_dir=str(work / "hf")))
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(HF_REPO, local_files_only=True))
    except Exception:
        if DEFAULT_SNAP.exists():
            return DEFAULT_SNAP
        if not a.download:
            raise SystemExit(
                f"no local snapshot for {HF_REPO}; pass --download")
        return Path(snapshot_download(HF_REPO))


def snapshot_for_tokenizer(a, model, work):
    """The tokenizer always comes from the HF snapshot, even for GGUF."""
    if model.suffix != ".gguf":
        return model
    if a.snapshot:
        return Path(a.snapshot).expanduser()
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(HF_REPO, local_files_only=True))
    except Exception:
        if DEFAULT_SNAP.exists():
            return DEFAULT_SNAP
        if not a.download:
            raise SystemExit(
                "GGUF needs a tokenizer snapshot; pass --snapshot or --download")
        allow = ["config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.json", "merges.txt"]
        return Path(snapshot_download(HF_REPO, allow_patterns=allow))


def base_env(tmax, target, work, snapshot, fused_layer=False):
    env = os.environ.copy()
    env.update(
        JOTNAR_REPO=str(REPO),
        JOTNAR_LLM_WORK=str(work),
        JOTNAR_RUN_ROOT=str(work / "runs"),
        JOTNAR_RUN=str(work / "runs" / "agent-jotnar"),
        JOTNAR_IO=str(work / "decode_io"),
        JOTNAR_DECODE=str(work / "decode_io"),
        JOTNAR_EMB=str(work / "embed_f32.npy"),
        JOTNAR_PREFILL=str(work / "runs" / "agent-prefill"),
        JOTNAR_PREFILL_1024=str(work / "runs" / "agent-prefill-1024"),
        JOTNAR_PREFILL_IO_1024=str(work / "prefill1024_io"),
        JOTNAR_PREFILL_IO_2048=str(work / "decode_io"),
        JOTNAR_IPC=str(work / "jotnar_ipc.txt"),
        JOTNAR_TASK_ROOT=str(work / "tasks"),
        JOTNAR_STATS=str(work / "jotnar_agent_stats.json"),
        JOTNAR_SNAP=str(snapshot),
        JOTNAR_GEOM=str(work / "manifest.json"),
        KV_TMAX=str(tmax),
        JOTNAR_TMAX=str(tmax),
        QWEN_BACKEND="jotnar",
    )
    env.pop("JOTNAR_SOCKET", None)
    if target == "hip":
        env.update(KV_F16="1", HIP_ARCH=env.get("HIP_ARCH", "gfx1100"))
        if fused_layer:
            env["KV_FUSED_LAYER"] = "1"
        else:
            env.pop("KV_FUSED_LAYER", None)
    else:
        env.pop("KV_FUSED_LAYER", None)
        env.pop("KV_F16", None)
    return env


def convert(a, model, work, env):
    marker = work / "manifest.json"
    if marker.exists() and not a.force:
        print(f"convert: {marker} exists (use --force to redo)")
        return
    cmd = [sys.executable, REPO / "llm" / "tools" / "convert_model.py",
           "--model", model, "--out", work, "--tmax", a.tmax]
    src = "gguf" if str(model).endswith(".gguf") else "safetensors"
    perm = qk_permute_for(src)
    if perm is not None:
        cmd += ["--qk-permute", "yes" if perm else "no"]
    if a.config:
        cmd += ["--config", a.config]
    if a.verify_ref:
        cmd += ["--verify-ref", a.verify_ref]
    if a.no_per_layer:
        cmd += ["--no-per-layer"]
    run(cmd, env)


def link_weights(src, dst):
    """The S=1024 prefill IO needs the weight streams, not just P_*."""
    for p in src.iterdir():
        if p.name.startswith("P_") or p.name in ("X.f32", "POS.i64", "LEN.i64"):
            continue
        d = dst / p.name
        if d.exists() or d.is_symlink():
            continue
        try:
            d.symlink_to(os.path.relpath(p, d.parent))
        except OSError:
            pass


def generate(work, env):
    lst = work / "listings"
    lst.mkdir(parents=True, exist_ok=True)
    e = dict(env, KV_ASM_OUT=str(lst / "decode.asm"))
    run([sys.executable, REPO / "llm" / "gen" / "gen_decode_merged.py"], e)
    shutil.copy(work / "decode_merged" / "shapes.json",
                lst / "decode_shapes.json")
    for s, name, io in ((1024, "prefill1024", work / "prefill1024_io"),
                        (2048, "prefill2048", work / "decode_io")):
        e = dict(env, KV_PREFILL_S=str(s), KV_PREFILL_IO=str(io),
                 KV_ASM_OUT=str(lst / f"{name}.asm"))
        run([sys.executable, REPO / "llm" / "gen" / "gen_prefill_merged.py"], e)
        shutil.copy(work / "prefill_merged" / "shapes.json",
                    lst / f"{name}_shapes.json")
        if s == 1024:
            link_weights(work / "decode_io", io)
    print(f"listings: {lst}")


def build(a, work, target, env):
    jotnar = Path(os.environ.get("JOTNAR_BIN",
                                 REPO / "target" / "release" / "jotnar"))
    if not jotnar.exists():
        raise SystemExit(f"{jotnar} missing; run cargo build --release -p jotnar")
    lst = work / "listings"
    jobs = [
        (lst / "decode.asm", lst / "decode_shapes.json", "TOK",
         work / "runs" / "agent-jotnar"),
        (lst / "prefill1024.asm", lst / "prefill1024_shapes.json", "P_TOK",
         work / "runs" / "agent-prefill-1024"),
        (lst / "prefill2048.asm", lst / "prefill2048_shapes.json", "P_TOK",
         work / "runs" / "agent-prefill"),
    ]
    for asm, shapes, outs, wd in jobs:
        run([jotnar, "build", asm, "--payload", shapes, "--outputs", outs,
             "--target", target, "--shape-only", "--opt=2",
             "--workdir", wd, "--name", "model"], env)
        print(f"built {wd}")


def test(work, env, target):
    out = work / f"test_calc_{target}.json"
    run([sys.executable, REPO / "llm" / "runtime" / "agent_tasks.py",
         "--only", "calc_explain", "--out", out], env)
    r = json.loads(Path(out).read_text())[0]
    print(f"test: {'PASS' if r['passed'] else 'FAIL'} "
          f"{r['tokens']} tokens in {r['wall_s']}s "
          f"gen {r['gen_s']}s checks={r['checks']}")
    if not r["passed"]:
        raise SystemExit("pipeline test failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(Path.home() / ".cache" / "jotnar" / "llm"))
    ap.add_argument("--model", default="", help="snapshot dir or .gguf")
    ap.add_argument("--source", choices=("auto", "safetensors", "gguf"),
                    default="auto")
    ap.add_argument("--snapshot", default="", help="tokenizer snapshot for GGUF")
    ap.add_argument("--config", default="",
                    help="config.json for geometry (GGUF has no config file)")
    ap.add_argument("--target", choices=("cuda", "hip"), default=default_target())
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--force", action="store_true", help="reconvert")
    ap.add_argument("--verify-ref", default="",
                    help="existing per-layer cache to compare against")
    ap.add_argument("--no-convert", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--no-per-layer", action="store_true",
                    help="skip the 14 GB model_f16_io tree (agent harness only)")
    ap.add_argument("--fused-layer", action="store_true",
                    help="use the 7B-only QWEN_LAYER fused decode")
    a = ap.parse_args()

    for m in ("numpy", "safetensors", "ml_dtypes"):
        try:
            __import__(m)
        except ImportError:
            raise SystemExit(f"missing {m}; pip install -r llm/requirements.txt")

    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    model = resolve_model(a, work)
    snapshot = snapshot_for_tokenizer(a, model, work)
    env = base_env(a.tmax, a.target, work, snapshot,
                   getattr(a, "fused_layer", False))
    print(f"work={work}\nmodel={model}\nsnapshot={snapshot}\ntarget={a.target}")

    if not a.no_convert:
        if model.suffix == ".gguf":
            try:
                __import__("gguf")
            except ImportError:
                raise SystemExit("GGUF needs the gguf package")
        convert(a, model, work, env)
    if not a.no_build:
        generate(work, env)
        build(a, work, a.target, env)
    if not a.no_test:
        test(work, env, a.target)


if __name__ == "__main__":
    main()
