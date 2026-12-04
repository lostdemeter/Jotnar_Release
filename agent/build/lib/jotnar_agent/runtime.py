"""Runtime backend detection and model-path helpers."""
import os
from pathlib import Path

DEFAULT_MODEL = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c")
MODEL_GB = 15.2


def model_path(override=None):
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.abspath(os.path.expanduser(
        os.environ.get("JOTNAR_MODEL")
        or os.environ.get("QWEN_MODEL")
        or DEFAULT_MODEL))


def detect_torch():
    """Return torch/backend/GPU info without failing when torch is absent."""
    try:
        import torch
    except Exception as e:  # pragma: no cover - depends on the host
        return {"available": False, "backend": "unavailable",
                "error": f"{type(e).__name__}: {e}"}

    hip = getattr(torch.version, "hip", None)
    cuda = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) is not None
                  and torch.backends.mps.is_available())
    if hip:
        backend = "rocm"
    elif cuda:
        backend = "cuda"
    elif mps_ok:
        backend = "mps"
    else:
        backend = "cpu"

    info = {"available": True, "version": torch.__version__,
            "hip": hip, "cuda": cuda, "mps": mps_ok,
            "backend": backend, "device_count": 0}
    if cuda:
        try:
            p = torch.cuda.get_device_properties(0)
            info["device_count"] = torch.cuda.device_count()
            info["gpu"] = p.name
            info["vram_gb"] = round(p.total_memory / 1e9, 2)
        except Exception as e:
            info["gpu_error"] = f"{type(e).__name__}: {e}"
    return info


def pick_device(info=None):
    info = info or detect_torch()
    if info.get("cuda"):
        return "cuda"
    if info.get("mps"):
        return "mps"
    return "cpu"


def dir_size_gb(path):
    p = Path(path)
    if not p.exists():
        return None
    total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file():  # follows symlinks, so HF snapshots count
                total += f.stat().st_size
        except OSError:
            pass
    return round(total / 1e9, 2)


def vram_advice(vram_gb, model_gb=MODEL_GB):
    if vram_gb is None:
        return {"status": "unknown",
                "message": "no GPU VRAM reported; CPU inference"}
    if vram_gb >= model_gb + 2.0:
        return {"status": "ok",
                "message": f"{vram_gb:.1f} GB VRAM fits "
                           f"{model_gb:.1f} GB fp16"}
    if vram_gb >= 12.0:
        return {"status": "tight",
                "message": f"{vram_gb:.1f} GB VRAM is tight for "
                           f"{model_gb:.1f} GB; expect OOM"}
    return {"status": "too_small",
            "message": f"{vram_gb:.1f} GB VRAM is too small for 7B fp16; "
                       f"use CPU or a smaller model"}
