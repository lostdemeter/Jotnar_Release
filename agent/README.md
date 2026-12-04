# jotnar-agent

Deployable packaging of the frozen `qwen7b-agent-v9` stack. v10 adds:

- backend auto-detection (ROCm/HIP, CUDA, CPU, optional MPS)
- `jotnar-agent doctor` — torch/GPU/VRAM/model/TTS/STT/audio report
- a terminal REPL (next slice)
- `install.sh` and `deploy_ssh.sh` (next slices)

## Slice 1 (this tree)

`doctor` + backend detection only. Nothing here changes the frozen v9 bridge.

```sh
PYTHONPATH=agent/src python3 -m jotnar_agent doctor
PYTHONPATH=agent/src python3 -m jotnar_agent doctor --json
PYTHONPATH=agent/src python3 -m jotnar_agent version
```

## Install (dev, once the next slices land)

The installer owns the torch wheel because the backend matters:

```sh
./install.sh                 # auto-detect
./install.sh --backend rocm  # force
./install.sh --cpu
./install.sh --tts --stt
```

The Python package itself declares `torch` as a dependency, but the install
command chooses the index (`rocm6.2`, CUDA, or CPU) and pins it so a later
`pip install` cannot swap it.

## Backend signal

```text
torch.version.hip != None  -> rocm
torch.cuda.is_available()  -> cuda
torch.backends.mps         -> mps
else                       -> cpu
```

Both CUDA and ROCm report `cuda=True`, so `torch.version.hip` is the
discriminator. `nvidia-smi`, `rocminfo`, and `/dev/kfd` are torch-free
fallbacks for the installer.

## Model

Default: `~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/f2826…`
Override with `JOTNAR_MODEL` (or `QWEN_MODEL`). The doctor reports whether the
model exists, its disk size, and whether the detected VRAM can hold 7B fp16
(~16 GB).
