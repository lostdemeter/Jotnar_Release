# jotnar-agent

Deployable packaging of the frozen `qwen7b-agent-v9` stack. v10 adds:

- backend auto-detection (ROCm/HIP, CUDA, CPU, optional MPS)
- `jotnar-agent doctor` — torch/GPU/VRAM/model/TTS/STT/audio report
- a terminal REPL (next slice)
- `install.sh` and `deploy_ssh.sh` (next slices)

## Slice 2 (this tree)

- `jotnar-agent` package + `doctor` + backend detection (slice 1).
- `install.sh` — local one-and-done install.
- `deploy_ssh.sh` — remote one-and-done install.
- Validated on `mintsession2`: fresh venv, ROCm torch 2.5.1+rocm6.2,
  RX 7900 XTX, model 15.24 GB, TTS + STT ready.
- Next slice: extract the agent loop/tools and add the terminal REPL.

Nothing here changes the frozen v9 bridge.

```sh
PYTHONPATH=agent/src python3 -m jotnar_agent doctor
PYTHONPATH=agent/src python3 -m jotnar_agent doctor --json
```

## Install (local)

```sh
./install.sh                 # auto-detect backend
./install.sh --backend rocm  # force
./install.sh --cpu
./install.sh --tts --stt
./install.sh --dry-run
```

The installer owns the torch wheel because the backend matters: it chooses the
ROCm/CUDA/CPU index, writes a constraints file pinning torch, installs the
runtime deps, fetches the model/voice/Whisper assets, writes
`~/.local/share/jotnar-agent/config.env`, installs `~/.local/bin/jotnar-agent`,
and runs `doctor`.

## Deploy over SSH

```sh
./deploy_ssh.sh --host mintsession2 --tts --stt
./deploy_ssh.sh --host mintsession2 --backend rocm
./deploy_ssh.sh --host mintsession2 --no-model
./deploy_ssh.sh --host mintsession2 --dry-run
```

It probes the remote OS/GPU, picks the backend, syncs this package, copies the
local 15 GB model when available, runs `install.sh` remotely, and prints
`doctor`. The remote host is treated as disposable.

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
