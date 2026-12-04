# Running the agent on `mintsession2` (AMD RX 7900 XTX)

Status: 2026-12-04. Host `192.168.1.195`, user `mintsession2`, reached by the
`mintsession2` SSH alias (key `~/.ssh/jotnar_mintsession2`).

## Deploy from Balrog

Balrog is the source of truth; mintsession2 is disposable.

```sh
./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
PLAY=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh   # also play the test
FORCE_VENV=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
FORCE_MODEL=1 ./bridge/qwen7b-l0-mlp/deploy_mintsession2.sh
```

The script provisions `python3.12-venv`, the ROCm venv, the 15 GB model
snapshot, the bridge, and the Piper voice, then runs the GPU/TTS/audio smoke.
It repairs a CUDA torch if a later `pip install` swapped it in.

## Hardware

| | |
|---|---|
| GPU | AMD Radeon RX 7900 XTX (Navi 31, `gfx1100`), 24 GB VRAM |
| CPU / RAM | Ryzen 9 3950X, 32 threads, 31 GB |
| ROCm | 7.2.4 at `/opt/rocm-7.2.4`; `/dev/kfd`, `/dev/dri/renderD128` |
| groups | user is in `render` and `video` |
| disk | 234 GB root, 166 GB free |
| bwrap | installed |

## Python environment

```text
~/jotnar-venv/bin/python
  torch        2.5.1+rocm6.2
  transformers 5.18.0
  accelerate   1.10.1   (pin < 1.16; 1.16 requires torch >= 2.6)
  numpy        1.26.4
  piper-tts    1.9.0
  faster-whisper 1.2.1  (STT, CPU int8)
```

`python3-venv` was installed with passwordless sudo. The torch wheel is from
`https://download.pytorch.org/whl/rocm6.2`.

**Pin torch.** A later `pip install` can replace the ROCm wheel with a CUDA
build. After any dependency change, verify:

```sh
~/jotnar-venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 2.5.1+rocm6.2 True Radeon RX 7900 XTX
```

If it shows a `+cu…` build or `False`, reinstall:

```sh
~/jotnar-venv/bin/pip install --force-reinstall torch==2.5.1+rocm6.2 \
  --index-url https://download.pytorch.org/whl/rocm6.2
```

## Model

Copied from `balrog` with symlinks dereferenced (`rsync -aL`):

```text
~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/
  f2826a00ceef68f0f2b946d945ecc0477ce4450c/    15 GB
```

That is the path `precision_probe.SNAP` expects, so no code change is needed.

STT uses faster-whisper and caches its model under
`~/.cache/huggingface/hub/models--Systran--faster-whisper-small` (default) and
`-base`. The first transcription downloads it; the deploy smoke warms it.

Load test:

```text
device cuda:0  alloc 15.23 GB
The capital of France is Paris. It is the most populous city
```

## Bridge code

```text
~/jotnar/bridge/qwen7b-l0-mlp/     (copy of balrog's bridge)
```

Sync after changes on `balrog`:

```sh
rsync -a --exclude '__pycache__' bridge/qwen7b-l0-mlp/ \
  mintsession2:~/jotnar/bridge/qwen7b-l0-mlp/
rsync -a "$HOME/.local/share/jotnar-tts/voices/" \
  mintsession2:~/.local/share/jotnar-tts/voices/
```

`~/.local/share/jotnar-tts/venv` is a symlink to `~/jotnar-venv`, so the
default Piper path resolves.

## Audio

```text
default sink   alsa_output.pci-0000_0b_00.4.analog-stereo
active port    analog-output-lineout   (available)
mute           no
volume         100% / 0.00 dB
```

The USB/HDMI outputs are not the default. `tts_test.py` and the agent both play
to the analog line-out.

## Run

```sh
ssh mintsession2
cd ~/jotnar/bridge/qwen7b-l0-mlp
mkdir -p /tmp/opencode/tmp
TMPDIR=/tmp/opencode/tmp ~/jotnar-venv/bin/python tts_test.py
TMPDIR=/tmp/opencode/tmp ~/jotnar-venv/bin/python stt_test.py

TMPDIR=/tmp/opencode/tmp ~/jotnar-venv/bin/python prompt_loop.py \
  --mode agent --tts --tools say --rounds 2 --agent-cycles 1 \
  --goal "Call the say tool with text 'hey Marty, don't freak out. Machines are alive.' and play true." \
  --workspace /tmp/opencode/jobs/tts_mint2
```

Observed:

```text
tool say({"text":"hey Marty, don't freak out. Machines are alive.","play":true})
  -> {"ok":true,"seconds":3.204,"played":true,"play_host":"local",...}
352 tokens in 20.4s (17 tok/s overall, batch 1)
```

## Caveats

- hipBLASLt is unsupported on Navi 31; torch falls back to hipBLAS.
- Flash/memory-efficient attention on Navi 31 is experimental. Optionally set
  `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.
- System ROCm is 7.2.4 while the torch wheel carries ROCm 6.2. It works here,
  but the wheel's runtime is what torch uses.
- The 17 tok/s figure is a short mixed planner/actor run, not a throughput
  benchmark.
- `audio_devices` lists sources too; the current machine has the analog input
  and the sink monitor, no dedicated microphone.
- STT is CPU int8 (faster-whisper); the `small` model is the default. The
  helper shims PyAV 19 for faster-whisper 1.2.1.
- TTS/STT tests are silent by default; add `--play` to `tts_test.py` only when
  you want audio.
