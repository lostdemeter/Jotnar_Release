# Dependency and language audit — post-v11.5

Status: 2026-12-04, after `qwen7b-agent-v11.5` (`45dbb78`). Covers the
cleaned Rust agent, its native dependencies, the v9 oracle, and the host
tooling needed to build/deploy. Supersedes the v11.1–v11.4 audit as the
current inventory; the older document is kept for history.

## Executive summary

- The agent has **8 direct Rust dependencies** and **59 runtime crates** with
  all features (`cuda,stt,tts`); **49 more crates are build-only** (bindgen,
  cmake, cc, syn/quote, rustls/ureq, etc.).
- The heavy runtime clusters are **TTS** (Piper + ONNX Runtime + espeak +
  two `ndarray` versions, ~23 crates) and **media** (`image`, ~15 crates).
  The agent loop/tools/REPL themselves are small.
- **No Python is used at runtime or in the deploy path.** `agent/` contains
  zero `.py` files. The only agent-related Python is the frozen v9 bridge
  (`bridge/qwen7b-l0-mlp`, 110 files / 17k lines), kept as the test oracle.
- Native code remains where it is the practical implementation: GPU driver/
  runtime, llama.cpp, whisper.cpp, espeak-ng, ONNX Runtime (statically linked
  through `ort`), and the optional system audio player. `bwrap` is vestigial
  for the Rust agent.
- Artifacts: 63 MB CUDA binary, 109 MB ROCm binary, 6.8 MB `jotnar` runner;
  6.4 GB CUDA / 5.6 GB ROCm offline bundles; 5.1 GB GGUF, 466 MB whisper
  model, 61 MB Piper voice.
- Realistic reduction targets: replace `image` with `png` + direct pixel
  ops (~10–12 crates), remove the duplicate `ndarray` in `piper-rs`, drop the
  unused `bwrap` report, and optionally replace Piper/ONNX Runtime with a
  pure-Rust TTS. Inference itself should stay llama.cpp unless ROCm support
  is sacrificed.

## 1. Languages in the repository

| language | files | lines | role |
|---|---:|---:|---|
| Rust | 239 | 137,277 | agent, Jotnar interpreter/codegen/training, lab, node, GPU runner, MCP |
| Python | 169 | 35,713 | 110 files/17k lines are the v9 bridge oracle; the rest are research/benchmark scripts |
| Shell | 29 | 3,295 | install, deploy, bundle, bench drivers |
| C | 51 | 42,564 | certificate artifacts and one codegen template; not an agent runtime |
| Jotnar `.asm` | 172 | 21,961 | listing data, not a host language |

The agent and deploy path use **Rust + shell**. Python is test-only.

## 2. Rust dependencies

### Direct dependencies

| crate | role | optional |
|---|---|---|
| `llama-cpp-2` | GGUF inference | yes (`llama`/`cuda`/`rocm`) |
| `whisper-rs` | STT | yes (`stt`) |
| `piper-rs` (vendored) | TTS | yes (`tts`) |
| `hound` | WAV | yes (`stt`/`tts`) |
| `image` | plot/image tools | no |
| `csv` | CSV tools | no |
| `regex` | verify matching | no |
| `serde_json` | protocol | no |

### Runtime crate counts

| feature set | runtime crates | total incl. build |
|---|---:|---:|
| base | 28 | 29 |
| `stt,tts` | 48 | 94 |
| `cuda,stt,tts` | **59** | **108** |

The base count is higher than v11.1 because `image` and `csv` are now
unconditional tool dependencies.

### Heavy subtrees

| root | subtree crates | notes |
|---|---:|---|
| `piper-rs` | ~23 | `ort`/`ort-sys`, ONNX Runtime download/build, `espeak-rs`/`sys`, `ndarray` 0.16 **and** 0.17 |
| `image` | ~15 | `png`, `flate2`, `miniz_oxide` (two versions), `moxcms`, `pxfm`, `bytemuck`, `byteorder-lite`, `crc32fast`, `fdeflate`, `simd-adler32` |
| `csv` | ~6 | `csv`, `csv-core`, `serde`, `itoa`, `ryu` |
| `llama-cpp-2` | native + tracing/enumflags/thiserror | llama.cpp itself is C++ |
| `whisper-rs` | native | whisper.cpp itself is C++ |

### Duplicate versions (runtime/build)

| crate | versions | why |
|---|---|---|
| `ndarray` | 0.16, 0.17 | `piper-rs` uses 0.16; `ort` uses 0.17 |
| `miniz_oxide` | 0.8, 0.9 | pulled through `png`/`flate2` |
| `bindgen` | 0.69, 0.72 | build-only: `espeak-rs-sys` vs `llama`/`whisper` |
| `itertools` | 0.12, 0.13 | build-only, bindgen |

## 3. Native dependencies

| dependency | role | Python-free | current form |
|---|---|---|---|
| CUDA / ROCm driver + user-space | GPU execution | yes | host driver; CUDA userspace bundled, ROCm host `/opt/rocm-7.2.4` |
| llama.cpp / ggml | LLM inference | yes | C++/CUDA/HIP |
| whisper.cpp (`whisper-rs`) | STT | yes | C++ (CUDA/HIP optional) |
| ONNX Runtime (`ort`) | Piper inference | yes | statically linked |
| espeak-ng (`espeak-rs`) | Piper phonemization | yes | C |
| `paplay`/`pacat`/`aplay` | optional playback | yes | system CLI |
| `pactl` | audio devices | yes | system CLI |
| `bwrap` | reported by `doctor` | yes | **not used** by the Rust agent (`workspace_run` is Jotnar) |
| `tar`, `zstd`, `sha256sum` | bundle/install integrity | yes | deployment tools |

The CUDA binary links 18 shared libraries (llama/ggml, cudart/cublas, driver,
libstdc++/gomp, libc). The ROCm binary links 21 (HIP/rocBLAS/hipBLASLt, hsa,
drm, rocprofiler, libc).

## 4. Assets and artifacts

| artifact | size |
|---|---:|
| Qwen2-7B Q5_K_M GGUF | 5.1 GB |
| whisper `ggml-small.bin` | 466 MB |
| Piper `en_US-lessac-medium` voice | 61 MB |
| CUDA binary | 63 MB |
| ROCm binary | 109 MB |
| `jotnar` runner | 6.8 MB |
| CUDA offline bundle | 6.4 GB |
| ROCm offline bundle | 5.6 GB |
| CPU offline bundle | 5.6 GB |

## 5. Host tooling

| stage | tools |
|---|---|
| build | `cargo`/`rustc`, `gcc`/`g++`, `cmake`, `libclang`, `nvcc` (CUDA) or `hipcc` (ROCm), `curl`/`wget` |
| deploy | `ssh`, `rsync`, `tar`, `zstd` |
| runtime | GPU driver, `/dev/kfd` (ROCm), `/opt/rocm-7.2.4`, optional `paplay`/`pactl` |
| offline install | `tar`, `zstd`, `sha256sum`, `cp`; **no network, no compiler, no Python** |

## 6. Reduction opportunities (ranked)

1. **Replace `image` with `png` + direct pixel operations.**
   The plot renderer already draws lines/rects itself; image ops can operate
   on raw RGBA/luma buffers. This removes ~10–12 crates (`moxcms`, `pxfm`,
   `flate2`, duplicate `miniz_oxide`, etc.) and likely 1–2 MB of binary.
   *Effort: medium. No capability loss for the current tools.*
2. **Remove the duplicate `ndarray`.**
   Patch vendored `piper-rs` to use `ort`'s `ndarray` 0.17 (or `Vec<f32>` +
   `Tensor::from_array`) instead of 0.16. Removes one `ndarray` and its
   `num-*`/`matrixmultiply`/`rawpointer` chain.
   *Effort: small–medium; touch only the vendored crate.*
3. **Drop `bwrap` from the Rust `doctor`/requirements.**
   It is not used by `workspace_run` (Jotnar listing) or any Rust tool. Removing
   the report removes a host-package assumption. *Effort: small.*
4. **Replace Piper/ONNX Runtime/espeak with pure-Rust TTS** (Kokoro/Candle,
   `any-tts`, or `tract-onnx` + a pure-Rust G2P). This is the largest
   dependency cut but changes the voice/model and may be CUDA-first only.
   *Effort: large; quality/asset decision.*
5. **Keep llama.cpp for inference.** Candle/mistral.rs are CUDA/Metal-only;
   Burn/CubeCL HIP is less mature. A pure-Rust engine would sacrifice the
   7900 XTX path or throughput. *Decision: keep; revisit with a Jotnar
   listing inference engine long-term.*
6. **Keep whisper.cpp for STT.** Pure-Rust Burn speech models are
   experimental; whisper.cpp has CUDA and hipBLAS and is proven here.
7. **Archive/prune the v9 Python bridge.** It is 110 files / 17k lines, test-
   only. Keeping it as the oracle is valuable; move it under an `oracle/`
   directory or vendor only the files `agent_tasks.py` needs.
8. **Keep `csv` and `regex`.** Small, pure Rust, and directly used; hand-
   parsing CSV or replacing regex would add risk for little gain.

### Suggested budget

| target | today | after 1–3 |
|---|---:|---:|
| runtime crates (cuda+stt+tts) | 59 | **~45–48** |
| Python in agent/deploy | 0 | **0** |
| native stacks | llama, whisper, Piper/ORT/espeak, GPU | same until TTS decision |
| host runtime tools | GPU driver, audio CLI, tar/zstd | same minus bwrap |

## 7. QEMU / fresh Linux Mint readiness

Checked on Balrog:

- `/dev/kvm` exists; `kvm`/`kvm_amd` modules loaded. Hardware virtualization
  is available.
- `qemu-system-x86_64` is **not installed**; it needs `qemu-system-x86`
  (apt, sudo). `qemu-img` is not required: the harness uses raw disks.
- 1.2 TB free disk. The harness has already prepared the Mint 22.3 ISO
  (2.9 GB), a 64 GB raw guest disk, and a 10 GB ext4 image containing the
  CPU bundle.

Important constraint: a QEMU VM on Balrog has **no NVIDIA/AMD passthrough**,
so the CUDA/ROCm bundles cannot run GPU inference there. The fresh-install
test uses the **CPU bundle** (built with `llama,stt,tts`, no `cuda`/`rocm`).
It is built and verified locally: doctor `backend=cpu`, install/selftests
pass, `parity` 16/16, and a CPU `calc_explain` task passes (~89 s). That validates the installer, model,
tools, Jotnar runner, and CPU selftest/parity without a GPU.

Proposed first pass:

1. Install QEMU/KVM: `sudo apt-get install -y qemu-system-x86`.
2. `agent/qemu_mint_test.sh install` boots the Mint 22.3 ISO with VNC
   (`127.0.0.1:5901`), 8 GB RAM, 8 vCPU, no network.
3. Install Mint through the GUI; the second virtio disk (`/dev/vdb`) is the
   ext4 image containing the CPU bundle.
4. Boot the installed disk (`agent/qemu_mint_test.sh boot`), mount `/dev/vdb`,
   and run the bundle's `install.sh` with the network off.
5. Run `doctor` (expect `backend=cpu`), `parity` (16/16), one CPU
   `tasks --only calc_explain`, and the silent audio test.
6. Only after that consider automating the OS install (preseed/Ubiquity) for
   a fully unattended first-boot test.

The VM test is the last guarantee that a fresh, known OS needs nothing beyond
the bundle. It does **not** validate GPU inference; that remains covered by
the bare-metal Balrog/mintsession2 runs.

## 8. Reproduction

```sh
cargo tree -p jotnar-agent-rs --features cuda,stt,tts -e normal --prefix none \
  | awk '{print $1}' | sed 's/@.*//' | sort -u | wc -l
cargo tree -p jotnar-agent-rs --features cuda,stt,tts -d
ldd target/release/jotnar-agent-rs
find agent -name '*.py' | wc -l
```
