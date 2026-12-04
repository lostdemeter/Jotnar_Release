#!/usr/bin/env bash
# Install the Rust agent (jotnar-agent-rs) with a GGUF model and launcher.
#
#   ./install_rust.sh --binary target/release/jotnar-agent-rs \
#       --lib-dir <llama-out>/lib --backend cuda --gguf model.gguf
#   ./install_rust.sh --build --backend rocm --gguf model.gguf
#
# A prebuilt binary keeps the install fast; --build uses the validated
# llama.cpp CUDA/ROCm build recipes.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
HOME_DIR=${JOTNAR_HOME:-$HOME/.local/share/jotnar-agent}
BIN_DIR=${JOTNAR_BIN:-$HOME/.local/bin}
BACKEND=auto
GGUF=""
NO_GGUF=0
BINARY=""
LIB_DIR=""
if [ -f "$HERE/crates/jotnar-agent-rs/Cargo.toml" ]; then
  RUST_SRC="$HERE/crates/jotnar-agent-rs"
else
  RUST_SRC="$ROOT/crates/jotnar-agent-rs"
fi
FORCE=0
DRY=0
CUDA_ROOT=${CUDAToolkit_ROOT:-${JOTNAR_CUDA_ROOT:-}}
CUDA_LIB=${JOTNAR_CUDA_LIB:-}
ROCM_ROOT=${ROCM_PATH:-${JOTNAR_ROCM_ROOT:-}}
ROCM_LIB=${JOTNAR_ROCM_LIB:-}

usage() {
  cat <<'EOF'
Options:
  --backend auto|cuda|rocm|cpu   default: auto
  --home DIR                     install root
  --bin-dir DIR                  launcher dir
  --binary PATH                  install this prebuilt jotnar-agent-rs
  --lib-dir DIR                  shared llama libs for the prebuilt (CUDA)
  --build                        build from source instead of --binary
  --rust-src DIR                 crate source for --build
  --cuda-root DIR                CUDA toolkit root
  --cuda-lib DIR                 CUDA runtime lib dir
  --rocm-root DIR                ROCm root (default /opt/rocm-7.2.4 or /opt/rocm)
  --rocm-lib DIR                 ROCm lib dir
  --gguf PATH                    copy this GGUF into the install
  --no-gguf                      skip the model/selftest
  --dry-run                      print the plan and exit
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND=$2; shift 2 ;;
    --home) HOME_DIR=$2; shift 2 ;;
    --bin-dir) BIN_DIR=$2; shift 2 ;;
    --binary) BINARY=$2; shift 2 ;;
    --lib-dir) LIB_DIR=$2; shift 2 ;;
    --build) BINARY=""; shift ;;
    --rust-src) RUST_SRC=$2; shift 2 ;;
    --cuda-root) CUDA_ROOT=$2; shift 2 ;;
    --cuda-lib) CUDA_LIB=$2; shift 2 ;;
    --rocm-root) ROCM_ROOT=$2; shift 2 ;;
    --rocm-lib) ROCM_LIB=$2; shift 2 ;;
    --gguf) GGUF=$2; shift 2 ;;
    --no-gguf) NO_GGUF=1; shift ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

log() { printf '== %s\n' "$*"; }
run() { if [ "$DRY" = 1 ]; then printf '   [dry] %s\n' "$*"; else "$@"; fi; }

detect_backend() {
  if [ "$BACKEND" != auto ]; then return; fi
  if command -v nvidia-smi >/dev/null 2>&1 \
     && nvidia-smi -L 2>/dev/null | grep -qi gpu; then
    BACKEND=cuda
  elif [ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1; then
    BACKEND=rocm
  else
    BACKEND=cpu
  fi
}

ensure_cargo() {
  if command -v cargo >/dev/null 2>&1; then return; fi
  if [ -x "$HOME/.cargo/bin/cargo" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"; return
  fi
  log "installing Rust via rustup"
  run bash -c 'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable'
  export PATH="$HOME/.cargo/bin:$PATH"
}

ensure_cmake() {
  if command -v cmake >/dev/null 2>&1; then return; fi
  log "installing cmake"
  run bash -c 'sudo -n apt-get install -y cmake >/tmp/jotnar-cmake.log 2>&1 || true'
  command -v cmake >/dev/null 2>&1 || {
    echo "cmake is required for --build" >&2; exit 1; }
}

ensure_libclang() {
  local inc dir found
  inc=$(gcc -print-file-name=include)
  export BINDGEN_EXTRA_CLANG_ARGS="-I$inc -I/usr/include/x86_64-linux-gnu -I/usr/include"
  if [ -n "${LIBCLANG_PATH:-}" ] && [ -e "$LIBCLANG_PATH" ]; then
    if [ -f "$LIBCLANG_PATH" ]; then
      LIBCLANG_PATH=$(dirname "$LIBCLANG_PATH"); export LIBCLANG_PATH
    fi
    return
  fi
  # Prefer a system libclang; only fall back to the pip wheel.
  found=$(ldconfig -p 2>/dev/null | awk '/libclang\.so/{print $NF; exit}')
  if [ -n "$found" ] && [ -e "$found" ]; then
    LIBCLANG_PATH=$(dirname "$found"); export LIBCLANG_PATH; return
  fi
  for dir in "$HOME/clangvenv" "$HOME_DIR/clangvenv"; do
    found=$(find "$dir" -name 'libclang.so*' 2>/dev/null | head -1)
    if [ -n "$found" ]; then
      LIBCLANG_PATH=$(dirname "$found"); export LIBCLANG_PATH; return
    fi
  done
  local v="$HOME_DIR/clangvenv"
  if [ ! -x "$v/bin/python" ]; then
    run python3 -m venv "$v"
  fi
  run "$v/bin/pip" install --quiet libclang
  found=$(find "$v" -name 'libclang.so*' 2>/dev/null | head -1)
  [ -n "$found" ] || { echo "libclang not found after pip install" >&2; exit 1; }
  LIBCLANG_PATH=$(dirname "$found"); export LIBCLANG_PATH
}

find_cuda() {
  if [ -n "$CUDA_ROOT" ] && [ -x "$CUDA_ROOT/bin/nvcc" ]; then
    CUDA_LIB=${CUDA_LIB:-$CUDA_ROOT/lib}; return
  fi
  for c in "$HOME/.local/lib/python3.12/site-packages/nvidia/cu13" \
           /usr/local/cuda /opt/cuda; do
    if [ -x "$c/bin/nvcc" ]; then CUDA_ROOT=$c; CUDA_LIB=${CUDA_LIB:-$c/lib}; return; fi
  done
  echo "CUDA toolkit not found; set --cuda-root" >&2
  exit 1
}

find_rocm() {
  if [ -n "$ROCM_ROOT" ] && [ -d "$ROCM_ROOT/lib" ]; then
    ROCM_LIB=${ROCM_LIB:-$ROCM_ROOT/lib}; return
  fi
  for c in /opt/rocm-7.2.4 /opt/rocm; do
    if [ -d "$c/lib" ]; then ROCM_ROOT=$c; ROCM_LIB=${ROCM_LIB:-$c/lib}; return; fi
  done
  echo "ROCm not found; set --rocm-root" >&2
  exit 1
}

detect_backend
log "backend: $BACKEND"
log "home:    $HOME_DIR"

if [ -z "$BINARY" ]; then
  log "building from $RUST_SRC"
  ensure_cargo
  ensure_cmake
  ensure_libclang
  FEATURES=llama
  case "$BACKEND" in
    cuda)
      find_cuda
      export CUDAToolkit_ROOT="$CUDA_ROOT"
      export CMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc"
      export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=86 -DCUDAToolkit_ROOT=$CUDA_ROOT"
      export LLAMA_BUILD_SHARED_LIBS=1
      FEATURES=cuda
      ;;
    rocm)
      find_rocm
      export ROCM_PATH="$ROCM_ROOT" HIP_PATH="$ROCM_ROOT"
      GFX=$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9]+' | head -1)
      GFX=${GFX:-gfx1100}
      export CMAKE_ARGS="-DCMAKE_HIP_ARCHITECTURES=$GFX -DAMDGPU_TARGETS=$GFX"
      unset LLAMA_BUILD_SHARED_LIBS || true
      FEATURES=rocm
      ;;
    cpu) ;;
  esac
  run cargo build --release --features "$FEATURES" \
    --manifest-path "$RUST_SRC/Cargo.toml"
  BINARY="$RUST_SRC/target/release/jotnar-agent-rs"
  if [ "$BACKEND" = cuda ]; then
    LIB_DIR=$(find "$RUST_SRC/target/release/build" \
      -path '*llama-cpp-sys-2*/out/lib' -type d 2>/dev/null | head -1)
  fi
fi

[ -x "$BINARY" ] || { echo "binary not found: $BINARY" >&2; exit 1; }
case "$BACKEND" in
  cuda) find_cuda ;;
  rocm) find_rocm ;;
esac

if [ "$DRY" = 1 ]; then
  log "binary:  $BINARY"
  [ -n "$LIB_DIR" ] && log "libs:    $LIB_DIR"
  log "gguf:    ${GGUF:-download-official-q5_k_m}"
  log "launcher: $BIN_DIR/jotnar-agent-rs"
  exit 0
fi

mkdir -p "$HOME_DIR/bin" "$HOME_DIR/lib/rust-llama" "$HOME_DIR/models" "$BIN_DIR"
cp -f "$BINARY" "$HOME_DIR/bin/jotnar-agent-rs"
chmod +x "$HOME_DIR/bin/jotnar-agent-rs"
if [ -n "$LIB_DIR" ] && [ -d "$LIB_DIR" ]; then
  cp -Lf "$LIB_DIR"/lib*.so* "$HOME_DIR/lib/rust-llama/" 2>/dev/null || true
fi

GGUF_OUT=""
if [ "$NO_GGUF" = 0 ]; then
  GGUF_OUT="$HOME_DIR/models/qwen2-7b-instruct-q5_k_m.gguf"
  if [ -n "$GGUF" ]; then
    [ -f "$GGUF" ] || { echo "gguf not found: $GGUF" >&2; exit 1; }
    if [ "$(readlink -f "$GGUF")" != "$(readlink -f "$GGUF_OUT" 2>/dev/null || echo)" ]; then
      cp -f "$GGUF" "$GGUF_OUT"
    fi
  elif [ ! -s "$GGUF_OUT" ]; then
    log "downloading Qwen2-7B-Instruct Q5_K_M GGUF"
    curl -L --fail --silent --show-error -o "$GGUF_OUT.part" \
      "https://huggingface.co/Qwen/Qwen2-7B-Instruct-GGUF/resolve/main/qwen2-7b-instruct-q5_k_m.gguf"
    mv "$GGUF_OUT.part" "$GGUF_OUT"
  fi
fi

LD_DIRS="$HOME_DIR/lib/rust-llama"
case "$BACKEND" in
  cuda) [ -n "$CUDA_LIB" ] && LD_DIRS="$LD_DIRS:$CUDA_LIB" ;;
  rocm) [ -n "$ROCM_LIB" ] && LD_DIRS="$LD_DIRS:$ROCM_LIB" ;;
esac

RUST_CONFIG="$HOME_DIR/rust.env"
cat > "$RUST_CONFIG" <<EOF
export JOTNAR_HOME='$HOME_DIR'
export JOTNAR_RUST_BACKEND='$BACKEND'
export JOTNAR_LD_DIRS='$LD_DIRS'
export JOTNAR_GGUF='$GGUF_OUT'
EOF

LAUNCHER="$BIN_DIR/jotnar-agent-rs"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT="\${JOTNAR_HOME:-$HOME_DIR}"
for f in "\$ROOT/config.env" "\$ROOT/rust.env"; do
  if [ -f "\$f" ]; then set -a; . "\$f"; set +a; fi
done
export LD_LIBRARY_PATH="\${JOTNAR_LD_DIRS:-}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "\$ROOT/bin/jotnar-agent-rs" "\$@"
EOF
chmod +x "$LAUNCHER"
log "launcher: $LAUNCHER"

log "doctor"
"$LAUNCHER" doctor

if [ -n "$GGUF_OUT" ]; then
  log "llama selftest"
  OUT=$("$LAUNCHER" run --backend llama --gguf "$GGUF_OUT" \
    --goal "Use calc to compute 2+2." --tools calc --rounds 2 --cycles 1 2>&1)
  echo "$OUT" | tail -6
  echo "$OUT" | grep -q '"result":4' || {
    echo "llama selftest failed" >&2; exit 1; }
  log "selftest passed"

  log "throughput"
  BENCH_ARGS=(--gguf "$GGUF_OUT" --tokens 64)
  case "$BACKEND" in
    cuda|rocm) BENCH_ARGS+=(--min-tok-s 40) ;;
  esac
  "$LAUNCHER" bench "${BENCH_ARGS[@]}" || {
    echo "throughput gate failed" >&2; exit 1; }
else
  log "no GGUF; llama selftest skipped"
fi
