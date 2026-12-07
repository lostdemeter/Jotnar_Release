#!/usr/bin/env bash
# Build and run the P1 small-M GEMM harness for the Python-installed CUDA toolkit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
real_nvcc=$(realpath "$(command -v nvcc)")
root=$(dirname "$(dirname "$real_nvcc")")
cccl=$(dirname "$(dirname "$(dirname "$root")")")/cuda/cccl/headers/include
out=${1:-/tmp/opencode/p1_gemm_bench}
export PATH="$root/bin:$root/nvvm/bin:$PATH"
nvcc -O2 -std=c++14 -gencode arch=compute_86,code=sm_86 \
  -I"$root/include" -I"$cccl" -L"$root/lib" \
  -Xlinker "-rpath=$root/lib" \
  "$here/p1_gemm_bench.cu" -o "$out" \
  -l:libcublas.so.13 -l:libcublasLt.so.13
"$out"
