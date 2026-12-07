// Per-shape GEMV benchmark for the Qwen2-7B decode weights.
// Compares the 8-wide (uint4) fused kernel against the 2-wide kernel and
// sweeps split-K. Host-only harness; the kernel bodies mirror src/codegen/hip.rs.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

__global__ void gemv8(const float *A, const __half *B, float *P, int k, int n,
                      int split, int grid) {
  int tiles = (n + 2047) / 2048;
  int work = tiles * split;
  for (int w = blockIdx.x; w < work; w += grid) {
    int tile = w % tiles, slice = w / tiles;
    int k0 = slice * (k / split);
    int k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
    int span = k1 - k0;
    int j0 = tile * 2048 + threadIdx.x * 8;
    if (j0 >= n) continue;
    float acc[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) acc[q] = 0.0f;
    for (int i = 0; i < span; ++i) {
      uint4 raw = *(const uint4 *)(B + (k0 + i) * n + j0);
      __half2 b0 = *(__half2 *)&raw.x, b1 = *(__half2 *)&raw.y,
              b2 = *(__half2 *)&raw.z, b3 = *(__half2 *)&raw.w;
      float2 f0 = __half22float2(b0), f1 = __half22float2(b1),
             f2 = __half22float2(b2), f3 = __half22float2(b3);
      float a = __half2float(A[k0 + i]);
      acc[0] += a * f0.x; acc[1] += a * f0.y;
      acc[2] += a * f1.x; acc[3] += a * f1.y;
      acc[4] += a * f2.x; acc[5] += a * f2.y;
      acc[6] += a * f3.x; acc[7] += a * f3.y;
    }
#pragma unroll
    for (int q = 0; q < 8; ++q) P[slice * n + j0 + q] = acc[q];
  }
}

__global__ void gemv2(const float *A, const __half *B, float *P, int k, int n,
                      int split, int grid) {
  int tiles = (n + 511) / 512;
  int work = tiles * split;
  for (int w = blockIdx.x; w < work; w += grid) {
    int tile = w % tiles, slice = w / tiles;
    int k0 = slice * (k / split);
    int k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
    int span = k1 - k0;
    int j0 = tile * 512 + threadIdx.x * 2;
    if (j0 >= n) continue;
    float2 acc = make_float2(0.0f, 0.0f);
    for (int i = 0; i < span; ++i) {
      __half2 bh = *(__half2 *)(B + (k0 + i) * n + j0);
      float2 bf = __half22float2(bh);
      float a = __half2float(A[k0 + i]);
      acc.x += a * bf.x;
      acc.y += a * bf.y;
    }
    P[slice * n + j0] = acc.x;
    P[slice * n + j0 + 1] = acc.y;
  }
}

__global__ void reduce(const float *P, float *C, int n, int split) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n;
       j += blockDim.x * gridDim.x) {
    float s = 0.0f;
    for (int i = 0; i < split; ++i) s += P[i * n + j];
    C[j] = s;
  }
}

static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec / 1e9;
}

// Flush the ~96 MB Infinity Cache between runs so the measurement is DRAM-bound.
static __half *flushbuf;
static const int FLUSH_ELEMS = 96 * 1024 * 1024 / 2;

static void flush() {
  hipMemset(flushbuf, 0, (size_t)FLUSH_ELEMS * 2);
}

int main() {
  struct Shape { const char *name; int k, n; } shapes[] = {
      {"WQKV", 3584, 4608},  {"WO", 3584, 3584},
      {"WGU", 3584, 37888},  {"WDOWN", 18944, 3584},
      {"HEAD", 3584, 152064}};
  hipMalloc(&flushbuf, (size_t)FLUSH_ELEMS * 2);
  float *A, *C;
  hipMalloc(&A, 18944 * 4);
  hipMemset(A, 1, 18944 * 4);
  int splits[] = {2, 4, 8, 16, 24, 32, 48, 72, 96};
  printf("%-6s %-6s %8s %8s %8s\n", "shape", "wid", "split", "ms", "GB/s");
  for (auto &sh : shapes) {
    __half *B;
    hipMalloc(&B, (size_t)sh.k * sh.n * 2);
    hipMemset(B, 1, (size_t)sh.k * sh.n * 2);
    hipMalloc(&C, (size_t)sh.n * 4);
    float *P;
    hipMalloc(&P, (size_t)sh.n * 96 * 4);
    double bytes = (double)sh.k * sh.n * 2;
    for (int wi = 0; wi < 2; ++wi) {
      for (int s = 0; s < 9; ++s) {
        int split = splits[s];
        int grid = 384;
        if (wi == 0) gemv8<<<grid, 256>>>(A, B, P, sh.k, sh.n, split, grid);
        else gemv2<<<grid, 256>>>(A, B, P, sh.k, sh.n, split, grid);
        reduce<<<(sh.n + 255) / 256, 256>>>(P, C, sh.n, split);
        hipDeviceSynchronize();
        flush();
        double t0 = now();
        if (wi == 0) gemv8<<<grid, 256>>>(A, B, P, sh.k, sh.n, split, grid);
        else gemv2<<<grid, 256>>>(A, B, P, sh.k, sh.n, split, grid);
        reduce<<<(sh.n + 255) / 256, 256>>>(P, C, sh.n, split);
        hipDeviceSynchronize();
        double dt = now() - t0;
        printf("%-6s %-6s %8d %8.3f %8.1f\n", sh.name, wi ? "2" : "8", split,
               dt * 1e3, bytes / dt / 1e9);
      }
    }
    hipFree(P); hipFree(C); hipFree(B);
  }
  return 0;
}
