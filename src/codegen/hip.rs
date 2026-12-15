//! HIP backend (FP32 compute, naive correctness-first kernels).
//!
//! This is a direct port of the CUDA emitter: the generated HIP source keeps
//! the same kernels, launch geometry, static-shape assumptions, and one
//! launch + sync per op. It is a correctness spike, not a tuned ROCm backend,
//! and it deliberately mirrors the CUDA opcode set. T streams are refused.

use std::collections::{HashMap, HashSet};

use crate::error::{Error, Result};
use crate::payload::Feeds;

use super::cuda::plan_cuda_arena;
use super::infer::{infer_shapes, CKind, StreamInfo};
use super::{sanitize_cnames, warm, Artifact, CompileOptions};

const HIP_RUNTIME: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define CK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { \
  fprintf(stderr, "HIP: %s\n", hipGetErrorString(_e)); return 4; } } while (0)

#define CB(x) do { hipblasStatus_t _s = (x); if (_s != HIPBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "HIPBLAS: %d\n", (int)_s); return 5; } } while (0)

#ifndef __shfl_down_sync
#define __shfl_down_sync(mask, var, delta) __shfl_down((var), (delta))
#endif

static hipblasHandle_t g_blas = 0;
static __half *g_half = 0;
static __half *g_gemm_half = 0;
static int64_t g_half_cap = 0;
static float *g_gemv_part = 0;
static float *g_col = 0;
static size_t g_col_n = 0;
static float *g_layer_ws = 0;
static int g_layer_grid = 0;
static hipGraph_t g_graph = 0;
static hipGraphExec_t g_exec = 0;
static int g_graph_ready = 0;
static int ensure_col(size_t n) {
  if (n <= g_col_n) return 1;
  if (g_col) { hipFree(g_col); g_col = 0; g_col_n = 0; }
  if (hipMalloc((void **)&g_col, n * sizeof(float)) != hipSuccess) return 0;
  g_col_n = n;
  return 1;
}
static int ensure_half(int64_t n) {
  if (n <= g_half_cap) return 1;
  if (g_half) { hipFree(g_half); g_half = 0; g_half_cap = 0; }
  if (hipMalloc((void **)&g_half, (size_t)n * sizeof(__half)) != hipSuccess) return 0;
  g_half_cap = n;
  return 1;
}

__global__ void k_add(const float *a, const float *b, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] + b[i];
}
__global__ void k_sub(const float *a, const float *b, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] - b[i];
}
__global__ void k_mul(const float *a, const float *b, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] * b[i];
}
__global__ void k_div(const float *a, const float *b, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] / b[i];
}
__global__ void k_silu(const float *a, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) { float x = a[i]; o[i] = x / (1.0f + expf(-x)); }
}
__global__ void k_fill(float *o, int64_t n, float v) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = v;
}
__global__ void k_gather(const float *t, const int64_t *ids, float *o, int64_t rows, int64_t w) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * w; i += blockDim.x * gridDim.x) {
    int64_t r = i / w, j = i % w; o[i] = t[ids[r] * w + j];
  }
}
__global__ void k_argmax(const float *x, int64_t *o, int64_t rows, int64_t w) {
  __shared__ float shv[256];
  __shared__ int64_t shi[256];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    float bv = -3.402823466e+38f; int64_t bi = 0;
    for (int64_t j = threadIdx.x; j < w; j += blockDim.x) {
      float v = x[r * w + j];
      if (v > bv) { bv = v; bi = j; }
    }
    shv[threadIdx.x] = bv; shi[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s && shv[threadIdx.x + s] > shv[threadIdx.x]) {
        shv[threadIdx.x] = shv[threadIdx.x + s];
        shi[threadIdx.x] = shi[threadIdx.x + s];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) o[r] = shi[0];
    __syncthreads();
  }
}
__global__ void k_matmul(const float *a, const float *b, float *o, int64_t m, int64_t k, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m * n; i += blockDim.x * gridDim.x) {
    int64_t r = i / n, c = i % n; float acc = 0.0f;
    for (int64_t t = 0; t < k; ++t) acc += a[r * k + t] * b[t * n + c];
    o[i] = acc;
  }
}
__global__ void k_matmul_bt(const float *a, const float *b, float *o,
                            int64_t M, int64_t K, int64_t N) {
  __shared__ float As[16][16];
  __shared__ float Bs[16][16];
  int64_t row = (int64_t)blockIdx.y * 16 + threadIdx.y;
  int64_t col = (int64_t)blockIdx.x * 16 + threadIdx.x;
  int64_t arow = (int64_t)blockIdx.y * 16 + threadIdx.y;
  int64_t brow = (int64_t)blockIdx.x * 16 + threadIdx.y;
  float acc = 0.0f;
  for (int64_t t0 = 0; t0 < K; t0 += 16) {
    int64_t ta = t0 + threadIdx.x;
    As[threadIdx.y][threadIdx.x] = (arow < M && ta < K) ? a[arow * K + ta] : 0.0f;
    Bs[threadIdx.y][threadIdx.x] = (brow < N && ta < K) ? b[brow * K + ta] : 0.0f;
    __syncthreads();
    for (int t = 0; t < 16; ++t) acc += As[threadIdx.y][t] * Bs[threadIdx.x][t];
    __syncthreads();
  }
  if (row < M && col < N) o[row * N + col] = acc;
}
__global__ void k_matmul_t(const float *a, const float *b, float *o,
                           int64_t M, int64_t K, int64_t N) {
  __shared__ float As[32][32];
  __shared__ float Bs[32][32];
  int tx = threadIdx.x, ty = threadIdx.y;
  int64_t r0 = (int64_t)blockIdx.y * 32 + ty, r1 = r0 + 16;
  int64_t c0 = (int64_t)blockIdx.x * 32 + tx, c1 = c0 + 16;
  float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
  for (int64_t k0 = 0; k0 < K; k0 += 32) {
    As[ty][tx] = (r0 < M && k0 + tx < K) ? a[r0 * K + k0 + tx] : 0.0f;
    As[ty][tx + 16] = (r0 < M && k0 + 16 + tx < K) ? a[r0 * K + k0 + 16 + tx] : 0.0f;
    As[ty + 16][tx] = (r1 < M && k0 + tx < K) ? a[r1 * K + k0 + tx] : 0.0f;
    As[ty + 16][tx + 16] = (r1 < M && k0 + 16 + tx < K) ? a[r1 * K + k0 + 16 + tx] : 0.0f;
    Bs[ty][tx] = (k0 + ty < K && c0 < N) ? b[(k0 + ty) * N + c0] : 0.0f;
    Bs[ty][tx + 16] = (k0 + ty < K && c1 < N) ? b[(k0 + ty) * N + c1] : 0.0f;
    Bs[ty + 16][tx] = (k0 + 16 + ty < K && c0 < N) ? b[(k0 + 16 + ty) * N + c0] : 0.0f;
    Bs[ty + 16][tx + 16] = (k0 + 16 + ty < K && c1 < N) ? b[(k0 + 16 + ty) * N + c1] : 0.0f;
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      float x0 = As[ty][kk], x1 = As[ty + 16][kk];
      float y0 = Bs[kk][tx], y1 = Bs[kk][tx + 16];
      a00 += x0 * y0; a01 += x0 * y1; a10 += x1 * y0; a11 += x1 * y1;
    }
    __syncthreads();
  }
  if (r0 < M && c0 < N) o[r0 * N + c0] = a00;
  if (r0 < M && c1 < N) o[r0 * N + c1] = a01;
  if (r1 < M && c0 < N) o[r1 * N + c0] = a10;
  if (r1 < M && c1 < N) o[r1 * N + c1] = a11;
}
__global__ void k_matmul_hw(const float *a, const __half *b, float *o,
                            int64_t M, int64_t K, int64_t N) {
  __shared__ float As[32][32];
  __shared__ float Bs[32][32];
  int tx = threadIdx.x, ty = threadIdx.y;
  int64_t r0 = (int64_t)blockIdx.y * 32 + ty, r1 = r0 + 16;
  int64_t c0 = (int64_t)blockIdx.x * 32 + tx, c1 = c0 + 16;
  float a00 = 0, a01 = 0, a10 = 0, a11 = 0;
  for (int64_t k0 = 0; k0 < K; k0 += 32) {
    As[ty][tx] = (r0 < M && k0 + tx < K) ? a[r0 * K + k0 + tx] : 0.0f;
    As[ty][tx + 16] = (r0 < M && k0 + 16 + tx < K) ? a[r0 * K + k0 + 16 + tx] : 0.0f;
    As[ty + 16][tx] = (r1 < M && k0 + tx < K) ? a[r1 * K + k0 + tx] : 0.0f;
    As[ty + 16][tx + 16] = (r1 < M && k0 + 16 + tx < K) ? a[r1 * K + k0 + 16 + tx] : 0.0f;
    Bs[ty][tx] = (k0 + ty < K && c0 < N) ? __half2float(b[(k0 + ty) * N + c0]) : 0.0f;
    Bs[ty][tx + 16] = (k0 + ty < K && c1 < N) ? __half2float(b[(k0 + ty) * N + c1]) : 0.0f;
    Bs[ty + 16][tx] = (k0 + 16 + ty < K && c0 < N) ? __half2float(b[(k0 + 16 + ty) * N + c0]) : 0.0f;
    Bs[ty + 16][tx + 16] = (k0 + 16 + ty < K && c1 < N) ? __half2float(b[(k0 + 16 + ty) * N + c1]) : 0.0f;
    __syncthreads();
    for (int kk = 0; kk < 32; ++kk) {
      float x0 = As[ty][kk], x1 = As[ty + 16][kk];
      float y0 = Bs[kk][tx], y1 = Bs[kk][tx + 16];
      a00 += x0 * y0; a01 += x0 * y1; a10 += x1 * y0; a11 += x1 * y1;
    }
    __syncthreads();
  }
  if (r0 < M && c0 < N) o[r0 * N + c0] = a00;
  if (r0 < M && c1 < N) o[r0 * N + c1] = a01;
  if (r1 < M && c0 < N) o[r1 * N + c0] = a10;
  if (r1 < M && c1 < N) o[r1 * N + c1] = a11;
}
__global__ void k_rope_table(const float *x, const float *cs, const float *sn, float *o,
                             int64_t rows, int64_t nh, int64_t dh) {
  int64_t total = rows * nh * dh;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
    int64_t d = i % dh, t = i / dh;
    int64_t h = t % nh, s = t / nh;
    int64_t base = s * (nh * dh) + h * dh;
    float c = cs[s * dh + d], q = sn[s * dh + d];
    float x0 = x[base + (d & ~1)], x1 = x[base + (d | 1)];
    o[base + d] = (d & 1) ? (x0 * q + x1 * c) : (x0 * c - x1 * q);
  }
}
__global__ void k_adaln(const float *x, const float *scale, const float *shift, float *o,
                        int64_t n, int64_t c) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int64_t j = i % c;
    o[i] = x[i] * (1.0f + scale[j]) + shift[j];
  }
}
__global__ void k_scale(const float *x, const float *g, float *o, int64_t n, int64_t c, int64_t glen) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    o[i] = x[i] * g[(glen == 1) ? 0 : (i % c)];
  }
}
__global__ void k_matmul_half_f(const __half *a, const __half *b, float *o, int64_t m, int64_t k, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m * n; i += blockDim.x * gridDim.x) {
    int64_t r = i / n, c = i % n; float acc = 0.0f;
    for (int64_t t = 0; t < k; ++t) acc += __half2float(a[r * k + t]) * __half2float(b[t * n + c]);
    o[i] = acc;
  }
}
__global__ void k_bmm(const float *a, const float *b, float *o, int64_t B, int64_t m, int64_t k, int64_t n, int64_t bb) {  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < B * m * n; i += blockDim.x * gridDim.x) {
    int64_t bi = i / (m * n), rem = i % (m * n), r = rem / n, c = rem % n;
    int64_t bj = (bb == 1) ? 0 : bi;
    float acc = 0.0f;
    for (int64_t t = 0; t < k; ++t) acc += a[(bi * m + r) * k + t] * b[(bj * k + t) * n + c];
    o[i] = acc;
  }
}
__global__ void k_bmmv(const float *a, const float *b, float *o, int64_t B, int64_t M, int64_t N, int64_t K, int64_t LAA, int64_t SA, int64_t LAB, int64_t SB, int TR) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < B * M * N; i += blockDim.x * gridDim.x) {
    int64_t bi = i / (M * N), rem = i % (M * N), mi = rem / N, ni = rem % N;
    float acc = 0.0f;
    for (int64_t kk = 0; kk < K; ++kk) {
      float bv = TR ? b[bi * SB + ni * LAB + kk] : b[bi * SB + kk * LAB + ni];
      acc += a[bi * SA + mi * LAA + kk] * bv;
    }
    o[i] = acc;
  }
}
__global__ void k_rmsnorm(const float *x, const float *w, float *o, int64_t rows, int64_t d, float eps) {
  __shared__ float sh[256];
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    float ss = 0.0f;
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) ss += x[r * d + j] * x[r * d + j];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
      if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
      __syncthreads();
    }
    float rs = rsqrtf(sh[0] / (float)d + eps);
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) o[r * d + j] = x[r * d + j] * rs * w[j];
    __syncthreads();
  }
}
__global__ void k_layernorm(const float *x, const float *w, const float *b, float *o, int64_t rows, int64_t d, float eps) {
  for (int64_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += blockDim.x * gridDim.x) {
    float mu = 0.0f;
    for (int64_t j = 0; j < d; ++j) mu += x[r * d + j];
    mu /= (float)d;
    float ss = 0.0f;
    for (int64_t j = 0; j < d; ++j) { float dv = x[r * d + j] - mu; ss += dv * dv; }
    float rs = rsqrtf(ss / (float)d + eps);
    for (int64_t j = 0; j < d; ++j) o[r * d + j] = (x[r * d + j] - mu) * rs * w[j] + b[j];
  }
}
__global__ void k_tshift(const float *x, float *o, int64_t rows, int64_t d) {
  for (int64_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += blockDim.x * gridDim.x) {
    float mx = x[r * d];
    for (int64_t j = 1; j < d; ++j) if (x[r * d + j] > mx) mx = x[r * d + j];
    for (int64_t j = 0; j < d; ++j) o[r * d + j] = x[r * d + j] - mx;
  }
}
__global__ void k_softmax(const float *x, float *o, int64_t rows, int64_t d) {
  for (int64_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += blockDim.x * gridDim.x) {
    float mx = x[r * d];
    for (int64_t j = 1; j < d; ++j) if (x[r * d + j] > mx) mx = x[r * d + j];
    float se = 0.0f;
    for (int64_t j = 0; j < d; ++j) { float e = expf(x[r * d + j] - mx); o[r * d + j] = e; se += e; }
    for (int64_t j = 0; j < d; ++j) o[r * d + j] /= se;
  }
}
__global__ void k_rotary(const float *x, const int64_t *pos, float *o, int64_t rows, int64_t d, float base) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * (d / 2); i += blockDim.x * gridDim.x) {
    int64_t r = i / (d / 2), h = i % (d / 2);
    float ang = (float)pos[r] * powf(base, -2.0f * (float)h / (float)d);
    float c = cosf(ang), s = sinf(ang);
    float x0 = x[r * d + 2 * h], x1 = x[r * d + 2 * h + 1];
    o[r * d + 2 * h] = x0 * c - x1 * s;
    o[r * d + 2 * h + 1] = x0 * s + x1 * c;
  }
}
__global__ void k_rope(const float *x, const int64_t *pos, float *o, int64_t rows, int64_t nh, int64_t dh, float base, int64_t scaling, float factor, float low, float high, float orig) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * nh * (dh / 2); i += blockDim.x * gridDim.x) {
    int64_t r = i / (nh * (dh / 2)), rem = i % (nh * (dh / 2)), h = rem / (dh / 2), p = rem % (dh / 2);
    float inv = powf(base, -2.0f * (float)p / (float)dh);
    if (scaling == 1) {
      float wavelen = 6.283185307179586f / inv;
      float low_w = orig / low, high_w = orig / high;
      if (wavelen > low_w) { inv = inv / factor; }
      else if (wavelen >= high_w) {
        float smooth = (orig / wavelen - low) / (high - low);
        inv = (1.0f - smooth) * inv / factor + smooth * inv;
      }
    }
    float ang = (float)pos[r] * inv;
    float sn = sinf(ang), cs = cosf(ang);
    int64_t i0 = r * nh * dh + h * dh + 2 * p, i1 = i0 + 1;
    float a = x[i0], b = x[i1];
    o[i0] = a * cs - b * sn; o[i1] = a * sn + b * cs;
  }
}
__global__ void k_swiglu(const float *x, float *o, int64_t rows, int64_t inter) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * inter; i += blockDim.x * gridDim.x) {
    int64_t r = i / inter, j = i % inter;
    float up = x[r * 2 * inter + j], g = x[r * 2 * inter + inter + j];
    o[i] = (g / (1.0f + expf(-g))) * up;
  }
}
__global__ void k_transpose(const float *x, float *o, int64_t r, int64_t c) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < r * c; i += blockDim.x * gridDim.x) {
    int64_t rr = i / c, cc = i % c; o[cc * r + rr] = x[i];
  }
}
__global__ void k_slice0(const float *x, float *o, int64_t lo, int64_t n, int64_t w) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * w; i += blockDim.x * gridDim.x) o[i] = x[(i / w + lo) * w + (i % w)];
}
__global__ void k_slice1(const float *x, float *o, int64_t lo, int64_t hi, int64_t rows, int64_t w) {
  int64_t ow = hi - lo;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * ow; i += blockDim.x * gridDim.x) {
    int64_t r = i / ow, c = i % ow; o[i] = x[r * w + lo + c];
  }
}
__global__ void k_concat(const float *a, const float *b, float *o, int64_t rows, int64_t wa, int64_t wb) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * (wa + wb); i += blockDim.x * gridDim.x) {
    int64_t r = i / (wa + wb), c = i % (wa + wb);
    o[i] = (c < wa) ? a[r * wa + c] : b[r * wb + c - wa];
  }
}
__global__ void k_concat0(const float *a, const float *b, float *o, int64_t ra, int64_t rb, int64_t w) {
  int64_t na = ra * w, n = (ra + rb) * w;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    o[i] = (i < na) ? a[i] : b[i - na];
  }
}
__global__ void k_select(const int64_t *m, const float *a, const float *b, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = m[i] ? a[i] : b[i];
}
__global__ void k_scatter_row(const float *row, const int64_t *idx, float *o, int64_t c) {
  int64_t r = idx[0];
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < c; i += blockDim.x * gridDim.x) o[r * c + i] = row[i];
}
__global__ void k_topk(const float *x, float *vals, int64_t *idx, int64_t rows, int64_t w, int64_t k) {
  for (int64_t r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += blockDim.x * gridDim.x) {
    int64_t tn = 0;
    for (int64_t c = 0; c < w; ++c) {
      float v = x[r * w + c];
      int64_t p = (tn < k) ? tn : k;
      while (p > 0 && v > vals[r * k + p - 1]) --p;
      if (p >= k) continue;
      int64_t m = (tn < k) ? tn : k - 1;
      for (int64_t s = m; s > p; --s) { vals[r * k + s] = vals[r * k + s - 1]; idx[r * k + s] = idx[r * k + s - 1]; }
      vals[r * k + p] = v; idx[r * k + p] = c;
      if (tn < k) ++tn;
    }
  }
}
__global__ void k_conv(const float *x, const float *ker, float *o, int64_t h, int64_t w, int64_t kh, int64_t kw) {
  int64_t rh = kh / 2, rw = kw / 2;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < h * w; i += blockDim.x * gridDim.x) {
    int64_t oy = i / w, ox = i % w; float acc = 0.0f;
    for (int64_t ky = 0; ky < kh; ++ky) {
      int64_t iy = oy + ky - rh; iy = iy < 0 ? 0 : (iy >= h ? h - 1 : iy);
      for (int64_t kx = 0; kx < kw; ++kx) {
        int64_t ix = ox + kx - rw; ix = ix < 0 ? 0 : (ix >= w ? w - 1 : ix);
        acc += x[iy * w + ix] * ker[ky * kw + kx];
      }
    }
    o[i] = acc;
  }
}
__global__ void k_interp(const float *x, float *o, int64_t h, int64_t w, int64_t c, int64_t ho, int64_t wo, float hscale, float wscale) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ho * wo * c; i += blockDim.x * gridDim.x) {
    int64_t oy = i / (wo * c), rem = i % (wo * c), ox = rem / c, cc = rem % c;
    float fsy = ((float)oy + 0.5f) * hscale - 0.5f;
    fsy = fsy < 0 ? 0 : (fsy > (float)(h - 1) ? (float)(h - 1) : fsy);
    int64_t y0 = (int64_t)floorf(fsy); float wy = fsy - y0;
    int64_t y1 = (y0 + 1 >= h) ? h - 1 : y0 + 1;
    float fsx = ((float)ox + 0.5f) * wscale - 0.5f;
    fsx = fsx < 0 ? 0 : (fsx > (float)(w - 1) ? (float)(w - 1) : fsx);
    int64_t x0 = (int64_t)floorf(fsx); float wx = fsx - x0;
    int64_t x1 = (x0 + 1 >= w) ? w - 1 : x0 + 1;
    o[i] = (1 - wy) * (1 - wx) * x[(y0 * w + x0) * c + cc]
         + (1 - wy) * wx * x[(y0 * w + x1) * c + cc]
         + wy * (1 - wx) * x[(y1 * w + x0) * c + cc]
         + wy * wx * x[(y1 * w + x1) * c + cc];
  }
}
__global__ void k_f2i(const float *x, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    float v = x[i];
    if (v != v || v >= 9223372036854775808.0f || v < -9223372036854775808.0f) { o[i] = 0; }
    else o[i] = (int64_t)v;
  }
}
__global__ void k_i2f(const int64_t *x, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = (float)x[i];
}
__global__ void k_iadd(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] + (uint64_t)b[i]);
}
__global__ void k_iadd_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] + (uint64_t)b);
}
__global__ void k_isub(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] - (uint64_t)b[i]);
}
__global__ void k_isub_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] - (uint64_t)b);
}
__global__ void k_imul(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] * (uint64_t)b[i]);
}
__global__ void k_imul_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] * (uint64_t)b);
}
__global__ void k_imad(const int64_t *a, const int64_t *b, const int64_t *c, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] * (uint64_t)b[i] + (uint64_t)c[i]);
}
__global__ void k_ixor(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] ^ b[i];
}
__global__ void k_ixor_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] ^ b;
}
__global__ void k_iand(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] & b[i];
}
__global__ void k_iand_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] & b;
}
__global__ void k_ior(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] | b[i];
}
__global__ void k_ior_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] | b;
}
__global__ void k_ishl(const int64_t *a, int64_t s, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] << (uint64_t)s);
}
__global__ void k_ishr(const int64_t *a, int64_t s, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (int64_t)((uint64_t)a[i] >> (uint64_t)s);
}
__global__ void k_isar(const int64_t *a, const int64_t *s, int64_t *o, int64_t n, int *ierr) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    if (s[i] < 0 || s[i] > 63) { atomicExch(ierr, 1); continue; }
    o[i] = a[i] >> s[i];
  }
}
__global__ void k_isar_s(const int64_t *a, int64_t s, int64_t *o, int64_t n, int *ierr) {
  if (s < 0 || s > 63) { atomicExch(ierr, 1); return; }
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] >> s;
}
__global__ void k_ieq(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = (a[i] == b[i]);
}
__global__ void k_ieq_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = (a[i] == b);
}
__global__ void k_ilt(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = (a[i] < b[i]);
}
__global__ void k_ilt_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = (a[i] < b);
}
__global__ void k_imax(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] > b[i] ? a[i] : b[i];
}
__global__ void k_imax_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = a[i] > b ? a[i] : b;
}
__global__ void k_sadd(const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (b[i] > 0 && a[i] > INT64_MAX - b[i]) ? INT64_MAX : ((b[i] < 0 && a[i] < INT64_MIN - b[i]) ? INT64_MIN : a[i] + b[i]);
}
__global__ void k_sadd_s(const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = (b > 0 && a[i] > INT64_MAX - b) ? INT64_MAX : ((b < 0 && a[i] < INT64_MIN - b) ? INT64_MIN : a[i] + b);
}
__global__ void k_idiv(const int64_t *a, const int64_t *b, int64_t *o, int64_t n, int *ierr, int mod) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int64_t bb = b[i];
    if (bb == 0 || (a[i] == INT64_MIN && bb == -1)) { atomicExch(ierr, 1); continue; }
    o[i] = mod ? (a[i] % bb) : (a[i] / bb);
  }
}
__global__ void k_idiv_s(const int64_t *a, int64_t b, int64_t *o, int64_t n, int *ierr, int mod) {
  if (b == 0) { atomicExch(ierr, 1); return; }
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    if (a[i] == INT64_MIN && b == -1) { atomicExch(ierr, 1); continue; }
    o[i] = mod ? (a[i] % b) : (a[i] / b);
  }
}
__global__ void k_idivu(const int64_t *a, const int64_t *b, int64_t *o, int64_t n, int *ierr, int mod) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    uint64_t bb = (uint64_t)b[i];
    if (bb == 0) { atomicExch(ierr, 1); continue; }
    uint64_t aa = (uint64_t)a[i];
    o[i] = (int64_t)(mod ? (aa % bb) : (aa / bb));
  }
}
__global__ void k_idivu_s(const int64_t *a, int64_t b, int64_t *o, int64_t n, int *ierr, int mod) {
  uint64_t bb = (uint64_t)b;
  if (bb == 0) { atomicExch(ierr, 1); return; }
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    uint64_t aa = (uint64_t)a[i];
    o[i] = (int64_t)(mod ? (aa % bb) : (aa / bb));
  }
}
__global__ void k_iselect(const int64_t *c, const int64_t *a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = c[i] ? a[i] : b[i];
}
__global__ void k_iselect_sab(const int64_t *c, int64_t a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = c[i] ? a : b;
}
__global__ void k_iselect_sa(const int64_t *c, int64_t a, const int64_t *b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = c[i] ? a : b[i];
}
__global__ void k_iselect_sb(const int64_t *c, const int64_t *a, int64_t b, int64_t *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = c[i] ? a[i] : b;
}
__global__ void k_attn(const float *qr, const float *kf, const float *vf,
                       const int64_t *mask, float *o,
                       int64_t rows, int64_t nh, int64_t nkv, int64_t dh,
                       int64_t S, float neg) {
  int64_t per = nh / nkv;
  int64_t nout = rows * nh * dh;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < nout; idx += blockDim.x * gridDim.x) {
    int64_t r = idx / (nh * dh);
    int64_t rem = idx % (nh * dh);
    int64_t head = rem / dh;
    int64_t d = rem % dh;
    int64_t g = head / per;
    int64_t hh = head % per;
    int64_t base = r * nh * dh + head * dh;
    float mx = -3.402823466e+38f;
    for (int64_t t = 0; t < S; ++t) {
      float acc = 0.0f;
      for (int64_t dd = 0; dd < dh; ++dd)
        acc += qr[base + dd] * kf[t * nkv * dh + g * dh + dd];
      if (mask[hh * S + t] == 0) acc = neg;
      if (acc > mx) mx = acc;
    }
    float se = 0.0f;
    for (int64_t t = 0; t < S; ++t) {
      float acc = 0.0f;
      for (int64_t dd = 0; dd < dh; ++dd)
        acc += qr[base + dd] * kf[t * nkv * dh + g * dh + dd];
      if (mask[hh * S + t] == 0) acc = neg;
      se += expf(acc - mx);
    }
    float sum = 0.0f;
    for (int64_t t = 0; t < S; ++t) {
      float acc = 0.0f;
      for (int64_t dd = 0; dd < dh; ++dd)
        acc += qr[base + dd] * kf[t * nkv * dh + g * dh + dd];
      if (mask[hh * S + t] == 0) acc = neg;
      float p = expf(acc - mx) / se;
      sum += p * vf[t * nkv * dh + g * dh + d];
    }
    o[idx] = sum;
  }
}
__global__ void k_gather3(const float *t, const int64_t *ii, const int64_t *jj, float *o, int64_t n, int64_t w, int64_t v2) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n * w; i += blockDim.x * gridDim.x) {
    int64_t r = i / w, c = i % w; o[i] = t[(ii[r] * v2 + jj[r]) * w + c];
  }
}
__global__ void k_f32_to_half(const float *a, __half *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) o[i] = __float2half_rn(a[i]);
}
// m=1 half-weight GEMV: one thread owns two output columns, split-K with a
// deterministic reduction. B is row-major [k,n]; A is a half activation.
__global__ void k_gemv_h(const float *A, const __half *B, float *C, float *P,
                         int64_t k, int64_t n, int64_t split) {
  extern __shared__ __half As[];
  int64_t slice = blockIdx.y;
  int64_t k0 = slice * (k / split);
  int64_t k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
  int64_t span = k1 - k0;
  for (int64_t i = threadIdx.x; i < span; i += blockDim.x) As[i] = __float2half_rn(A[k0 + i]);
  __syncthreads();
  int64_t j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (j0 >= n) return;
  float2 acc = make_float2(0.0f, 0.0f);
  for (int64_t i = 0; i < span; ++i) {
    __half2 bh = *(__half2 *)(B + (k0 + i) * n + j0);
    float2 bf = __half22float2(bh);
    float a = __half2float(As[i]);
    acc.x += a * bf.x;
    acc.y += a * bf.y;
  }
  if (split == 1) {
    C[j0] = acc.x;
    if (j0 + 1 < n) C[j0 + 1] = acc.y;
  } else {
    P[slice * n + j0] = acc.x;
    if (j0 + 1 < n) P[slice * n + j0 + 1] = acc.y;
  }
}
__global__ void k_gemv_h8(const float *A, const __half *B, float *C, float *P,
                          int64_t k, int64_t n, int64_t split) {
  extern __shared__ __half As[];
  int64_t slice = blockIdx.y;
  int64_t k0 = slice * (k / split);
  int64_t k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
  int64_t span = k1 - k0;
  for (int64_t i = threadIdx.x; i < span; i += blockDim.x)
    As[i] = __float2half_rn(A[k0 + i]);
  __syncthreads();
  int64_t j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (j0 >= n) return;
  float acc[8];
  #pragma unroll
  for (int q = 0; q < 8; ++q) acc[q] = 0.0f;
  if (((n & 7) == 0) && j0 + 8 <= n) {
    for (int64_t i = 0; i < span; ++i) {
      uint4 raw = *(const uint4 *)(B + (k0 + i) * n + j0);
      __half2 b0 = *(__half2 *)&raw.x, b1 = *(__half2 *)&raw.y,
              b2 = *(__half2 *)&raw.z, b3 = *(__half2 *)&raw.w;
      float2 f0 = __half22float2(b0), f1 = __half22float2(b1),
             f2 = __half22float2(b2), f3 = __half22float2(b3);
      float a = __half2float(As[i]);
      acc[0] += a * f0.x; acc[1] += a * f0.y;
      acc[2] += a * f1.x; acc[3] += a * f1.y;
      acc[4] += a * f2.x; acc[5] += a * f2.y;
      acc[6] += a * f3.x; acc[7] += a * f3.y;
    }
  } else {
    for (int64_t i = 0; i < span; ++i) {
      float a = __half2float(As[i]);
      for (int q = 0; q < 8 && j0 + q < n; ++q)
        acc[q] += a * __half2float(B[(k0 + i) * n + j0 + q]);
    }
  }
  #pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (j0 + q >= n) break;
    if (split == 1) C[j0 + q] = acc[q];
    else P[slice * n + j0 + q] = acc[q];
  }
}
__global__ void k_gemv_reduce(const float *P, float *C, int64_t n, int64_t split) {
  int64_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  float s = 0.0f;
  for (int64_t i = 0; i < split; ++i) s += P[i * n + j];
  C[j] = s;
}
__global__ void k_half_to_float(const __half *a, float *o, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    o[i] = __half2float(a[i]);
}
__global__ void k_add_bias(const float *a, const float *b, float *o, int64_t rows, int64_t w) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * w; i += blockDim.x * gridDim.x)
    o[i] = a[i] + b[i % w];
}
__global__ void k_im2col(const float *x, float *col, int64_t h, int64_t w, int64_t cin,
                         int64_t kh, int64_t kw, int64_t ho, int64_t wo,
                         int64_t stride, int64_t pad, int64_t p0, int64_t rows) {
  int64_t K = kh * kw * cin;
  int64_t total = rows * K;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
    int64_t lp = i / K, t = i % K;
    int64_t ci = t % cin; t /= cin;
    int64_t kx = t % kw; t /= kw;
    int64_t ky = t % kh;
    int64_t p = p0 + lp;
    int64_t oy = p / wo, ox = p % wo;
    int64_t iy = oy * stride + ky - pad;
    int64_t ix = ox * stride + kx - pad;
    col[i] = (iy >= 0 && iy < h && ix >= 0 && ix < w)
           ? x[(iy * w + ix) * cin + ci] : 0.0f;
  }
}
__device__ float k_block_sum(float *s, float v) {
  s[threadIdx.x] = v;
  __syncthreads();
  for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
    if (threadIdx.x < i) s[threadIdx.x] += s[threadIdx.x + i];
    __syncthreads();
  }
  return s[0];
}
__device__ float k_block_max(float *s, float v) {
  s[threadIdx.x] = v;
  __syncthreads();
  for (int i = blockDim.x >> 1; i > 0; i >>= 1) {
    if (threadIdx.x < i && s[threadIdx.x + i] > s[threadIdx.x]) s[threadIdx.x] = s[threadIdx.x + i];
    __syncthreads();
  }
  return s[0];
}
__global__ void k_group_norm(const float *x, const float *w, const float *b, float *o,
                             int64_t h, int64_t wd, int64_t c, int64_t groups, float eps) {
  __shared__ float red[256];
  int64_t cg = c / groups;
  int64_t n = h * wd * cg;
  int64_t g = blockIdx.x;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t ci = i % cg, t = i / cg, xx = t % wd, yy = t / wd;
    sum += x[(yy * wd + xx) * c + g * cg + ci];
  }
  float mean = k_block_sum(red, sum) / (float)n;
  __syncthreads();
  float var = 0.0f;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t ci = i % cg, t = i / cg, xx = t % wd, yy = t / wd;
    float d = x[(yy * wd + xx) * c + g * cg + ci] - mean;
    var += d * d;
  }
  float rs = rsqrtf(k_block_sum(red, var) / (float)n + eps);
  __syncthreads();
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t ci = i % cg, t = i / cg, xx = t % wd, yy = t / wd;
    int64_t cc = g * cg + ci;
    o[(yy * wd + xx) * c + cc] = (x[(yy * wd + xx) * c + cc] - mean) * rs * w[cc] + b[cc];
  }
}
__global__ void k_pad2d(const float *x, float *o, int64_t h, int64_t w, int64_t c,
                        int64_t pt, int64_t pl, int64_t ho, int64_t wo) {
  int64_t n = ho * wo * c;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int64_t cc = i % c, t = i / c, ox = t % wo, oy = t / wo;
    int64_t iy = oy - pt, ix = ox - pl;
    o[i] = (iy >= 0 && iy < h && ix >= 0 && ix < w) ? x[(iy * w + ix) * c + cc] : 0.0f;
  }
}
__global__ void k_nearest2d(const float *x, float *o, int64_t h, int64_t w, int64_t c,
                            int64_t ho, int64_t wo) {
  int64_t n = ho * wo * c;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    int64_t cc = i % c, t = i / c, ox = t % wo, oy = t / wo;
    int64_t iy = oy * h / ho, ix = ox * w / wo;
    o[i] = x[(iy * w + ix) * c + cc];
  }
}
__global__ void k_self_attn_w(const float *q, const float *k, const float *v, float *o,
                             int64_t rows, int64_t nh, int64_t dh, float scale) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int64_t idx = (int64_t)blockIdx.x * 8 + warp;
  int64_t head = idx % nh, row = idx / nh;
  if (row >= rows) return;
  int64_t C = nh * dh, hb = head * dh;
  int vd = (int)(dh >> 5);
  float qv[32], ov[32];
  for (int i = 0; i < vd; ++i) {
    qv[i] = q[row * C + hb + lane + 32 * i];
    ov[i] = 0.0f;
  }
  float m = -3.402823466e+38f, l = 0.0f;
  for (int64_t t = 0; t < rows; ++t) {
    const float *kt = k + t * C + hb;
    const float *vt = v + t * C + hb;
    float s = 0.0f;
    for (int i = 0; i < vd; ++i) s += qv[i] * kt[lane + 32 * i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
    s = __shfl_sync(0xffffffffffffffffULL, s, 0) * scale;
    float mn = fmaxf(m, s);
    float alpha = expf(m - mn), e = expf(s - mn);
    l = l * alpha + e;
    for (int i = 0; i < vd; ++i) ov[i] = ov[i] * alpha + e * vt[lane + 32 * i];
    m = mn;
  }
  float inv = 1.0f / l;
  for (int i = 0; i < vd; ++i) o[row * C + hb + lane + 32 * i] = ov[i] * inv;
}
__global__ void k_self_attn(const float *q, const float *k, const float *v, float *o,
                            int64_t rows, int64_t nh, int64_t dh, int64_t S, float scale) {
  extern __shared__ float sc[];
  __shared__ float red[256];
  int64_t row = blockIdx.x, h = blockIdx.y;
  int64_t C = nh * dh, hb = h * dh;
  const float *qr = q + row * C + hb;
  float mx = -3.402823466e+38f;
  for (int64_t t = threadIdx.x; t < S; t += blockDim.x) {
    const float *kr = k + t * C + hb;
    float s = 0.0f;
    for (int64_t d = 0; d < dh; ++d) s += qr[d] * kr[d];
    s *= scale;
    sc[t] = s;
    if (s > mx) mx = s;
  }
  mx = k_block_max(red, mx);
  __syncthreads();
  float sum = 0.0f;
  for (int64_t t = threadIdx.x; t < S; t += blockDim.x) {
    float e = expf(sc[t] - mx);
    sc[t] = e;
    sum += e;
  }
  sum = k_block_sum(red, sum);
  __syncthreads();
  for (int64_t d = threadIdx.x; d < dh; d += blockDim.x) {
    float acc = 0.0f;
    for (int64_t t = 0; t < S; ++t) acc += sc[t] * v[t * C + hb + d];
    o[row * C + hb + d] = acc / sum;
  }
}
__global__ void k_kv_append(float *cache, const float *row, const int64_t *lenp, int64_t width) {
  int64_t r = lenp[0];
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x)
    cache[r * width + i] = row[i];
}
__global__ void k_kv_store(float *cache, const float *rows, int64_t start, int64_t s, int64_t w) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < s * w; i += blockDim.x * gridDim.x) {
    int64_t r = i / w, c = i % w;
    cache[(start + r) * w + c] = rows[i];
  }
}
__global__ void k_kv_append_h(__half *cache, const float *row, const int64_t *lenp, int64_t width) {
  int64_t r = lenp[0];
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += blockDim.x * gridDim.x)
    cache[r * width + i] = __float2half_rn(row[i]);
}
__global__ void k_kv_store_h(__half *cache, const float *rows, int64_t start, int64_t s, int64_t w) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < s * w; i += blockDim.x * gridDim.x) {
    int64_t r = i / w, c = i % w;
    cache[(start + r) * w + c] = __float2half_rn(rows[i]);
  }
}
__global__ void k_qwen_attn(const float *q, const float *k, const float *v,
                            const float *mask, float *o,
                            int64_t rows, int64_t nh, int64_t nkv,
                            int64_t dh, int64_t S) {
  extern __shared__ float sh[];
  float *qs = sh;
  float *ks = qs + dh;
  float *red = ks + dh;
  float *sc = red + dh;
  int64_t per = nh / nkv;
  int64_t idx = blockIdx.x;
  if (idx >= nh * rows) return;
  int64_t h = idx / rows, r = idx % rows;
  int64_t g = h / per;
  int64_t d = threadIdx.x;
  if (d < dh) qs[d] = q[r * nh * dh + h * dh + d];
  __syncthreads();
  for (int64_t t = 0; t < S; ++t) {
    float kd = (d < dh) ? k[t * nkv * dh + g * dh + d] : 0.0f;
    red[d] = (d < dh) ? qs[d] * kd : 0.0f;
    __syncthreads();
    for (int64_t st = blockDim.x / 2; st > 0; st >>= 1) {
      if (d < st) red[d] += red[d + st];
      __syncthreads();
    }
    if (d == 0) sc[t] = red[0] + mask[r * S + t];
    __syncthreads();
  }
  if (d == 0) {
    float mx = -3.402823466e+38f;
    for (int64_t t = 0; t < S; ++t) mx = fmaxf(mx, sc[t]);
    float se = 0.0f;
    for (int64_t t = 0; t < S; ++t) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
    for (int64_t t = 0; t < S; ++t) sc[t] /= se;
  }
  __syncthreads();
  float acc = 0.0f;
  for (int64_t t = 0; t < S; ++t) acc += sc[t] * v[t * nkv * dh + g * dh + d];
  o[r * nh * dh + h * dh + d] = acc;
}
__global__ void k_qwen_attn_flash(const float *q, const float *k, const float *v,
                                  const float *mask, float *o,
                                  int64_t rows, int64_t nh, int64_t nkv,
                                  int64_t dh, int64_t S) {
  if (dh != 128) return;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int64_t h = blockIdx.x % nh;
  int64_t tile = blockIdx.x / nh;
  int64_t r = tile * 8 + warp;
  if (r >= rows) return;
  int64_t g = h / (nh / nkv);
  float qv[4], ov[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    qv[i] = q[r * nh * dh + h * dh + lane + 32 * i];
    ov[i] = 0.0f;
  }
  float m = -3.402823466e+38f, l = 0.0f;
  for (int64_t t = 0; t < S; ++t) {
    const float *kt = k + t * nkv * dh + g * dh;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s += qv[i] * kt[lane + 32 * i];
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_down_sync(0xffffffffu, s, off);
    s = __shfl_sync(0xffffffffffffffffULL, s, 0) + (mask ? mask[r * S + t] : 0.0f);
    float mn = fmaxf(m, s);
    float alpha = expf(m - mn);
    float e = expf(s - mn);
    l = l * alpha + e;
    const float *vt = v + t * nkv * dh + g * dh;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      ov[i] = ov[i] * alpha + e * vt[lane + 32 * i];
    m = mn;
  }
  float inv = 1.0f / l;
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    o[r * nh * dh + h * dh + lane + 32 * i] = ov[i] * inv;
}
__device__ __forceinline__ float kv_ld(float x) { return x; }
__device__ __forceinline__ float kv_ld(__half x) { return __half2float(x); }
__device__ __forceinline__ void kv_st(float *p, float v) { *p = v; }
__device__ __forceinline__ void kv_st(__half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void st_half8(float *dst, const __half *src) {
  uint4 raw = *(const uint4 *)src;
  float2 a = __half22float2(*(__half2 *)&raw.x);
  float2 b = __half22float2(*(__half2 *)&raw.y);
  float2 c = __half22float2(*(__half2 *)&raw.z);
  float2 d = __half22float2(*(__half2 *)&raw.w);
  dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
  dst[4] = c.x; dst[5] = c.y; dst[6] = d.x; dst[7] = d.y;
}
__device__ __forceinline__ void st_float8(float *dst, const float *src) {
  float4 a = *(const float4 *)src;
  float4 b = *(const float4 *)(src + 4);
  dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
  dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
}
__device__ __forceinline__ void st_kv8(float *dst, const float *src) { st_float8(dst, src); }
__device__ __forceinline__ void st_kv8(float *dst, const __half *src) { st_half8(dst, src); }
#define QKV_TILE 8
template <typename KT>
__device__ __forceinline__ void d_gqa_attn_t(const float *q, const float *kn,
    const float *vn, const KT *kc, const KT *vc, const int64_t *lenp,
    float *o, int64_t nh, int64_t nkv, int64_t dh, int64_t tmax, float *kvsh) {
  int g = blockIdx.x;
  int per = (int)(nh / nkv);
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int64_t L = lenp[0];
  if (L < 0 || L >= tmax) return;
  int h = g * per + warp;
  int use = (warp < per && h < nh);
  float qv[4], ov[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    qv[i] = use ? q[h * dh + lane + 32 * i] : 0.0f;
    ov[i] = 0.0f;
  }
  float m = -3.402823466e+38f, l = 0.0f;
  // Block-softmax over QKV_TILE tokens: the QK dots are independent, so one
  // max and one rescale per tile replace the per-token online-softmax chain.
  // The same tokens are weighted; only f32 rounding differs from the serial
  // update.
  for (int64_t t0 = 0; t0 <= L; t0 += QKV_TILE) {
    int64_t nt = L + 1 - t0;
    if (nt > QKV_TILE) nt = QKV_TILE;
    int tid = threadIdx.x;
    if (nt == QKV_TILE && dh == 128) {
      // 16-byte loads: 16 threads cover each 128-half K/V row; 128 threads
      // handle K, 128 handle V.
      int hi = tid & 127;
      int j = hi >> 4;
      int off = (hi & 15) * 8;
      int64_t t = t0 + j;
      if (tid < 128) {
        float *dst = kvsh + j * 2 * dh + off;
        if (t < L) st_kv8(dst, kc + t * nkv * dh + g * dh + off);
        else st_float8(dst, kn + g * dh + off);
      } else {
        float *dst = kvsh + j * 2 * dh + dh + off;
        if (t < L) st_kv8(dst, vc + t * nkv * dh + g * dh + off);
        else st_float8(dst, vn + g * dh + off);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < QKV_TILE; ++j) {
        int idx = j * 2 * (int)dh + tid;
        int64_t t = t0 + j;
        if (j >= nt) {
          if (tid < 2 * dh) kvsh[idx] = 0.0f;
        } else if (tid < dh) {
          kvsh[idx] = (t < L) ? kv_ld(kc[t * nkv * dh + g * dh + tid]) : kn[g * dh + tid];
        } else if (tid < 2 * dh) {
          int e = tid - dh;
          kvsh[idx] = (t < L) ? kv_ld(vc[t * nkv * dh + g * dh + e]) : vn[g * dh + e];
        }
      }
    }
    __syncthreads();
    if (use) {
      // Serial online softmax, exactly as the one-token version: the tile only
      // changes where the K/V values are staged, not the arithmetic order.
      #pragma unroll
      for (int j = 0; j < QKV_TILE; ++j) {
        if (j >= nt) break;
        const float *ks = kvsh + j * 2 * dh;
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s += qv[i] * ks[lane + 32 * i];
        for (int off = 16; off > 0; off >>= 1)
          s += __shfl_down_sync(0xffffffffffffffffULL, s, off);
        s = __shfl_sync(0xffffffffffffffffULL, s, 0);
        float mn = fmaxf(m, s);
        float alpha = expf(m - mn);
        float e = expf(s - mn);
        l = l * alpha + e;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          ov[i] = ov[i] * alpha + e * ks[dh + lane + 32 * i];
        m = mn;
      }
    }
    __syncthreads();
  }
  if (use) {
    float inv = 1.0f / l;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      o[h * dh + lane + 32 * i] = ov[i] * inv;
  }
}
__device__ __forceinline__ void d_gqa_attn(const float *q, const float *kn,
    const float *vn, const float *kc, const float *vc, const int64_t *lenp,
    float *o, int64_t nh, int64_t nkv, int64_t dh, int64_t tmax, float *kvsh) {
  d_gqa_attn_t<float>(q, kn, vn, kc, vc, lenp, o, nh, nkv, dh, tmax, kvsh);
}
__global__ void k_qwen_attn_kv_gqa(const float *q, const float *kn, const float *vn,
    const float *kc, const float *vc, const int64_t *lenp, float *o,
    int64_t nh, int64_t nkv, int64_t dh, int64_t tmax) {
  __shared__ float kvsh[QKV_TILE * 256];
  d_gqa_attn_t<float>(q, kn, vn, kc, vc, lenp, o, nh, nkv, dh, tmax, kvsh);
}
__global__ void k_qwen_attn_kv_gqa_h(const float *q, const float *kn, const float *vn,
    const __half *kc, const __half *vc, const int64_t *lenp, float *o,
    int64_t nh, int64_t nkv, int64_t dh, int64_t tmax) {
  __shared__ float kvsh[QKV_TILE * 256];
  d_gqa_attn_t<__half>(q, kn, vn, kc, vc, lenp, o, nh, nkv, dh, tmax, kvsh);
}
__global__ void k_qwen_attn_kv(const float *q, const float *kn, const float *vn,
                               const float *kc, const float *vc,
                               const int64_t *lenp, float *o,
                               int64_t nh, int64_t nkv, int64_t dh,
                               int64_t tmax) {
  extern __shared__ float sc[];
  int64_t per = nh / nkv;
  int64_t h = blockIdx.x;
  int64_t g = h / per;
  int lane = threadIdx.x & 31;
  int64_t L = lenp[0];
  if (L < 0 || L >= tmax) return;
  int64_t n = L + 1;
  for (int64_t t = 0; t < n; ++t) {
    const float *kt = (t < L) ? (kc + t * nkv * dh + g * dh) : (kn + g * dh);
    float v = 0.0f;
    for (int64_t i = lane; i < dh; i += 32) v += q[h * dh + i] * kt[i];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sc[t] = v;
  }
  __syncwarp();
  if (lane == 0) {
    float mx = -3.402823466e+38f;
    for (int64_t t = 0; t < n; ++t) mx = fmaxf(mx, sc[t]);
    float se = 0.0f;
    for (int64_t t = 0; t < n; ++t) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
    for (int64_t t = 0; t < n; ++t) sc[t] /= se;
  }
  __syncwarp();
  for (int64_t i = lane; i < dh; i += 32) {
    float acc = 0.0f;
    for (int64_t t = 0; t < L; ++t) acc += sc[t] * vc[t * nkv * dh + g * dh + i];
    acc += sc[L] * vn[g * dh + i];
    o[h * dh + i] = acc;
  }
}

"#;

const LAYER_RUNTIME: &str = r#"
#include <hip/hip_cooperative_groups.h>
namespace cg = cooperative_groups;

#define QH 3584
#define QKVW 512
#define QI 18944
#define QNH 28
#define QNKV 4
#define QDH 128
#define QTMAX 4096
#define QNQKV 4608
#define QNGU 37888

__device__ __forceinline__ void d_rmsnorm(const float *x, const float *w,
                                          float *o, int n, float eps) {
  __shared__ float red[32];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
  for (int off = 16; off > 0; off >>= 1)
    ss += __shfl_down_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 8) {
    float v = red[threadIdx.x];
    for (int off = 4; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  float scale = rsqrtf(red[0] / (float)n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    o[i] = x[i] * scale * w[i];
}

__device__ __forceinline__ void d_rope(const float *x, const int64_t *pos,
                                       float *o, int nh, int dh, float base) {
  int total = nh * (dh / 2);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    int h = i / (dh / 2), p = i % (dh / 2);
    float ang = (float)pos[0] * powf(base, -2.0f * (float)p / (float)dh);
    float sn = sinf(ang), cs = cosf(ang);
    int i0 = h * dh + 2 * p, i1 = i0 + 1;
    float a = x[i0], b = x[i1];
    o[i0] = a * cs - b * sn;
    o[i1] = a * sn + b * cs;
  }
}

template <typename KT>
__device__ __forceinline__ void d_kv_append_t(KT *cache, const float *row,
                                              const int64_t *lenp, int width) {
  int64_t r = lenp[0];
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    kv_st(cache + r * width + i, row[i]);
}

__device__ __forceinline__ void d_add(const float *a, const float *b, float *o,
                                      int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x)
    o[i] = a[i] + b[i];
}

__device__ __forceinline__ void d_swiglu(const float *x, float *o, int inter) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < inter;
       i += blockDim.x * gridDim.x) {
    float up = x[i], g = x[inter + i];
    o[i] = (g / (1.0f + expf(-g))) * up;
  }
}

__device__ __forceinline__ void d_gemv_part8(const float *A, const __half *B,
                                             float *P, int k, int n, int split,
                                             __half *As) {
  // gfx1100: one thread owns eight output columns and reads a 16-byte uint4
  // (eight __half) per k-row. Wider loads raise DRAM efficiency; split is
  // chosen per GEMM so tiles*split still fills the CUs (see call sites).
  int tiles = (n + 2047) / 2048;
  int work = tiles * split;
  for (int w = blockIdx.x; w < work; w += gridDim.x) {
    int tile = w % tiles, slice = w / tiles;
    int k0 = slice * (k / split);
    int k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
    int span = k1 - k0;
    for (int i = threadIdx.x; i < span; i += blockDim.x)
      As[i] = __float2half_rn(A[k0 + i]);
    __syncthreads();
    int j0 = tile * 2048 + threadIdx.x * 8;
    if (j0 < n) {
      float acc[8];
      #pragma unroll
      for (int q = 0; q < 8; ++q) acc[q] = 0.0f;
      if (((n & 7) == 0) && j0 + 8 <= n) {
        for (int i = 0; i < span; ++i) {
          uint4 raw = *(const uint4 *)(B + (k0 + i) * n + j0);
          __half2 b0 = *(__half2 *)&raw.x, b1 = *(__half2 *)&raw.y,
                  b2 = *(__half2 *)&raw.z, b3 = *(__half2 *)&raw.w;
          float2 f0 = __half22float2(b0), f1 = __half22float2(b1),
                 f2 = __half22float2(b2), f3 = __half22float2(b3);
          float a = __half2float(As[i]);
          acc[0] += a * f0.x; acc[1] += a * f0.y;
          acc[2] += a * f1.x; acc[3] += a * f1.y;
          acc[4] += a * f2.x; acc[5] += a * f2.y;
          acc[6] += a * f3.x; acc[7] += a * f3.y;
        }
      } else {
        for (int i = 0; i < span; ++i) {
          float a = __half2float(As[i]);
          for (int q = 0; q < 8 && j0 + q < n; ++q)
            acc[q] += a * __half2float(B[(k0 + i) * n + j0 + q]);
        }
      }
      #pragma unroll
      for (int q = 0; q < 8; ++q)
        if (j0 + q < n) P[slice * n + j0 + q] = acc[q];
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void d_gemv_part2(const float *A, const __half *B,
                                             float *P, int k, int n, int split,
                                             __half *As) {
  // Narrow tiles give small-n GEMMs more blocks; gfx1100 prefers this for
  // n=3584/4608, where 16-byte loads starve the CUs.
  int tiles = (n + 511) / 512;
  int work = tiles * split;
  for (int w = blockIdx.x; w < work; w += gridDim.x) {
    int tile = w % tiles, slice = w / tiles;
    int k0 = slice * (k / split);
    int k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
    int span = k1 - k0;
    for (int i = threadIdx.x; i < span; i += blockDim.x)
      As[i] = __float2half_rn(A[k0 + i]);
    __syncthreads();
    int j0 = tile * 512 + threadIdx.x * 2;
    if (j0 < n) {
      float2 acc = make_float2(0.0f, 0.0f);
      for (int i = 0; i < span; ++i) {
        __half2 bh = *(__half2 *)(B + (k0 + i) * n + j0);
        float2 bf = __half22float2(bh);
        float a = __half2float(As[i]);
        acc.x += a * bf.x;
        acc.y += a * bf.y;
      }
      P[slice * n + j0] = acc.x;
      if (j0 + 1 < n) P[slice * n + j0 + 1] = acc.y;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void d_gemv_reduce(const float *P, const float *bias,
                                              float *O, int n, int split) {
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n;
       j += blockDim.x * gridDim.x) {
    float s = 0.0f;
    for (int i = 0; i < split; ++i) s += P[i * n + j];
    O[j] = s + (bias ? bias[j] : 0.0f);
  }
}

__device__ __forceinline__ void d_attn_kv(const float *q, const float *kn,
                                          const float *vn, const float *kc,
                                          const float *vc, const int64_t *lenp,
                                          float *o, float *sc) {
  if (threadIdx.x >= 32) return;
  int h = blockIdx.x;
  int g = h / (QNH / QNKV);
  int lane = threadIdx.x & 31;
  int64_t L = lenp[0];
  if (L < 0 || L >= QTMAX) return;
  int64_t n = L + 1;
  for (int64_t t = 0; t < n; ++t) {
    const float *kt = (t < L) ? (kc + t * QNKV * QDH + g * QDH) : (kn + g * QDH);
    float v = 0.0f;
    for (int i = lane; i < QDH; i += 32) v += q[h * QDH + i] * kt[i];
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sc[t] = v;
  }
  __syncwarp();
  if (lane == 0) {
    float mx = -3.402823466e+38f;
    for (int64_t t = 0; t < n; ++t) mx = fmaxf(mx, sc[t]);
    float se = 0.0f;
    for (int64_t t = 0; t < n; ++t) {
      sc[t] = expf(sc[t] - mx);
      se += sc[t];
    }
    for (int64_t t = 0; t < n; ++t) sc[t] /= se;
  }
  __syncwarp();
  for (int i = lane; i < QDH; i += 32) {
    float acc = 0.0f;
    for (int64_t t = 0; t < L; ++t)
      acc += sc[t] * vc[t * QNKV * QDH + g * QDH + i];
    acc += sc[L] * vn[g * QDH + i];
    o[h * QDH + i] = acc;
  }
}

template <typename KT>
__device__ void qwen_layer_body(
    const float *X, const float *LN1, const float *LN2, const __half *WQKV,
    const float *BQKV, const __half *WO, const __half *WGU,
    const __half *WDOWN, KT *KC, KT *VC, const int64_t *POS,
    const int64_t *LEN, float *OUT, float *WS, float *smem) {
  cg::grid_group g = cg::this_grid();
  float *N1 = WS, *QKVv = WS + 3584, *QROT = WS + 8192, *KNEW = WS + 11776,
        *A = WS + 12800, *O = WS + 16384, *RES = WS + 19968,
        *N2 = WS + 23552, *GU = WS + 27136, *M = WS + 65024,
        *D = WS + 83968, *PART = WS + 87552;
  float *VN = QKVv + 4096;
  if (blockIdx.x == 0) d_rmsnorm(X, LN1, N1, QH, 1e-6f);
  g.sync();
  d_gemv_part2(N1, WQKV, PART, QH, QNQKV, 32, (__half *)smem);
  g.sync();
  d_gemv_reduce(PART, BQKV, QKVv, QNQKV, 32);
  g.sync();
  d_rope(QKVv, POS, QROT, QNH, QDH, 1000000.0f);
  d_rope(QKVv + 3584, POS, KNEW, QNKV, QDH, 1000000.0f);
  if (blockIdx.x == 0) {
    d_kv_append_t<KT>(KC, KNEW, LEN, QKVW);
    d_kv_append_t<KT>(VC, VN, LEN, QKVW);
  }
  g.sync();
  if (blockIdx.x < QNKV)
    d_gqa_attn_t<KT>(QROT, KNEW, VN, KC, VC, LEN, A, QNH, QNKV, QDH, QTMAX, smem);
  g.sync();
  d_gemv_part2(A, WO, PART, QH, QH, 32, (__half *)smem);
  g.sync();
  d_gemv_reduce(PART, 0, O, QH, 32);
  g.sync();
  d_add(X, O, RES, QH);
  g.sync();
  if (blockIdx.x == 0) d_rmsnorm(RES, LN2, N2, QH, 1e-6f);
  g.sync();
  d_gemv_part8(N2, WGU, PART, QH, QNGU, 8, (__half *)smem);
  g.sync();
  d_gemv_reduce(PART, 0, GU, QNGU, 8);
  g.sync();
  d_swiglu(GU, M, QI);
  g.sync();
  d_gemv_part8(M, WDOWN, PART, QI, QH, 48, (__half *)smem);
  g.sync();
  d_gemv_reduce(PART, 0, D, QH, 48);
  g.sync();
  d_add(RES, D, OUT, QH);
}

extern "C" __global__ void k_qwen_layer_f32(
    const float *X, const float *LN1, const float *LN2, const __half *WQKV,
    const float *BQKV, const __half *WO, const __half *WGU,
    const __half *WDOWN, float *KC, float *VC, const int64_t *POS,
    const int64_t *LEN, float *OUT, float *WS) {
  extern __shared__ float smem[];
  qwen_layer_body<float>(X, LN1, LN2, WQKV, BQKV, WO, WGU, WDOWN,
                         KC, VC, POS, LEN, OUT, WS, smem);
}

extern "C" __global__ void k_qwen_layer_f16(
    const float *X, const float *LN1, const float *LN2, const __half *WQKV,
    const float *BQKV, const __half *WO, const __half *WGU,
    const __half *WDOWN, __half *KC, __half *VC, const int64_t *POS,
    const int64_t *LEN, float *OUT, float *WS) {
  extern __shared__ float smem[];
  qwen_layer_body<__half>(X, LN1, LN2, WQKV, BQKV, WO, WGU, WDOWN,
                          KC, VC, POS, LEN, OUT, WS, smem);
}

"#;

fn launch(kernel: &str, grid: &str, block: &str, args: &str) -> String {
    format!(
        "  hipLaunchKernelGGL({kernel}, dim3({grid}), dim3({block}), 0, 0, {args});\n  CK(hipGetLastError());\n  CK(hipDeviceSynchronize());"
    )
}

fn launch_s(kernel: &str, grid: &str, block: &str, shmem: &str, args: &str) -> String {
    format!(
        "  hipLaunchKernelGGL({kernel}, dim3({grid}), dim3({block}), {shmem}, 0, {args});\n  CK(hipGetLastError());\n  CK(hipDeviceSynchronize());"
    )
}

fn grid_expr(n: &str) -> String {
    format!("((({n}) + 255) / 256 > 65535 ? 65535 : (({n}) + 255) / 256)")
}

struct C {
    streams: HashMap<String, StreamInfo>,
    config: crate::ir::Config,
    half: HashSet<String>,
    gemm_f16_out: bool,
}

impl C {
    fn s(&self, n: &str) -> Result<&StreamInfo> {
        self.streams
            .get(n)
            .ok_or_else(|| Error::asm(format!("HIP: unknown stream '{n}'")))
    }
    fn n(&self, n: &str) -> Result<usize> {
        self.s(n)?
            .elems()
            .ok_or_else(|| Error::unimplemented(format!("HIP: dynamic shape in {n}")))
    }
    fn rows(&self, n: &str) -> Result<usize> {
        self.s(n)?
            .rows()
            .ok_or_else(|| Error::unimplemented(format!("HIP: dynamic rows in {n}")))
    }
    fn w(&self, n: &str) -> Result<usize> {
        self.s(n)?
            .shape
            .last()
            .copied()
            .flatten()
            .ok_or_else(|| Error::unimplemented(format!("HIP: dynamic width in {n}")))
    }
    /// Rows after flattening leading dims: H*W for HWC, rows for 2D.
    fn flat_rows(&self, n: &str) -> Result<usize> {
        let elems = self
            .s(n)?
            .elems()
            .ok_or_else(|| Error::unimplemented(format!("HIP: dynamic shape in {n}")))?;
        Ok(elems / self.w(n)?)
    }
}

pub fn pattern(mn: &str, outs: &[String], args: &[String], c: &C) -> Result<String> {
    let o = outs.first().map(|s| s.as_str()).unwrap_or("");
    let a = |i: usize| args.get(i).map(|s| s.as_str()).unwrap_or("");
    let one = |kernel: &str, n: usize, args: &str| {
        launch(kernel, &grid_expr(&n.to_string()), "256", args)
    };
    match mn {
        "ADD_BIAS" => {
            let rows = c.flat_rows(a(0))?;
            let w = c.w(a(0))?;
            Ok(one(
                "k_add_bias",
                rows * w,
                &format!("{}, {}, {}, {}, {}", a(0), a(1), o, rows, w),
            ))
        }
        "ADD" | "SUB" | "MUL" | "DIV" | "SILU" => {
            let n = c.n(o)?;
            let k = match mn {
                "ADD" => "k_add",
                "SUB" => "k_sub",
                "MUL" => "k_mul",
                "DIV" => "k_div",
                _ => "k_silu",
            };
            if mn == "SILU" {
                Ok(one(k, n, &format!("{}, {}, {}", a(0), o, n)))
            } else {
                Ok(one(k, n, &format!("{}, {}, {}, {}", a(0), a(1), o, n)))
            }
        }
        "BETA" | "TBETA" => {
            let n = c.n(o)?;
            let v = if mn == "TBETA" {
                c.config
                    .get_f64_or("beta_b", c.config.get_f64_or("beta", 0.5))
            } else {
                c.config.get_f64_or("beta", 0.5)
            };
            Ok(one("k_fill", n, &format!("{}, {}, {:?}f", o, n, v)))
        }
        "GATHER" => {
            let rows = c.rows(&a(1))?;
            let w = c.w(a(0))?;
            Ok(one(
                "k_gather",
                rows * w,
                &format!("{}, {}, {}, {}, {}", a(0), a(1), o, rows, w),
            ))
        }
        "ARGMAX" => {
            let rows = c.rows(a(0))?;
            let w = c.w(a(0))?;
            Ok(one(
                "k_argmax",
                rows,
                &format!("{}, {}, {}, {}", a(0), o, rows, w),
            ))
        }
        "MATMUL_F16" => {
            let ash = c.s(a(0))?.shape.clone();
            let bsh = c.s(a(1))?.shape.clone();
            if ash.len() != 2 || bsh.len() != 2 {
                return Err(Error::unimplemented("HIP MATMUL_F16 needs 2D operands"));
            }
            let (Some(m), Some(k), Some(n)) = (ash[0], ash[1], bsh[1]) else {
                return Err(Error::unimplemented("HIP MATMUL_F16 needs static shapes"));
            };
            if bsh[0] != Some(k) {
                return Err(Error::asm("HIP MATMUL_F16 inner dims mismatch"));
            }
            if !c.half.contains(a(1)) {
                return Err(Error::asm(format!(
                    "HIP MATMUL_F16 weight '{}' must be listed in CONFIG half_inputs",
                    a(1)
                )));
            }
            let gemv = c
                .config
                .get("gemv")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if gemv && m == 1 {
                let split: usize = if n >= 65536 {
                    2
                } else if n >= 16384 {
                    4
                } else {
                    32
                };
                let span = (k + split - 1) / split;
                let gx = ((n + 2047) / 2048).max(1);
                let primary = launch_s(
                    "k_gemv_h8",
                    &format!("{gx}, {split}"),
                    "256",
                    &format!("{span} * sizeof(__half)"),
                    &format!(
                        "{}, {}, {}, g_gemv_part, {}, {}, {}",
                        a(0),
                        a(1),
                        o,
                        k,
                        n,
                        split
                    ),
                );
                let reduce = if split > 1 {
                    launch_s(
                        "k_gemv_reduce",
                        &((n + 255) / 256).to_string(),
                        "256",
                        "0",
                        &format!("g_gemv_part, {}, {}, {}", o, n, split),
                    )
                } else {
                    String::new()
                };
                return Ok(format!("{primary}\n{reduce}"));
            }
            let naive_f16 = std::env::var("JOTNAR_HIP_F16")
                .map(|v| v.eq_ignore_ascii_case("naive"))
                .unwrap_or(false);
            if naive_f16 {
                // Correctness-first f16 matmul with an f32 accumulator. No
                // hipBLAS/rocBLAS, so it runs on targets (gfx803) that have
                // no rocBLAS kernels.
                let ak = m * k;
                let mn = m * n;
                return Ok(format!(
                    "  if (!ensure_half({ak})) return 7;\n  k_f32_to_half<<<{}, 256>>>({}, g_half, {ak});\n  CK(hipGetLastError());\n  k_matmul_half_f<<<{}, 256>>>(g_half, {}, {}, {}, {}, {});\n  CK(hipGetLastError()); CK(hipDeviceSynchronize());",
                    grid_expr(&ak.to_string()),
                    a(0),
                    grid_expr(&mn.to_string()),
                    a(1),
                    o,
                    m,
                    k,
                    n
                ));
            }
            let ak = m * k;
            if c.gemm_f16_out {
                let mn = m * n;
                let conv = launch_s(
                    "k_half_to_float",
                    &grid_expr(&mn.to_string()),
                    "256",
                    "0",
                    &format!("g_gemm_half, {o}, {mn}"),
                );
                return Ok(format!(
                    "  if (!g_blas) {{ CB(hipblasCreate(&g_blas)); }}\n  if (!ensure_half({ak})) return 7;\n  k_f32_to_half<<<{}, 256>>>({}, g_half, {ak});\n  CK(hipGetLastError());\n  {{ float _alpha = 1.0f, _beta = 0.0f;\n    CB(hipblasGemmEx(g_blas, HIPBLAS_OP_N, HIPBLAS_OP_N, {n}, {m}, {k}, &_alpha, {}, HIPBLAS_R_16F, {n}, g_half, HIPBLAS_R_16F, {k}, &_beta, g_gemm_half, HIPBLAS_R_16F, {n}, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));\n    CK(hipGetLastError()); }}\n{}",
                    grid_expr(&ak.to_string()),
                    a(0),
                    a(1),
                    conv
                ));
            }
            Ok(format!(
                "  if (!g_blas) {{ CB(hipblasCreate(&g_blas)); }}\n  if (!ensure_half({ak})) return 7;\n  k_f32_to_half<<<{}, 256>>>({}, g_half, {ak});\n  CK(hipGetLastError());\n  {{ float _alpha = 1.0f, _beta = 0.0f;\n    CB(hipblasGemmEx(g_blas, HIPBLAS_OP_N, HIPBLAS_OP_N, {n}, {m}, {k}, &_alpha, {}, HIPBLAS_R_16F, {n}, g_half, HIPBLAS_R_16F, {k}, &_beta, {}, HIPBLAS_R_32F, {n}, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));\n    CK(hipGetLastError()); CK(hipDeviceSynchronize()); }}",
                grid_expr(&ak.to_string()),
                a(0),
                a(1),
                o
            ))
        }
        "MATMUL" | "BATCH_MATMUL" => {
            let ash = c.s(a(0))?.shape.clone();
            let bsh = c.s(a(1))?.shape.clone();
            if ash.len() == 2 {
                let (m, k, n) = (ash[0].unwrap(), ash[1].unwrap(), bsh[1].unwrap());
                let kernel = if c.half.contains(a(1)) {
                    "k_matmul_hw"
                } else {
                    "k_matmul_t"
                };
                Ok(format!(
                    "  hipLaunchKernelGGL({kernel}, dim3((({n}+31)/32), (({m}+31)/32)), dim3(16, 16), 0, 0, {}, {}, {}, {}, {}, {});\n  CK(hipGetLastError()); CK(hipDeviceSynchronize());",
                    a(0), a(1), o, m, k, n
                ))
            } else {
                let (b, m, k, n) = (
                    ash[0].unwrap(),
                    ash[1].unwrap(),
                    ash[2].unwrap(),
                    bsh[2].unwrap(),
                );
                let bb = bsh[0].unwrap();
                Ok(one(
                    "k_bmm",
                    b * m * n,
                    &format!(
                        "{}, {}, {}, {}, {}, {}, {}, {}",
                        a(0),
                        a(1),
                        o,
                        b,
                        m,
                        k,
                        n,
                        bb
                    ),
                ))
            }
        }
        "BMMV" => {
            let nums: Vec<i64> = (2..13)
                .map(|i| {
                    a(i).parse::<f64>()
                        .map(|v| v as i64)
                        .map_err(|_| Error::asm(format!("HIP BMMV: bad literal {}", a(i))))
                })
                .collect::<Result<_>>()?;
            let (bb, m, n, k, laa, sa, lab, sb, _lac, _sc, tr) = (
                nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6], nums[7], nums[8],
                nums[9], nums[10],
            );
            Ok(one(
                "k_bmmv",
                (bb * m * n) as usize,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                    a(0),
                    a(1),
                    o,
                    bb,
                    m,
                    n,
                    k,
                    laa,
                    sa,
                    lab,
                    sb,
                    tr
                ),
            ))
        }
        "RMSNORM" | "LAYERNORM" => {
            let rows = c.rows(o)?;
            let d = c.w(a(0))?;
            let eps = if mn == "RMSNORM" {
                c.config
                    .get_f64("eps_rms")
                    .ok_or_else(|| Error::asm("HIP RMSNORM needs CONFIG eps_rms"))?
            } else {
                c.config
                    .get_f64("eps_ln")
                    .ok_or_else(|| Error::asm("HIP LAYERNORM needs CONFIG eps_ln"))?
            };
            if mn == "RMSNORM" {
                Ok(launch_s(
                    "k_rmsnorm",
                    &rows.to_string(),
                    "256",
                    "0",
                    &format!("{}, {}, {}, {}, {}, {:?}f", a(0), a(1), o, rows, d, eps),
                ))
            } else {
                Ok(one(
                    "k_layernorm",
                    rows,
                    &format!(
                        "{}, {}, {}, {}, {}, {}, {:?}f",
                        a(0),
                        a(1),
                        a(2),
                        o,
                        rows,
                        d,
                        eps
                    ),
                ))
            }
        }
        "GROUPNORM" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 3 {
                return Err(Error::unimplemented("HIP GROUPNORM needs HWC"));
            }
            let (Some(h), Some(w), Some(cch)) = (sh[0], sh[1], sh[2]) else {
                return Err(Error::unimplemented("HIP GROUPNORM: dynamic shape"));
            };
            let groups = a(3)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP GROUPNORM: bad groups"))?;
            let eps = a(4)
                .parse::<f64>()
                .map_err(|_| Error::asm("HIP GROUPNORM: bad eps"))?;
            if groups <= 0 || (cch as i64) % groups != 0 {
                return Err(Error::asm("HIP GROUPNORM: groups must divide channels"));
            }
            Ok(launch(
                "k_group_norm",
                &groups.to_string(),
                "256",
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {:?}f",
                    a(0), a(1), a(2), o, h, w, cch, groups, eps
                ),
            ))
        }
        "TSHIFT" => {
            let rows = c.rows(o)?;
            let d = c.w(a(0))?;
            Ok(one(
                "k_tshift",
                rows,
                &format!("{}, {}, {}, {}", a(0), o, rows, d),
            ))
        }
        "SOFTMAX" | "SOFTMAX_WIDE" => {
            let rows = c.rows(o)?;
            let d = c.w(a(0))?;
            Ok(one(
                "k_softmax",
                rows,
                &format!("{}, {}, {}, {}", a(0), o, rows, d),
            ))
        }
        "ROTARY" => {
            let rows = c.rows(a(0))?;
            let d = c.w(a(0))?;
            let base = c.config.get_f64_or("rope_base", 10000.0);
            Ok(one(
                "k_rotary",
                rows * (d / 2),
                &format!("{}, {}, {}, {}, {}, {:?}f", a(0), a(1), o, rows, d, base),
            ))
        }
        "ROPE" => {
            let rows = c.rows(a(0))?;
            let nh = a(2).parse::<i64>().map_err(|_| Error::asm("HIP ROPE nh"))?;
            let dh = a(3).parse::<i64>().map_err(|_| Error::asm("HIP ROPE dh"))?;
            let base = c.config.get_f64_or("rope_base", 10000.0);
            let scaling = c.config.get_i64_or("rope_scaling", 0);
            let factor = c.config.get_f64_or("rope_factor", 1.0);
            let low = c.config.get_f64_or("rope_low", 1.0);
            let high = c.config.get_f64_or("rope_high", 4.0);
            let orig = c.config.get_f64_or("rope_orig", 0.0);
            Ok(one(
                "k_rope",
                rows * nh as usize * (dh / 2) as usize,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {:?}f, {}, {:?}f, {:?}f, {:?}f, {:?}f",
                    a(0),
                    a(1),
                    o,
                    rows,
                    nh,
                    dh,
                    base,
                    scaling,
                    factor,
                    low,
                    high,
                    orig
                ),
            ))
        }
        "ROPE_TABLE" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::asm("HIP ROPE_TABLE needs 2D x"));
            }
            let (Some(rows), Some(width)) = (sh[0], sh[1]) else {
                return Err(Error::unimplemented("HIP ROPE_TABLE: dynamic x"));
            };
            let nh = a(3)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP ROPE_TABLE nh"))?;
            let dh = a(4)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP ROPE_TABLE dh"))?;
            if nh <= 0 || dh <= 0 || dh % 2 != 0 || width != (nh * dh) as usize {
                return Err(Error::asm("HIP ROPE_TABLE: bad geometry"));
            }
            if c.s(a(1))?.shape != vec![Some(rows), Some(dh as usize)]
                || c.s(a(2))?.shape != vec![Some(rows), Some(dh as usize)]
            {
                return Err(Error::asm("HIP ROPE_TABLE: cos/sin must be [S,dh]"));
            }
            Ok(one(
                "k_rope_table",
                rows * (nh * dh) as usize,
                &format!("{}, {}, {}, {}, {}, {}, {}", a(0), a(1), a(2), o, rows, nh, dh),
            ))
        }
        "ADALN" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 2 && sh.len() != 3 {
                return Err(Error::asm("HIP ADALN needs 2D or HWC x"));
            }
            let cd = sh.last().copied().flatten();
            let Some(cd) = cd else {
                return Err(Error::unimplemented("HIP ADALN: dynamic width"));
            };
            for v in 1..3 {
                let vsh = c.s(a(v))?.shape.clone();
                if c.n(a(v))? != cd || (vsh.len() > 2) {
                    return Err(Error::asm("HIP ADALN: vector width mismatch"));
                }
            }
            let n = c.n(o)?;
            Ok(one(
                "k_adaln",
                n,
                &format!("{}, {}, {}, {}, {}, {}", a(0), a(1), a(2), o, n, cd),
            ))
        }
        "SCALE" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 2 && sh.len() != 3 {
                return Err(Error::asm("HIP SCALE needs 2D or HWC x"));
            }
            let Some(cd) = sh.last().copied().flatten() else {
                return Err(Error::unimplemented("HIP SCALE: dynamic width"));
            };
            let glen = c.n(a(1))?;
            if glen != 1 && glen != cd {
                return Err(Error::asm("HIP SCALE: gate must be scalar or C"));
            }
            let n = c.n(o)?;
            Ok(one(
                "k_scale",
                n,
                &format!("{}, {}, {}, {}, {}, {}", a(0), a(1), o, n, cd, glen),
            ))
        }
        "SWIGLU" => {
            let rows = c.rows(a(0))?;
            let inter = a(1)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SWIGLU inter"))?;
            Ok(one(
                "k_swiglu",
                rows * inter as usize,
                &format!("{}, {}, {}, {}", a(0), o, rows, inter),
            ))
        }
        "TRANSPOSE" => {
            let sh = c.s(a(0))?.shape.clone();
            let (r, w) = (sh[0].unwrap(), sh[1].unwrap());
            Ok(one(
                "k_transpose",
                r * w,
                &format!("{}, {}, {}, {}", a(0), o, r, w),
            ))
        }
        "RESHAPE2" | "RESHAPE3" => {
            let n = c.n(o)?;
            Ok(format!(
                "  hipMemcpy({}, {}, (size_t){} * sizeof(float), hipMemcpyDeviceToDevice);\n  CK(hipGetLastError());\n  CK(hipDeviceSynchronize());",
                o, a(0), n
            ))
        }
        "SLICE" => {
            let sh = c.s(a(0))?.shape.clone();
            let ax = a(1)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SLICE axis"))?;
            let lo = a(2)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SLICE lo"))?;
            let hi = a(3)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SLICE hi"))?;
            let (r, w) = (sh[0].unwrap(), sh[1].unwrap());
            if ax == 1 {
                Ok(one(
                    "k_slice1",
                    r * (hi - lo) as usize,
                    &format!("{}, {}, {}, {}, {}, {}", a(0), o, lo, hi, r, w),
                ))
            } else {
                Ok(one(
                    "k_slice0",
                    (hi - lo) as usize * w,
                    &format!("{}, {}, {}, {}, {}", a(0), o, lo, (hi - lo) as usize, w),
                ))
            }
        }
        "CONCAT" => {
            let wa = c.w(a(0))?;
            let wb = c.w(a(1))?;
            let rows = c.flat_rows(a(0))?;
            let axis = a(2)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP CONCAT: bad axis literal"))?;
            if axis == 0 {
                let ra = c.rows(a(0))?;
                let rb = c.rows(a(1))?;
                return Ok(one(
                    "k_concat0",
                    (ra + rb) * wa,
                    &format!("{}, {}, {}, {}, {}, {}", a(0), a(1), o, ra, rb, wa),
                ));
            }
            Ok(one(
                "k_concat",
                rows * (wa + wb),
                &format!("{}, {}, {}, {}, {}, {}", a(0), a(1), o, rows, wa, wb),
            ))
        }
        "SELECT" => {
            let n = c.n(o)?;
            Ok(one(
                "k_select",
                n,
                &format!("{}, {}, {}, {}, {}", a(0), a(1), a(2), o, n),
            ))
        }
        "SCATTER" => {
            let sh = c.s(a(0))?.shape.clone();
            let (r, w) = (sh[0].unwrap(), sh[1].unwrap());
            let copy = format!(
                "  CK(hipMemcpy({o}, {}, {} * sizeof(float), hipMemcpyDeviceToDevice));\n",
                a(0),
                r * w
            );
            let launch = one(
                "k_scatter_row",
                w,
                &format!("{}, {}, {}, {}", a(1), a(2), o, w),
            );
            Ok(copy + &launch)
        }
        "TOPK" => {
            let rows = c.rows(a(0))?;
            let w = c.w(a(0))?;
            let k = a(1).parse::<i64>().map_err(|_| Error::asm("HIP TOPK k"))?;
            Ok(one(
                "k_topk",
                rows,
                &format!("{}, {}, {}, {}, {}, {}", a(0), outs[0], outs[1], rows, w, k),
            ))
        }
        "CONV" => {
            let sh = c.s(a(0))?.shape.clone();
            let ksh = c.s(a(1))?.shape.clone();
            let (h, w, kh, kw) = (
                sh[0].unwrap(),
                sh[1].unwrap(),
                ksh[0].unwrap(),
                ksh[1].unwrap(),
            );
            Ok(one(
                "k_conv",
                h * w,
                &format!("{}, {}, {}, {}, {}, {}, {}", a(0), a(1), o, h, w, kh, kw),
            ))
        }
        "CONV2D" => {
            let xsh = c.s(a(0))?.shape.clone();
            let wsh = c.s(a(1))?.shape.clone();
            if xsh.len() != 3 || wsh.len() != 4 {
                return Err(Error::unimplemented("HIP CONV2D needs HWC + 4D weight"));
            }
            let (Some(h), Some(w), Some(cin)) = (xsh[0], xsh[1], xsh[2]) else {
                return Err(Error::unimplemented("HIP CONV2D: dynamic input shape"));
            };
            let (Some(cout), Some(kh), Some(kw), Some(wcin)) =
                (wsh[0], wsh[1], wsh[2], wsh[3])
            else {
                return Err(Error::unimplemented("HIP CONV2D: dynamic weight shape"));
            };
            if wcin != cin {
                return Err(Error::asm("HIP CONV2D: channel mismatch"));
            }
            let stride = a(3)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP CONV2D: bad stride literal"))?;
            let pad = a(4)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP CONV2D: bad pad literal"))?;
            if stride <= 0 || pad < 0 {
                return Err(Error::asm("HIP CONV2D: bad stride/pad"));
            }
            let ho = ((h as i64 + 2 * pad - kh as i64) / stride + 1) as usize;
            let wo = ((w as i64 + 2 * pad - kw as i64) / stride + 1) as usize;
            if ho == 0 || wo == 0 {
                return Err(Error::asm("HIP CONV2D: empty output"));
            }
            let p = ho * wo;
            let k = kh * kw * cin;
            let n = p * cout;
            // Tile the im2col so g_col stays bounded (64 MiB of f32) even at
            // 512/1024 output. Each tile is a contiguous row range of C.
            let cap = 16_777_216usize;
            let tile = ((cap / k) / 16 * 16).max(16).min(p);
            let im2col = format!(
                "    hipLaunchKernelGGL(k_im2col, dim3((((_rows) * {} + 255) / 256 > 65535 ? 65535 : ((_rows) * {} + 255) / 256)), dim3(256), 0, 0, {}, g_col, {}, {}, {}, {}, {}, {}, {}, {}, {}, _p0, _rows);\n    CK(hipGetLastError());",
                k, k, a(0), h, w, cin, kh, kw, ho, wo, stride, pad
            );
            let gemm = format!(
                "    hipLaunchKernelGGL(k_matmul_bt, dim3((({}+15)/16), ((_rows+15)/16)), dim3(16, 16), 0, 0, g_col, {}, {} + _p0 * {}, _rows, {}, {});\n    CK(hipGetLastError());",
                cout, a(1), o, cout, k, cout
            );
            let bias = launch(
                "k_add_bias",
                &grid_expr(&n.to_string()),
                "256",
                &format!("{}, {}, {}, {}, {}", o, a(2), o, p, cout),
            );
            Ok(format!(
                "  if (!ensure_col({})) return 4;\n  for (int64_t _p0 = 0; _p0 < {}; _p0 += {}) {{\n    int64_t _rows = ({} - _p0 < {}) ? ({} - _p0) : {};\n{}\n{}\n  }}\n  CK(hipDeviceSynchronize());\n{}",
                tile * k, p, tile, p, tile, p, tile, im2col, gemm, bias
            ))
        }
        "INTERP" => {
            let sh = c.s(a(0))?.shape.clone();
            let sy = a(1)
                .parse::<f64>()
                .map_err(|_| Error::asm("HIP INTERP sy"))?;
            let sx = a(2)
                .parse::<f64>()
                .map_err(|_| Error::asm("HIP INTERP sx"))?;
            let (h, w) = (sh[0].unwrap(), sh[1].unwrap());
            let ch = if sh.len() == 3 { sh[2].unwrap() } else { 1 };
            let ho = ((h as f64 * sy).round().max(1.0)) as usize;
            let wo = ((w as f64 * sx).round().max(1.0)) as usize;
            Ok(one(
                "k_interp",
                ho * wo * ch,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {:?}f, {:?}f",
                    a(0),
                    o,
                    h,
                    w,
                    ch,
                    ho,
                    wo,
                    h as f64 / ho as f64,
                    w as f64 / wo as f64
                ),
            ))
        }
        "PAD2D" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 3 {
                return Err(Error::unimplemented("HIP PAD2D needs HWC"));
            }
            let (Some(h), Some(w), Some(cch)) = (sh[0], sh[1], sh[2]) else {
                return Err(Error::unimplemented("HIP PAD2D: dynamic shape"));
            };
            let pt = a(1).parse::<usize>().map_err(|_| Error::asm("HIP PAD2D pt"))?;
            let pb = a(2).parse::<usize>().map_err(|_| Error::asm("HIP PAD2D pb"))?;
            let pl = a(3).parse::<usize>().map_err(|_| Error::asm("HIP PAD2D pl"))?;
            let pr = a(4).parse::<usize>().map_err(|_| Error::asm("HIP PAD2D pr"))?;
            let ho = h + pt + pb;
            let wo = w + pl + pr;
            Ok(launch(
                "k_pad2d",
                &grid_expr(&(ho * wo * cch).to_string()),
                "256",
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}",
                    a(0), o, h, w, cch, pt, pl, ho, wo
                ),
            ))
        }
        "NEAREST2D" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 3 {
                return Err(Error::unimplemented("HIP NEAREST2D needs HWC"));
            }
            let (Some(h), Some(w), Some(cch)) = (sh[0], sh[1], sh[2]) else {
                return Err(Error::unimplemented("HIP NEAREST2D: dynamic shape"));
            };
            let ho = a(1)
                .parse::<usize>()
                .map_err(|_| Error::asm("HIP NEAREST2D ho"))?;
            let wo = a(2)
                .parse::<usize>()
                .map_err(|_| Error::asm("HIP NEAREST2D wo"))?;
            Ok(launch(
                "k_nearest2d",
                &grid_expr(&(ho * wo * cch).to_string()),
                "256",
                &format!("{}, {}, {}, {}, {}, {}, {}", a(0), o, h, w, cch, ho, wo),
            ))
        }
        "F2I" => {
            let n = c.n(o)?;
            Ok(one("k_f2i", n, &format!("{}, {}, {}", a(0), o, n)))
        }
        "I2F" => {
            let n = c.n(o)?;
            Ok(one("k_i2f", n, &format!("{}, {}, {}", a(0), o, n)))
        }
        "IADD" | "ISUB" | "IMUL" | "IXOR" | "IAND" | "IOR" | "IEQ" | "ILT" | "IMAX" | "SADD" => {
            let (a, b, o) = (a(0), a(1), o);
            let n = c.n(o)?;
            let kern = match mn {
                "IADD" => "k_iadd",
                "ISUB" => "k_isub",
                "IMUL" => "k_imul",
                "IXOR" => "k_ixor",
                "IAND" => "k_iand",
                "IOR" => "k_ior",
                "IEQ" => "k_ieq",
                "ILT" => "k_ilt",
                "IMAX" => "k_imax",
                _ => "k_sadd",
            };
            if c.streams.contains_key(b) {
                Ok(one(kern, n, &format!("{}, {}, {}, {}", a, b, o, n)))
            } else {
                let lit = b
                    .parse::<i64>()
                    .map_err(|_| Error::asm(format!("HIP {mn}: bad literal {b}")))?;
                Ok(one(
                    &format!("{kern}_s"),
                    n,
                    &format!("{}, {}, {}, {}", a, lit, o, n),
                ))
            }
        }
        "IMAD" => {
            let (a, b, cc, o) = (a(0), a(1), a(2), o);
            if !c.streams.contains_key(b) || !c.streams.contains_key(cc) {
                return Err(Error::unimplemented(
                    "HIP IMAD literal operands are not ported yet",
                ));
            }
            let n = c.n(o)?;
            Ok(one(
                "k_imad",
                n,
                &format!("{}, {}, {}, {}, {}", a, b, cc, o, n),
            ))
        }
        "ISHL" | "ISHR" => {
            let (a, b, o) = (a(0), a(1), o);
            let n = c.n(o)?;
            let lit = b
                .parse::<i64>()
                .map_err(|_| Error::asm(format!("HIP {mn}: literal shift")))?;
            if !(0..=63).contains(&lit) {
                return Err(Error::asm(format!("{mn}: shift must be 0..63, got {lit}")));
            }
            let kern = if mn == "ISHL" { "k_ishl" } else { "k_ishr" };
            Ok(one(kern, n, &format!("{}, {}, {}, {}", a, lit, o, n)))
        }
        "ISAR" => {
            let (a, b, o) = (a(0), a(1), o);
            let n = c.n(o)?;
            let check = "int *_jerr=0; CK(hipMalloc(&_jerr,sizeof(int))); CK(hipMemset(_jerr,0,sizeof(int)));";
            let tail = "CK(hipGetLastError()); CK(hipDeviceSynchronize()); int _h=0; CK(hipMemcpy(&_h,_jerr,sizeof(int),hipMemcpyDeviceToHost)); hipFree(_jerr); if(_h) return 30;";
            if c.streams.contains_key(b) {
                Ok(format!(
                    "  {{ {check} {}\n  {tail} }}",
                    launch(
                        "k_isar",
                        &grid_expr(&n.to_string()),
                        "256",
                        &format!("{}, {}, {}, {}, _jerr", a, b, o, n)
                    )
                ))
            } else {
                let lit = b
                    .parse::<i64>()
                    .map_err(|_| Error::asm("HIP ISAR literal"))?;
                Ok(format!(
                    "  {{ {check} {}\n  {tail} }}",
                    launch(
                        "k_isar_s",
                        &grid_expr(&n.to_string()),
                        "256",
                        &format!("{}, {}, {}, {}, _jerr", a, lit, o, n)
                    )
                ))
            }
        }
        "IDIV" | "IMOD" | "IDIVU" | "IMODU" => {
            let (a, b, o) = (a(0), a(1), o);
            let n = c.n(o)?;
            let unsigned = mn == "IDIVU" || mn == "IMODU";
            let modv = if mn == "IMOD" || mn == "IMODU" { 1 } else { 0 };
            let check = "int *_jerr=0; CK(hipMalloc(&_jerr,sizeof(int))); CK(hipMemset(_jerr,0,sizeof(int)));";
            let tail = "CK(hipGetLastError()); CK(hipDeviceSynchronize()); int _h=0; CK(hipMemcpy(&_h,_jerr,sizeof(int),hipMemcpyDeviceToHost)); hipFree(_jerr); if(_h) return 30;";
            let base = if unsigned { "k_idivu" } else { "k_idiv" };
            if c.streams.contains_key(b) {
                Ok(format!(
                    "  {{ {check} {}\n  {tail} }}",
                    launch(
                        base,
                        &grid_expr(&n.to_string()),
                        "256",
                        &format!("{}, {}, {}, {}, _jerr, {}", a, b, o, n, modv)
                    )
                ))
            } else {
                let lit = b
                    .parse::<i64>()
                    .map_err(|_| Error::asm("HIP IDIV literal"))?;
                Ok(format!(
                    "  {{ {check} {}\n  {tail} }}",
                    launch(
                        &format!("{base}_s"),
                        &grid_expr(&n.to_string()),
                        "256",
                        &format!("{}, {}, {}, {}, _jerr, {}", a, lit, o, n, modv)
                    )
                ))
            }
        }
        "ISELECT" => {
            let (cc, a, b, o) = (a(0), a(1), a(2), o);
            let n = c.n(o)?;
            let as_ = c.streams.contains_key(a);
            let bs = c.streams.contains_key(b);
            let aexpr = if as_ {
                a.to_string()
            } else {
                a.parse::<i64>()
                    .map_err(|_| Error::asm("HIP ISELECT literal"))?
                    .to_string()
            };
            let bexpr = if bs {
                b.to_string()
            } else {
                b.parse::<i64>()
                    .map_err(|_| Error::asm("HIP ISELECT literal"))?
                    .to_string()
            };
            let kern = match (as_, bs) {
                (true, true) => "k_iselect",
                (false, true) => "k_iselect_sa",
                (true, false) => "k_iselect_sb",
                (false, false) => "k_iselect_sab",
            };
            Ok(one(
                kern,
                n,
                &format!("{}, {}, {}, {}, {}", cc, aexpr, bexpr, o, n),
            ))
        }
        "GATHER3" => {
            let (t, ii, jj, o) = (a(0), a(1), a(2), o);
            let sh = c.s(t)?.shape.clone();
            if sh.len() != 3 {
                return Err(Error::unimplemented("HIP GATHER3 needs 3D table"));
            }
            let rows = c.rows(jj)?;
            let w = sh[2].unwrap();
            let v2 = sh[1].unwrap();
            Ok(one(
                "k_gather3",
                rows * w,
                &format!("{}, {}, {}, {}, {}, {}, {}", t, ii, jj, o, rows, w, v2),
            ))
        }
        "ATTN" => {
            let (qr, kf, vf, mask, o) = (a(0), a(1), a(2), a(3), o);
            let nh = a(4).parse::<i64>().map_err(|_| Error::asm("HIP ATTN nh"))?;
            let nkv = a(5)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP ATTN nkv"))?;
            let dh = a(6).parse::<i64>().map_err(|_| Error::asm("HIP ATTN dh"))?;
            let sv = a(7).parse::<i64>().map_err(|_| Error::asm("HIP ATTN S"))?;
            let neg = c.config.get_f64_or("beta", -1e9);
            let rows = c.rows(o)?;
            Ok(one(
                "k_attn",
                rows * nh as usize * dh as usize,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {:?}f",
                    qr, kf, vf, mask, o, rows, nh, nkv, dh, sv, neg
                ),
            ))
        }
        "SELF_ATTN" => {
            let sh = c.s(a(0))?.shape.clone();
            if sh.len() != 2 {
                return Err(Error::unimplemented("HIP SELF_ATTN needs 2D Q"));
            }
            let (Some(rows), Some(width)) = (sh[0], sh[1]) else {
                return Err(Error::unimplemented("HIP SELF_ATTN: dynamic shape"));
            };
            let nh = a(3)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SELF_ATTN nh"))?;
            let dh = a(4)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP SELF_ATTN dh"))?;
            let scale = a(5)
                .parse::<f64>()
                .map_err(|_| Error::asm("HIP SELF_ATTN scale"))?;
            if nh <= 0 || dh <= 0 || width != (nh * dh) as usize || !scale.is_finite() {
                return Err(Error::asm("HIP SELF_ATTN: bad geometry"));
            }
            if dh % 32 == 0 {
                return Ok(launch(
                    "k_self_attn_w",
                    &format!("({} * {} + 7) / 8", rows, nh),
                    "256",
                    &format!(
                        "{}, {}, {}, {}, {}, {}, {}, {:?}f",
                        a(0), a(1), a(2), o, rows, nh, dh, scale
                    ),
                ));
            }
            Ok(launch_s(
                "k_self_attn",
                &format!("{}, {}", rows, nh),
                "256",
                &format!("{} * sizeof(float)", rows),
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {:?}f",
                    a(0), a(1), a(2), o, rows, nh, dh, rows, scale
                ),
            ))
        }
        "KV_APPEND" => {
            let (cache, row, lenp) = (a(0), a(1), a(2));
            let csh = c.s(cache)?.shape.clone();
            let rsh = c.s(row)?.shape.clone();
            if csh.len() != 2 {
                return Err(Error::asm("HIP KV_APPEND: cache must be 2D"));
            }
            let w = csh[1].ok_or_else(|| Error::unimplemented("HIP KV_APPEND: dynamic width"))?;
            if rsh != vec![Some(1), Some(w)] && rsh != vec![Some(w)] {
                return Err(Error::asm("HIP KV_APPEND: row width mismatch"));
            }
            let kname = if c.half.contains(cache) {
                "k_kv_append_h"
            } else {
                "k_kv_append"
            };
            Ok(format!(
                "  {o} = {cache};\n  {kname}<<<{}, 256>>>({cache}, {row}, {lenp}, {w});\n  CK(hipGetLastError());",
                grid_expr(&w.to_string())
            ))
        }
        "KV_STORE" => {
            let (cache, rows, startp) = (a(0), a(1), a(2));
            let csh = c.s(cache)?.shape.clone();
            let rsh = c.s(rows)?.shape.clone();
            if csh.len() != 2 || rsh.len() != 2 || csh[1] != rsh[1] {
                return Err(Error::asm("HIP KV_STORE: shape mismatch"));
            }
            let start = startp
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP KV_STORE: start must be a literal"))?;
            let s = rsh[0].ok_or_else(|| Error::unimplemented("HIP KV_STORE: dynamic rows"))?;
            let w = rsh[1].ok_or_else(|| Error::unimplemented("HIP KV_STORE: dynamic width"))?;
            if start < 0 {
                return Err(Error::asm("HIP KV_STORE: negative start"));
            }
            let kname = if c.half.contains(cache) {
                "k_kv_store_h"
            } else {
                "k_kv_store"
            };
            Ok(format!(
                "  {o} = {cache};\n  {kname}<<<{}, 256>>>({cache}, {rows}, {start}, {s}, {w});\n  CK(hipGetLastError());",
                grid_expr(&(s * w).to_string())
            ))
        }
        "QWEN_ATTN_KV" => {
            let (q, kn, vn, kc, vc, lenp) = (a(0), a(1), a(2), a(3), a(4), a(5));
            let nh = a(6)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN_KV nh"))?;
            let nkv = a(7)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN_KV nkv"))?;
            let dh = a(8)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN_KV dh"))?;
            if nh <= 0 || nkv <= 0 || dh <= 0 || nh % nkv != 0 || !(dh as u64).is_power_of_two() {
                return Err(Error::asm("HIP QWEN_ATTN_KV: bad nh/nkv/dh"));
            }
            let qsh = c.s(q)?.shape.clone();
            let ksh = c.s(kn)?.shape.clone();
            let vsh = c.s(vn)?.shape.clone();
            let kcsh = c.s(kc)?.shape.clone();
            let vcsh = c.s(vc)?.shape.clone();
            let lsh = c.s(lenp)?.shape.clone();
            if qsh.len() != 2
                || qsh[0] != Some(1)
                || qsh[1] != Some((nh * dh) as usize)
                || ksh.len() != 2
                || ksh[0] != Some(1)
                || ksh[1] != Some((nkv * dh) as usize)
                || vsh != ksh
                || kcsh.len() != 2
                || kcsh[1] != Some((nkv * dh) as usize)
                || vcsh != kcsh
                || lsh != vec![Some(1)]
            {
                return Err(Error::asm("HIP QWEN_ATTN_KV: shape mismatch"));
            }
            let tmax = kcsh[0]
                .ok_or_else(|| Error::unimplemented("HIP QWEN_ATTN_KV: dynamic TMAX"))?
                as i64;
            if tmax <= 0 {
                return Err(Error::asm("HIP QWEN_ATTN_KV: empty cache"));
            }
            let kv_half = c.half.contains(kc);
            if kv_half && !c.half.contains(vc) {
                return Err(Error::asm("HIP QWEN_ATTN_KV: KC/VC dtype mismatch"));
            }
            if dh == 128 {
                let kname = if kv_half {
                    "k_qwen_attn_kv_gqa_h"
                } else {
                    "k_qwen_attn_kv_gqa"
                };
                return Ok(launch_s(
                    kname,
                    &nkv.to_string(),
                    "256",
                    "0",
                    &format!(
                        "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                        q, kn, vn, kc, vc, lenp, o, nh, nkv, dh, tmax
                    ),
                ));
            }
            if kv_half {
                return Err(Error::unimplemented(
                    "HIP QWEN_ATTN_KV: f16 cache needs dh == 128",
                ));
            }
            let shmem = format!("({tmax}*sizeof(float))");
            Ok(launch_s(
                "k_qwen_attn_kv",
                &nh.to_string(),
                "32",
                &shmem,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                    q, kn, vn, kc, vc, lenp, o, nh, nkv, dh, tmax
                ),
            ))
        }
        "QWEN_ATTN" => {
            let mask = if a(3) == "0" {
                "((const float *)0)"
            } else {
                a(3)
            };
            let (q, k, v) = (a(0), a(1), a(2));
            let nh = a(4)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN nh"))?;
            let nkv = a(5)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN nkv"))?;
            let dh = a(6)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN dh"))?;
            let sv = a(7)
                .parse::<i64>()
                .map_err(|_| Error::asm("HIP QWEN_ATTN S"))?;
            if nh <= 0 || nkv <= 0 || dh <= 0 || sv <= 0 || nh % nkv != 0 {
                return Err(Error::asm("HIP QWEN_ATTN: bad nh/nkv/dh/S"));
            }
            let masked = a(3) != "0";
            let qsh = c.s(q)?.shape.clone();
            let ksh = c.s(k)?.shape.clone();
            let vsh = c.s(v)?.shape.clone();
            let msh = if masked { Some(c.s(mask)?.shape.clone()) } else { None };
            let (Some(rows), Some(qw)) = (
                qsh.first().copied().flatten(),
                qsh.get(1).copied().flatten(),
            ) else {
                return Err(Error::unimplemented("HIP QWEN_ATTN: dynamic Q shape"));
            };
            if qsh.len() != 2 || ksh.len() != 2 || vsh.len() != 2 {
                return Err(Error::unimplemented("HIP QWEN_ATTN needs 2D Q/K/V"));
            }
            if rows != sv as usize
                || qw != (nh * dh) as usize
                || ksh[0] != Some(sv as usize)
                || ksh[1] != Some((nkv * dh) as usize)
                || vsh != ksh
            {
                return Err(Error::asm("HIP QWEN_ATTN: shape mismatch"));
            }
            if let Some(m) = &msh {
                if m.len() != 2 || m[0] != Some(sv as usize) || m[1] != Some(sv as usize) {
                    return Err(Error::asm("HIP QWEN_ATTN: mask shape mismatch"));
                }
            } else if dh != 128 {
                return Err(Error::unimplemented(
                    "HIP QWEN_ATTN: null mask needs the dh=128 flash kernel",
                ));
            }
            if dh == 128 {
                let grid = format!("(({} + 7) / 8) * {}", rows, nh);
                return Ok(launch_s(
                    "k_qwen_attn_flash",
                    &grid,
                    "256",
                    "0",
                    &format!(
                        "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                        q, k, v, mask, o, rows, nh, nkv, dh, sv
                    ),
                ));
            }
            let grid = (rows as i64) * nh;
            let shmem = format!("((3*{dh}+{sv})*sizeof(float))");
            Ok(launch_s(
                "k_qwen_attn",
                &grid.to_string(),
                &dh.to_string(),
                &shmem,
                &format!(
                    "{}, {}, {}, {}, {}, {}, {}, {}, {}, {}",
                    q, k, v, mask, o, rows, nh, nkv, dh, sv
                ),
            ))
        }
        "QWEN_LAYER" => {
            let mut p = String::new();
            for i in 0..12 {
                p.push_str(&format!("&{}, ", a(i)));
            }
            p.push_str(&format!("&{}, &g_layer_ws", o));
            let kname = if c.half.contains(a(8)) {
                "k_qwen_layer_f16"
            } else {
                "k_qwen_layer_f32"
            };
            Ok(format!(
                "  {{ void *__la[] = {{{p}}};\n  CK(hipLaunchCooperativeKernel((void*){kname}, dim3(g_layer_grid), dim3(256), __la, 16384, 0));\n  CK(hipDeviceSynchronize()); }}"
            ))
        }
        other => Err(Error::unimplemented(format!("hip: no pattern for {other}"))),
    }
}

fn input_decl(name: &str, s: &StreamInfo, half: bool) -> String {
    match s.kind {
        CKind::F if half => format!("  __half *{name} = 0;"),
        CKind::F => format!("  float *h_{name} = 0, *{name} = 0;"),
        CKind::I => format!("  int64_t *h_{name} = 0, *{name} = 0;"),
        CKind::T => String::new(),
    }
}

fn elem_size(k: CKind, f16: bool) -> usize {
    match k {
        CKind::F => {
            if f16 {
                2
            } else {
                4
            }
        }
        _ => 8,
    }
}

pub fn compile_hip(text: &str, opts: &CompileOptions, sample: Feeds) -> Result<Artifact> {
    if opts.outputs.is_empty() {
        return Err(Error::asm(
            "compile_program needs outputs=[...] (OUT streams)",
        ));
    }
    let mut bound = crate::asm::assemble(text, &opts.asm)?;
    let mut sample = sample;
    let mut outputs = opts.outputs.clone();
    sanitize_cnames(&mut bound, &mut outputs, &mut sample)?;
    let streams = infer_shapes(&bound, &sample)?;
    for s in streams.values() {
        if s.kind == CKind::T {
            return Err(Error::unimplemented(
                "HIP: T streams are not supported (decode/quantize first)",
            ));
        }
    }
    for o in &outputs {
        if !streams.contains_key(o) {
            return Err(Error::asm(format!("HIP: output '{o}' is not a stream")));
        }
    }
    let source_inputs: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let source_outputs = opts.outputs.clone();
    let in_names: Vec<String> = bound.inputs.iter().map(|d| d.name.clone()).collect();
    let has_layer = bound.instrs.iter().any(|i| i.mn == "QWEN_LAYER");
    let f16 = opts.use_fp16;
    let gemv_enabled = bound
        .config
        .get("gemv")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let graph_enabled = bound
        .config
        .get("graph")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if graph_enabled && !gemv_enabled {
        return Err(Error::unimplemented(
            "HIP graph mode currently needs CONFIG gemv 1",
        ));
    }
    let mut gemv_part_n = 0usize;
    if gemv_enabled {
        for ins in &bound.instrs {
            if ins.mn != "MATMUL_F16" {
                continue;
            }
            let (Some(a0), Some(a1)) = (ins.args.first(), ins.args.get(1)) else {
                continue;
            };
            let (Some(ash), Some(bsh)) = (streams.get(a0), streams.get(a1)) else {
                continue;
            };
            if ash.shape.len() != 2 || bsh.shape.len() != 2 || ash.shape[0] != Some(1) {
                continue;
            }
            let n = bsh.shape[1].unwrap_or(0);
            let split = if n >= 65536 {
                2
            } else if n >= 16384 {
                4
            } else {
                32
            };
            gemv_part_n = gemv_part_n.max(split * n);
        }
    }
    let warm_frame = bound
        .config
        .get("warm_frame")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if warm_frame {
        if f16 {
            return Err(Error::unimplemented(
                "HIP warm_frame does not support --fp16 yet",
            ));
        }
        for (name, s) in &streams {
            if s.kind == CKind::T {
                return Err(Error::unimplemented(format!(
                    "HIP warm_frame does not support T stream {name:?}"
                )));
            }
            if s.shape.iter().any(|d| d.is_none()) {
                return Err(Error::unimplemented(format!(
                    "HIP warm_frame needs static shapes: {name:?}"
                )));
            }
        }
    }
    let mut half_streams: HashSet<String> = bound
        .config
        .get("half_inputs")
        .map(|v| {
            v.split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    // KV_STORE / KV_APPEND return the cache they write, so an aliased output
    // inherits the cache dtype.
    for ins in &bound.instrs {
        if ins.mn != "KV_STORE" && ins.mn != "KV_APPEND" {
            continue;
        }
        let (Some(o), Some(cache)) = (ins.outs.first(), ins.args.first()) else {
            continue;
        };
        if half_streams.contains(cache) {
            half_streams.insert(o.clone());
        }
    }
    let gemm_f16_out = bound
        .config
        .get("gemm_f16_out")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut gemm_half_n = 0usize;
    if gemm_f16_out {
        for ins in &bound.instrs {
            if ins.mn != "MATMUL_F16" {
                continue;
            }
            let (Some(a0), Some(a1)) = (ins.args.first(), ins.args.get(1)) else {
                continue;
            };
            let (Some(ash), Some(bsh)) = (streams.get(a0), streams.get(a1)) else {
                continue;
            };
            if ash.shape.len() != 2 || bsh.shape.len() != 2 || ash.shape[0] == Some(1) {
                continue;
            }
            let m = ash.shape[0].unwrap_or(0);
            let n = bsh.shape[1].unwrap_or(0);
            gemm_half_n = gemm_half_n.max(m * n);
        }
    }
    let layer_kernel = bound
        .instrs
        .iter()
        .find(|i| i.mn == "QWEN_LAYER")
        .and_then(|i| i.args.get(8))
        .map(|a| {
            if half_streams.contains(a) {
                "k_qwen_layer_f16"
            } else {
                "k_qwen_layer_f32"
            }
        })
        .unwrap_or("k_qwen_layer_f32");
    let mut c = C {
        streams: streams.clone(),
        config: bound.config.clone(),
        half: half_streams.clone(),
        gemm_f16_out,
    };

    let serve_inputs_cfg = bound.config.get("serve_inputs").map(str::to_string);
    let serve_input_cfg = bound.config.get("serve_input").map(str::to_string);
    let serve_outputs_cfg = bound.config.get("serve_outputs").map(str::to_string);
    let serve_output_cfg = bound.config.get("serve_output").map(str::to_string);
    if serve_inputs_cfg.is_some() && serve_input_cfg.is_some() {
        return Err(Error::asm("HIP use serve_input or serve_inputs, not both"));
    }
    let split_list = |s: &str| -> Vec<String> {
        s.split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(str::to_string)
            .collect()
    };
    let serve_in_list = serve_inputs_cfg
        .or(serve_input_cfg)
        .as_deref()
        .map(split_list)
        .unwrap_or_default();
    let serve_out_list = serve_outputs_cfg
        .or(serve_output_cfg)
        .as_deref()
        .map(split_list)
        .unwrap_or_default();
    let serve = !serve_in_list.is_empty();
    for n in serve_in_list.iter().chain(serve_out_list.iter()) {
        if !streams.contains_key(n) {
            return Err(Error::asm(format!(
                "HIP serve stream '{n}' is not a stream"
            )));
        }
    }
    let ipc_share_vec: Vec<String> = bound
        .config
        .get("ipc_share")
        .map(split_list)
        .unwrap_or_default();
    for n in &ipc_share_vec {
        if !in_names.contains(n) {
            return Err(Error::asm(format!(
                "HIP ipc_share '{n}' must be an IN stream"
            )));
        }
    }
    let ipc_share: HashSet<String> = ipc_share_vec.iter().cloned().collect();
    let ipc_export = bound.config.get("ipc_export").map(str::to_string);
    let ipc_import = bound.config.get("ipc_import").map(str::to_string);
    let nosync = bound
        .config
        .get("nosync")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if graph_enabled && !nosync {
        return Err(Error::unimplemented(
            "HIP graph mode currently needs CONFIG nosync 1",
        ));
    }
    let arena_enabled = bound
        .config
        .get("cuda_arena")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
        || std::env::var("JOTNAR_ARENA").ok().as_deref() == Some("1");
    if warm_frame && arena_enabled {
        return Err(Error::unimplemented(
            "HIP warm_frame does not support cuda_arena yet",
        ));
    }
    if warm_frame && serve {
        return Err(Error::unimplemented(
            "HIP warm_frame does not support serve yet",
        ));
    }
    let arena = if arena_enabled {
        plan_cuda_arena(&bound, &streams, &in_names, &outputs, f16)
    } else {
        None
    };
    let alias_outs: HashSet<String> = bound
        .instrs
        .iter()
        .filter(|i| i.mn == "KV_APPEND" || i.mn == "KV_STORE")
        .flat_map(|i| i.outs.iter().cloned())
        .collect();

    let mut src = String::new();
    src.push_str(HIP_RUNTIME);
    if has_layer {
        src.push_str(LAYER_RUNTIME);
    }
    src.push('\n');
    for n in &in_names {
        src.push_str(&input_decl(
            n,
            streams.get(n).unwrap(),
            half_streams.contains(n),
        ));
        src.push('\n');
    }
    for o in &outputs {
        if in_names.contains(o) {
            continue;
        }
        let s = streams.get(o).unwrap();
        match s.kind {
            CKind::F if half_streams.contains(o) => src.push_str(&format!("__half *{o} = 0;\n")),
            CKind::F => src.push_str(&format!("float *{o} = 0;\n")),
            CKind::I => src.push_str(&format!("int64_t *{o} = 0; int64_t *h_{o} = 0;\n")),
            CKind::T => {}
        }
    }
    let mut inter: Vec<String> = Vec::new();
    for ins in &bound.instrs {
        for x in &ins.outs {
            if !in_names.contains(x) && !outputs.contains(x) && !inter.contains(x) {
                inter.push(x.clone());
            }
        }
    }
    for x in &inter {
        let s = streams.get(x).unwrap();
        match s.kind {
            CKind::F if half_streams.contains(x) => {
                src.push_str(&format!("__half *{x} = 0;\n"))
            }
            CKind::F => src.push_str(&format!("float *{x} = 0;\n")),
            CKind::I => src.push_str(&format!("int64_t *{x} = 0;\n")),
            CKind::T => {}
        }
    }

    let n_argv = in_names.len() + outputs.len();
    let serve_argc = 2 + in_names.len();
    let normal_argc = n_argv + 1;
    if warm_frame {
        src.push_str("int warm_main(int argc, char **argv);\n");
    }
    src.push_str("\nint main(int argc, char **argv) {\n");
    if warm_frame {
        src.push_str(
            "  if (argc >= 2 && strcmp(argv[1], \"--warm-frame\") == 0) return warm_main(argc, argv);\n",
        );
    }
    src.push_str("  bool __serve = argc >= 2 && strcmp(argv[1], \"--serve\") == 0;\n");
    src.push_str("  int argi = __serve ? 2 : 1;\n");
    if arena.is_some() {
        src.push_str("  char *g_hip_arena = NULL;\n");
    }
    src.push_str(&format!(
        "  if ((__serve && argc != {serve_argc}) || (!__serve && argc != {normal_argc})) return 9;\n"
    ));

    if let Some(path) = &ipc_import {
        src.push_str(&format!(
            "  {{ FILE *__ipc = fopen(\"{}\", \"r\"); if (!__ipc) return 11;\n",
            path
        ));
        for n in &ipc_share_vec {
            let s = streams.get(n).unwrap();
            let ty = if half_streams.contains(n) {
                "__half*"
            } else if s.kind == CKind::I {
                "int64_t*"
            } else {
                "float*"
            };
            src.push_str(&format!(
                "    {{ char __nm[256]; unsigned long long __bytes; char __hex[512]; if (fscanf(__ipc, \"%255s %llu %511s\", __nm, &__bytes, __hex) != 3) return 11; hipIpcMemHandle_t __h; for (int __i=0;__i<(int)sizeof(__h);++__i) {{ unsigned int __b=0; if (sscanf(__hex+2*__i, \"%2x\", &__b)!=1) return 11; ((unsigned char*)&__h)[__i]=(unsigned char)__b; }} void *__p=0; CK(hipIpcOpenMemHandle(&__p, __h, hipIpcMemLazyEnablePeerAccess)); {n} = ({ty})__p; }}\n"
            ));
        }
        src.push_str("    fclose(__ipc); }\n");
    }

    for n in &in_names {
        if ipc_import.is_some() && ipc_share.contains(n) {
            src.push_str("  argi++;\n");
            continue;
        }
        let s = streams.get(n).unwrap();
        match s.kind {
            CKind::F if half_streams.contains(n) => {
                src.push_str(&format!(
                    "  {{ FILE *f = fopen(argv[argi++], \"rb\"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    __half *hb = (__half*)malloc(_fb); if (fread(hb,1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    CK(hipMalloc(&{n}, _fb)); CK(hipMemcpy({n}, hb, _fb, hipMemcpyHostToDevice)); free(hb); }}\n"
                ));
            }
            CKind::F if f16 => {
                src.push_str(&format!(
                    "  {{ FILE *f = fopen(argv[argi++], \"rb\"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    __half *hb = (__half*)malloc(_fb); if (fread(hb,1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    long N = _fb / sizeof(__half); float *hf = (float*)malloc(N*4);
    for (long i=0;i<N;i++) hf[i] = __half2float(hb[i]);
    free(hb); CK(hipMalloc(&{n}, N*4)); CK(hipMemcpy({n}, hf, N*4, hipMemcpyHostToDevice)); free(hf); }}\n"
                ));
            }
            CKind::F => {
                src.push_str(&format!(
                    "  {{ FILE *f = fopen(argv[argi++], \"rb\"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    h_{n} = (float*)malloc(_fb); if (fread(h_{n},1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    CK(hipMalloc(&{n}, _fb)); CK(hipMemcpy({n}, h_{n}, _fb, hipMemcpyHostToDevice)); }}\n"
                ));
            }
            CKind::I => {
                src.push_str(&format!(
                    "  {{ FILE *f = fopen(argv[argi++], \"rb\"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    h_{n} = (int64_t*)malloc(_fb); if (fread(h_{n},1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    CK(hipMalloc(&{n}, _fb)); CK(hipMemcpy({n}, h_{n}, _fb, hipMemcpyHostToDevice)); }}\n"
                ));
            }
            CKind::T => {}
        }
    }

    if let Some(path) = &ipc_export {
        src.push_str(&format!(
            "  {{ FILE *__ipc = fopen(\"{}\", \"w\"); if (!__ipc) return 10;\n",
            path
        ));
        for n in &ipc_share_vec {
            let s = streams.get(n).unwrap();
            let bytes = if half_streams.contains(n) {
                s.elems().unwrap() * 2
            } else {
                s.elems().unwrap() * elem_size(s.kind, f16)
            };
            src.push_str(&format!(
                "    {{ hipIpcMemHandle_t __h; CK(hipIpcGetMemHandle(&__h, (void*){n})); fprintf(__ipc, \"{n} {bytes} \"); for (size_t __i=0;__i<sizeof(__h);++__i) fprintf(__ipc, \"%02x\", ((unsigned char*)&__h)[__i]); fprintf(__ipc, \"\\n\"); }}\n"
            ));
        }
        src.push_str("    fclose(__ipc); }\n");
    }

    if gemv_part_n > 0 {
        src.push_str(&format!(
            "  CK(hipMalloc(&g_gemv_part, {} * sizeof(float)));\n",
            gemv_part_n
        ));
    }
    if gemm_half_n > 0 {
        src.push_str(&format!(
            "  CK(hipMalloc((void **)&g_gemm_half, {} * sizeof(__half)));\n",
            gemm_half_n
        ));
    }
    if has_layer {
        src.push_str("  CK(hipMalloc(&g_layer_ws, 390656 * sizeof(float)));\n");
        src.push_str(&format!("  {{ int __mb=0; hipOccupancyMaxActiveBlocksPerMultiprocessor(&__mb, {layer_kernel}, 256, 16384); int __dev; hipGetDevice(&__dev); hipDeviceProp_t __p; hipGetDeviceProperties(&__p, __dev); g_layer_grid = __mb * __p.multiProcessorCount; if (g_layer_grid > 384) g_layer_grid = 384; if (g_layer_grid < 32) g_layer_grid = 32; }}\n"));
    }
    if let Some(plan) = &arena {
        src.push_str(&format!(
            "  CK(hipMalloc((void **)&g_hip_arena, {}));\n",
            plan.pool_bytes
        ));
    }
    for x in &inter {
        if alias_outs.contains(x) {
            continue;
        }
        let s = streams.get(x).unwrap();
        let n = s.elems().unwrap();
        if let Some(plan) = &arena {
            if let Some(slot) = plan.slots.get(x) {
                match slot.kind {
                    CKind::F if half_streams.contains(x) => src.push_str(&format!(
                        "  {x} = (__half *)(g_hip_arena + {});\n",
                        slot.off
                    )),
                    CKind::F => {
                        src.push_str(&format!("  {x} = (float *)(g_hip_arena + {});\n", slot.off))
                    }
                    CKind::I => src.push_str(&format!(
                        "  {x} = (int64_t *)(g_hip_arena + {});\n",
                        slot.off
                    )),
                    CKind::T => {}
                }
                continue;
            }
        }
        match s.kind {
            CKind::F if half_streams.contains(x) => src.push_str(&format!(
                "  CK(hipMalloc((void **)&{x}, {} * sizeof(__half)));\n",
                n
            )),
            CKind::F => src.push_str(&format!("  CK(hipMalloc(&{x}, {} * sizeof(float)));\n", n)),
            CKind::I => src.push_str(&format!(
                "  CK(hipMalloc(&{x}, {} * sizeof(int64_t)));\n",
                n
            )),
            CKind::T => {}
        }
    }
    for o in &outputs {
        if in_names.contains(o) || alias_outs.contains(o) {
            continue;
        }
        let s = streams.get(o).unwrap();
        let n = s.elems().unwrap();
        if let Some(plan) = &arena {
            if let Some(slot) = plan.slots.get(o) {
                match slot.kind {
                    CKind::F => {
                        src.push_str(&format!("  {o} = (float *)(g_hip_arena + {});\n", slot.off))
                    }
                    CKind::I => src.push_str(&format!(
                        "  {o} = (int64_t *)(g_hip_arena + {});\n",
                        slot.off
                    )),
                    CKind::T => {}
                }
                continue;
            }
        }
        match s.kind {
            CKind::F if half_streams.contains(o) => src.push_str(&format!(
                "  CK(hipMalloc((void **)&{o}, {} * sizeof(__half)));\n",
                n
            )),
            CKind::F => src.push_str(&format!("  CK(hipMalloc(&{o}, {} * sizeof(float)));\n", n)),
            CKind::I => src.push_str(&format!(
                "  CK(hipMalloc(&{o}, {} * sizeof(int64_t)));\n",
                n
            )),
            CKind::T => {}
        }
    }

    let mut ops = String::new();
    for ins in &bound.instrs {
        match ins.mn.as_str() {
            "__REPEAT__" => {
                ops.push_str("  for (int64_t _it = 0; _it < 1; ++_it) {\n");
            }
            "__END__" => ops.push_str("  }\n"),
            "__BREAK__" => {}
            _ => {
                let body = pattern(&ins.mn, &ins.outs, &ins.args, &c)?;
                ops.push_str(&format!("  /* L{}: {} */\n{}\n", ins.line, ins.mn, body));
            }
        }
    }
    if nosync {
        ops = ops.replace("CK(hipDeviceSynchronize());", "");
    }

    if serve {
        let mut pipe = String::from("  {\n");
        for (i, n) in serve_in_list.iter().enumerate() {
            let st = streams.get(n).unwrap();
            let bytes = st.elems().unwrap() * elem_size(st.kind, half_streams.contains(n));
            pipe.push_str(&format!(
                "    unsigned char *__in{i} = (unsigned char*)malloc({bytes});\n"
            ));
        }
        for (i, n) in serve_out_list.iter().enumerate() {
            let st = streams.get(n).unwrap();
            let bytes = st.elems().unwrap() * elem_size(st.kind, half_streams.contains(n));
            pipe.push_str(&format!(
                "    unsigned char *__out{i} = (unsigned char*)malloc({bytes});\n"
            ));
        }
        pipe.push_str("    int __ok = 1;\n    while (__ok) {\n");
        for (i, n) in serve_in_list.iter().enumerate() {
            let st = streams.get(n).unwrap();
            let bytes = st.elems().unwrap() * elem_size(st.kind, half_streams.contains(n));
            pipe.push_str(&format!(
                "      if (fread(__in{i}, 1, {bytes}, stdin) != {bytes}) {{ __ok = 0; break; }}\n      CK(hipMemcpy({n}, __in{i}, {bytes}, hipMemcpyHostToDevice));\n"
            ));
        }
        if graph_enabled {
            pipe.push_str("      if (!g_graph_ready) {\n");
            pipe.push_str("        CK(hipStreamBeginCapture(hipStreamPerThread, hipStreamCaptureModeGlobal));\n");
            pipe.push_str(&ops);
            pipe.push_str("        CK(hipStreamEndCapture(hipStreamPerThread, &g_graph));\n");
            pipe.push_str("        CK(hipGraphInstantiate(&g_exec, g_graph, 0, 0, 0));\n");
            pipe.push_str("        g_graph_ready = 1;\n      }\n");
            pipe.push_str("      CK(hipGraphLaunch(g_exec, hipStreamPerThread));\n");
        } else {
            pipe.push_str(&ops);
        }
        pipe.push_str("      CK(hipDeviceSynchronize());\n");
        for (i, n) in serve_out_list.iter().enumerate() {
            let st = streams.get(n).unwrap();
            let bytes = st.elems().unwrap() * elem_size(st.kind, half_streams.contains(n));
            pipe.push_str(&format!(
                "      CK(hipMemcpy(__out{i}, {n}, {bytes}, hipMemcpyDeviceToHost));\n      fwrite(__out{i}, 1, {bytes}, stdout);\n"
            ));
        }
        pipe.push_str("      fflush(stdout);\n    }\n");
        for i in 0..serve_in_list.len() {
            pipe.push_str(&format!("    free(__in{i});\n"));
        }
        for i in 0..serve_out_list.len() {
            pipe.push_str(&format!("    free(__out{i});\n"));
        }
        pipe.push_str("  }\n");
        src.push_str(&pipe);
    } else {
        src.push_str(&ops);
        src.push_str("  CK(hipDeviceSynchronize());\n");
        for o in &outputs {
            let s = streams.get(o).unwrap();
            let n = s.elems().unwrap();
            match s.kind {
                CKind::F if half_streams.contains(o) => {
                    src.push_str(&format!(
                        "  {{ __half *ho = (__half*)malloc({} * sizeof(__half)); CK(hipMemcpy(ho, {o}, {} * sizeof(__half), hipMemcpyDeviceToHost));
    FILE *f = fopen(argv[argi++], \"wb\"); if (!f) return 3; fwrite(ho, sizeof(__half), {n}, f); fclose(f); free(ho); }}\n", n, n
                    ));
                }
                CKind::F => {
                    src.push_str(&format!(
                        "  {{ float *ho = (float*)malloc({} * sizeof(float)); CK(hipMemcpy(ho, {o}, {} * sizeof(float), hipMemcpyDeviceToHost));
    FILE *f = fopen(argv[argi++], \"wb\"); if (!f) return 3; fwrite(ho, sizeof(float), {n}, f); fclose(f); free(ho); }}\n", n, n
                    ));
                }
                CKind::I => {
                    src.push_str(&format!(
                        "  {{ h_{o} = (int64_t*)malloc({} * sizeof(int64_t)); CK(hipMemcpy(h_{o}, {o}, {} * sizeof(int64_t), hipMemcpyDeviceToHost));
    FILE *f = fopen(argv[argi++], \"wb\"); if (!f) return 3; fwrite(h_{o}, sizeof(int64_t), {n}, f); fclose(f); free(h_{o}); }}\n", n, n
                    ));
                }
                CKind::T => {}
            }
        }
    }
    src.push_str("  return 0;\n}\n");

    if warm_frame {
        let inputs: Vec<warm::WarmBuffer> = in_names
            .iter()
            .map(|n| {
                let s = streams.get(n).unwrap();
                warm::WarmBuffer {
                    name: n.clone(),
                    kind: s.kind,
                    elems: s.elems().unwrap(),
                }
            })
            .collect();
        let inters: Vec<warm::WarmBuffer> = inter
            .iter()
            .map(|n| {
                let s = streams.get(n).unwrap();
                warm::WarmBuffer {
                    name: n.clone(),
                    kind: s.kind,
                    elems: s.elems().unwrap(),
                }
            })
            .collect();
        let outs: Vec<warm::WarmBuffer> = outputs
            .iter()
            .map(|n| {
                let s = streams.get(n).unwrap();
                warm::WarmBuffer {
                    name: n.clone(),
                    kind: s.kind,
                    elems: s.elems().unwrap(),
                }
            })
            .collect();
        let api = warm::WarmApi {
            target: "hip",
            malloc: "hipMalloc",
            memcpy: "hipMemcpy",
            host_to_device: "hipMemcpyHostToDevice",
            device_to_host: "hipMemcpyDeviceToHost",
            sync: "hipDeviceSynchronize",
        };
        src.push_str(&warm::emit_main(&api, &inputs, &inters, &outs, &ops));
    }

    Ok(Artifact {
        source: src,
        streams,
        inputs: in_names,
        outputs,
        source_inputs,
        source_outputs,
        config: bound.config.clone(),
        n_argv,
        warm_frame,
    })
}

fn find_hipcc() -> std::path::PathBuf {
    let requested = std::env::var("HIPCC").unwrap_or_else(|_| "hipcc".to_string());
    if std::path::Path::new(&requested).is_absolute() {
        return std::path::PathBuf::from(requested);
    }
    let path = std::env::var("PATH").unwrap_or_default();
    for dir in path.split(':') {
        let p = std::path::Path::new(dir).join(&requested);
        if p.is_file() {
            return p;
        }
    }
    let fallback = std::path::PathBuf::from("/opt/rocm/bin/hipcc");
    if fallback.is_file() {
        return fallback;
    }
    std::path::PathBuf::from(requested)
}

/// Build a .hip source with hipcc.
const HIP_PAGE: &str = r##"
#include <pthread.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#define PG_MAXS 8
#define PG_MAXG 64
#define PG_MAXE 512
typedef struct { void **p; int fd; int64_t bytes; int group; } pg_ent;
static pg_ent pg_tab[PG_MAXE];
static int pg_n = 0;
static int64_t pg_gbytes[PG_MAXG];
static unsigned char *pg_slot[PG_MAXS];
static int pg_slot_group[PG_MAXS];
static int pg_slots = PG_SLOTS_INIT;
static int pg_groups = 0;
static void *pg_pin[2];
static int pg_pin_busy[2];
static int pg_pin_of[PG_MAXG];
static int pg_pin_ready[PG_MAXG];
static int pg_requested[PG_MAXG];
static int pg_err[PG_MAXG];
static hipEvent_t pg_pin_free[2];
static pthread_mutex_t pg_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pg_cv = PTHREAD_COND_INITIALIZER;
static int pg_req[PG_MAXG * 2];
static int pg_req_n = 0;
static int pg_stop = 0;
static pthread_t pg_thread;

static void *pg_worker(void *arg) {
  (void)arg;
  for (;;) {
    int g;
    pthread_mutex_lock(&pg_mu);
    while (pg_req_n == 0 && !pg_stop) pthread_cond_wait(&pg_cv, &pg_mu);
    if (pg_req_n == 0 && pg_stop) { pthread_mutex_unlock(&pg_mu); break; }
    g = pg_req[0];
    for (int i = 1; i < pg_req_n; ++i) pg_req[i - 1] = pg_req[i];
    pg_req_n--;
    while (pg_pin_busy[0] && pg_pin_busy[1]) pthread_cond_wait(&pg_cv, &pg_mu);
    int buf = pg_pin_busy[0] ? 1 : 0;
    pg_pin_busy[buf] = 1;
    pthread_mutex_unlock(&pg_mu);
    hipEventSynchronize(pg_pin_free[buf]);
    int64_t off = 0;
    for (int i = 0; i < pg_n; ++i)
      if (pg_tab[i].group == g) {
        ssize_t got = pread(pg_tab[i].fd, (char *)pg_pin[buf] + off,
                            (size_t)pg_tab[i].bytes, 0);
        if (got != (ssize_t)pg_tab[i].bytes) { off = -1; break; }
        off += pg_tab[i].bytes;
      }
    pthread_mutex_lock(&pg_mu);
    if (off < 0) pg_err[g] = 1;
    pg_pin_of[g] = buf;
    pg_pin_ready[g] = 1;
    pthread_cond_broadcast(&pg_cv);
    pthread_mutex_unlock(&pg_mu);
  }
  return 0;
}

static int pg_add(const char *path, void **p, int group) {
  if (pg_n >= PG_MAXE || group < 0 || group >= PG_MAXG) return -1;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0) { close(fd); return -1; }
  pg_tab[pg_n].p = p; pg_tab[pg_n].fd = fd;
  pg_tab[pg_n].bytes = (int64_t)st.st_size; pg_tab[pg_n].group = group;
  pg_gbytes[group] += (int64_t)st.st_size;
  pg_n++;
  return 0;
}

static int pg_layout(void) {
  int64_t mx = 0;
  for (int g = 0; g < PG_MAXG; ++g)
    if (pg_gbytes[g] > 0) {
      if (g + 1 > pg_groups) pg_groups = g + 1;
      if (pg_gbytes[g] > mx) mx = pg_gbytes[g];
    }
  if (pg_n == 0) return 0;
  for (int s = 0; s < pg_slots; ++s) {
    if (hipMalloc((void **)&pg_slot[s], (size_t)(mx + 4096)) != hipSuccess) return -1;
    pg_slot_group[s] = -1;
  }
  for (int b = 0; b < 2; ++b) {
    if (hipHostMalloc(&pg_pin[b], (size_t)(mx + 4096), hipHostMallocDefault) != hipSuccess) return -1;
    hipEventCreateWithFlags(&pg_pin_free[b], hipEventDisableTiming);
    hipEventRecord(pg_pin_free[b], hipStreamPerThread);
    hipEventSynchronize(pg_pin_free[b]);
    pg_pin_busy[b] = 0;
  }
  int64_t off[PG_MAXG];
  for (int g = 0; g < PG_MAXG; ++g) off[g] = 0;
  for (int i = 0; i < pg_n; ++i) {
    int g = pg_tab[i].group;
    off[g] = (off[g] + 255) & ~((int64_t)255);
    *(pg_tab[i].p) = (void *)(pg_slot[g % pg_slots] + off[g]);
    off[g] += pg_tab[i].bytes;
  }
  pthread_create(&pg_thread, NULL, pg_worker, NULL);
  return 0;
}

static void pg_prefetch(int g) {
  pthread_mutex_lock(&pg_mu);
  if (!pg_requested[g] && !pg_pin_ready[g]) {
    pg_requested[g] = 1;
    pg_req[pg_req_n++] = g;
    pthread_cond_signal(&pg_cv);
  }
  pthread_mutex_unlock(&pg_mu);
}

static int pg_wait(int g) {
  if (pg_n == 0) return 0;
  int slot = g % pg_slots;
  if (pg_slot_group[slot] == g) return 0;
  for (int h = g; h <= g + 1 && h < pg_groups; ++h)
    if (!pg_pin_ready[h]) pg_prefetch(h);
  int buf;
  pthread_mutex_lock(&pg_mu);
  while (!pg_pin_ready[g]) pthread_cond_wait(&pg_cv, &pg_mu);
  pg_pin_ready[g] = 0;
  pg_requested[g] = 0;
  buf = pg_pin_of[g];
  int err = pg_err[g];
  pthread_mutex_unlock(&pg_mu);
  if (err) return -1;
  int64_t off = 0;
  for (int i = 0; i < pg_n; ++i)
    if (pg_tab[i].group == g) {
      hipMemcpyAsync(*(pg_tab[i].p), (char *)pg_pin[buf] + off,
                     (size_t)pg_tab[i].bytes, hipMemcpyHostToDevice,
                     hipStreamPerThread);
      off += pg_tab[i].bytes;
    }
  hipEventRecord(pg_pin_free[buf], hipStreamPerThread);
  pg_slot_group[slot] = g;
  pthread_mutex_lock(&pg_mu);
  pg_pin_busy[buf] = 0;
  pthread_cond_broadcast(&pg_cv);
  pthread_mutex_unlock(&pg_mu);
  return 0;
}
"##;

fn page_group(name: &str, state: &HashSet<String>) -> Option<String> {
    if state.contains(name) {
        return None;
    }
    let us = name.find('_')?;
    let prefix = &name[..us];
    if prefix.is_empty() {
        return None;
    }
    if !prefix.chars().next()?.is_ascii_alphabetic() {
        return None;
    }
    if !prefix.chars().all(|c| c.is_ascii_alphabetic() || c.is_ascii_digit()) {
        return None;
    }
    if !prefix.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(prefix.to_string())
}

fn load_name(line: &str) -> Option<String> {
    let p = line.find("hipMalloc(&")? + "hipMalloc(&".len();
    let name: String = line[p..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

fn groups_in(line: &str, gid: &HashMap<String, usize>) -> Vec<usize> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    for i in 0..bytes.len() {
        if bytes[i] != b'_' {
            continue;
        }
        let mut j = i;
        while j > 0 && (bytes[j - 1].is_ascii_alphanumeric()) {
            j -= 1;
        }
        if j == i {
            continue;
        }
        let tok = &line[j..i];
        if let Some(&g) = gid.get(tok) {
            if !out.contains(&g) {
                out.push(g);
            }
        }
    }
    out
}

fn page_transform(source: &str, slots: usize, resident: usize) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let mut state: HashSet<String> = HashSet::new();
    for l in &lines {
        if let Some(pos) = l.find("k_kv_append") {
            if let Some(p) = l[pos..].find(">>>(") {
                let rest = &l[pos + p + 4..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    state.insert(name);
                }
            }
        }
    }
    let mut gid: HashMap<String, usize> = HashMap::new();
    let mut paged: HashMap<String, usize> = HashMap::new();
    let mut i = 0;
    while i + 2 < lines.len() {
        if lines[i].starts_with("  { FILE *f = fopen(argv[argi++]")
            && lines[i + 2].contains("hipMalloc(&")
        {
            if let Some(name) = load_name(lines[i + 2]) {
                if let Some(g) = page_group(&name, &state) {
                    let next = gid.len();
                    let id = *gid.entry(g).or_insert(next);
                    if id >= resident {
                        paged.insert(name, id);
                    }
                }
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out: Vec<String> = Vec::new();
    let mut last_load: Option<usize> = None;
    i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.starts_with("  { FILE *f = fopen(argv[argi++]")
            && i + 2 < lines.len()
            && lines[i + 2].contains("hipMalloc(&")
        {
            if let Some(name) = load_name(lines[i + 2]) {
                if let Some(&id) = paged.get(&name) {
                    out.push(format!(
                        "  if (pg_add(argv[argi++], (void **)&{}, {}) != 0) return 3;",
                        name, id
                    ));
                    last_load = Some(out.len());
                    i += 3;
                    continue;
                }
            }
        }
        out.push(l.to_string());
        i += 1;
    }
    if let Some(pos) = last_load {
        out.insert(pos, "  if (pg_layout() != 0) return 3;".to_string());
    }
    // Wait before every launch that reads a paged group. pg_wait is cheap when
    // the group already occupies its slot (slot ownership is tracked in the
    // prelude), so a repeat pass over layers costs a compare, not a reload.
    let mut k = 0;
    while k < out.len() {
        if out[k].contains("hipLaunchKernelGGL") {
            let gs = groups_in(&out[k], &gid);
            let inserts: Vec<usize> = gs.into_iter().filter(|g| *g >= resident).collect();
            let n = inserts.len();
            for (idx, g) in inserts.into_iter().enumerate() {
                out.insert(k + idx, format!("  if (pg_wait({}) != 0) return 3;", g));
            }
            k += n;
        }
        k += 1;
    }
    let mut src = out.join("\n");
    src.push('\n');
    if let Some(pos) = src.rfind("int main(") {
        src.insert_str(pos, &HIP_PAGE.replace("PG_SLOTS_INIT", &slots.to_string()));
    }
    src
}

pub fn build_hip(
    source: &str,
    workdir: &std::path::Path,
    name: &str,
    page: Option<(usize, usize)>,
) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(workdir)?;
    let src = workdir.join(format!("{name}.hip"));
    let exe = workdir.join(name);
    let (page_slots, page_resident) = match page {
        Some((s, r)) => (s, r),
        None => (
            std::env::var("JOTNAR_HIP_PAGE_SLOTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
            std::env::var("JOTNAR_HIP_PAGE_RESIDENT")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0),
        ),
    };
    let mut source = source.to_string();
    if page_slots > 0 {
        if source.contains("hipGraphLaunch") {
            return Err(Error::asm(
                "HIP paging requires CONFIG graph 0; the emitted host captures a graph"
                    .to_string(),
            ));
        }
        source = page_transform(&source, page_slots, page_resident);
    }
    std::fs::write(&src, &source)?;
    let hipcc = find_hipcc();
    if !hipcc.is_file() {
        return Err(Error::asm(format!(
            "hipcc not found; set HIPCC or install ROCm (looked for {})",
            hipcc.display()
        )));
    }
    let mut cmd = std::process::Command::new(&hipcc);
    cmd.args(["-O2", "-std=c++14", "-fgpu-default-stream=per-thread"]);
    if page_slots > 0 {
        cmd.arg("-pthread");
    }
    // Auto-detection is the default. Set HIP_ARCH (e.g. gfx1100) to pin the
    // offload target when the machine has more than one visible GPU.
    if let Ok(arch) = std::env::var("HIP_ARCH") {
        if !arch.trim().is_empty() {
            cmd.arg(format!("--offload-arch={}", arch.trim()));
        }
    }
    let out = cmd
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .arg("-lhipblas")
        .output()?;
    if !out.status.success() {
        return Err(Error::asm(format!(
            "HIP build failed ({}):\n{}",
            hipcc.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(exe)
}

#[cfg(test)]
mod page_tests {
    const SRC: &str = r#"int main(int argc, char **argv) {
  bool __serve = argc >= 2 && strcmp(argv[1], "--serve") == 0;
  int argi = __serve ? 2 : 1;
  { FILE *f = fopen(argv[argi++], "rb"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    h_L0_W = (float*)malloc(_fb); if (fread(h_L0_W,1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    CK(hipMalloc(&L0_W, _fb)); CK(hipMemcpy(L0_W, h_L0_W, _fb, hipMemcpyHostToDevice)); }
  { FILE *f = fopen(argv[argi++], "rb"); if (!f) return 1; fseek(f,0,SEEK_END); long _fb=ftell(f); fseek(f,0,SEEK_SET);
    h_L1_W = (float*)malloc(_fb); if (fread(h_L1_W,1,_fb,f)!=(size_t)_fb) return 2; fclose(f);
    CK(hipMalloc(&L1_W, _fb)); CK(hipMemcpy(L1_W, h_L1_W, _fb, hipMemcpyHostToDevice)); }
  hipLaunchKernelGGL(k_matmul, dim3(1), dim3(256), 0, 0, X, L0_W, Y, 1, 8, 8);
  hipLaunchKernelGGL(k_matmul, dim3(1), dim3(256), 0, 0, Y, L1_W, OUT, 1, 8, 8);
  return 0;
}
"#;

    #[test]
    fn inserts_wait_before_paged_launch() {
        let out = super::page_transform(SRC, 2, 1);
        assert!(
            out.contains("if (pg_wait(1) != 0) return 3;"),
            "no wait call inserted:\n{out}"
        );
        assert!(
            out.find("if (pg_wait(1)").unwrap() > out.find("pg_layout()").unwrap(),
            "wait must follow the layout"
        );
        assert_eq!(out.matches("if (pg_wait(").count(), 1);
        assert_eq!(out.matches("pg_add(argv").count(), 1);
    }

    #[test]
    fn resident_groups_are_not_paged() {
        let out = super::page_transform(SRC, 2, 2);
        assert!(!out.contains("pg_add(argv"), "nothing paged at full residency");
        assert!(!out.contains("if (pg_wait("), "no waits at full residency");
    }

}
