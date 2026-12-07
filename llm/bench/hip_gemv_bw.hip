#include <hip/hip_fp16.h>
#include <stdint.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
__global__ void gemv(const float *A, const __half *B, float *C, int64_t k, int64_t n, int64_t split) {
  int64_t slice = blockIdx.y;
  int64_t k0 = slice * (k / split), k1 = (slice == split - 1) ? k : (slice + 1) * (k / split);
  int64_t span = k1 - k0;
  int64_t j0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (j0 >= n) return;
  float acc[8]; for (int q=0;q<8;++q) acc[q]=0.f;
  for (int64_t i = 0; i < span; ++i) {
    float a = A[k0 + i];
    uint4 raw = *(const uint4 *)(B + (k0 + i) * n + j0);
    __half2 b0=*(__half2*)&raw.x,b1=*(__half2*)&raw.y,b2=*(__half2*)&raw.z,b3=*(__half2*)&raw.w;
    float2 f0=__half22float2(b0),f1=__half22float2(b1),f2=__half22float2(b2),f3=__half22float2(b3);
    acc[0]+=a*f0.x;acc[1]+=a*f0.y;acc[2]+=a*f1.x;acc[3]+=a*f1.y;
    acc[4]+=a*f2.x;acc[5]+=a*f2.y;acc[6]+=a*f3.x;acc[7]+=a*f3.y;
  }
  for (int q=0;q<8;++q) C[j0+q]=acc[q];
}
int main(int argc, char **argv) {
  int64_t k = 3584, n = argc > 1 ? atoll(argv[1]) : 37888;
  int64_t split = 8, gx = (n + 2047) / 2048, block = 256;
  __half *B; hipMalloc(&B, k * n * 2); hipMemset(B, 1, k * n * 2);
  float *A, *C; hipMalloc(&A, k * 4); hipMalloc(&C, n * 4);
  dim3 grid(gx, split);
  gemv<<<grid, block>>>(A, B, C, k, n, split); hipDeviceSynchronize();
  struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
  int reps = 20;
  for (int r = 0; r < reps; ++r) gemv<<<grid, block>>>(A, B, C, k, n, split);
  hipDeviceSynchronize(); clock_gettime(CLOCK_MONOTONIC, &t1);
  double s = (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9;
  printf("n=%lld BW %.1f GB/s (%.3f s, %d reps)\n", (long long)n, reps*k*n*2.0/s/1e9, s, reps);
  return 0;
}
