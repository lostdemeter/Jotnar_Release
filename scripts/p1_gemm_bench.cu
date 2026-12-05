// P1 small-M GEMM harness: Qwen2 projection/MLP shapes.
// Compares the current cublasGemmEx path against cublasLt heuristics.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} } while(0)
#define CB(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %s:%d %d\n",__FILE__,__LINE__,(int)s);exit(1);} } while(0)

typedef struct { const char *name; int m,k,n; } Shape;

static float ms_between(cudaEvent_t a, cudaEvent_t b, int iters) {
  float ms=0; CK(cudaEventElapsedTime(&ms,a,b)); return ms/(float)iters;
}

static void fill_half(__half *p, size_t n) {
  for (size_t i=0;i<n;i++) p[i]=__float2half_rn(((float)(rand()%2001)-1000.0f)/10000.0f);
}

static void bench_shape(const Shape *s, cublasHandle_t blas, cublasLtHandle_t lt) {
  int m=s->m,k=s->k,n=s->n;
  __half *A=0,*B=0,*C16=0;
  float *C32=0;
  CK(cudaMalloc(&A,(size_t)m*k*sizeof(__half)));
  CK(cudaMalloc(&B,(size_t)k*n*sizeof(__half)));
  CK(cudaMalloc(&C32,(size_t)m*n*sizeof(float)));
  CK(cudaMalloc(&C16,(size_t)m*n*sizeof(__half)));
  __half *hA=(__half*)malloc((size_t)m*k*sizeof(__half));
  __half *hB=(__half*)malloc((size_t)k*n*sizeof(__half));
  if(!hA||!hB){fprintf(stderr,"host oom\n");exit(1);}
  fill_half(hA,(size_t)m*k); fill_half(hB,(size_t)k*n);
  CK(cudaMemcpy(A,hA,(size_t)m*k*sizeof(__half),cudaMemcpyHostToDevice));
  CK(cudaMemcpy(B,hB,(size_t)k*n*sizeof(__half),cudaMemcpyHostToDevice));

  const float alpha=1.0f, beta=0.0f;
  const __half alpha_h=__float2half(1.0f), beta_h=__float2half(0.0f);
  cudaEvent_t t0,t1; CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));

  // current path: half inputs, f32 accumulate, f32 output
  for(int i=0;i<3;i++)
    CB(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,
       B,CUDA_R_16F,n,A,CUDA_R_16F,k,&beta,C32,CUDA_R_32F,n,
       CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(t0));
  for(int i=0;i<20;i++)
    CB(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,
       B,CUDA_R_16F,n,A,CUDA_R_16F,k,&beta,C32,CUDA_R_32F,n,
       CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
  double gemmex_f32=ms_between(t0,t1,20);

  // half accumulate, half output
  for(int i=0;i<3;i++)
    CB(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha_h,
       B,CUDA_R_16F,n,A,CUDA_R_16F,k,&beta_h,C16,CUDA_R_16F,n,
       CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(t0));
  for(int i=0;i<20;i++)
    CB(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha_h,
       B,CUDA_R_16F,n,A,CUDA_R_16F,k,&beta_h,C16,CUDA_R_16F,n,
       CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
  double gemmex_f16=ms_between(t0,t1,20);

  // cublasLt, f32 output
  cublasLtMatmulDesc_t op=0; cublasLtMatrixLayout_t la=0,lb=0,lc=0;
  cublasLtMatmulPreference_t pref=0; cublasLtMatmulHeuristicResult_t heur;
  CB(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t tn=CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&tn,sizeof(tn)));
  CB(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tn,sizeof(tn)));
  CB(cublasLtMatrixLayoutCreate(&la,CUDA_R_16F,n,k,n));
  CB(cublasLtMatrixLayoutCreate(&lb,CUDA_R_16F,k,m,k));
  CB(cublasLtMatrixLayoutCreate(&lc,CUDA_R_32F,n,m,n));
  CB(cublasLtMatmulPreferenceCreate(&pref));
  size_t maxws=8u<<20; CB(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&maxws,sizeof(maxws)));
  int ret=0; CB(cublasLtMatmulAlgoGetHeuristic(lt,op,la,lb,lc,lc,pref,1,&heur,&ret));
  void *ws=0; if(heur.workspaceSize) CK(cudaMalloc(&ws,heur.workspaceSize));
  for(int i=0;i<3;i++)
    CB(cublasLtMatmul(lt,op,&alpha,B,la,A,lb,&beta,C32,lc,C32,lc,&heur.algo,ws,heur.workspaceSize,0));
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(t0));
  for(int i=0;i<20;i++)
    CB(cublasLtMatmul(lt,op,&alpha,B,la,A,lb,&beta,C32,lc,C32,lc,&heur.algo,ws,heur.workspaceSize,0));
  CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
  double lt_f32=ms_between(t0,t1,20);

  // cublasLt, f16 output
  cublasLtMatmulDesc_t op16=0; cublasLtMatrixLayout_t lc16=0;
  cublasLtMatmulHeuristicResult_t heur16;
  CB(cublasLtMatmulDescCreate(&op16,CUBLAS_COMPUTE_16F,CUDA_R_16F));
  CB(cublasLtMatmulDescSetAttribute(op16,CUBLASLT_MATMUL_DESC_TRANSA,&tn,sizeof(tn)));
  CB(cublasLtMatmulDescSetAttribute(op16,CUBLASLT_MATMUL_DESC_TRANSB,&tn,sizeof(tn)));
  CB(cublasLtMatrixLayoutCreate(&lc16,CUDA_R_16F,n,m,n));
  int ret16=0; CB(cublasLtMatmulAlgoGetHeuristic(lt,op16,la,lb,lc16,lc16,pref,1,&heur16,&ret16));
  void *ws16=0; if(heur16.workspaceSize) CK(cudaMalloc(&ws16,heur16.workspaceSize));
  for(int i=0;i<3;i++)
    CB(cublasLtMatmul(lt,op16,&alpha_h,B,la,A,lb,&beta_h,C16,lc16,C16,lc16,&heur16.algo,ws16,heur16.workspaceSize,0));
  CK(cudaDeviceSynchronize());
  CK(cudaEventRecord(t0));
  for(int i=0;i<20;i++)
    CB(cublasLtMatmul(lt,op16,&alpha_h,B,la,A,lb,&beta_h,C16,lc16,C16,lc16,&heur16.algo,ws16,heur16.workspaceSize,0));
  CK(cudaEventRecord(t1)); CK(cudaEventSynchronize(t1));
  double lt_f16=ms_between(t0,t1,20);

  printf("%-10s m=%d k=%d n=%d  gemmex_f32=%.4f  gemmex_f16=%.4f  lt_f32=%.4f  lt_f16=%.4f ms\n",
         s->name,m,k,n,gemmex_f32,gemmex_f16,lt_f32,lt_f16);
  fflush(stdout);

  if(ws) cudaFree(ws); if(ws16) cudaFree(ws16);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
  cublasLtMatrixLayoutDestroy(lc16);
  cublasLtMatmulDescDestroy(op); cublasLtMatmulDescDestroy(op16);
  cudaFree(A); cudaFree(B); cudaFree(C32); cudaFree(C16); free(hA); free(hB);
  cudaEventDestroy(t0); cudaEventDestroy(t1);
}

int main(void) {
  srand(1);
  cublasHandle_t blas; CB(cublasCreate(&blas));
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  Shape shapes[] = {
    {"QKV-q",5,3584,3584},
    {"QKV-kv",5,3584,512},
    {"O",5,3584,3584},
    {"gate",5,3584,18944},
    {"up",5,3584,18944},
    {"down",5,18944,3584},
    {"head",5,3584,152064},
  };
  for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);i++) bench_shape(&shapes[i],blas,lt);
  cublasDestroy(blas); cublasLtDestroy(lt);
  return 0;
}
