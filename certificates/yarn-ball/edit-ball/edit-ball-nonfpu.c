#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *D; static int64_t D_N;
static int64_t *U; static int64_t U_N;
static int64_t *G; static int64_t G_N;
static int64_t *W; static int64_t W_N;
static int64_t *DOSE1; static int64_t DOSE1_N;
static int64_t *DOSE2; static int64_t DOSE2_N;
static int64_t *R; static int64_t R_N;
static int64_t *E1; static int64_t E1_N;
static int64_t *E2; static int64_t E2_N;
static int64_t *E12; static int64_t E12_N;
static int64_t *R1; static int64_t R1_N;
static int64_t *R2; static int64_t R2_N;
static int64_t *R12; static int64_t R12_N;
static int64_t *ORTH0; static int64_t ORTH0_N;
static int64_t *ORTH1; static int64_t ORTH1_N;
static int64_t *ORTH2; static int64_t ORTH2_N;
static int64_t *ORTH12; static int64_t ORTH12_N;
static int64_t *SIG0; static int64_t SIG0_N;
static int64_t *SIG1; static int64_t SIG1_N;
static int64_t *SIG2; static int64_t SIG2_N;
static int64_t *SIG12; static int64_t SIG12_N;
static int64_t *EDIT_ADD; static int64_t EDIT_ADD_N;
static int64_t *SIG_ADD; static int64_t SIG_ADD_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DU; int64_t DU_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *UU; int64_t UU_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
int main(int argc, char **argv) {
  if (argc != 24) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D = malloc(D_N * sizeof(int64_t)); if (fread(D, 8, D_N, _fp) != (size_t)D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); W_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    W = malloc(W_N * sizeof(int64_t)); if (fread(W, 8, W_N, _fp) != (size_t)W_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE1_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE1 = malloc(DOSE1_N * sizeof(int64_t)); if (fread(DOSE1, 8, DOSE1_N, _fp) != (size_t)DOSE1_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE2_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE2 = malloc(DOSE2_N * sizeof(int64_t)); if (fread(DOSE2, 8, DOSE2_N, _fp) != (size_t)DOSE2_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  DU_N = (1); DU = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  UU_N = (1); UU = malloc((1) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  R_N = (3); R = malloc((3) * sizeof(int64_t));
  E1_N = (3); E1 = malloc((3) * sizeof(int64_t));
  E2_N = (3); E2 = malloc((3) * sizeof(int64_t));
  E12_N = (3); E12 = malloc((3) * sizeof(int64_t));
  R1_N = (3); R1 = malloc((3) * sizeof(int64_t));
  R2_N = (3); R2 = malloc((3) * sizeof(int64_t));
  R12_N = (3); R12 = malloc((3) * sizeof(int64_t));
  ORTH0_N = (1); ORTH0 = malloc((1) * sizeof(int64_t));
  ORTH1_N = (1); ORTH1 = malloc((1) * sizeof(int64_t));
  ORTH2_N = (1); ORTH2 = malloc((1) * sizeof(int64_t));
  ORTH12_N = (1); ORTH12 = malloc((1) * sizeof(int64_t));
  SIG0_N = (1); SIG0 = malloc((1) * sizeof(int64_t));
  SIG1_N = (1); SIG1 = malloc((1) * sizeof(int64_t));
  SIG2_N = (1); SIG2 = malloc((1) * sizeof(int64_t));
  SIG12_N = (1); SIG12 = malloc((1) * sizeof(int64_t));
  EDIT_ADD_N = (3); EDIT_ADD = malloc((3) * sizeof(int64_t));
  SIG_ADD_N = (1); SIG_ADD = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:8: IMUL */
  /* __expr1 = IMUL(D, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:8: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:8: IREDUCE_SUM */
  /* DU = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:9: IMUL */
  /* __expr3 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:9: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:9: IREDUCE_SUM */
  /* UU = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:10: IMUL */
  /* __expr5 = IMUL(D, UU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:10: IMUL */
  /* __expr6 = IMUL(U, DU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:10: ISUB */
  /* R = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:11: IMUL */
  /* __expr7 = IMUL(R, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:11: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:11: IREDUCE_SUM */
  /* ORTH0 = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    ORTH0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:13: IMUL */
  /* E1 = IMUL(R, DOSE1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E1[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(DOSE1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:14: IMUL */
  /* E2 = IMUL(R, DOSE2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E2[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(DOSE2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:15: IADD */
  /* E12 = IADD(E1, E2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E12[e_i] = (int64_t)((uint64_t)E1[e_i] + (uint64_t)(E2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:16: IADD */
  /* R1 = IADD(R, E1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R1[e_i] = (int64_t)((uint64_t)R[e_i] + (uint64_t)(E1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:17: IADD */
  /* R2 = IADD(R, E2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R2[e_i] = (int64_t)((uint64_t)R[e_i] + (uint64_t)(E2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:18: IADD */
  /* R12 = IADD(R, E12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R12[e_i] = (int64_t)((uint64_t)R[e_i] + (uint64_t)(E12[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:20: IMUL */
  /* __expr9 = IMUL(R1, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:20: IMUL */
  /* __expr10 = IMUL(__expr9, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:20: IREDUCE_SUM */
  /* ORTH1 = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    ORTH1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:21: IMUL */
  /* __expr11 = IMUL(R2, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:21: IMUL */
  /* __expr12 = IMUL(__expr11, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)__expr11[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:21: IREDUCE_SUM */
  /* ORTH2 = IREDUCE_SUM(__expr12) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr12[e_i]);
    ORTH2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:22: IMUL */
  /* __expr13 = IMUL(R12, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)R12[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:22: IMUL */
  /* __expr14 = IMUL(__expr13, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)__expr13[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:22: IREDUCE_SUM */
  /* ORTH12 = IREDUCE_SUM(__expr14) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr14[e_i]);
    ORTH12[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:24: IMUL */
  /* __expr15 = IMUL(R, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:24: IREDUCE_SUM */
  /* SIG0 = IREDUCE_SUM(__expr15) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr15[e_i]);
    SIG0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:25: IMUL */
  /* __expr16 = IMUL(R1, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:25: IREDUCE_SUM */
  /* SIG1 = IREDUCE_SUM(__expr16) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr16[e_i]);
    SIG1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:26: IMUL */
  /* __expr17 = IMUL(R2, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:26: IREDUCE_SUM */
  /* SIG2 = IREDUCE_SUM(__expr17) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr17[e_i]);
    SIG2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:27: IMUL */
  /* __expr18 = IMUL(R12, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)R12[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:27: IREDUCE_SUM */
  /* SIG12 = IREDUCE_SUM(__expr18) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr18[e_i]);
    SIG12[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:29: IADD */
  /* __expr19 = IADD(E1, E2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)E1[e_i] + (uint64_t)(E2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:29: ISUB */
  /* EDIT_ADD = ISUB(E12, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    EDIT_ADD[e_i] = (int64_t)((uint64_t)E12[e_i] - (uint64_t)(__expr19[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:30: IADD */
  /* __expr20 = IADD(SIG1, SIG2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)SIG1[e_i] + (uint64_t)(SIG2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:30: IADD */
  /* __expr21 = IADD(SIG0, SIG12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)SIG0[e_i] + (uint64_t)(SIG12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball:30: ISUB */
  /* SIG_ADD = ISUB(__expr20, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIG_ADD[e_i] = (int64_t)((uint64_t)__expr20[e_i] - (uint64_t)(__expr21[0]));
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(R, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(E1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(E2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(E12, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(R1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(R2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(R12, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(ORTH0, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(ORTH1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(ORTH2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(ORTH12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(SIG0, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(SIG1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(SIG2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(SIG12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(EDIT_ADD, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(SIG_ADD, 8, 1, _fp); fclose(_fp); }
  return 0;
}
