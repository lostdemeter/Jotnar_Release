#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *I0; static int64_t I0_N;
static int64_t *I1; static int64_t I1_N;
static int64_t *I2; static int64_t I2_N;
static int64_t *D; static int64_t D_N;
static int64_t *U; static int64_t U_N;
static int64_t *GTABLE; static int64_t GTABLE_N;
static int64_t *WTABLE; static int64_t WTABLE_N;
static int64_t *S00; static int64_t S00_N;
static int64_t *S01; static int64_t S01_N;
static int64_t *S02; static int64_t S02_N;
static int64_t *S10; static int64_t S10_N;
static int64_t *S11; static int64_t S11_N;
static int64_t *S12; static int64_t S12_N;
static int64_t *S20; static int64_t S20_N;
static int64_t *S21; static int64_t S21_N;
static int64_t *S22; static int64_t S22_N;
static int64_t *D00; static int64_t D00_N;
static int64_t *D01; static int64_t D01_N;
static int64_t *D02; static int64_t D02_N;
static int64_t *D10; static int64_t D10_N;
static int64_t *D11; static int64_t D11_N;
static int64_t *D12; static int64_t D12_N;
static int64_t *D20; static int64_t D20_N;
static int64_t *D21; static int64_t D21_N;
static int64_t *D22; static int64_t D22_N;
/* intermediates */
static int64_t *G0; int64_t G0_N;
static int64_t *G1; int64_t G1_N;
static int64_t *G2; int64_t G2_N;
static int64_t *W0; int64_t W0_N;
static int64_t *W1; int64_t W1_N;
static int64_t *W2; int64_t W2_N;
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DU0; int64_t DU0_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *UU0; int64_t UU0_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *R0; int64_t R0_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *DU1; int64_t DU1_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *UU1; int64_t UU1_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *R1; int64_t R1_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *DU2; int64_t DU2_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *UU2; int64_t UU2_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *R2; int64_t R2_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
int main(int argc, char **argv) {
  if (argc != 26) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); I0_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    I0 = malloc(I0_N * sizeof(int64_t)); if (fread(I0, 8, I0_N, _fp) != (size_t)I0_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); I1_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    I1 = malloc(I1_N * sizeof(int64_t)); if (fread(I1, 8, I1_N, _fp) != (size_t)I1_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); I2_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    I2 = malloc(I2_N * sizeof(int64_t)); if (fread(I2, 8, I2_N, _fp) != (size_t)I2_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D = malloc(D_N * sizeof(int64_t)); if (fread(D, 8, D_N, _fp) != (size_t)D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); GTABLE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    GTABLE = malloc(GTABLE_N * sizeof(int64_t)); if (fread(GTABLE, 8, GTABLE_N, _fp) != (size_t)GTABLE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); WTABLE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    WTABLE = malloc(WTABLE_N * sizeof(int64_t)); if (fread(WTABLE, 8, WTABLE_N, _fp) != (size_t)WTABLE_N) return 2; fclose(_fp); }
  G0_N = (3); G0 = malloc((3) * sizeof(int64_t));
  G1_N = (3); G1 = malloc((3) * sizeof(int64_t));
  G2_N = (3); G2 = malloc((3) * sizeof(int64_t));
  W0_N = (3); W0 = malloc((3) * sizeof(int64_t));
  W1_N = (3); W1 = malloc((3) * sizeof(int64_t));
  W2_N = (3); W2 = malloc((3) * sizeof(int64_t));
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  DU0_N = (1); DU0 = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  UU0_N = (1); UU0 = malloc((1) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  R0_N = (3); R0 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  DU1_N = (1); DU1 = malloc((1) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  UU1_N = (1); UU1 = malloc((1) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  R1_N = (3); R1 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  DU2_N = (1); DU2 = malloc((1) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  UU2_N = (1); UU2 = malloc((1) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  R2_N = (3); R2 = malloc((3) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  __expr20_N = (3); __expr20 = malloc((3) * sizeof(int64_t));
  __expr21_N = (3); __expr21 = malloc((3) * sizeof(int64_t));
  __expr22_N = (3); __expr22 = malloc((3) * sizeof(int64_t));
  __expr23_N = (3); __expr23 = malloc((3) * sizeof(int64_t));
  __expr24_N = (3); __expr24 = malloc((3) * sizeof(int64_t));
  __expr25_N = (3); __expr25 = malloc((3) * sizeof(int64_t));
  __expr26_N = (3); __expr26 = malloc((3) * sizeof(int64_t));
  __expr27_N = (3); __expr27 = malloc((3) * sizeof(int64_t));
  S00_N = (1); S00 = malloc((1) * sizeof(int64_t));
  S01_N = (1); S01 = malloc((1) * sizeof(int64_t));
  S02_N = (1); S02 = malloc((1) * sizeof(int64_t));
  S10_N = (1); S10 = malloc((1) * sizeof(int64_t));
  S11_N = (1); S11 = malloc((1) * sizeof(int64_t));
  S12_N = (1); S12 = malloc((1) * sizeof(int64_t));
  S20_N = (1); S20 = malloc((1) * sizeof(int64_t));
  S21_N = (1); S21 = malloc((1) * sizeof(int64_t));
  S22_N = (1); S22 = malloc((1) * sizeof(int64_t));
  D00_N = (1); D00 = malloc((1) * sizeof(int64_t));
  D01_N = (1); D01 = malloc((1) * sizeof(int64_t));
  D02_N = (1); D02 = malloc((1) * sizeof(int64_t));
  D10_N = (1); D10 = malloc((1) * sizeof(int64_t));
  D11_N = (1); D11 = malloc((1) * sizeof(int64_t));
  D12_N = (1); D12 = malloc((1) * sizeof(int64_t));
  D20_N = (1); D20 = malloc((1) * sizeof(int64_t));
  D21_N = (1); D21 = malloc((1) * sizeof(int64_t));
  D22_N = (1); D22 = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:9: GATHER */
  /* G0 = GATHER(GTABLE, I0) materialized rows */
  for (int64_t g_i = 0; g_i < I0_N; ++g_i)
    memcpy(&G0[g_i * 3], &GTABLE[I0[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:10: GATHER */
  /* G1 = GATHER(GTABLE, I1) materialized rows */
  for (int64_t g_i = 0; g_i < I1_N; ++g_i)
    memcpy(&G1[g_i * 3], &GTABLE[I1[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:11: GATHER */
  /* G2 = GATHER(GTABLE, I2) materialized rows */
  for (int64_t g_i = 0; g_i < I2_N; ++g_i)
    memcpy(&G2[g_i * 3], &GTABLE[I2[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:12: GATHER */
  /* W0 = GATHER(WTABLE, I0) materialized rows */
  for (int64_t g_i = 0; g_i < I0_N; ++g_i)
    memcpy(&W0[g_i * 3], &WTABLE[I0[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:13: GATHER */
  /* W1 = GATHER(WTABLE, I1) materialized rows */
  for (int64_t g_i = 0; g_i < I1_N; ++g_i)
    memcpy(&W1[g_i * 3], &WTABLE[I1[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:14: GATHER */
  /* W2 = GATHER(WTABLE, I2) materialized rows */
  for (int64_t g_i = 0; g_i < I2_N; ++g_i)
    memcpy(&W2[g_i * 3], &WTABLE[I2[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:16: IMUL */
  /* __expr1 = IMUL(D, G0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:16: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:16: IREDUCE_SUM */
  /* DU0 = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:17: IMUL */
  /* __expr3 = IMUL(U, G0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:17: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:17: IREDUCE_SUM */
  /* UU0 = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:18: IMUL */
  /* __expr5 = IMUL(D, UU0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU0[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:18: IMUL */
  /* __expr6 = IMUL(U, DU0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU0[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:18: ISUB */
  /* R0 = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R0[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:19: IMUL */
  /* __expr7 = IMUL(D, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:19: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:19: IREDUCE_SUM */
  /* DU1 = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    DU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:20: IMUL */
  /* __expr9 = IMUL(U, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:20: IMUL */
  /* __expr10 = IMUL(__expr9, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:20: IREDUCE_SUM */
  /* UU1 = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    UU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:21: IMUL */
  /* __expr11 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:21: IMUL */
  /* __expr12 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:21: ISUB */
  /* R1 = ISUB(__expr11, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R1[e_i] = (int64_t)((uint64_t)__expr11[e_i] - (uint64_t)(__expr12[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:22: IMUL */
  /* __expr13 = IMUL(D, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:22: IMUL */
  /* __expr14 = IMUL(__expr13, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)__expr13[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:22: IREDUCE_SUM */
  /* DU2 = IREDUCE_SUM(__expr14) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr14[e_i]);
    DU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:23: IMUL */
  /* __expr15 = IMUL(U, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:23: IMUL */
  /* __expr16 = IMUL(__expr15, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)__expr15[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:23: IREDUCE_SUM */
  /* UU2 = IREDUCE_SUM(__expr16) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr16[e_i]);
    UU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:24: IMUL */
  /* __expr17 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:24: IMUL */
  /* __expr18 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:24: ISUB */
  /* R2 = ISUB(__expr17, __expr18) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R2[e_i] = (int64_t)((uint64_t)__expr17[e_i] - (uint64_t)(__expr18[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:26: IMUL */
  /* __expr19 = IMUL(R0, W0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(W0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:26: IREDUCE_SUM */
  /* S00 = IREDUCE_SUM(__expr19) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr19[e_i]);
    S00[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:27: IMUL */
  /* __expr20 = IMUL(R0, W1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(W1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:27: IREDUCE_SUM */
  /* S01 = IREDUCE_SUM(__expr20) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr20[e_i]);
    S01[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:28: IMUL */
  /* __expr21 = IMUL(R0, W2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(W2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:28: IREDUCE_SUM */
  /* S02 = IREDUCE_SUM(__expr21) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr21[e_i]);
    S02[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:29: IMUL */
  /* __expr22 = IMUL(R1, W0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:29: IREDUCE_SUM */
  /* S10 = IREDUCE_SUM(__expr22) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr22[e_i]);
    S10[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:30: IMUL */
  /* __expr23 = IMUL(R1, W1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:30: IREDUCE_SUM */
  /* S11 = IREDUCE_SUM(__expr23) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr23[e_i]);
    S11[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:31: IMUL */
  /* __expr24 = IMUL(R1, W2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:31: IREDUCE_SUM */
  /* S12 = IREDUCE_SUM(__expr24) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr24[e_i]);
    S12[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:32: IMUL */
  /* __expr25 = IMUL(R2, W0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:32: IREDUCE_SUM */
  /* S20 = IREDUCE_SUM(__expr25) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr25[e_i]);
    S20[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:33: IMUL */
  /* __expr26 = IMUL(R2, W1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:33: IREDUCE_SUM */
  /* S21 = IREDUCE_SUM(__expr26) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr26[e_i]);
    S21[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:34: IMUL */
  /* __expr27 = IMUL(R2, W2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:34: IREDUCE_SUM */
  /* S22 = IREDUCE_SUM(__expr27) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr27[e_i]);
    S22[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:36: ISUB */
  /* D00 = ISUB(S00, 3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D00[e_i] = (int64_t)((uint64_t)S00[e_i] - (uint64_t)(3LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:37: ISUB */
  /* D01 = ISUB(S01, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D01[e_i] = (int64_t)((uint64_t)S01[e_i] - (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:38: ISUB */
  /* D02 = ISUB(S02, -1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D02[e_i] = (int64_t)((uint64_t)S02[e_i] - (uint64_t)(-1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:39: ISUB */
  /* D10 = ISUB(S10, 9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D10[e_i] = (int64_t)((uint64_t)S10[e_i] - (uint64_t)(9LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:40: ISUB */
  /* D11 = ISUB(S11, 4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D11[e_i] = (int64_t)((uint64_t)S11[e_i] - (uint64_t)(4LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:41: ISUB */
  /* D12 = ISUB(S12, -1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D12[e_i] = (int64_t)((uint64_t)S12[e_i] - (uint64_t)(-1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:42: ISUB */
  /* D20 = ISUB(S20, 6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D20[e_i] = (int64_t)((uint64_t)S20[e_i] - (uint64_t)(6LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:43: ISUB */
  /* D21 = ISUB(S21, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D21[e_i] = (int64_t)((uint64_t)S21[e_i] - (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-entries:44: ISUB */
  /* D22 = ISUB(S22, -4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D22[e_i] = (int64_t)((uint64_t)S22[e_i] - (uint64_t)(-4LL));
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(S00, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(S01, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(S02, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(S10, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(S11, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(S12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(S20, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(S21, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(S22, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(D00, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(D01, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(D02, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(D10, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(D11, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(D12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(D20, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(D21, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(D22, 8, 1, _fp); fclose(_fp); }
  return 0;
}
