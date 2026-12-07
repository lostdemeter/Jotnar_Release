#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *R1; static int64_t R1_N;
static int64_t *R2; static int64_t R2_N;
static int64_t *R3; static int64_t R3_N;
static int64_t *G; static int64_t G_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *THREE; static int64_t THREE_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *G11; static int64_t G11_N;
static int64_t *G12; static int64_t G12_N;
static int64_t *G13; static int64_t G13_N;
static int64_t *G22; static int64_t G22_N;
static int64_t *G23; static int64_t G23_N;
static int64_t *G33; static int64_t G33_N;
static int64_t *D1; static int64_t D1_N;
static int64_t *D2; static int64_t D2_N;
static int64_t *D3; static int64_t D3_N;
static int64_t *N_POS; static int64_t N_POS_N;
static int64_t *N_NEG; static int64_t N_NEG_N;
static int64_t *N_ZERO; static int64_t N_ZERO_N;
static int64_t *RANK; static int64_t RANK_N;
static int64_t *NULLITY; static int64_t NULLITY_N;
static int64_t *POS_CLAIM; static int64_t POS_CLAIM_N;
static int64_t *NEG_CLAIM; static int64_t NEG_CLAIM_N;
static int64_t *ZERO_CLAIM; static int64_t ZERO_CLAIM_N;
static int64_t *RANK_CLAIM; static int64_t RANK_CLAIM_N;
static int64_t *NULL_CLAIM; static int64_t NULL_CLAIM_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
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
static int64_t *T1; int64_t T1_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *T2; int64_t T2_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *T3; int64_t T3_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *PROD2; int64_t PROD2_N;
static int64_t *PROD3; int64_t PROD3_N;
static int64_t *S1P; int64_t S1P_N;
static int64_t *S1N; int64_t S1N_N;
static int64_t *S2P; int64_t S2P_N;
static int64_t *S2N; int64_t S2N_N;
static int64_t *S3P; int64_t S3P_N;
static int64_t *S3N; int64_t S3N_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
int main(int argc, char **argv) {
  if (argc != 31) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); R1_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    R1 = malloc(R1_N * sizeof(int64_t)); if (fread(R1, 8, R1_N, _fp) != (size_t)R1_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); R2_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    R2 = malloc(R2_N * sizeof(int64_t)); if (fread(R2, 8, R2_N, _fp) != (size_t)R2_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); R3_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    R3 = malloc(R3_N * sizeof(int64_t)); if (fread(R3, 8, R3_N, _fp) != (size_t)R3_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  __expr14_N = (1); __expr14 = malloc((1) * sizeof(int64_t));
  __expr15_N = (1); __expr15 = malloc((1) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  T1_N = (1); T1 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  T2_N = (1); T2 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  __expr22_N = (1); __expr22 = malloc((1) * sizeof(int64_t));
  __expr23_N = (1); __expr23 = malloc((1) * sizeof(int64_t));
  T3_N = (1); T3 = malloc((1) * sizeof(int64_t));
  __expr24_N = (1); __expr24 = malloc((1) * sizeof(int64_t));
  PROD2_N = (1); PROD2 = malloc((1) * sizeof(int64_t));
  PROD3_N = (1); PROD3 = malloc((1) * sizeof(int64_t));
  S1P_N = (1); S1P = malloc((1) * sizeof(int64_t));
  S1N_N = (1); S1N = malloc((1) * sizeof(int64_t));
  S2P_N = (1); S2P = malloc((1) * sizeof(int64_t));
  S2N_N = (1); S2N = malloc((1) * sizeof(int64_t));
  S3P_N = (1); S3P = malloc((1) * sizeof(int64_t));
  S3N_N = (1); S3N = malloc((1) * sizeof(int64_t));
  __expr25_N = (1); __expr25 = malloc((1) * sizeof(int64_t));
  __expr26_N = (1); __expr26 = malloc((1) * sizeof(int64_t));
  __expr27_N = (1); __expr27 = malloc((1) * sizeof(int64_t));
  G11_N = (1); G11 = malloc((1) * sizeof(int64_t));
  G12_N = (1); G12 = malloc((1) * sizeof(int64_t));
  G13_N = (1); G13 = malloc((1) * sizeof(int64_t));
  G22_N = (1); G22 = malloc((1) * sizeof(int64_t));
  G23_N = (1); G23 = malloc((1) * sizeof(int64_t));
  G33_N = (1); G33 = malloc((1) * sizeof(int64_t));
  D1_N = (1); D1 = malloc((1) * sizeof(int64_t));
  D2_N = (1); D2 = malloc((1) * sizeof(int64_t));
  D3_N = (1); D3 = malloc((1) * sizeof(int64_t));
  N_POS_N = (1); N_POS = malloc((1) * sizeof(int64_t));
  N_NEG_N = (1); N_NEG = malloc((1) * sizeof(int64_t));
  N_ZERO_N = (1); N_ZERO = malloc((1) * sizeof(int64_t));
  RANK_N = (1); RANK = malloc((1) * sizeof(int64_t));
  NULLITY_N = (1); NULLITY = malloc((1) * sizeof(int64_t));
  POS_CLAIM_N = (1); POS_CLAIM = malloc((1) * sizeof(int64_t));
  NEG_CLAIM_N = (1); NEG_CLAIM = malloc((1) * sizeof(int64_t));
  ZERO_CLAIM_N = (1); ZERO_CLAIM = malloc((1) * sizeof(int64_t));
  RANK_CLAIM_N = (1); RANK_CLAIM = malloc((1) * sizeof(int64_t));
  NULL_CLAIM_N = (1); NULL_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:13: IMUL */
  /* __expr1 = IMUL(R1, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:13: IMUL */
  /* __expr2 = IMUL(__expr1, R1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(R1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:13: IREDUCE_SUM */
  /* G11 = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    G11[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:14: IMUL */
  /* __expr3 = IMUL(R1, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:14: IMUL */
  /* __expr4 = IMUL(__expr3, R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(R2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:14: IREDUCE_SUM */
  /* G12 = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    G12[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:15: IMUL */
  /* __expr5 = IMUL(R1, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:15: IMUL */
  /* __expr6 = IMUL(__expr5, R3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)__expr5[e_i] * (uint64_t)(R3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:15: IREDUCE_SUM */
  /* G13 = IREDUCE_SUM(__expr6) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr6[e_i]);
    G13[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:16: IMUL */
  /* __expr7 = IMUL(R2, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:16: IMUL */
  /* __expr8 = IMUL(__expr7, R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(R2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:16: IREDUCE_SUM */
  /* G22 = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    G22[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:17: IMUL */
  /* __expr9 = IMUL(R2, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:17: IMUL */
  /* __expr10 = IMUL(__expr9, R3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(R3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:17: IREDUCE_SUM */
  /* G23 = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    G23[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:18: IMUL */
  /* __expr11 = IMUL(R3, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:18: IMUL */
  /* __expr12 = IMUL(__expr11, R3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)__expr11[e_i] * (uint64_t)(R3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:18: IREDUCE_SUM */
  /* G33 = IREDUCE_SUM(__expr12) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr12[e_i]);
    G33[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:20: ISUB */
  /* D1 = ISUB(G11, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D1[e_i] = (int64_t)((uint64_t)G11[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:21: IMUL */
  /* __expr13 = IMUL(G11, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:21: IMUL */
  /* __expr14 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:21: ISUB */
  /* D2 = ISUB(__expr13, __expr14) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2[e_i] = (int64_t)((uint64_t)__expr13[e_i] - (uint64_t)(__expr14[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:22: IMUL */
  /* __expr15 = IMUL(G22, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:22: IMUL */
  /* __expr16 = IMUL(G23, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:22: ISUB */
  /* __expr17 = ISUB(__expr15, __expr16) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)__expr15[e_i] - (uint64_t)(__expr16[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:22: IMUL */
  /* T1 = IMUL(G11, __expr17) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T1[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(__expr17[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:23: IMUL */
  /* __expr18 = IMUL(G12, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:23: IMUL */
  /* __expr19 = IMUL(G23, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:23: ISUB */
  /* __expr20 = ISUB(__expr18, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)__expr18[e_i] - (uint64_t)(__expr19[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:23: IMUL */
  /* T2 = IMUL(G12, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T2[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr20[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:24: IMUL */
  /* __expr21 = IMUL(G12, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:24: IMUL */
  /* __expr22 = IMUL(G22, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:24: ISUB */
  /* __expr23 = ISUB(__expr21, __expr22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)__expr21[e_i] - (uint64_t)(__expr22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:24: IMUL */
  /* T3 = IMUL(G13, __expr23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T3[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(__expr23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:25: IADD */
  /* __expr24 = IADD(T1, T3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)T1[e_i] + (uint64_t)(T3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:25: ISUB */
  /* D3 = ISUB(__expr24, T2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D3[e_i] = (int64_t)((uint64_t)__expr24[e_i] - (uint64_t)(T2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:27: IMUL */
  /* PROD2 = IMUL(D2, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    PROD2[e_i] = (int64_t)((uint64_t)D2[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:28: IMUL */
  /* PROD3 = IMUL(D3, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    PROD3[e_i] = (int64_t)((uint64_t)D3[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:29: ILT */
  /* S1P = ILT(ZERO, D1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1P[e_i] = (int64_t)((ZERO[e_i]) < (D1[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:30: ILT */
  /* S1N = ILT(D1, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1N[e_i] = (int64_t)((D1[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:31: ILT */
  /* S2P = ILT(ZERO, PROD2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2P[e_i] = (int64_t)((ZERO[e_i]) < (PROD2[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:32: ILT */
  /* S2N = ILT(PROD2, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2N[e_i] = (int64_t)((PROD2[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:33: ILT */
  /* S3P = ILT(ZERO, PROD3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3P[e_i] = (int64_t)((ZERO[e_i]) < (PROD3[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:34: ILT */
  /* S3N = ILT(PROD3, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3N[e_i] = (int64_t)((PROD3[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:35: IADD */
  /* __expr25 = IADD(S2P, S3P) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)S2P[e_i] + (uint64_t)(S3P[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:35: IADD */
  /* N_POS = IADD(S1P, __expr25) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_POS[e_i] = (int64_t)((uint64_t)S1P[e_i] + (uint64_t)(__expr25[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:36: IADD */
  /* __expr26 = IADD(S2N, S3N) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)S2N[e_i] + (uint64_t)(S3N[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:36: IADD */
  /* N_NEG = IADD(S1N, __expr26) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_NEG[e_i] = (int64_t)((uint64_t)S1N[e_i] + (uint64_t)(__expr26[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:37: IADD */
  /* __expr27 = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:37: ISUB */
  /* N_ZERO = ISUB(THREE, __expr27) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(__expr27[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:38: IADD */
  /* RANK = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:39: ISUB */
  /* NULLITY = ISUB(N_ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:41: ISUB */
  /* POS_CLAIM = ISUB(N_POS, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)N_POS[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:42: ISUB */
  /* NEG_CLAIM = ISUB(N_NEG, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)N_NEG[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:43: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:44: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/inertia3-degenerate:45: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(G11, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(G12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(G13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(G22, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(G23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(G33, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(D1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(D2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(D3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(N_POS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(N_NEG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(POS_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(NEG_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(ZERO_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(RANK_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
