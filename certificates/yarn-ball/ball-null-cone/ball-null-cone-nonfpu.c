#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *RA; static int64_t RA_N;
static int64_t *RB; static int64_t RB_N;
static int64_t *G; static int64_t G_N;
static int64_t *E_PLUS_EXPECT; static int64_t E_PLUS_EXPECT_N;
static int64_t *E_MINUS_EXPECT; static int64_t E_MINUS_EXPECT_N;
static int64_t *EXPECT_DISC; static int64_t EXPECT_DISC_N;
static int64_t *A; static int64_t A_N;
static int64_t *B; static int64_t B_N;
static int64_t *C; static int64_t C_N;
static int64_t *DISC; static int64_t DISC_N;
static int64_t *DISC_CLAIM; static int64_t DISC_CLAIM_N;
static int64_t *E_PLUS; static int64_t E_PLUS_N;
static int64_t *E_MINUS; static int64_t E_MINUS_N;
static int64_t *E_PLUS_CLAIM; static int64_t E_PLUS_CLAIM_N;
static int64_t *E_MINUS_CLAIM; static int64_t E_MINUS_CLAIM_N;
static int64_t *Q_PLUS; static int64_t Q_PLUS_N;
static int64_t *Q_MINUS; static int64_t Q_MINUS_N;
static int64_t *Q_SUM_PLUS; static int64_t Q_SUM_PLUS_N;
static int64_t *Q_SUM_MINUS; static int64_t Q_SUM_MINUS_N;
static int64_t *Q_LAW_PLUS; static int64_t Q_LAW_PLUS_N;
static int64_t *Q_LAW_MINUS; static int64_t Q_LAW_MINUS_N;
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
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *__expr24; int64_t __expr24_N;
int main(int argc, char **argv) {
  if (argc != 22) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); RA_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    RA = malloc(RA_N * sizeof(int64_t)); if (fread(RA, 8, RA_N, _fp) != (size_t)RA_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); RB_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    RB = malloc(RB_N * sizeof(int64_t)); if (fread(RB, 8, RB_N, _fp) != (size_t)RB_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); E_PLUS_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    E_PLUS_EXPECT = malloc(E_PLUS_EXPECT_N * sizeof(int64_t)); if (fread(E_PLUS_EXPECT, 8, E_PLUS_EXPECT_N, _fp) != (size_t)E_PLUS_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); E_MINUS_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    E_MINUS_EXPECT = malloc(E_MINUS_EXPECT_N * sizeof(int64_t)); if (fread(E_MINUS_EXPECT, 8, E_MINUS_EXPECT_N, _fp) != (size_t)E_MINUS_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_DISC_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_DISC = malloc(EXPECT_DISC_N * sizeof(int64_t)); if (fread(EXPECT_DISC, 8, EXPECT_DISC_N, _fp) != (size_t)EXPECT_DISC_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  __expr22_N = (1); __expr22 = malloc((1) * sizeof(int64_t));
  __expr23_N = (1); __expr23 = malloc((1) * sizeof(int64_t));
  __expr24_N = (1); __expr24 = malloc((1) * sizeof(int64_t));
  A_N = (1); A = malloc((1) * sizeof(int64_t));
  B_N = (1); B = malloc((1) * sizeof(int64_t));
  C_N = (1); C = malloc((1) * sizeof(int64_t));
  DISC_N = (1); DISC = malloc((1) * sizeof(int64_t));
  DISC_CLAIM_N = (1); DISC_CLAIM = malloc((1) * sizeof(int64_t));
  E_PLUS_N = (3); E_PLUS = malloc((3) * sizeof(int64_t));
  E_MINUS_N = (3); E_MINUS = malloc((3) * sizeof(int64_t));
  E_PLUS_CLAIM_N = (3); E_PLUS_CLAIM = malloc((3) * sizeof(int64_t));
  E_MINUS_CLAIM_N = (3); E_MINUS_CLAIM = malloc((3) * sizeof(int64_t));
  Q_PLUS_N = (1); Q_PLUS = malloc((1) * sizeof(int64_t));
  Q_MINUS_N = (1); Q_MINUS = malloc((1) * sizeof(int64_t));
  Q_SUM_PLUS_N = (1); Q_SUM_PLUS = malloc((1) * sizeof(int64_t));
  Q_SUM_MINUS_N = (1); Q_SUM_MINUS = malloc((1) * sizeof(int64_t));
  Q_LAW_PLUS_N = (1); Q_LAW_PLUS = malloc((1) * sizeof(int64_t));
  Q_LAW_MINUS_N = (1); Q_LAW_MINUS = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:8: IMUL */
  /* __expr1 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:8: IMUL */
  /* __expr2 = IMUL(__expr1, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:8: IREDUCE_SUM */
  /* A = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:9: IMUL */
  /* __expr3 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:9: IMUL */
  /* __expr4 = IMUL(__expr3, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:9: IREDUCE_SUM */
  /* B = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:10: IMUL */
  /* __expr5 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:10: IMUL */
  /* __expr6 = IMUL(__expr5, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)__expr5[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:10: IREDUCE_SUM */
  /* C = IREDUCE_SUM(__expr6) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr6[e_i]);
    C[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:11: IMUL */
  /* __expr7 = IMUL(A, C) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(C[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:11: IMUL */
  /* __expr8 = IMUL(B, B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:11: ISUB */
  /* DISC = ISUB(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DISC[e_i] = (int64_t)((uint64_t)__expr7[e_i] - (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:12: ISUB */
  /* DISC_CLAIM = ISUB(DISC, EXPECT_DISC) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DISC_CLAIM[e_i] = (int64_t)((uint64_t)DISC[e_i] - (uint64_t)(EXPECT_DISC[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:14: IMUL */
  /* __expr9 = IMUL(RA, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:14: IMUL */
  /* __expr10 = IMUL(RB, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:14: IADD */
  /* E_PLUS = IADD(__expr9, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E_PLUS[e_i] = (int64_t)((uint64_t)__expr9[e_i] + (uint64_t)(__expr10[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:15: IMUL */
  /* __expr11 = IMUL(RA, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:15: IMUL */
  /* __expr12 = IMUL(RB, -1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(-1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:15: IADD */
  /* E_MINUS = IADD(__expr11, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E_MINUS[e_i] = (int64_t)((uint64_t)__expr11[e_i] + (uint64_t)(__expr12[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:16: ISUB */
  /* E_PLUS_CLAIM = ISUB(E_PLUS, E_PLUS_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E_PLUS_CLAIM[e_i] = (int64_t)((uint64_t)E_PLUS[e_i] - (uint64_t)(E_PLUS_EXPECT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:17: ISUB */
  /* E_MINUS_CLAIM = ISUB(E_MINUS, E_MINUS_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E_MINUS_CLAIM[e_i] = (int64_t)((uint64_t)E_MINUS[e_i] - (uint64_t)(E_MINUS_EXPECT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:19: IMUL */
  /* __expr13 = IMUL(E_PLUS, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)E_PLUS[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:19: IMUL */
  /* __expr14 = IMUL(__expr13, E_PLUS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)__expr13[e_i] * (uint64_t)(E_PLUS[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:19: IREDUCE_SUM */
  /* Q_PLUS = IREDUCE_SUM(__expr14) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr14[e_i]);
    Q_PLUS[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:20: IMUL */
  /* __expr15 = IMUL(E_MINUS, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)E_MINUS[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:20: IMUL */
  /* __expr16 = IMUL(__expr15, E_MINUS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)__expr15[e_i] * (uint64_t)(E_MINUS[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:20: IREDUCE_SUM */
  /* Q_MINUS = IREDUCE_SUM(__expr16) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr16[e_i]);
    Q_MINUS[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:21: IMUL */
  /* __expr17 = IMUL(A, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:21: IMUL */
  /* __expr18 = IMUL(B, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:21: IMUL */
  /* __expr19 = IMUL(C, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)C[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:21: IADD */
  /* __expr20 = IADD(__expr18, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)__expr18[e_i] + (uint64_t)(__expr19[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:21: IADD */
  /* Q_SUM_PLUS = IADD(__expr17, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_SUM_PLUS[e_i] = (int64_t)((uint64_t)__expr17[e_i] + (uint64_t)(__expr20[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:22: IMUL */
  /* __expr21 = IMUL(A, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:22: IMUL */
  /* __expr22 = IMUL(B, -2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(-2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:22: IMUL */
  /* __expr23 = IMUL(C, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)C[e_i] * (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:22: IADD */
  /* __expr24 = IADD(__expr22, __expr23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)__expr22[e_i] + (uint64_t)(__expr23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:22: IADD */
  /* Q_SUM_MINUS = IADD(__expr21, __expr24) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_SUM_MINUS[e_i] = (int64_t)((uint64_t)__expr21[e_i] + (uint64_t)(__expr24[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:23: ISUB */
  /* Q_LAW_PLUS = ISUB(Q_PLUS, Q_SUM_PLUS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_LAW_PLUS[e_i] = (int64_t)((uint64_t)Q_PLUS[e_i] - (uint64_t)(Q_SUM_PLUS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-null-cone:24: ISUB */
  /* Q_LAW_MINUS = ISUB(Q_MINUS, Q_SUM_MINUS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_LAW_MINUS[e_i] = (int64_t)((uint64_t)Q_MINUS[e_i] - (uint64_t)(Q_SUM_MINUS[0]));
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(C, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(DISC, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(DISC_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(E_PLUS, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(E_MINUS, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(E_PLUS_CLAIM, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(E_MINUS_CLAIM, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(Q_PLUS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(Q_MINUS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(Q_SUM_PLUS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(Q_SUM_MINUS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(Q_LAW_PLUS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(Q_LAW_MINUS, 8, 1, _fp); fclose(_fp); }
  return 0;
}
