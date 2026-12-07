#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *RA; static int64_t RA_N;
static int64_t *RB; static int64_t RB_N;
static int64_t *G; static int64_t G_N;
static int64_t *U; static int64_t U_N;
static int64_t *DOSE_A; static int64_t DOSE_A_N;
static int64_t *DOSE_B; static int64_t DOSE_B_N;
static int64_t *EXPECT_DISC; static int64_t EXPECT_DISC_N;
static int64_t *E_EXPECT; static int64_t E_EXPECT_N;
static int64_t *A; static int64_t A_N;
static int64_t *B; static int64_t B_N;
static int64_t *C; static int64_t C_N;
static int64_t *DISC; static int64_t DISC_N;
static int64_t *DISC_CLAIM; static int64_t DISC_CLAIM_N;
static int64_t *E; static int64_t E_N;
static int64_t *E_CLAIM; static int64_t E_CLAIM_N;
static int64_t *Q; static int64_t Q_N;
static int64_t *Q_EXP; static int64_t Q_EXP_N;
static int64_t *Q_LAW; static int64_t Q_LAW_N;
static int64_t *ORTH_A; static int64_t ORTH_A_N;
static int64_t *ORTH_B; static int64_t ORTH_B_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *EA; int64_t EA_N;
static int64_t *EB; int64_t EB_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *DA_SQ; int64_t DA_SQ_N;
static int64_t *DB_SQ; int64_t DB_SQ_N;
static int64_t *DAB; int64_t DAB_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
int main(int argc, char **argv) {
  if (argc != 21) return 9;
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
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE_A_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE_A = malloc(DOSE_A_N * sizeof(int64_t)); if (fread(DOSE_A, 8, DOSE_A_N, _fp) != (size_t)DOSE_A_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE_B_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE_B = malloc(DOSE_B_N * sizeof(int64_t)); if (fread(DOSE_B, 8, DOSE_B_N, _fp) != (size_t)DOSE_B_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_DISC_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_DISC = malloc(EXPECT_DISC_N * sizeof(int64_t)); if (fread(EXPECT_DISC, 8, EXPECT_DISC_N, _fp) != (size_t)EXPECT_DISC_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); E_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    E_EXPECT = malloc(E_EXPECT_N * sizeof(int64_t)); if (fread(E_EXPECT, 8, E_EXPECT_N, _fp) != (size_t)E_EXPECT_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  EA_N = (3); EA = malloc((3) * sizeof(int64_t));
  EB_N = (3); EB = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  DA_SQ_N = (1); DA_SQ = malloc((1) * sizeof(int64_t));
  DB_SQ_N = (1); DB_SQ = malloc((1) * sizeof(int64_t));
  DAB_N = (1); DAB = malloc((1) * sizeof(int64_t));
  __expr11_N = (1); __expr11 = malloc((1) * sizeof(int64_t));
  __expr12_N = (1); __expr12 = malloc((1) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  __expr14_N = (1); __expr14 = malloc((1) * sizeof(int64_t));
  __expr15_N = (1); __expr15 = malloc((1) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  A_N = (1); A = malloc((1) * sizeof(int64_t));
  B_N = (1); B = malloc((1) * sizeof(int64_t));
  C_N = (1); C = malloc((1) * sizeof(int64_t));
  DISC_N = (1); DISC = malloc((1) * sizeof(int64_t));
  DISC_CLAIM_N = (1); DISC_CLAIM = malloc((1) * sizeof(int64_t));
  E_N = (3); E = malloc((3) * sizeof(int64_t));
  E_CLAIM_N = (3); E_CLAIM = malloc((3) * sizeof(int64_t));
  Q_N = (1); Q = malloc((1) * sizeof(int64_t));
  Q_EXP_N = (1); Q_EXP = malloc((1) * sizeof(int64_t));
  Q_LAW_N = (1); Q_LAW = malloc((1) * sizeof(int64_t));
  ORTH_A_N = (1); ORTH_A = malloc((1) * sizeof(int64_t));
  ORTH_B_N = (1); ORTH_B = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:10: IMUL */
  /* __expr1 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:10: IMUL */
  /* __expr2 = IMUL(__expr1, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:10: IREDUCE_SUM */
  /* A = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:11: IMUL */
  /* __expr3 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:11: IMUL */
  /* __expr4 = IMUL(__expr3, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:11: IREDUCE_SUM */
  /* B = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:12: IMUL */
  /* __expr5 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:12: IMUL */
  /* __expr6 = IMUL(__expr5, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)__expr5[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:12: IREDUCE_SUM */
  /* C = IREDUCE_SUM(__expr6) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr6[e_i]);
    C[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:13: IMUL */
  /* __expr7 = IMUL(A, C) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(C[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:13: IMUL */
  /* __expr8 = IMUL(B, B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:13: ISUB */
  /* DISC = ISUB(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DISC[e_i] = (int64_t)((uint64_t)__expr7[e_i] - (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:14: ISUB */
  /* DISC_CLAIM = ISUB(DISC, EXPECT_DISC) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DISC_CLAIM[e_i] = (int64_t)((uint64_t)DISC[e_i] - (uint64_t)(EXPECT_DISC[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:16: IMUL */
  /* EA = IMUL(RA, DOSE_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    EA[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(DOSE_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:17: IMUL */
  /* EB = IMUL(RB, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    EB[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:18: IADD */
  /* E = IADD(EA, EB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E[e_i] = (int64_t)((uint64_t)EA[e_i] + (uint64_t)(EB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:19: ISUB */
  /* E_CLAIM = ISUB(E, E_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E_CLAIM[e_i] = (int64_t)((uint64_t)E[e_i] - (uint64_t)(E_EXPECT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:21: IMUL */
  /* __expr9 = IMUL(E, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)E[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:21: IMUL */
  /* __expr10 = IMUL(__expr9, E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(E[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:21: IREDUCE_SUM */
  /* Q = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    Q[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:22: IMUL */
  /* DA_SQ = IMUL(DOSE_A, DOSE_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DA_SQ[e_i] = (int64_t)((uint64_t)DOSE_A[e_i] * (uint64_t)(DOSE_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:23: IMUL */
  /* DB_SQ = IMUL(DOSE_B, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DB_SQ[e_i] = (int64_t)((uint64_t)DOSE_B[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:24: IMUL */
  /* DAB = IMUL(DOSE_A, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DAB[e_i] = (int64_t)((uint64_t)DOSE_A[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IMUL */
  /* __expr11 = IMUL(A, DA_SQ) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(DA_SQ[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IMUL */
  /* __expr12 = IMUL(DAB, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)DAB[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IMUL */
  /* __expr13 = IMUL(B, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(__expr12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IMUL */
  /* __expr14 = IMUL(C, DB_SQ) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)C[e_i] * (uint64_t)(DB_SQ[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IADD */
  /* __expr15 = IADD(__expr13, __expr14) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)__expr13[e_i] + (uint64_t)(__expr14[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:25: IADD */
  /* Q_EXP = IADD(__expr11, __expr15) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_EXP[e_i] = (int64_t)((uint64_t)__expr11[e_i] + (uint64_t)(__expr15[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:26: ISUB */
  /* Q_LAW = ISUB(Q, Q_EXP) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q_LAW[e_i] = (int64_t)((uint64_t)Q[e_i] - (uint64_t)(Q_EXP[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:28: IMUL */
  /* __expr16 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:28: IMUL */
  /* __expr17 = IMUL(__expr16, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)__expr16[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:28: IREDUCE_SUM */
  /* ORTH_A = IREDUCE_SUM(__expr17) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr17[e_i]);
    ORTH_A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:29: IMUL */
  /* __expr18 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:29: IMUL */
  /* __expr19 = IMUL(__expr18, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)__expr18[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/ball-no-root:29: IREDUCE_SUM */
  /* ORTH_B = IREDUCE_SUM(__expr19) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr19[e_i]);
    ORTH_B[0] = _acc; }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(C, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(DISC, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(DISC_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(E, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(E_CLAIM, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(Q, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(Q_EXP, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(Q_LAW, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(ORTH_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(ORTH_B, 8, 1, _fp); fclose(_fp); }
  return 0;
}
