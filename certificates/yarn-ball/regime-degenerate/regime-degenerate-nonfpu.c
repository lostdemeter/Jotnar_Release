#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *RA; static int64_t RA_N;
static int64_t *RB; static int64_t RB_N;
static int64_t *G; static int64_t G_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *EXPECT_D; static int64_t EXPECT_D_N;
static int64_t *EXPECT_SIGN; static int64_t EXPECT_SIGN_N;
static int64_t *EXPECT_REGIME; static int64_t EXPECT_REGIME_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *A; static int64_t A_N;
static int64_t *B; static int64_t B_N;
static int64_t *C; static int64_t C_N;
static int64_t *D; static int64_t D_N;
static int64_t *SIGN; static int64_t SIGN_N;
static int64_t *REGIME; static int64_t REGIME_N;
static int64_t *NULL_LINES; static int64_t NULL_LINES_N;
static int64_t *D_CLAIM; static int64_t D_CLAIM_N;
static int64_t *SIGN_CLAIM; static int64_t SIGN_CLAIM_N;
static int64_t *REGIME_CLAIM; static int64_t REGIME_CLAIM_N;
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
static int64_t *IS_POS; int64_t IS_POS_N;
static int64_t *IS_ZERO; int64_t IS_ZERO_N;
static int64_t *IS_NEG; int64_t IS_NEG_N;
static int64_t *__expr9; int64_t __expr9_N;
int main(int argc, char **argv) {
  if (argc != 20) return 9;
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
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_D = malloc(EXPECT_D_N * sizeof(int64_t)); if (fread(EXPECT_D, 8, EXPECT_D_N, _fp) != (size_t)EXPECT_D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_SIGN_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_SIGN = malloc(EXPECT_SIGN_N * sizeof(int64_t)); if (fread(EXPECT_SIGN, 8, EXPECT_SIGN_N, _fp) != (size_t)EXPECT_SIGN_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_REGIME_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_REGIME = malloc(EXPECT_REGIME_N * sizeof(int64_t)); if (fread(EXPECT_REGIME, 8, EXPECT_REGIME_N, _fp) != (size_t)EXPECT_REGIME_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  IS_POS_N = (1); IS_POS = malloc((1) * sizeof(int64_t));
  IS_ZERO_N = (1); IS_ZERO = malloc((1) * sizeof(int64_t));
  IS_NEG_N = (1); IS_NEG = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  A_N = (1); A = malloc((1) * sizeof(int64_t));
  B_N = (1); B = malloc((1) * sizeof(int64_t));
  C_N = (1); C = malloc((1) * sizeof(int64_t));
  D_N = (1); D = malloc((1) * sizeof(int64_t));
  SIGN_N = (1); SIGN = malloc((1) * sizeof(int64_t));
  REGIME_N = (1); REGIME = malloc((1) * sizeof(int64_t));
  NULL_LINES_N = (1); NULL_LINES = malloc((1) * sizeof(int64_t));
  D_CLAIM_N = (1); D_CLAIM = malloc((1) * sizeof(int64_t));
  SIGN_CLAIM_N = (1); SIGN_CLAIM = malloc((1) * sizeof(int64_t));
  REGIME_CLAIM_N = (1); REGIME_CLAIM = malloc((1) * sizeof(int64_t));
  NULL_CLAIM_N = (1); NULL_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:10: IMUL */
  /* __expr1 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:10: IMUL */
  /* __expr2 = IMUL(__expr1, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:10: IREDUCE_SUM */
  /* A = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:11: IMUL */
  /* __expr3 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:11: IMUL */
  /* __expr4 = IMUL(__expr3, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:11: IREDUCE_SUM */
  /* B = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:12: IMUL */
  /* __expr5 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:12: IMUL */
  /* __expr6 = IMUL(__expr5, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)__expr5[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:12: IREDUCE_SUM */
  /* C = IREDUCE_SUM(__expr6) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr6[e_i]);
    C[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:13: IMUL */
  /* __expr7 = IMUL(A, C) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)A[e_i] * (uint64_t)(C[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:13: IMUL */
  /* __expr8 = IMUL(B, B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)B[e_i] * (uint64_t)(B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:13: ISUB */
  /* D = ISUB(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D[e_i] = (int64_t)((uint64_t)__expr7[e_i] - (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:14: ISUB */
  /* D_CLAIM = ISUB(D, EXPECT_D) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D_CLAIM[e_i] = (int64_t)((uint64_t)D[e_i] - (uint64_t)(EXPECT_D[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:16: ILT */
  /* IS_POS = ILT(ZERO, D) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    IS_POS[e_i] = (int64_t)((ZERO[e_i]) < (D[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:17: IEQ */
  /* IS_ZERO = IEQ(D, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    IS_ZERO[e_i] = (int64_t)((D[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:18: ILT */
  /* IS_NEG = ILT(D, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    IS_NEG[e_i] = (int64_t)((D[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:19: ISUB */
  /* SIGN = ISUB(IS_POS, IS_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIGN[e_i] = (int64_t)((uint64_t)IS_POS[e_i] - (uint64_t)(IS_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:20: IMUL */
  /* __expr9 = IMUL(IS_NEG, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)IS_NEG[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:20: IADD */
  /* REGIME = IADD(IS_ZERO, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    REGIME[e_i] = (int64_t)((uint64_t)IS_ZERO[e_i] + (uint64_t)(__expr9[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:21: ISUB */
  /* NULL_LINES = ISUB(REGIME, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_LINES[e_i] = (int64_t)((uint64_t)REGIME[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:22: ISUB */
  /* SIGN_CLAIM = ISUB(SIGN, EXPECT_SIGN) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIGN_CLAIM[e_i] = (int64_t)((uint64_t)SIGN[e_i] - (uint64_t)(EXPECT_SIGN[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:23: ISUB */
  /* REGIME_CLAIM = ISUB(REGIME, EXPECT_REGIME) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    REGIME_CLAIM[e_i] = (int64_t)((uint64_t)REGIME[e_i] - (uint64_t)(EXPECT_REGIME[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/regime-degenerate:24: ISUB */
  /* NULL_CLAIM = ISUB(NULL_LINES, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULL_LINES[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(C, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(D, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(SIGN, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(REGIME, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(NULL_LINES, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(D_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(SIGN_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(REGIME_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
