#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *G11; static int64_t G11_N;
static int64_t *G12; static int64_t G12_N;
static int64_t *G13; static int64_t G13_N;
static int64_t *G22; static int64_t G22_N;
static int64_t *G23; static int64_t G23_N;
static int64_t *G33; static int64_t G33_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *ONE; static int64_t ONE_N;
static int64_t *THREE; static int64_t THREE_N;
static int64_t *EXPECT_DET; static int64_t EXPECT_DET_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *GSUM; static int64_t GSUM_N;
static int64_t *CONG_SCORE; static int64_t CONG_SCORE_N;
static int64_t *DET_P; static int64_t DET_P_N;
static int64_t *N_ZERO; static int64_t N_ZERO_N;
static int64_t *RANK; static int64_t RANK_N;
static int64_t *NULLITY; static int64_t NULLITY_N;
static int64_t *ZMAT_CLAIM; static int64_t ZMAT_CLAIM_N;
static int64_t *DET_CLAIM; static int64_t DET_CLAIM_N;
static int64_t *POS_CLAIM; static int64_t POS_CLAIM_N;
static int64_t *NEG_CLAIM; static int64_t NEG_CLAIM_N;
static int64_t *ZERO_CLAIM; static int64_t ZERO_CLAIM_N;
static int64_t *RANK_CLAIM; static int64_t RANK_CLAIM_N;
static int64_t *NULL_CLAIM; static int64_t NULL_CLAIM_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *Z11; int64_t Z11_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *Z12; int64_t Z12_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *Z13; int64_t Z13_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *Z22; int64_t Z22_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *Z23; int64_t Z23_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *Z33; int64_t Z33_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
int main(int argc, char **argv) {
  if (argc != 29) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G11_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G11 = malloc(G11_N * sizeof(int64_t)); if (fread(G11, 8, G11_N, _fp) != (size_t)G11_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G12_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G12 = malloc(G12_N * sizeof(int64_t)); if (fread(G12, 8, G12_N, _fp) != (size_t)G12_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G13_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G13 = malloc(G13_N * sizeof(int64_t)); if (fread(G13, 8, G13_N, _fp) != (size_t)G13_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G22_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G22 = malloc(G22_N * sizeof(int64_t)); if (fread(G22, 8, G22_N, _fp) != (size_t)G22_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G23_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G23 = malloc(G23_N * sizeof(int64_t)); if (fread(G23, 8, G23_N, _fp) != (size_t)G23_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G33_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G33 = malloc(G33_N * sizeof(int64_t)); if (fread(G33, 8, G33_N, _fp) != (size_t)G33_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ONE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ONE = malloc(ONE_N * sizeof(int64_t)); if (fread(ONE, 8, ONE_N, _fp) != (size_t)ONE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_DET_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_DET = malloc(EXPECT_DET_N * sizeof(int64_t)); if (fread(EXPECT_DET, 8, EXPECT_DET_N, _fp) != (size_t)EXPECT_DET_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  __expr1_N = (1); __expr1 = malloc((1) * sizeof(int64_t));
  Z11_N = (1); Z11 = malloc((1) * sizeof(int64_t));
  __expr2_N = (1); __expr2 = malloc((1) * sizeof(int64_t));
  Z12_N = (1); Z12 = malloc((1) * sizeof(int64_t));
  __expr3_N = (1); __expr3 = malloc((1) * sizeof(int64_t));
  Z13_N = (1); Z13 = malloc((1) * sizeof(int64_t));
  __expr4_N = (1); __expr4 = malloc((1) * sizeof(int64_t));
  Z22_N = (1); Z22 = malloc((1) * sizeof(int64_t));
  __expr5_N = (1); __expr5 = malloc((1) * sizeof(int64_t));
  Z23_N = (1); Z23 = malloc((1) * sizeof(int64_t));
  __expr6_N = (1); __expr6 = malloc((1) * sizeof(int64_t));
  Z33_N = (1); Z33 = malloc((1) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  __expr10_N = (1); __expr10 = malloc((1) * sizeof(int64_t));
  GSUM_N = (1); GSUM = malloc((1) * sizeof(int64_t));
  CONG_SCORE_N = (1); CONG_SCORE = malloc((1) * sizeof(int64_t));
  DET_P_N = (1); DET_P = malloc((1) * sizeof(int64_t));
  N_ZERO_N = (1); N_ZERO = malloc((1) * sizeof(int64_t));
  RANK_N = (1); RANK = malloc((1) * sizeof(int64_t));
  NULLITY_N = (1); NULLITY = malloc((1) * sizeof(int64_t));
  ZMAT_CLAIM_N = (1); ZMAT_CLAIM = malloc((1) * sizeof(int64_t));
  DET_CLAIM_N = (1); DET_CLAIM = malloc((1) * sizeof(int64_t));
  POS_CLAIM_N = (1); POS_CLAIM = malloc((1) * sizeof(int64_t));
  NEG_CLAIM_N = (1); NEG_CLAIM = malloc((1) * sizeof(int64_t));
  ZERO_CLAIM_N = (1); ZERO_CLAIM = malloc((1) * sizeof(int64_t));
  RANK_CLAIM_N = (1); RANK_CLAIM = malloc((1) * sizeof(int64_t));
  NULL_CLAIM_N = (1); NULL_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:17: ISUB */
  /* __expr1 = ISUB(ZERO, G11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:17: IMAX */
  /* Z11 = IMAX(G11, __expr1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z11[e_i] = (G11[e_i] > (__expr1[0])) ? (G11[e_i]) : (__expr1[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:18: ISUB */
  /* __expr2 = ISUB(ZERO, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:18: IMAX */
  /* Z12 = IMAX(G12, __expr2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z12[e_i] = (G12[e_i] > (__expr2[0])) ? (G12[e_i]) : (__expr2[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:19: ISUB */
  /* __expr3 = ISUB(ZERO, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:19: IMAX */
  /* Z13 = IMAX(G13, __expr3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z13[e_i] = (G13[e_i] > (__expr3[0])) ? (G13[e_i]) : (__expr3[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:20: ISUB */
  /* __expr4 = ISUB(ZERO, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:20: IMAX */
  /* Z22 = IMAX(G22, __expr4) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z22[e_i] = (G22[e_i] > (__expr4[0])) ? (G22[e_i]) : (__expr4[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:21: ISUB */
  /* __expr5 = ISUB(ZERO, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:21: IMAX */
  /* Z23 = IMAX(G23, __expr5) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z23[e_i] = (G23[e_i] > (__expr5[0])) ? (G23[e_i]) : (__expr5[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:22: ISUB */
  /* __expr6 = ISUB(ZERO, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:22: IMAX */
  /* Z33 = IMAX(G33, __expr6) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    Z33[e_i] = (G33[e_i] > (__expr6[0])) ? (G33[e_i]) : (__expr6[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:23: IADD */
  /* __expr7 = IADD(Z23, Z33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)Z23[e_i] + (uint64_t)(Z33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:23: IADD */
  /* __expr8 = IADD(Z22, __expr7) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)Z22[e_i] + (uint64_t)(__expr7[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:23: IADD */
  /* __expr9 = IADD(Z13, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)Z13[e_i] + (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:23: IADD */
  /* __expr10 = IADD(Z12, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)Z12[e_i] + (uint64_t)(__expr9[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:23: IADD */
  /* GSUM = IADD(Z11, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GSUM[e_i] = (int64_t)((uint64_t)Z11[e_i] + (uint64_t)(__expr10[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:24: ISUB */
  /* ZMAT_CLAIM = ISUB(GSUM, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZMAT_CLAIM[e_i] = (int64_t)((uint64_t)GSUM[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:40: ISUB */
  /* CONG_SCORE = ISUB(GSUM, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CONG_SCORE[e_i] = (int64_t)((uint64_t)GSUM[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:41: ISUB */
  /* DET_P = ISUB(ONE, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_P[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:42: ISUB */
  /* DET_CLAIM = ISUB(DET_P, EXPECT_DET) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_CLAIM[e_i] = (int64_t)((uint64_t)DET_P[e_i] - (uint64_t)(EXPECT_DET[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:46: ISUB */
  /* N_ZERO = ISUB(THREE, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:47: ISUB */
  /* RANK = ISUB(ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:48: ISUB */
  /* NULLITY = ISUB(THREE, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:50: ISUB */
  /* POS_CLAIM = ISUB(ZERO, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:51: ISUB */
  /* NEG_CLAIM = ISUB(ZERO, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:52: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:53: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-zero:54: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(GSUM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(CONG_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(DET_P, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(ZMAT_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(DET_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(POS_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(NEG_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(ZERO_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(RANK_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
