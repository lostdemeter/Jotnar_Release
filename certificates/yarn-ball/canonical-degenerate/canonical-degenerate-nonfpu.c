#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *G; static int64_t G_N;
static int64_t *P; static int64_t P_N;
static int64_t *PT; static int64_t PT_N;
static int64_t *DCANON; static int64_t DCANON_N;
static int64_t *P3; static int64_t P3_N;
static int64_t *KCOL_EXPECT; static int64_t KCOL_EXPECT_N;
static int64_t *P11; static int64_t P11_N;
static int64_t *P12; static int64_t P12_N;
static int64_t *P13; static int64_t P13_N;
static int64_t *P21; static int64_t P21_N;
static int64_t *P22; static int64_t P22_N;
static int64_t *P23; static int64_t P23_N;
static int64_t *P31; static int64_t P31_N;
static int64_t *P32; static int64_t P32_N;
static int64_t *P33; static int64_t P33_N;
static int64_t *D11; static int64_t D11_N;
static int64_t *D22; static int64_t D22_N;
static int64_t *D33; static int64_t D33_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *THREE; static int64_t THREE_N;
static int64_t *DET_EXPECT; static int64_t DET_EXPECT_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *CONG_DIFF; static int64_t CONG_DIFF_N;
static int64_t *KCOL_DIFF; static int64_t KCOL_DIFF_N;
static int64_t *DET_P; static int64_t DET_P_N;
static int64_t *DET_CLAIM; static int64_t DET_CLAIM_N;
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
static int64_t *GP; int64_t GP_N;
static int64_t *CONG; int64_t CONG_N;
static int64_t *KCOL; int64_t KCOL_N;
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *T1; int64_t T1_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *T2; int64_t T2_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *T3; int64_t T3_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *S1P; int64_t S1P_N;
static int64_t *S1N; int64_t S1N_N;
static int64_t *S2P; int64_t S2P_N;
static int64_t *S2N; int64_t S2N_N;
static int64_t *S3P; int64_t S3P_N;
static int64_t *S3N; int64_t S3N_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
int main(int argc, char **argv) {
  if (argc != 41) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P = malloc(P_N * sizeof(int64_t)); if (fread(P, 8, P_N, _fp) != (size_t)P_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); PT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    PT = malloc(PT_N * sizeof(int64_t)); if (fread(PT, 8, PT_N, _fp) != (size_t)PT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DCANON_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DCANON = malloc(DCANON_N * sizeof(int64_t)); if (fread(DCANON, 8, DCANON_N, _fp) != (size_t)DCANON_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P3_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P3 = malloc(P3_N * sizeof(int64_t)); if (fread(P3, 8, P3_N, _fp) != (size_t)P3_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); KCOL_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    KCOL_EXPECT = malloc(KCOL_EXPECT_N * sizeof(int64_t)); if (fread(KCOL_EXPECT, 8, KCOL_EXPECT_N, _fp) != (size_t)KCOL_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P11_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P11 = malloc(P11_N * sizeof(int64_t)); if (fread(P11, 8, P11_N, _fp) != (size_t)P11_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P12_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P12 = malloc(P12_N * sizeof(int64_t)); if (fread(P12, 8, P12_N, _fp) != (size_t)P12_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P13_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P13 = malloc(P13_N * sizeof(int64_t)); if (fread(P13, 8, P13_N, _fp) != (size_t)P13_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P21_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P21 = malloc(P21_N * sizeof(int64_t)); if (fread(P21, 8, P21_N, _fp) != (size_t)P21_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P22_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P22 = malloc(P22_N * sizeof(int64_t)); if (fread(P22, 8, P22_N, _fp) != (size_t)P22_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P23_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P23 = malloc(P23_N * sizeof(int64_t)); if (fread(P23, 8, P23_N, _fp) != (size_t)P23_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P31_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P31 = malloc(P31_N * sizeof(int64_t)); if (fread(P31, 8, P31_N, _fp) != (size_t)P31_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P32_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P32 = malloc(P32_N * sizeof(int64_t)); if (fread(P32, 8, P32_N, _fp) != (size_t)P32_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); P33_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    P33 = malloc(P33_N * sizeof(int64_t)); if (fread(P33, 8, P33_N, _fp) != (size_t)P33_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D11_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D11 = malloc(D11_N * sizeof(int64_t)); if (fread(D11, 8, D11_N, _fp) != (size_t)D11_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D22_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D22 = malloc(D22_N * sizeof(int64_t)); if (fread(D22, 8, D22_N, _fp) != (size_t)D22_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D33_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D33 = malloc(D33_N * sizeof(int64_t)); if (fread(D33, 8, D33_N, _fp) != (size_t)D33_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DET_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DET_EXPECT = malloc(DET_EXPECT_N * sizeof(int64_t)); if (fread(DET_EXPECT, 8, DET_EXPECT_N, _fp) != (size_t)DET_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  GP_N = (9); GP = malloc((9) * sizeof(int64_t));
  CONG_N = (9); CONG = malloc((9) * sizeof(int64_t));
  KCOL_N = (3); KCOL = malloc((3) * sizeof(int64_t));
  __expr1_N = (1); __expr1 = malloc((1) * sizeof(int64_t));
  __expr2_N = (1); __expr2 = malloc((1) * sizeof(int64_t));
  __expr3_N = (1); __expr3 = malloc((1) * sizeof(int64_t));
  T1_N = (1); T1 = malloc((1) * sizeof(int64_t));
  __expr4_N = (1); __expr4 = malloc((1) * sizeof(int64_t));
  __expr5_N = (1); __expr5 = malloc((1) * sizeof(int64_t));
  __expr6_N = (1); __expr6 = malloc((1) * sizeof(int64_t));
  T2_N = (1); T2 = malloc((1) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  T3_N = (1); T3 = malloc((1) * sizeof(int64_t));
  __expr10_N = (1); __expr10 = malloc((1) * sizeof(int64_t));
  S1P_N = (1); S1P = malloc((1) * sizeof(int64_t));
  S1N_N = (1); S1N = malloc((1) * sizeof(int64_t));
  S2P_N = (1); S2P = malloc((1) * sizeof(int64_t));
  S2N_N = (1); S2N = malloc((1) * sizeof(int64_t));
  S3P_N = (1); S3P = malloc((1) * sizeof(int64_t));
  S3N_N = (1); S3N = malloc((1) * sizeof(int64_t));
  __expr11_N = (1); __expr11 = malloc((1) * sizeof(int64_t));
  __expr12_N = (1); __expr12 = malloc((1) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  CONG_DIFF_N = (9); CONG_DIFF = malloc((9) * sizeof(int64_t));
  KCOL_DIFF_N = (3); KCOL_DIFF = malloc((3) * sizeof(int64_t));
  DET_P_N = (1); DET_P = malloc((1) * sizeof(int64_t));
  DET_CLAIM_N = (1); DET_CLAIM = malloc((1) * sizeof(int64_t));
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
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:28: IMATMUL */
  /* GP = IMATMUL(G, P) exact 64-bit wrap, [3x3] * [3x3] */
  for (int64_t i_i = 0; i_i < 3; ++i_i) {
    for (int64_t j_i = 0; j_i < 3; ++j_i) {
      int64_t _acc = 0;
      for (int64_t k_i = 0; k_i < 3; ++k_i)
        _acc = (int64_t)((uint64_t)_acc + (uint64_t)((int64_t)((uint64_t)G[i_i * 3 + k_i] * (uint64_t)P[k_i * 3 + j_i])));
      GP[i_i * 3 + j_i] = _acc;
    }
  }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:29: IMATMUL */
  /* CONG = IMATMUL(PT, GP) exact 64-bit wrap, [3x3] * [3x3] */
  for (int64_t i_i = 0; i_i < 3; ++i_i) {
    for (int64_t j_i = 0; j_i < 3; ++j_i) {
      int64_t _acc = 0;
      for (int64_t k_i = 0; k_i < 3; ++k_i)
        _acc = (int64_t)((uint64_t)_acc + (uint64_t)((int64_t)((uint64_t)PT[i_i * 3 + k_i] * (uint64_t)GP[k_i * 3 + j_i])));
      CONG[i_i * 3 + j_i] = _acc;
    }
  }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:30: ISUB */
  /* CONG_DIFF = ISUB(CONG, DCANON) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 9; ++e_i)
    CONG_DIFF[e_i] = (int64_t)((uint64_t)CONG[e_i] - (uint64_t)(DCANON[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:32: IMATMUL */
  /* KCOL = IMATMUL(G, P3) exact 64-bit wrap, [3x3] * [3x1] */
  for (int64_t i_i = 0; i_i < 3; ++i_i) {
    for (int64_t j_i = 0; j_i < 1; ++j_i) {
      int64_t _acc = 0;
      for (int64_t k_i = 0; k_i < 3; ++k_i)
        _acc = (int64_t)((uint64_t)_acc + (uint64_t)((int64_t)((uint64_t)G[i_i * 3 + k_i] * (uint64_t)P3[k_i * 1 + j_i])));
      KCOL[i_i * 1 + j_i] = _acc;
    }
  }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:33: ISUB */
  /* KCOL_DIFF = ISUB(KCOL, KCOL_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    KCOL_DIFF[e_i] = (int64_t)((uint64_t)KCOL[e_i] - (uint64_t)(KCOL_EXPECT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:35: IMUL */
  /* __expr1 = IMUL(P22, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)P22[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:35: IMUL */
  /* __expr2 = IMUL(P23, P32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)P23[e_i] * (uint64_t)(P32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:35: ISUB */
  /* __expr3 = ISUB(__expr1, __expr2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)__expr1[e_i] - (uint64_t)(__expr2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:35: IMUL */
  /* T1 = IMUL(P11, __expr3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T1[e_i] = (int64_t)((uint64_t)P11[e_i] * (uint64_t)(__expr3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:36: IMUL */
  /* __expr4 = IMUL(P21, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)P21[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:36: IMUL */
  /* __expr5 = IMUL(P23, P31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)P23[e_i] * (uint64_t)(P31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:36: ISUB */
  /* __expr6 = ISUB(__expr4, __expr5) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)__expr4[e_i] - (uint64_t)(__expr5[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:36: IMUL */
  /* T2 = IMUL(P12, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T2[e_i] = (int64_t)((uint64_t)P12[e_i] * (uint64_t)(__expr6[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:37: IMUL */
  /* __expr7 = IMUL(P21, P32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)P21[e_i] * (uint64_t)(P32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:37: IMUL */
  /* __expr8 = IMUL(P22, P31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)P22[e_i] * (uint64_t)(P31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:37: ISUB */
  /* __expr9 = ISUB(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)__expr7[e_i] - (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:37: IMUL */
  /* T3 = IMUL(P13, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T3[e_i] = (int64_t)((uint64_t)P13[e_i] * (uint64_t)(__expr9[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:38: IADD */
  /* __expr10 = IADD(T1, T3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)T1[e_i] + (uint64_t)(T3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:38: ISUB */
  /* DET_P = ISUB(__expr10, T2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_P[e_i] = (int64_t)((uint64_t)__expr10[e_i] - (uint64_t)(T2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:39: ISUB */
  /* DET_CLAIM = ISUB(DET_P, DET_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_CLAIM[e_i] = (int64_t)((uint64_t)DET_P[e_i] - (uint64_t)(DET_EXPECT[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:41: ILT */
  /* S1P = ILT(ZERO, D11) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1P[e_i] = (int64_t)((ZERO[e_i]) < (D11[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:42: ILT */
  /* S1N = ILT(D11, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1N[e_i] = (int64_t)((D11[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:43: ILT */
  /* S2P = ILT(ZERO, D22) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2P[e_i] = (int64_t)((ZERO[e_i]) < (D22[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:44: ILT */
  /* S2N = ILT(D22, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2N[e_i] = (int64_t)((D22[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:45: ILT */
  /* S3P = ILT(ZERO, D33) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3P[e_i] = (int64_t)((ZERO[e_i]) < (D33[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:46: ILT */
  /* S3N = ILT(D33, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3N[e_i] = (int64_t)((D33[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:47: IADD */
  /* __expr11 = IADD(S2P, S3P) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)S2P[e_i] + (uint64_t)(S3P[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:47: IADD */
  /* N_POS = IADD(S1P, __expr11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_POS[e_i] = (int64_t)((uint64_t)S1P[e_i] + (uint64_t)(__expr11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:48: IADD */
  /* __expr12 = IADD(S2N, S3N) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)S2N[e_i] + (uint64_t)(S3N[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:48: IADD */
  /* N_NEG = IADD(S1N, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_NEG[e_i] = (int64_t)((uint64_t)S1N[e_i] + (uint64_t)(__expr12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:49: IADD */
  /* __expr13 = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:49: ISUB */
  /* N_ZERO = ISUB(THREE, __expr13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(__expr13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:50: IADD */
  /* RANK = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:51: ISUB */
  /* NULLITY = ISUB(N_ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:53: ISUB */
  /* POS_CLAIM = ISUB(N_POS, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)N_POS[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:54: ISUB */
  /* NEG_CLAIM = ISUB(N_NEG, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)N_NEG[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:55: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:56: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonical-degenerate:57: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(CONG_DIFF, 8, 9, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(KCOL_DIFF, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(DET_P, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(DET_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(N_POS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(N_NEG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[34], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[35], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[36], "wb"); if (!_fp) return 3;
    fwrite(POS_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[37], "wb"); if (!_fp) return 3;
    fwrite(NEG_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[38], "wb"); if (!_fp) return 3;
    fwrite(ZERO_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[39], "wb"); if (!_fp) return 3;
    fwrite(RANK_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[40], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
