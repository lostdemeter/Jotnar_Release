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
static int64_t *THREE; static int64_t THREE_N;
static int64_t *DET_EXPECT; static int64_t DET_EXPECT_N;
static int64_t *K1; static int64_t K1_N;
static int64_t *K2; static int64_t K2_N;
static int64_t *K3; static int64_t K3_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *D1; static int64_t D1_N;
static int64_t *D2; static int64_t D2_N;
static int64_t *D3; static int64_t D3_N;
static int64_t *P13; static int64_t P13_N;
static int64_t *P23; static int64_t P23_N;
static int64_t *P33; static int64_t P33_N;
static int64_t *Dp1; static int64_t Dp1_N;
static int64_t *Dp2; static int64_t Dp2_N;
static int64_t *Dp3; static int64_t Dp3_N;
static int64_t *GC31; static int64_t GC31_N;
static int64_t *GC32; static int64_t GC32_N;
static int64_t *GC33; static int64_t GC33_N;
static int64_t *CONG_SCORE; static int64_t CONG_SCORE_N;
static int64_t *KCOL_SCORE; static int64_t KCOL_SCORE_N;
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
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *T1; int64_t T1_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *T2; int64_t T2_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *T3; int64_t T3_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *Q; int64_t Q_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *GC21; int64_t GC21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *GC22; int64_t GC22_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *GC23; int64_t GC23_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *C22; int64_t C22_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *__expr35; int64_t __expr35_N;
static int64_t *__expr36; int64_t __expr36_N;
static int64_t *__expr37; int64_t __expr37_N;
static int64_t *__expr38; int64_t __expr38_N;
static int64_t *__expr39; int64_t __expr39_N;
static int64_t *__expr40; int64_t __expr40_N;
static int64_t *__expr41; int64_t __expr41_N;
static int64_t *__expr42; int64_t __expr42_N;
static int64_t *__expr43; int64_t __expr43_N;
static int64_t *C23; int64_t C23_N;
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *C33; int64_t C33_N;
static int64_t *d11; int64_t d11_N;
static int64_t *d12; int64_t d12_N;
static int64_t *d13; int64_t d13_N;
static int64_t *d22; int64_t d22_N;
static int64_t *d23; int64_t d23_N;
static int64_t *d33; int64_t d33_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *A11; int64_t A11_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *A12; int64_t A12_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *A13; int64_t A13_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *A22; int64_t A22_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *A23; int64_t A23_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *A33; int64_t A33_N;
static int64_t *__expr54; int64_t __expr54_N;
static int64_t *__expr55; int64_t __expr55_N;
static int64_t *__expr56; int64_t __expr56_N;
static int64_t *__expr57; int64_t __expr57_N;
static int64_t *kd1; int64_t kd1_N;
static int64_t *kd2; int64_t kd2_N;
static int64_t *kd3; int64_t kd3_N;
static int64_t *__expr58; int64_t __expr58_N;
static int64_t *K1A; int64_t K1A_N;
static int64_t *__expr59; int64_t __expr59_N;
static int64_t *K2A; int64_t K2A_N;
static int64_t *__expr60; int64_t __expr60_N;
static int64_t *K3A; int64_t K3A_N;
static int64_t *__expr61; int64_t __expr61_N;
static int64_t *__expr62; int64_t __expr62_N;
static int64_t *S1P; int64_t S1P_N;
static int64_t *S1N; int64_t S1N_N;
static int64_t *S2P; int64_t S2P_N;
static int64_t *S2N; int64_t S2N_N;
static int64_t *S3P; int64_t S3P_N;
static int64_t *S3N; int64_t S3N_N;
static int64_t *__expr63; int64_t __expr63_N;
static int64_t *__expr64; int64_t __expr64_N;
static int64_t *__expr65; int64_t __expr65_N;
int main(int argc, char **argv) {
  if (argc != 44) return 9;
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
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DET_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DET_EXPECT = malloc(DET_EXPECT_N * sizeof(int64_t)); if (fread(DET_EXPECT, 8, DET_EXPECT_N, _fp) != (size_t)DET_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K1_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K1 = malloc(K1_N * sizeof(int64_t)); if (fread(K1, 8, K1_N, _fp) != (size_t)K1_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K2_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K2 = malloc(K2_N * sizeof(int64_t)); if (fread(K2, 8, K2_N, _fp) != (size_t)K2_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K3_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K3 = malloc(K3_N * sizeof(int64_t)); if (fread(K3, 8, K3_N, _fp) != (size_t)K3_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  __expr1_N = (1); __expr1 = malloc((1) * sizeof(int64_t));
  __expr2_N = (1); __expr2 = malloc((1) * sizeof(int64_t));
  __expr3_N = (1); __expr3 = malloc((1) * sizeof(int64_t));
  __expr4_N = (1); __expr4 = malloc((1) * sizeof(int64_t));
  __expr5_N = (1); __expr5 = malloc((1) * sizeof(int64_t));
  T1_N = (1); T1 = malloc((1) * sizeof(int64_t));
  __expr6_N = (1); __expr6 = malloc((1) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  T2_N = (1); T2 = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  __expr10_N = (1); __expr10 = malloc((1) * sizeof(int64_t));
  __expr11_N = (1); __expr11 = malloc((1) * sizeof(int64_t));
  T3_N = (1); T3 = malloc((1) * sizeof(int64_t));
  __expr12_N = (1); __expr12 = malloc((1) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  __expr14_N = (1); __expr14 = malloc((1) * sizeof(int64_t));
  Q_N = (1); Q = malloc((1) * sizeof(int64_t));
  __expr15_N = (1); __expr15 = malloc((1) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  GC21_N = (1); GC21 = malloc((1) * sizeof(int64_t));
  __expr22_N = (1); __expr22 = malloc((1) * sizeof(int64_t));
  __expr23_N = (1); __expr23 = malloc((1) * sizeof(int64_t));
  GC22_N = (1); GC22 = malloc((1) * sizeof(int64_t));
  __expr24_N = (1); __expr24 = malloc((1) * sizeof(int64_t));
  __expr25_N = (1); __expr25 = malloc((1) * sizeof(int64_t));
  GC23_N = (1); GC23 = malloc((1) * sizeof(int64_t));
  __expr26_N = (1); __expr26 = malloc((1) * sizeof(int64_t));
  __expr27_N = (1); __expr27 = malloc((1) * sizeof(int64_t));
  __expr28_N = (1); __expr28 = malloc((1) * sizeof(int64_t));
  C22_N = (1); C22 = malloc((1) * sizeof(int64_t));
  __expr29_N = (1); __expr29 = malloc((1) * sizeof(int64_t));
  __expr30_N = (1); __expr30 = malloc((1) * sizeof(int64_t));
  __expr31_N = (1); __expr31 = malloc((1) * sizeof(int64_t));
  __expr32_N = (1); __expr32 = malloc((1) * sizeof(int64_t));
  __expr33_N = (1); __expr33 = malloc((1) * sizeof(int64_t));
  __expr34_N = (1); __expr34 = malloc((1) * sizeof(int64_t));
  __expr35_N = (1); __expr35 = malloc((1) * sizeof(int64_t));
  __expr36_N = (1); __expr36 = malloc((1) * sizeof(int64_t));
  __expr37_N = (1); __expr37 = malloc((1) * sizeof(int64_t));
  __expr38_N = (1); __expr38 = malloc((1) * sizeof(int64_t));
  __expr39_N = (1); __expr39 = malloc((1) * sizeof(int64_t));
  __expr40_N = (1); __expr40 = malloc((1) * sizeof(int64_t));
  __expr41_N = (1); __expr41 = malloc((1) * sizeof(int64_t));
  __expr42_N = (1); __expr42 = malloc((1) * sizeof(int64_t));
  __expr43_N = (1); __expr43 = malloc((1) * sizeof(int64_t));
  C23_N = (1); C23 = malloc((1) * sizeof(int64_t));
  __expr44_N = (1); __expr44 = malloc((1) * sizeof(int64_t));
  __expr45_N = (1); __expr45 = malloc((1) * sizeof(int64_t));
  __expr46_N = (1); __expr46 = malloc((1) * sizeof(int64_t));
  __expr47_N = (1); __expr47 = malloc((1) * sizeof(int64_t));
  C33_N = (1); C33 = malloc((1) * sizeof(int64_t));
  d11_N = (1); d11 = malloc((1) * sizeof(int64_t));
  d12_N = (1); d12 = malloc((1) * sizeof(int64_t));
  d13_N = (1); d13 = malloc((1) * sizeof(int64_t));
  d22_N = (1); d22 = malloc((1) * sizeof(int64_t));
  d23_N = (1); d23 = malloc((1) * sizeof(int64_t));
  d33_N = (1); d33 = malloc((1) * sizeof(int64_t));
  __expr48_N = (1); __expr48 = malloc((1) * sizeof(int64_t));
  A11_N = (1); A11 = malloc((1) * sizeof(int64_t));
  __expr49_N = (1); __expr49 = malloc((1) * sizeof(int64_t));
  A12_N = (1); A12 = malloc((1) * sizeof(int64_t));
  __expr50_N = (1); __expr50 = malloc((1) * sizeof(int64_t));
  A13_N = (1); A13 = malloc((1) * sizeof(int64_t));
  __expr51_N = (1); __expr51 = malloc((1) * sizeof(int64_t));
  A22_N = (1); A22 = malloc((1) * sizeof(int64_t));
  __expr52_N = (1); __expr52 = malloc((1) * sizeof(int64_t));
  A23_N = (1); A23 = malloc((1) * sizeof(int64_t));
  __expr53_N = (1); __expr53 = malloc((1) * sizeof(int64_t));
  A33_N = (1); A33 = malloc((1) * sizeof(int64_t));
  __expr54_N = (1); __expr54 = malloc((1) * sizeof(int64_t));
  __expr55_N = (1); __expr55 = malloc((1) * sizeof(int64_t));
  __expr56_N = (1); __expr56 = malloc((1) * sizeof(int64_t));
  __expr57_N = (1); __expr57 = malloc((1) * sizeof(int64_t));
  kd1_N = (1); kd1 = malloc((1) * sizeof(int64_t));
  kd2_N = (1); kd2 = malloc((1) * sizeof(int64_t));
  kd3_N = (1); kd3 = malloc((1) * sizeof(int64_t));
  __expr58_N = (1); __expr58 = malloc((1) * sizeof(int64_t));
  K1A_N = (1); K1A = malloc((1) * sizeof(int64_t));
  __expr59_N = (1); __expr59 = malloc((1) * sizeof(int64_t));
  K2A_N = (1); K2A = malloc((1) * sizeof(int64_t));
  __expr60_N = (1); __expr60 = malloc((1) * sizeof(int64_t));
  K3A_N = (1); K3A = malloc((1) * sizeof(int64_t));
  __expr61_N = (1); __expr61 = malloc((1) * sizeof(int64_t));
  __expr62_N = (1); __expr62 = malloc((1) * sizeof(int64_t));
  S1P_N = (1); S1P = malloc((1) * sizeof(int64_t));
  S1N_N = (1); S1N = malloc((1) * sizeof(int64_t));
  S2P_N = (1); S2P = malloc((1) * sizeof(int64_t));
  S2N_N = (1); S2N = malloc((1) * sizeof(int64_t));
  S3P_N = (1); S3P = malloc((1) * sizeof(int64_t));
  S3N_N = (1); S3N = malloc((1) * sizeof(int64_t));
  __expr63_N = (1); __expr63 = malloc((1) * sizeof(int64_t));
  __expr64_N = (1); __expr64 = malloc((1) * sizeof(int64_t));
  __expr65_N = (1); __expr65 = malloc((1) * sizeof(int64_t));
  D1_N = (1); D1 = malloc((1) * sizeof(int64_t));
  D2_N = (1); D2 = malloc((1) * sizeof(int64_t));
  D3_N = (1); D3 = malloc((1) * sizeof(int64_t));
  P13_N = (1); P13 = malloc((1) * sizeof(int64_t));
  P23_N = (1); P23 = malloc((1) * sizeof(int64_t));
  P33_N = (1); P33 = malloc((1) * sizeof(int64_t));
  Dp1_N = (1); Dp1 = malloc((1) * sizeof(int64_t));
  Dp2_N = (1); Dp2 = malloc((1) * sizeof(int64_t));
  Dp3_N = (1); Dp3 = malloc((1) * sizeof(int64_t));
  GC31_N = (1); GC31 = malloc((1) * sizeof(int64_t));
  GC32_N = (1); GC32 = malloc((1) * sizeof(int64_t));
  GC33_N = (1); GC33 = malloc((1) * sizeof(int64_t));
  CONG_SCORE_N = (1); CONG_SCORE = malloc((1) * sizeof(int64_t));
  KCOL_SCORE_N = (1); KCOL_SCORE = malloc((1) * sizeof(int64_t));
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
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:19: ISUB */
  /* D1 = ISUB(G11, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D1[e_i] = (int64_t)((uint64_t)G11[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:20: IMUL */
  /* __expr1 = IMUL(G11, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:20: IMUL */
  /* __expr2 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:20: ISUB */
  /* D2 = ISUB(__expr1, __expr2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2[e_i] = (int64_t)((uint64_t)__expr1[e_i] - (uint64_t)(__expr2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:21: IMUL */
  /* __expr3 = IMUL(G22, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:21: IMUL */
  /* __expr4 = IMUL(G23, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:21: ISUB */
  /* __expr5 = ISUB(__expr3, __expr4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)__expr3[e_i] - (uint64_t)(__expr4[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:21: IMUL */
  /* T1 = IMUL(G11, __expr5) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T1[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(__expr5[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:22: IMUL */
  /* __expr6 = IMUL(G12, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:22: IMUL */
  /* __expr7 = IMUL(G23, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:22: ISUB */
  /* __expr8 = ISUB(__expr6, __expr7) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr6[e_i] - (uint64_t)(__expr7[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:22: IMUL */
  /* T2 = IMUL(G12, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T2[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:23: IMUL */
  /* __expr9 = IMUL(G12, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:23: IMUL */
  /* __expr10 = IMUL(G22, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:23: ISUB */
  /* __expr11 = ISUB(__expr9, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)__expr9[e_i] - (uint64_t)(__expr10[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:23: IMUL */
  /* T3 = IMUL(G13, __expr11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T3[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(__expr11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:24: IADD */
  /* __expr12 = IADD(T1, T3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)T1[e_i] + (uint64_t)(T3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:24: ISUB */
  /* D3 = ISUB(__expr12, T2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D3[e_i] = (int64_t)((uint64_t)__expr12[e_i] - (uint64_t)(T2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:26: IMUL */
  /* __expr13 = IMUL(G23, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:26: IMUL */
  /* __expr14 = IMUL(G12, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:26: ISUB */
  /* Q = ISUB(__expr13, __expr14) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q[e_i] = (int64_t)((uint64_t)__expr13[e_i] - (uint64_t)(__expr14[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:27: IMUL */
  /* __expr15 = IMUL(G12, Q) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Q[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:27: IMUL */
  /* __expr16 = IMUL(G13, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:27: ISUB */
  /* P13 = ISUB(__expr15, __expr16) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P13[e_i] = (int64_t)((uint64_t)__expr15[e_i] - (uint64_t)(__expr16[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:28: IMUL */
  /* __expr17 = IMUL(Q, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)Q[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:28: ISUB */
  /* P23 = ISUB(ZERO, __expr17) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P23[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(__expr17[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:29: IMUL */
  /* P33 = IMUL(D1, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P33[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:31: ISUB */
  /* Dp1 = ISUB(D1, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp1[e_i] = (int64_t)((uint64_t)D1[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:32: IMUL */
  /* Dp2 = IMUL(D1, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp2[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:33: IMUL */
  /* __expr18 = IMUL(D1, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:33: IMUL */
  /* __expr19 = IMUL(D2, D3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)D2[e_i] * (uint64_t)(D3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:33: IMUL */
  /* Dp3 = IMUL(__expr18, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp3[e_i] = (int64_t)((uint64_t)__expr18[e_i] * (uint64_t)(__expr19[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:35: IMUL */
  /* __expr20 = IMUL(G12, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:35: IMUL */
  /* __expr21 = IMUL(G11, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:35: ISUB */
  /* GC21 = ISUB(__expr20, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC21[e_i] = (int64_t)((uint64_t)__expr20[e_i] - (uint64_t)(__expr21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:36: IMUL */
  /* __expr22 = IMUL(G22, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:36: IMUL */
  /* __expr23 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:36: ISUB */
  /* GC22 = ISUB(__expr22, __expr23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC22[e_i] = (int64_t)((uint64_t)__expr22[e_i] - (uint64_t)(__expr23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:37: IMUL */
  /* __expr24 = IMUL(G23, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:37: IMUL */
  /* __expr25 = IMUL(G13, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:37: ISUB */
  /* GC23 = ISUB(__expr24, __expr25) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC23[e_i] = (int64_t)((uint64_t)__expr24[e_i] - (uint64_t)(__expr25[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:38: ISUB */
  /* __expr26 = ISUB(ZERO, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:38: IMUL */
  /* __expr27 = IMUL(__expr26, GC21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)__expr26[e_i] * (uint64_t)(GC21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:38: IMUL */
  /* __expr28 = IMUL(D1, GC22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(GC22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:38: IADD */
  /* C22 = IADD(__expr27, __expr28) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C22[e_i] = (int64_t)((uint64_t)__expr27[e_i] + (uint64_t)(__expr28[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:40: IMUL */
  /* __expr29 = IMUL(G11, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:40: IMUL */
  /* __expr30 = IMUL(G12, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:40: IMUL */
  /* __expr31 = IMUL(G13, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:40: IADD */
  /* __expr32 = IADD(__expr30, __expr31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)__expr30[e_i] + (uint64_t)(__expr31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:40: IADD */
  /* GC31 = IADD(__expr29, __expr32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC31[e_i] = (int64_t)((uint64_t)__expr29[e_i] + (uint64_t)(__expr32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:41: IMUL */
  /* __expr33 = IMUL(G12, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:41: IMUL */
  /* __expr34 = IMUL(G22, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:41: IMUL */
  /* __expr35 = IMUL(G23, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:41: IADD */
  /* __expr36 = IADD(__expr34, __expr35) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)__expr34[e_i] + (uint64_t)(__expr35[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:41: IADD */
  /* GC32 = IADD(__expr33, __expr36) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC32[e_i] = (int64_t)((uint64_t)__expr33[e_i] + (uint64_t)(__expr36[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:42: IMUL */
  /* __expr37 = IMUL(G13, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:42: IMUL */
  /* __expr38 = IMUL(G23, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:42: IMUL */
  /* __expr39 = IMUL(G33, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:42: IADD */
  /* __expr40 = IADD(__expr38, __expr39) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)__expr38[e_i] + (uint64_t)(__expr39[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:42: IADD */
  /* GC33 = IADD(__expr37, __expr40) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC33[e_i] = (int64_t)((uint64_t)__expr37[e_i] + (uint64_t)(__expr40[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:43: ISUB */
  /* __expr41 = ISUB(ZERO, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:43: IMUL */
  /* __expr42 = IMUL(__expr41, GC31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)__expr41[e_i] * (uint64_t)(GC31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:43: IMUL */
  /* __expr43 = IMUL(D1, GC32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(GC32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:43: IADD */
  /* C23 = IADD(__expr42, __expr43) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C23[e_i] = (int64_t)((uint64_t)__expr42[e_i] + (uint64_t)(__expr43[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:44: IMUL */
  /* __expr44 = IMUL(P13, GC31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)P13[e_i] * (uint64_t)(GC31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:44: IMUL */
  /* __expr45 = IMUL(P23, GC32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)P23[e_i] * (uint64_t)(GC32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:44: IMUL */
  /* __expr46 = IMUL(P33, GC33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)P33[e_i] * (uint64_t)(GC33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:44: IADD */
  /* __expr47 = IADD(__expr45, __expr46) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)__expr45[e_i] + (uint64_t)(__expr46[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:44: IADD */
  /* C33 = IADD(__expr44, __expr47) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C33[e_i] = (int64_t)((uint64_t)__expr44[e_i] + (uint64_t)(__expr47[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:46: ISUB */
  /* d11 = ISUB(G11, Dp1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d11[e_i] = (int64_t)((uint64_t)G11[e_i] - (uint64_t)(Dp1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:47: ISUB */
  /* d12 = ISUB(GC21, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d12[e_i] = (int64_t)((uint64_t)GC21[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:48: ISUB */
  /* d13 = ISUB(GC31, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d13[e_i] = (int64_t)((uint64_t)GC31[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:49: ISUB */
  /* d22 = ISUB(C22, Dp2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d22[e_i] = (int64_t)((uint64_t)C22[e_i] - (uint64_t)(Dp2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:50: ISUB */
  /* d23 = ISUB(C23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d23[e_i] = (int64_t)((uint64_t)C23[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:51: ISUB */
  /* d33 = ISUB(C33, Dp3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d33[e_i] = (int64_t)((uint64_t)C33[e_i] - (uint64_t)(Dp3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:52: ISUB */
  /* __expr48 = ISUB(ZERO, d11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:52: IMAX */
  /* A11 = IMAX(d11, __expr48) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A11[e_i] = (d11[e_i] > (__expr48[0])) ? (d11[e_i]) : (__expr48[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:53: ISUB */
  /* __expr49 = ISUB(ZERO, d12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:53: IMAX */
  /* A12 = IMAX(d12, __expr49) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A12[e_i] = (d12[e_i] > (__expr49[0])) ? (d12[e_i]) : (__expr49[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:54: ISUB */
  /* __expr50 = ISUB(ZERO, d13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:54: IMAX */
  /* A13 = IMAX(d13, __expr50) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A13[e_i] = (d13[e_i] > (__expr50[0])) ? (d13[e_i]) : (__expr50[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:55: ISUB */
  /* __expr51 = ISUB(ZERO, d22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:55: IMAX */
  /* A22 = IMAX(d22, __expr51) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A22[e_i] = (d22[e_i] > (__expr51[0])) ? (d22[e_i]) : (__expr51[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:56: ISUB */
  /* __expr52 = ISUB(ZERO, d23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:56: IMAX */
  /* A23 = IMAX(d23, __expr52) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A23[e_i] = (d23[e_i] > (__expr52[0])) ? (d23[e_i]) : (__expr52[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:57: ISUB */
  /* __expr53 = ISUB(ZERO, d33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:57: IMAX */
  /* A33 = IMAX(d33, __expr53) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A33[e_i] = (d33[e_i] > (__expr53[0])) ? (d33[e_i]) : (__expr53[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:58: IADD */
  /* __expr54 = IADD(A23, A33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)A23[e_i] + (uint64_t)(A33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:58: IADD */
  /* __expr55 = IADD(A22, __expr54) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr55[e_i] = (int64_t)((uint64_t)A22[e_i] + (uint64_t)(__expr54[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:58: IADD */
  /* __expr56 = IADD(A13, __expr55) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr56[e_i] = (int64_t)((uint64_t)A13[e_i] + (uint64_t)(__expr55[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:58: IADD */
  /* __expr57 = IADD(A12, __expr56) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr57[e_i] = (int64_t)((uint64_t)A12[e_i] + (uint64_t)(__expr56[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:58: IADD */
  /* CONG_SCORE = IADD(A11, __expr57) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CONG_SCORE[e_i] = (int64_t)((uint64_t)A11[e_i] + (uint64_t)(__expr57[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:60: ISUB */
  /* kd1 = ISUB(GC31, K1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd1[e_i] = (int64_t)((uint64_t)GC31[e_i] - (uint64_t)(K1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:61: ISUB */
  /* kd2 = ISUB(GC32, K2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd2[e_i] = (int64_t)((uint64_t)GC32[e_i] - (uint64_t)(K2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:62: ISUB */
  /* kd3 = ISUB(GC33, K3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd3[e_i] = (int64_t)((uint64_t)GC33[e_i] - (uint64_t)(K3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:63: ISUB */
  /* __expr58 = ISUB(ZERO, kd1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr58[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:63: IMAX */
  /* K1A = IMAX(kd1, __expr58) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K1A[e_i] = (kd1[e_i] > (__expr58[0])) ? (kd1[e_i]) : (__expr58[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:64: ISUB */
  /* __expr59 = ISUB(ZERO, kd2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr59[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:64: IMAX */
  /* K2A = IMAX(kd2, __expr59) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K2A[e_i] = (kd2[e_i] > (__expr59[0])) ? (kd2[e_i]) : (__expr59[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:65: ISUB */
  /* __expr60 = ISUB(ZERO, kd3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr60[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:65: IMAX */
  /* K3A = IMAX(kd3, __expr60) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K3A[e_i] = (kd3[e_i] > (__expr60[0])) ? (kd3[e_i]) : (__expr60[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:66: IADD */
  /* __expr61 = IADD(K2A, K3A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr61[e_i] = (int64_t)((uint64_t)K2A[e_i] + (uint64_t)(K3A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:66: IADD */
  /* KCOL_SCORE = IADD(K1A, __expr61) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KCOL_SCORE[e_i] = (int64_t)((uint64_t)K1A[e_i] + (uint64_t)(__expr61[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:68: IMUL */
  /* __expr62 = IMUL(D1, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr62[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:68: IMUL */
  /* DET_P = IMUL(__expr62, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_P[e_i] = (int64_t)((uint64_t)__expr62[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:69: ISUB */
  /* DET_CLAIM = ISUB(DET_P, DET_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_CLAIM[e_i] = (int64_t)((uint64_t)DET_P[e_i] - (uint64_t)(DET_EXPECT[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:71: ILT */
  /* S1P = ILT(ZERO, Dp1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1P[e_i] = (int64_t)((ZERO[e_i]) < (Dp1[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:72: ILT */
  /* S1N = ILT(Dp1, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1N[e_i] = (int64_t)((Dp1[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:73: ILT */
  /* S2P = ILT(ZERO, Dp2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2P[e_i] = (int64_t)((ZERO[e_i]) < (Dp2[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:74: ILT */
  /* S2N = ILT(Dp2, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2N[e_i] = (int64_t)((Dp2[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:75: ILT */
  /* S3P = ILT(ZERO, Dp3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3P[e_i] = (int64_t)((ZERO[e_i]) < (Dp3[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:76: ILT */
  /* S3N = ILT(Dp3, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3N[e_i] = (int64_t)((Dp3[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:77: IADD */
  /* __expr63 = IADD(S2P, S3P) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr63[e_i] = (int64_t)((uint64_t)S2P[e_i] + (uint64_t)(S3P[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:77: IADD */
  /* N_POS = IADD(S1P, __expr63) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_POS[e_i] = (int64_t)((uint64_t)S1P[e_i] + (uint64_t)(__expr63[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:78: IADD */
  /* __expr64 = IADD(S2N, S3N) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr64[e_i] = (int64_t)((uint64_t)S2N[e_i] + (uint64_t)(S3N[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:78: IADD */
  /* N_NEG = IADD(S1N, __expr64) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_NEG[e_i] = (int64_t)((uint64_t)S1N[e_i] + (uint64_t)(__expr64[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:79: IADD */
  /* __expr65 = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr65[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:79: ISUB */
  /* N_ZERO = ISUB(THREE, __expr65) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(__expr65[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:80: IADD */
  /* RANK = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:81: ISUB */
  /* NULLITY = ISUB(N_ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:83: ISUB */
  /* POS_CLAIM = ISUB(N_POS, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)N_POS[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:84: ISUB */
  /* NEG_CLAIM = ISUB(N_NEG, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)N_NEG[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:85: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:86: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-degenerate:87: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(D1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(D2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(D3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(P13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(P23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(P33, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(Dp1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(Dp2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(Dp3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(GC31, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(GC32, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(GC33, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(CONG_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(KCOL_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(DET_P, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(DET_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[34], "wb"); if (!_fp) return 3;
    fwrite(N_POS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[35], "wb"); if (!_fp) return 3;
    fwrite(N_NEG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[36], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[37], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[38], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[39], "wb"); if (!_fp) return 3;
    fwrite(POS_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[40], "wb"); if (!_fp) return 3;
    fwrite(NEG_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[41], "wb"); if (!_fp) return 3;
    fwrite(ZERO_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[42], "wb"); if (!_fp) return 3;
    fwrite(RANK_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[43], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
