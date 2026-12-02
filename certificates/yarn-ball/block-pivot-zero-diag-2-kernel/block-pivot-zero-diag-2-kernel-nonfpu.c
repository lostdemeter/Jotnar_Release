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
static int64_t *TWO; static int64_t TWO_N;
static int64_t *THREE; static int64_t THREE_N;
static int64_t *DET_EXPECT; static int64_t DET_EXPECT_N;
static int64_t *K1E; static int64_t K1E_N;
static int64_t *K2E; static int64_t K2E_N;
static int64_t *K3E; static int64_t K3E_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *Dp1; static int64_t Dp1_N;
static int64_t *Dp2; static int64_t Dp2_N;
static int64_t *Dp3; static int64_t Dp3_N;
static int64_t *DET_P; static int64_t DET_P_N;
static int64_t *Gc13; static int64_t Gc13_N;
static int64_t *Gc23; static int64_t Gc23_N;
static int64_t *Gc33; static int64_t Gc33_N;
static int64_t *M13; static int64_t M13_N;
static int64_t *M23; static int64_t M23_N;
static int64_t *CONG_SCORE; static int64_t CONG_SCORE_N;
static int64_t *KCOL_SCORE; static int64_t KCOL_SCORE_N;
static int64_t *ZDIAG_SCORE; static int64_t ZDIAG_SCORE_N;
static int64_t *A_ZERO_FLAG; static int64_t A_ZERO_FLAG_N;
static int64_t *N_POS; static int64_t N_POS_N;
static int64_t *N_NEG; static int64_t N_NEG_N;
static int64_t *N_ZERO; static int64_t N_ZERO_N;
static int64_t *RANK; static int64_t RANK_N;
static int64_t *NULLITY; static int64_t NULLITY_N;
static int64_t *DET_CLAIM; static int64_t DET_CLAIM_N;
static int64_t *POS_CLAIM; static int64_t POS_CLAIM_N;
static int64_t *NEG_CLAIM; static int64_t NEG_CLAIM_N;
static int64_t *ZERO_CLAIM; static int64_t ZERO_CLAIM_N;
static int64_t *RANK_CLAIM; static int64_t RANK_CLAIM_N;
static int64_t *NULL_CLAIM; static int64_t NULL_CLAIM_N;
/* intermediates */
static int64_t *M22; int64_t M22_N;
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *Gc11; int64_t Gc11_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *Gc12; int64_t Gc12_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *Gc21; int64_t Gc21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *Gc22; int64_t Gc22_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *Gc31; int64_t Gc31_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *__expr35; int64_t __expr35_N;
static int64_t *__expr36; int64_t __expr36_N;
static int64_t *__expr37; int64_t __expr37_N;
static int64_t *Gc32; int64_t Gc32_N;
static int64_t *__expr38; int64_t __expr38_N;
static int64_t *__expr39; int64_t __expr39_N;
static int64_t *__expr40; int64_t __expr40_N;
static int64_t *__expr41; int64_t __expr41_N;
static int64_t *__expr42; int64_t __expr42_N;
static int64_t *__expr43; int64_t __expr43_N;
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *C11; int64_t C11_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *C12; int64_t C12_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *C13; int64_t C13_N;
static int64_t *__expr54; int64_t __expr54_N;
static int64_t *__expr55; int64_t __expr55_N;
static int64_t *__expr56; int64_t __expr56_N;
static int64_t *__expr57; int64_t __expr57_N;
static int64_t *C21; int64_t C21_N;
static int64_t *__expr58; int64_t __expr58_N;
static int64_t *__expr59; int64_t __expr59_N;
static int64_t *__expr60; int64_t __expr60_N;
static int64_t *__expr61; int64_t __expr61_N;
static int64_t *C22; int64_t C22_N;
static int64_t *__expr62; int64_t __expr62_N;
static int64_t *__expr63; int64_t __expr63_N;
static int64_t *__expr64; int64_t __expr64_N;
static int64_t *__expr65; int64_t __expr65_N;
static int64_t *C23; int64_t C23_N;
static int64_t *__expr66; int64_t __expr66_N;
static int64_t *__expr67; int64_t __expr67_N;
static int64_t *__expr68; int64_t __expr68_N;
static int64_t *__expr69; int64_t __expr69_N;
static int64_t *C31; int64_t C31_N;
static int64_t *__expr70; int64_t __expr70_N;
static int64_t *__expr71; int64_t __expr71_N;
static int64_t *__expr72; int64_t __expr72_N;
static int64_t *__expr73; int64_t __expr73_N;
static int64_t *C32; int64_t C32_N;
static int64_t *__expr74; int64_t __expr74_N;
static int64_t *__expr75; int64_t __expr75_N;
static int64_t *__expr76; int64_t __expr76_N;
static int64_t *__expr77; int64_t __expr77_N;
static int64_t *C33; int64_t C33_N;
static int64_t *d11; int64_t d11_N;
static int64_t *d12; int64_t d12_N;
static int64_t *d13; int64_t d13_N;
static int64_t *d21; int64_t d21_N;
static int64_t *d22; int64_t d22_N;
static int64_t *d23; int64_t d23_N;
static int64_t *d31; int64_t d31_N;
static int64_t *d32; int64_t d32_N;
static int64_t *d33; int64_t d33_N;
static int64_t *__expr78; int64_t __expr78_N;
static int64_t *A11; int64_t A11_N;
static int64_t *__expr79; int64_t __expr79_N;
static int64_t *A12; int64_t A12_N;
static int64_t *__expr80; int64_t __expr80_N;
static int64_t *A13; int64_t A13_N;
static int64_t *__expr81; int64_t __expr81_N;
static int64_t *A21; int64_t A21_N;
static int64_t *__expr82; int64_t __expr82_N;
static int64_t *A22; int64_t A22_N;
static int64_t *__expr83; int64_t __expr83_N;
static int64_t *A23; int64_t A23_N;
static int64_t *__expr84; int64_t __expr84_N;
static int64_t *A31; int64_t A31_N;
static int64_t *__expr85; int64_t __expr85_N;
static int64_t *A32; int64_t A32_N;
static int64_t *__expr86; int64_t __expr86_N;
static int64_t *A33; int64_t A33_N;
static int64_t *__expr87; int64_t __expr87_N;
static int64_t *__expr88; int64_t __expr88_N;
static int64_t *__expr89; int64_t __expr89_N;
static int64_t *__expr90; int64_t __expr90_N;
static int64_t *__expr91; int64_t __expr91_N;
static int64_t *__expr92; int64_t __expr92_N;
static int64_t *__expr93; int64_t __expr93_N;
static int64_t *__expr94; int64_t __expr94_N;
static int64_t *__expr95; int64_t __expr95_N;
static int64_t *__expr96; int64_t __expr96_N;
static int64_t *__expr97; int64_t __expr97_N;
static int64_t *__expr98; int64_t __expr98_N;
static int64_t *__expr99; int64_t __expr99_N;
static int64_t *__expr100; int64_t __expr100_N;
static int64_t *__expr101; int64_t __expr101_N;
static int64_t *__expr102; int64_t __expr102_N;
static int64_t *__expr103; int64_t __expr103_N;
static int64_t *__expr104; int64_t __expr104_N;
static int64_t *__expr105; int64_t __expr105_N;
static int64_t *__expr106; int64_t __expr106_N;
static int64_t *kd1; int64_t kd1_N;
static int64_t *kd2; int64_t kd2_N;
static int64_t *kd3; int64_t kd3_N;
static int64_t *__expr107; int64_t __expr107_N;
static int64_t *K1A; int64_t K1A_N;
static int64_t *__expr108; int64_t __expr108_N;
static int64_t *K2A; int64_t K2A_N;
static int64_t *__expr109; int64_t __expr109_N;
static int64_t *K3A; int64_t K3A_N;
static int64_t *__expr110; int64_t __expr110_N;
static int64_t *__expr111; int64_t __expr111_N;
static int64_t *z1; int64_t z1_N;
static int64_t *__expr112; int64_t __expr112_N;
static int64_t *z2; int64_t z2_N;
static int64_t *__expr113; int64_t __expr113_N;
static int64_t *z3; int64_t z3_N;
static int64_t *__expr114; int64_t __expr114_N;
static int64_t *S1P; int64_t S1P_N;
static int64_t *S1N; int64_t S1N_N;
static int64_t *S2P; int64_t S2P_N;
static int64_t *S2N; int64_t S2N_N;
static int64_t *S3P; int64_t S3P_N;
static int64_t *S3N; int64_t S3N_N;
static int64_t *__expr115; int64_t __expr115_N;
static int64_t *__expr116; int64_t __expr116_N;
static int64_t *__expr117; int64_t __expr117_N;
int main(int argc, char **argv) {
  if (argc != 43) return 9;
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
    fseek(_fp, 0, SEEK_END); TWO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    TWO = malloc(TWO_N * sizeof(int64_t)); if (fread(TWO, 8, TWO_N, _fp) != (size_t)TWO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DET_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DET_EXPECT = malloc(DET_EXPECT_N * sizeof(int64_t)); if (fread(DET_EXPECT, 8, DET_EXPECT_N, _fp) != (size_t)DET_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K1E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K1E = malloc(K1E_N * sizeof(int64_t)); if (fread(K1E, 8, K1E_N, _fp) != (size_t)K1E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K2E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K2E = malloc(K2E_N * sizeof(int64_t)); if (fread(K2E, 8, K2E_N, _fp) != (size_t)K2E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K3E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K3E = malloc(K3E_N * sizeof(int64_t)); if (fread(K3E, 8, K3E_N, _fp) != (size_t)K3E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  M22_N = (1); M22 = malloc((1) * sizeof(int64_t));
  __expr1_N = (1); __expr1 = malloc((1) * sizeof(int64_t));
  __expr2_N = (1); __expr2 = malloc((1) * sizeof(int64_t));
  __expr3_N = (1); __expr3 = malloc((1) * sizeof(int64_t));
  __expr4_N = (1); __expr4 = malloc((1) * sizeof(int64_t));
  __expr5_N = (1); __expr5 = malloc((1) * sizeof(int64_t));
  __expr6_N = (1); __expr6 = malloc((1) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  Gc11_N = (1); Gc11 = malloc((1) * sizeof(int64_t));
  __expr10_N = (1); __expr10 = malloc((1) * sizeof(int64_t));
  __expr11_N = (1); __expr11 = malloc((1) * sizeof(int64_t));
  __expr12_N = (1); __expr12 = malloc((1) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  Gc12_N = (1); Gc12 = malloc((1) * sizeof(int64_t));
  __expr14_N = (1); __expr14 = malloc((1) * sizeof(int64_t));
  __expr15_N = (1); __expr15 = malloc((1) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  Gc21_N = (1); Gc21 = malloc((1) * sizeof(int64_t));
  __expr22_N = (1); __expr22 = malloc((1) * sizeof(int64_t));
  __expr23_N = (1); __expr23 = malloc((1) * sizeof(int64_t));
  __expr24_N = (1); __expr24 = malloc((1) * sizeof(int64_t));
  __expr25_N = (1); __expr25 = malloc((1) * sizeof(int64_t));
  Gc22_N = (1); Gc22 = malloc((1) * sizeof(int64_t));
  __expr26_N = (1); __expr26 = malloc((1) * sizeof(int64_t));
  __expr27_N = (1); __expr27 = malloc((1) * sizeof(int64_t));
  __expr28_N = (1); __expr28 = malloc((1) * sizeof(int64_t));
  __expr29_N = (1); __expr29 = malloc((1) * sizeof(int64_t));
  __expr30_N = (1); __expr30 = malloc((1) * sizeof(int64_t));
  __expr31_N = (1); __expr31 = malloc((1) * sizeof(int64_t));
  __expr32_N = (1); __expr32 = malloc((1) * sizeof(int64_t));
  __expr33_N = (1); __expr33 = malloc((1) * sizeof(int64_t));
  Gc31_N = (1); Gc31 = malloc((1) * sizeof(int64_t));
  __expr34_N = (1); __expr34 = malloc((1) * sizeof(int64_t));
  __expr35_N = (1); __expr35 = malloc((1) * sizeof(int64_t));
  __expr36_N = (1); __expr36 = malloc((1) * sizeof(int64_t));
  __expr37_N = (1); __expr37 = malloc((1) * sizeof(int64_t));
  Gc32_N = (1); Gc32 = malloc((1) * sizeof(int64_t));
  __expr38_N = (1); __expr38 = malloc((1) * sizeof(int64_t));
  __expr39_N = (1); __expr39 = malloc((1) * sizeof(int64_t));
  __expr40_N = (1); __expr40 = malloc((1) * sizeof(int64_t));
  __expr41_N = (1); __expr41 = malloc((1) * sizeof(int64_t));
  __expr42_N = (1); __expr42 = malloc((1) * sizeof(int64_t));
  __expr43_N = (1); __expr43 = malloc((1) * sizeof(int64_t));
  __expr44_N = (1); __expr44 = malloc((1) * sizeof(int64_t));
  __expr45_N = (1); __expr45 = malloc((1) * sizeof(int64_t));
  C11_N = (1); C11 = malloc((1) * sizeof(int64_t));
  __expr46_N = (1); __expr46 = malloc((1) * sizeof(int64_t));
  __expr47_N = (1); __expr47 = malloc((1) * sizeof(int64_t));
  __expr48_N = (1); __expr48 = malloc((1) * sizeof(int64_t));
  __expr49_N = (1); __expr49 = malloc((1) * sizeof(int64_t));
  C12_N = (1); C12 = malloc((1) * sizeof(int64_t));
  __expr50_N = (1); __expr50 = malloc((1) * sizeof(int64_t));
  __expr51_N = (1); __expr51 = malloc((1) * sizeof(int64_t));
  __expr52_N = (1); __expr52 = malloc((1) * sizeof(int64_t));
  __expr53_N = (1); __expr53 = malloc((1) * sizeof(int64_t));
  C13_N = (1); C13 = malloc((1) * sizeof(int64_t));
  __expr54_N = (1); __expr54 = malloc((1) * sizeof(int64_t));
  __expr55_N = (1); __expr55 = malloc((1) * sizeof(int64_t));
  __expr56_N = (1); __expr56 = malloc((1) * sizeof(int64_t));
  __expr57_N = (1); __expr57 = malloc((1) * sizeof(int64_t));
  C21_N = (1); C21 = malloc((1) * sizeof(int64_t));
  __expr58_N = (1); __expr58 = malloc((1) * sizeof(int64_t));
  __expr59_N = (1); __expr59 = malloc((1) * sizeof(int64_t));
  __expr60_N = (1); __expr60 = malloc((1) * sizeof(int64_t));
  __expr61_N = (1); __expr61 = malloc((1) * sizeof(int64_t));
  C22_N = (1); C22 = malloc((1) * sizeof(int64_t));
  __expr62_N = (1); __expr62 = malloc((1) * sizeof(int64_t));
  __expr63_N = (1); __expr63 = malloc((1) * sizeof(int64_t));
  __expr64_N = (1); __expr64 = malloc((1) * sizeof(int64_t));
  __expr65_N = (1); __expr65 = malloc((1) * sizeof(int64_t));
  C23_N = (1); C23 = malloc((1) * sizeof(int64_t));
  __expr66_N = (1); __expr66 = malloc((1) * sizeof(int64_t));
  __expr67_N = (1); __expr67 = malloc((1) * sizeof(int64_t));
  __expr68_N = (1); __expr68 = malloc((1) * sizeof(int64_t));
  __expr69_N = (1); __expr69 = malloc((1) * sizeof(int64_t));
  C31_N = (1); C31 = malloc((1) * sizeof(int64_t));
  __expr70_N = (1); __expr70 = malloc((1) * sizeof(int64_t));
  __expr71_N = (1); __expr71 = malloc((1) * sizeof(int64_t));
  __expr72_N = (1); __expr72 = malloc((1) * sizeof(int64_t));
  __expr73_N = (1); __expr73 = malloc((1) * sizeof(int64_t));
  C32_N = (1); C32 = malloc((1) * sizeof(int64_t));
  __expr74_N = (1); __expr74 = malloc((1) * sizeof(int64_t));
  __expr75_N = (1); __expr75 = malloc((1) * sizeof(int64_t));
  __expr76_N = (1); __expr76 = malloc((1) * sizeof(int64_t));
  __expr77_N = (1); __expr77 = malloc((1) * sizeof(int64_t));
  C33_N = (1); C33 = malloc((1) * sizeof(int64_t));
  d11_N = (1); d11 = malloc((1) * sizeof(int64_t));
  d12_N = (1); d12 = malloc((1) * sizeof(int64_t));
  d13_N = (1); d13 = malloc((1) * sizeof(int64_t));
  d21_N = (1); d21 = malloc((1) * sizeof(int64_t));
  d22_N = (1); d22 = malloc((1) * sizeof(int64_t));
  d23_N = (1); d23 = malloc((1) * sizeof(int64_t));
  d31_N = (1); d31 = malloc((1) * sizeof(int64_t));
  d32_N = (1); d32 = malloc((1) * sizeof(int64_t));
  d33_N = (1); d33 = malloc((1) * sizeof(int64_t));
  __expr78_N = (1); __expr78 = malloc((1) * sizeof(int64_t));
  A11_N = (1); A11 = malloc((1) * sizeof(int64_t));
  __expr79_N = (1); __expr79 = malloc((1) * sizeof(int64_t));
  A12_N = (1); A12 = malloc((1) * sizeof(int64_t));
  __expr80_N = (1); __expr80 = malloc((1) * sizeof(int64_t));
  A13_N = (1); A13 = malloc((1) * sizeof(int64_t));
  __expr81_N = (1); __expr81 = malloc((1) * sizeof(int64_t));
  A21_N = (1); A21 = malloc((1) * sizeof(int64_t));
  __expr82_N = (1); __expr82 = malloc((1) * sizeof(int64_t));
  A22_N = (1); A22 = malloc((1) * sizeof(int64_t));
  __expr83_N = (1); __expr83 = malloc((1) * sizeof(int64_t));
  A23_N = (1); A23 = malloc((1) * sizeof(int64_t));
  __expr84_N = (1); __expr84 = malloc((1) * sizeof(int64_t));
  A31_N = (1); A31 = malloc((1) * sizeof(int64_t));
  __expr85_N = (1); __expr85 = malloc((1) * sizeof(int64_t));
  A32_N = (1); A32 = malloc((1) * sizeof(int64_t));
  __expr86_N = (1); __expr86 = malloc((1) * sizeof(int64_t));
  A33_N = (1); A33 = malloc((1) * sizeof(int64_t));
  __expr87_N = (1); __expr87 = malloc((1) * sizeof(int64_t));
  __expr88_N = (1); __expr88 = malloc((1) * sizeof(int64_t));
  __expr89_N = (1); __expr89 = malloc((1) * sizeof(int64_t));
  __expr90_N = (1); __expr90 = malloc((1) * sizeof(int64_t));
  __expr91_N = (1); __expr91 = malloc((1) * sizeof(int64_t));
  __expr92_N = (1); __expr92 = malloc((1) * sizeof(int64_t));
  __expr93_N = (1); __expr93 = malloc((1) * sizeof(int64_t));
  __expr94_N = (1); __expr94 = malloc((1) * sizeof(int64_t));
  __expr95_N = (1); __expr95 = malloc((1) * sizeof(int64_t));
  __expr96_N = (1); __expr96 = malloc((1) * sizeof(int64_t));
  __expr97_N = (1); __expr97 = malloc((1) * sizeof(int64_t));
  __expr98_N = (1); __expr98 = malloc((1) * sizeof(int64_t));
  __expr99_N = (1); __expr99 = malloc((1) * sizeof(int64_t));
  __expr100_N = (1); __expr100 = malloc((1) * sizeof(int64_t));
  __expr101_N = (1); __expr101 = malloc((1) * sizeof(int64_t));
  __expr102_N = (1); __expr102 = malloc((1) * sizeof(int64_t));
  __expr103_N = (1); __expr103 = malloc((1) * sizeof(int64_t));
  __expr104_N = (1); __expr104 = malloc((1) * sizeof(int64_t));
  __expr105_N = (1); __expr105 = malloc((1) * sizeof(int64_t));
  __expr106_N = (1); __expr106 = malloc((1) * sizeof(int64_t));
  kd1_N = (1); kd1 = malloc((1) * sizeof(int64_t));
  kd2_N = (1); kd2 = malloc((1) * sizeof(int64_t));
  kd3_N = (1); kd3 = malloc((1) * sizeof(int64_t));
  __expr107_N = (1); __expr107 = malloc((1) * sizeof(int64_t));
  K1A_N = (1); K1A = malloc((1) * sizeof(int64_t));
  __expr108_N = (1); __expr108 = malloc((1) * sizeof(int64_t));
  K2A_N = (1); K2A = malloc((1) * sizeof(int64_t));
  __expr109_N = (1); __expr109 = malloc((1) * sizeof(int64_t));
  K3A_N = (1); K3A = malloc((1) * sizeof(int64_t));
  __expr110_N = (1); __expr110 = malloc((1) * sizeof(int64_t));
  __expr111_N = (1); __expr111 = malloc((1) * sizeof(int64_t));
  z1_N = (1); z1 = malloc((1) * sizeof(int64_t));
  __expr112_N = (1); __expr112 = malloc((1) * sizeof(int64_t));
  z2_N = (1); z2 = malloc((1) * sizeof(int64_t));
  __expr113_N = (1); __expr113 = malloc((1) * sizeof(int64_t));
  z3_N = (1); z3 = malloc((1) * sizeof(int64_t));
  __expr114_N = (1); __expr114 = malloc((1) * sizeof(int64_t));
  S1P_N = (1); S1P = malloc((1) * sizeof(int64_t));
  S1N_N = (1); S1N = malloc((1) * sizeof(int64_t));
  S2P_N = (1); S2P = malloc((1) * sizeof(int64_t));
  S2N_N = (1); S2N = malloc((1) * sizeof(int64_t));
  S3P_N = (1); S3P = malloc((1) * sizeof(int64_t));
  S3N_N = (1); S3N = malloc((1) * sizeof(int64_t));
  __expr115_N = (1); __expr115 = malloc((1) * sizeof(int64_t));
  __expr116_N = (1); __expr116 = malloc((1) * sizeof(int64_t));
  __expr117_N = (1); __expr117 = malloc((1) * sizeof(int64_t));
  Dp1_N = (1); Dp1 = malloc((1) * sizeof(int64_t));
  Dp2_N = (1); Dp2 = malloc((1) * sizeof(int64_t));
  Dp3_N = (1); Dp3 = malloc((1) * sizeof(int64_t));
  DET_P_N = (1); DET_P = malloc((1) * sizeof(int64_t));
  Gc13_N = (1); Gc13 = malloc((1) * sizeof(int64_t));
  Gc23_N = (1); Gc23 = malloc((1) * sizeof(int64_t));
  Gc33_N = (1); Gc33 = malloc((1) * sizeof(int64_t));
  M13_N = (1); M13 = malloc((1) * sizeof(int64_t));
  M23_N = (1); M23 = malloc((1) * sizeof(int64_t));
  CONG_SCORE_N = (1); CONG_SCORE = malloc((1) * sizeof(int64_t));
  KCOL_SCORE_N = (1); KCOL_SCORE = malloc((1) * sizeof(int64_t));
  ZDIAG_SCORE_N = (1); ZDIAG_SCORE = malloc((1) * sizeof(int64_t));
  A_ZERO_FLAG_N = (1); A_ZERO_FLAG = malloc((1) * sizeof(int64_t));
  N_POS_N = (1); N_POS = malloc((1) * sizeof(int64_t));
  N_NEG_N = (1); N_NEG = malloc((1) * sizeof(int64_t));
  N_ZERO_N = (1); N_ZERO = malloc((1) * sizeof(int64_t));
  RANK_N = (1); RANK = malloc((1) * sizeof(int64_t));
  NULLITY_N = (1); NULLITY = malloc((1) * sizeof(int64_t));
  DET_CLAIM_N = (1); DET_CLAIM = malloc((1) * sizeof(int64_t));
  POS_CLAIM_N = (1); POS_CLAIM = malloc((1) * sizeof(int64_t));
  NEG_CLAIM_N = (1); NEG_CLAIM = malloc((1) * sizeof(int64_t));
  ZERO_CLAIM_N = (1); ZERO_CLAIM = malloc((1) * sizeof(int64_t));
  RANK_CLAIM_N = (1); RANK_CLAIM = malloc((1) * sizeof(int64_t));
  NULL_CLAIM_N = (1); NULL_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:26: ISUB */
  /* M13 = ISUB(ZERO, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    M13[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:28: ISUB */
  /* M22 = ISUB(ZERO, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    M22[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:29: ISUB */
  /* M23 = ISUB(ZERO, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    M23[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:34: IMUL */
  /* __expr1 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:34: IMUL */
  /* __expr2 = IMUL(G12, __expr1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:34: IMUL */
  /* Dp1 = IMUL(TWO, __expr2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp1[e_i] = (int64_t)((uint64_t)TWO[e_i] * (uint64_t)(__expr2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:35: ISUB */
  /* Dp2 = ISUB(ZERO, Dp1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp2[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(Dp1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:36: IMUL */
  /* __expr3 = IMUL(G13, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:36: IMUL */
  /* __expr4 = IMUL(G12, __expr3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:36: IMUL */
  /* __expr5 = IMUL(TWO, __expr4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)TWO[e_i] * (uint64_t)(__expr4[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:36: ISUB */
  /* Dp3 = ISUB(ZERO, __expr5) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp3[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(__expr5[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:38: IMUL */
  /* __expr6 = IMUL(G11, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:38: IMUL */
  /* __expr7 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:38: IMUL */
  /* __expr8 = IMUL(G13, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:38: IADD */
  /* __expr9 = IADD(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)__expr7[e_i] + (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:38: IADD */
  /* Gc11 = IADD(__expr6, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc11[e_i] = (int64_t)((uint64_t)__expr6[e_i] + (uint64_t)(__expr9[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:39: IMUL */
  /* __expr10 = IMUL(G11, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:39: IMUL */
  /* __expr11 = IMUL(G12, M22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(M22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:39: IMUL */
  /* __expr12 = IMUL(G13, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:39: IADD */
  /* __expr13 = IADD(__expr11, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)__expr11[e_i] + (uint64_t)(__expr12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:39: IADD */
  /* Gc12 = IADD(__expr10, __expr13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc12[e_i] = (int64_t)((uint64_t)__expr10[e_i] + (uint64_t)(__expr13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:40: IMUL */
  /* __expr14 = IMUL(G11, M13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(M13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:40: IMUL */
  /* __expr15 = IMUL(G12, M23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(M23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:40: IMUL */
  /* __expr16 = IMUL(G13, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:40: IADD */
  /* __expr17 = IADD(__expr15, __expr16) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)__expr15[e_i] + (uint64_t)(__expr16[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:40: IADD */
  /* Gc13 = IADD(__expr14, __expr17) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc13[e_i] = (int64_t)((uint64_t)__expr14[e_i] + (uint64_t)(__expr17[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:41: IMUL */
  /* __expr18 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:41: IMUL */
  /* __expr19 = IMUL(G22, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:41: IMUL */
  /* __expr20 = IMUL(G23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:41: IADD */
  /* __expr21 = IADD(__expr19, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)__expr19[e_i] + (uint64_t)(__expr20[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:41: IADD */
  /* Gc21 = IADD(__expr18, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc21[e_i] = (int64_t)((uint64_t)__expr18[e_i] + (uint64_t)(__expr21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:42: IMUL */
  /* __expr22 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:42: IMUL */
  /* __expr23 = IMUL(G22, M22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(M22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:42: IMUL */
  /* __expr24 = IMUL(G23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:42: IADD */
  /* __expr25 = IADD(__expr23, __expr24) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)__expr23[e_i] + (uint64_t)(__expr24[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:42: IADD */
  /* Gc22 = IADD(__expr22, __expr25) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc22[e_i] = (int64_t)((uint64_t)__expr22[e_i] + (uint64_t)(__expr25[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:43: IMUL */
  /* __expr26 = IMUL(G12, M13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(M13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:43: IMUL */
  /* __expr27 = IMUL(G22, M23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(M23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:43: IMUL */
  /* __expr28 = IMUL(G23, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:43: IADD */
  /* __expr29 = IADD(__expr27, __expr28) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)__expr27[e_i] + (uint64_t)(__expr28[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:43: IADD */
  /* Gc23 = IADD(__expr26, __expr29) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc23[e_i] = (int64_t)((uint64_t)__expr26[e_i] + (uint64_t)(__expr29[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:44: IMUL */
  /* __expr30 = IMUL(G13, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:44: IMUL */
  /* __expr31 = IMUL(G23, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:44: IMUL */
  /* __expr32 = IMUL(G33, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:44: IADD */
  /* __expr33 = IADD(__expr31, __expr32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)__expr31[e_i] + (uint64_t)(__expr32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:44: IADD */
  /* Gc31 = IADD(__expr30, __expr33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc31[e_i] = (int64_t)((uint64_t)__expr30[e_i] + (uint64_t)(__expr33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:45: IMUL */
  /* __expr34 = IMUL(G13, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:45: IMUL */
  /* __expr35 = IMUL(G23, M22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(M22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:45: IMUL */
  /* __expr36 = IMUL(G33, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:45: IADD */
  /* __expr37 = IADD(__expr35, __expr36) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)__expr35[e_i] + (uint64_t)(__expr36[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:45: IADD */
  /* Gc32 = IADD(__expr34, __expr37) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc32[e_i] = (int64_t)((uint64_t)__expr34[e_i] + (uint64_t)(__expr37[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:46: IMUL */
  /* __expr38 = IMUL(G13, M13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(M13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:46: IMUL */
  /* __expr39 = IMUL(G23, M23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(M23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:46: IMUL */
  /* __expr40 = IMUL(G33, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:46: IADD */
  /* __expr41 = IADD(__expr39, __expr40) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)__expr39[e_i] + (uint64_t)(__expr40[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:46: IADD */
  /* Gc33 = IADD(__expr38, __expr41) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Gc33[e_i] = (int64_t)((uint64_t)__expr38[e_i] + (uint64_t)(__expr41[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:48: IMUL */
  /* __expr42 = IMUL(G12, Gc11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:48: IMUL */
  /* __expr43 = IMUL(G12, Gc21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:48: IMUL */
  /* __expr44 = IMUL(ZERO, Gc31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:48: IADD */
  /* __expr45 = IADD(__expr43, __expr44) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)__expr43[e_i] + (uint64_t)(__expr44[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:48: IADD */
  /* C11 = IADD(__expr42, __expr45) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C11[e_i] = (int64_t)((uint64_t)__expr42[e_i] + (uint64_t)(__expr45[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:49: IMUL */
  /* __expr46 = IMUL(G12, Gc12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:49: IMUL */
  /* __expr47 = IMUL(G12, Gc22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:49: IMUL */
  /* __expr48 = IMUL(ZERO, Gc32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:49: IADD */
  /* __expr49 = IADD(__expr47, __expr48) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)__expr47[e_i] + (uint64_t)(__expr48[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:49: IADD */
  /* C12 = IADD(__expr46, __expr49) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C12[e_i] = (int64_t)((uint64_t)__expr46[e_i] + (uint64_t)(__expr49[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:50: IMUL */
  /* __expr50 = IMUL(G12, Gc13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:50: IMUL */
  /* __expr51 = IMUL(G12, Gc23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:50: IMUL */
  /* __expr52 = IMUL(ZERO, Gc33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:50: IADD */
  /* __expr53 = IADD(__expr51, __expr52) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)__expr51[e_i] + (uint64_t)(__expr52[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:50: IADD */
  /* C13 = IADD(__expr50, __expr53) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C13[e_i] = (int64_t)((uint64_t)__expr50[e_i] + (uint64_t)(__expr53[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:51: IMUL */
  /* __expr54 = IMUL(G12, Gc11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:51: IMUL */
  /* __expr55 = IMUL(M22, Gc21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr55[e_i] = (int64_t)((uint64_t)M22[e_i] * (uint64_t)(Gc21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:51: IMUL */
  /* __expr56 = IMUL(ZERO, Gc31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr56[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:51: IADD */
  /* __expr57 = IADD(__expr55, __expr56) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr57[e_i] = (int64_t)((uint64_t)__expr55[e_i] + (uint64_t)(__expr56[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:51: IADD */
  /* C21 = IADD(__expr54, __expr57) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C21[e_i] = (int64_t)((uint64_t)__expr54[e_i] + (uint64_t)(__expr57[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:52: IMUL */
  /* __expr58 = IMUL(G12, Gc12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr58[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:52: IMUL */
  /* __expr59 = IMUL(M22, Gc22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr59[e_i] = (int64_t)((uint64_t)M22[e_i] * (uint64_t)(Gc22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:52: IMUL */
  /* __expr60 = IMUL(ZERO, Gc32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr60[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:52: IADD */
  /* __expr61 = IADD(__expr59, __expr60) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr61[e_i] = (int64_t)((uint64_t)__expr59[e_i] + (uint64_t)(__expr60[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:52: IADD */
  /* C22 = IADD(__expr58, __expr61) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C22[e_i] = (int64_t)((uint64_t)__expr58[e_i] + (uint64_t)(__expr61[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:53: IMUL */
  /* __expr62 = IMUL(G12, Gc13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr62[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:53: IMUL */
  /* __expr63 = IMUL(M22, Gc23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr63[e_i] = (int64_t)((uint64_t)M22[e_i] * (uint64_t)(Gc23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:53: IMUL */
  /* __expr64 = IMUL(ZERO, Gc33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr64[e_i] = (int64_t)((uint64_t)ZERO[e_i] * (uint64_t)(Gc33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:53: IADD */
  /* __expr65 = IADD(__expr63, __expr64) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr65[e_i] = (int64_t)((uint64_t)__expr63[e_i] + (uint64_t)(__expr64[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:53: IADD */
  /* C23 = IADD(__expr62, __expr65) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C23[e_i] = (int64_t)((uint64_t)__expr62[e_i] + (uint64_t)(__expr65[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:54: IMUL */
  /* __expr66 = IMUL(M13, Gc11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr66[e_i] = (int64_t)((uint64_t)M13[e_i] * (uint64_t)(Gc11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:54: IMUL */
  /* __expr67 = IMUL(M23, Gc21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr67[e_i] = (int64_t)((uint64_t)M23[e_i] * (uint64_t)(Gc21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:54: IMUL */
  /* __expr68 = IMUL(G12, Gc31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr68[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:54: IADD */
  /* __expr69 = IADD(__expr67, __expr68) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr69[e_i] = (int64_t)((uint64_t)__expr67[e_i] + (uint64_t)(__expr68[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:54: IADD */
  /* C31 = IADD(__expr66, __expr69) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C31[e_i] = (int64_t)((uint64_t)__expr66[e_i] + (uint64_t)(__expr69[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:55: IMUL */
  /* __expr70 = IMUL(M13, Gc12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr70[e_i] = (int64_t)((uint64_t)M13[e_i] * (uint64_t)(Gc12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:55: IMUL */
  /* __expr71 = IMUL(M23, Gc22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr71[e_i] = (int64_t)((uint64_t)M23[e_i] * (uint64_t)(Gc22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:55: IMUL */
  /* __expr72 = IMUL(G12, Gc32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr72[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:55: IADD */
  /* __expr73 = IADD(__expr71, __expr72) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr73[e_i] = (int64_t)((uint64_t)__expr71[e_i] + (uint64_t)(__expr72[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:55: IADD */
  /* C32 = IADD(__expr70, __expr73) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C32[e_i] = (int64_t)((uint64_t)__expr70[e_i] + (uint64_t)(__expr73[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:56: IMUL */
  /* __expr74 = IMUL(M13, Gc13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr74[e_i] = (int64_t)((uint64_t)M13[e_i] * (uint64_t)(Gc13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:56: IMUL */
  /* __expr75 = IMUL(M23, Gc23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr75[e_i] = (int64_t)((uint64_t)M23[e_i] * (uint64_t)(Gc23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:56: IMUL */
  /* __expr76 = IMUL(G12, Gc33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr76[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(Gc33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:56: IADD */
  /* __expr77 = IADD(__expr75, __expr76) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr77[e_i] = (int64_t)((uint64_t)__expr75[e_i] + (uint64_t)(__expr76[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:56: IADD */
  /* C33 = IADD(__expr74, __expr77) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C33[e_i] = (int64_t)((uint64_t)__expr74[e_i] + (uint64_t)(__expr77[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:58: ISUB */
  /* d11 = ISUB(C11, Dp1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d11[e_i] = (int64_t)((uint64_t)C11[e_i] - (uint64_t)(Dp1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:59: ISUB */
  /* d12 = ISUB(C12, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d12[e_i] = (int64_t)((uint64_t)C12[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:60: ISUB */
  /* d13 = ISUB(C13, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d13[e_i] = (int64_t)((uint64_t)C13[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:61: ISUB */
  /* d21 = ISUB(C21, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d21[e_i] = (int64_t)((uint64_t)C21[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:62: ISUB */
  /* d22 = ISUB(C22, Dp2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d22[e_i] = (int64_t)((uint64_t)C22[e_i] - (uint64_t)(Dp2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:63: ISUB */
  /* d23 = ISUB(C23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d23[e_i] = (int64_t)((uint64_t)C23[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:64: ISUB */
  /* d31 = ISUB(C31, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d31[e_i] = (int64_t)((uint64_t)C31[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:65: ISUB */
  /* d32 = ISUB(C32, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d32[e_i] = (int64_t)((uint64_t)C32[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:66: ISUB */
  /* d33 = ISUB(C33, Dp3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d33[e_i] = (int64_t)((uint64_t)C33[e_i] - (uint64_t)(Dp3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:67: ISUB */
  /* __expr78 = ISUB(ZERO, d11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr78[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:67: IMAX */
  /* A11 = IMAX(d11, __expr78) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A11[e_i] = (d11[e_i] > (__expr78[0])) ? (d11[e_i]) : (__expr78[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:68: ISUB */
  /* __expr79 = ISUB(ZERO, d12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr79[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:68: IMAX */
  /* A12 = IMAX(d12, __expr79) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A12[e_i] = (d12[e_i] > (__expr79[0])) ? (d12[e_i]) : (__expr79[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:69: ISUB */
  /* __expr80 = ISUB(ZERO, d13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr80[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:69: IMAX */
  /* A13 = IMAX(d13, __expr80) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A13[e_i] = (d13[e_i] > (__expr80[0])) ? (d13[e_i]) : (__expr80[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:70: ISUB */
  /* __expr81 = ISUB(ZERO, d21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr81[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:70: IMAX */
  /* A21 = IMAX(d21, __expr81) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A21[e_i] = (d21[e_i] > (__expr81[0])) ? (d21[e_i]) : (__expr81[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:71: ISUB */
  /* __expr82 = ISUB(ZERO, d22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr82[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:71: IMAX */
  /* A22 = IMAX(d22, __expr82) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A22[e_i] = (d22[e_i] > (__expr82[0])) ? (d22[e_i]) : (__expr82[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:72: ISUB */
  /* __expr83 = ISUB(ZERO, d23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr83[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:72: IMAX */
  /* A23 = IMAX(d23, __expr83) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A23[e_i] = (d23[e_i] > (__expr83[0])) ? (d23[e_i]) : (__expr83[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:73: ISUB */
  /* __expr84 = ISUB(ZERO, d31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr84[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:73: IMAX */
  /* A31 = IMAX(d31, __expr84) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A31[e_i] = (d31[e_i] > (__expr84[0])) ? (d31[e_i]) : (__expr84[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:74: ISUB */
  /* __expr85 = ISUB(ZERO, d32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr85[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:74: IMAX */
  /* A32 = IMAX(d32, __expr85) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A32[e_i] = (d32[e_i] > (__expr85[0])) ? (d32[e_i]) : (__expr85[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:75: ISUB */
  /* __expr86 = ISUB(ZERO, d33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr86[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:75: IMAX */
  /* A33 = IMAX(d33, __expr86) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A33[e_i] = (d33[e_i] > (__expr86[0])) ? (d33[e_i]) : (__expr86[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr87 = IADD(A32, A33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr87[e_i] = (int64_t)((uint64_t)A32[e_i] + (uint64_t)(A33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr88 = IADD(A31, __expr87) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr88[e_i] = (int64_t)((uint64_t)A31[e_i] + (uint64_t)(__expr87[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr89 = IADD(A23, __expr88) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr89[e_i] = (int64_t)((uint64_t)A23[e_i] + (uint64_t)(__expr88[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr90 = IADD(A22, __expr89) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr90[e_i] = (int64_t)((uint64_t)A22[e_i] + (uint64_t)(__expr89[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr91 = IADD(A21, __expr90) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr91[e_i] = (int64_t)((uint64_t)A21[e_i] + (uint64_t)(__expr90[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr92 = IADD(A13, __expr91) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr92[e_i] = (int64_t)((uint64_t)A13[e_i] + (uint64_t)(__expr91[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* __expr93 = IADD(A12, __expr92) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr93[e_i] = (int64_t)((uint64_t)A12[e_i] + (uint64_t)(__expr92[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:76: IADD */
  /* CONG_SCORE = IADD(A11, __expr93) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CONG_SCORE[e_i] = (int64_t)((uint64_t)A11[e_i] + (uint64_t)(__expr93[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr94 = IMUL(M22, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr94[e_i] = (int64_t)((uint64_t)M22[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr95 = IMUL(M23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr95[e_i] = (int64_t)((uint64_t)M23[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: ISUB */
  /* __expr96 = ISUB(__expr94, __expr95) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr96[e_i] = (int64_t)((uint64_t)__expr94[e_i] - (uint64_t)(__expr95[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr97 = IMUL(G12, __expr96) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr97[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr96[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr98 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr98[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr99 = IMUL(M23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr99[e_i] = (int64_t)((uint64_t)M23[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: ISUB */
  /* __expr100 = ISUB(__expr98, __expr99) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr100[e_i] = (int64_t)((uint64_t)__expr98[e_i] - (uint64_t)(__expr99[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr101 = IMUL(G12, __expr100) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr101[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(__expr100[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr102 = IMUL(G12, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr102[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr103 = IMUL(M22, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr103[e_i] = (int64_t)((uint64_t)M22[e_i] * (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: ISUB */
  /* __expr104 = ISUB(__expr102, __expr103) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr104[e_i] = (int64_t)((uint64_t)__expr102[e_i] - (uint64_t)(__expr103[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IMUL */
  /* __expr105 = IMUL(M13, __expr104) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr105[e_i] = (int64_t)((uint64_t)M13[e_i] * (uint64_t)(__expr104[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: IADD */
  /* __expr106 = IADD(__expr101, __expr105) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr106[e_i] = (int64_t)((uint64_t)__expr101[e_i] + (uint64_t)(__expr105[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:78: ISUB */
  /* DET_P = ISUB(__expr97, __expr106) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_P[e_i] = (int64_t)((uint64_t)__expr97[e_i] - (uint64_t)(__expr106[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:79: ISUB */
  /* DET_CLAIM = ISUB(DET_P, DET_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_CLAIM[e_i] = (int64_t)((uint64_t)DET_P[e_i] - (uint64_t)(DET_EXPECT[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:81: ISUB */
  /* kd1 = ISUB(Gc13, K1E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd1[e_i] = (int64_t)((uint64_t)Gc13[e_i] - (uint64_t)(K1E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:82: ISUB */
  /* kd2 = ISUB(Gc23, K2E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd2[e_i] = (int64_t)((uint64_t)Gc23[e_i] - (uint64_t)(K2E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:83: ISUB */
  /* kd3 = ISUB(Gc33, K3E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd3[e_i] = (int64_t)((uint64_t)Gc33[e_i] - (uint64_t)(K3E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:84: ISUB */
  /* __expr107 = ISUB(ZERO, kd1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr107[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:84: IMAX */
  /* K1A = IMAX(kd1, __expr107) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K1A[e_i] = (kd1[e_i] > (__expr107[0])) ? (kd1[e_i]) : (__expr107[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:85: ISUB */
  /* __expr108 = ISUB(ZERO, kd2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr108[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:85: IMAX */
  /* K2A = IMAX(kd2, __expr108) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K2A[e_i] = (kd2[e_i] > (__expr108[0])) ? (kd2[e_i]) : (__expr108[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:86: ISUB */
  /* __expr109 = ISUB(ZERO, kd3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr109[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:86: IMAX */
  /* K3A = IMAX(kd3, __expr109) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K3A[e_i] = (kd3[e_i] > (__expr109[0])) ? (kd3[e_i]) : (__expr109[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:87: IADD */
  /* __expr110 = IADD(K2A, K3A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr110[e_i] = (int64_t)((uint64_t)K2A[e_i] + (uint64_t)(K3A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:87: IADD */
  /* KCOL_SCORE = IADD(K1A, __expr110) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KCOL_SCORE[e_i] = (int64_t)((uint64_t)K1A[e_i] + (uint64_t)(__expr110[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:89: IEQ */
  /* A_ZERO_FLAG = IEQ(G12, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A_ZERO_FLAG[e_i] = (int64_t)((G12[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:90: ISUB */
  /* __expr111 = ISUB(ZERO, G11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr111[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:90: IMAX */
  /* z1 = IMAX(G11, __expr111) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    z1[e_i] = (G11[e_i] > (__expr111[0])) ? (G11[e_i]) : (__expr111[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:91: ISUB */
  /* __expr112 = ISUB(ZERO, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr112[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:91: IMAX */
  /* z2 = IMAX(G22, __expr112) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    z2[e_i] = (G22[e_i] > (__expr112[0])) ? (G22[e_i]) : (__expr112[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:92: ISUB */
  /* __expr113 = ISUB(ZERO, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr113[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:92: IMAX */
  /* z3 = IMAX(G33, __expr113) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    z3[e_i] = (G33[e_i] > (__expr113[0])) ? (G33[e_i]) : (__expr113[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:93: IADD */
  /* __expr114 = IADD(z2, z3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr114[e_i] = (int64_t)((uint64_t)z2[e_i] + (uint64_t)(z3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:93: IADD */
  /* ZDIAG_SCORE = IADD(z1, __expr114) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZDIAG_SCORE[e_i] = (int64_t)((uint64_t)z1[e_i] + (uint64_t)(__expr114[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:95: ILT */
  /* S1P = ILT(ZERO, Dp1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1P[e_i] = (int64_t)((ZERO[e_i]) < (Dp1[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:96: ILT */
  /* S1N = ILT(Dp1, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1N[e_i] = (int64_t)((Dp1[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:97: ILT */
  /* S2P = ILT(ZERO, Dp2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2P[e_i] = (int64_t)((ZERO[e_i]) < (Dp2[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:98: ILT */
  /* S2N = ILT(Dp2, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2N[e_i] = (int64_t)((Dp2[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:99: ILT */
  /* S3P = ILT(ZERO, Dp3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3P[e_i] = (int64_t)((ZERO[e_i]) < (Dp3[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:100: ILT */
  /* S3N = ILT(Dp3, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3N[e_i] = (int64_t)((Dp3[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:101: IADD */
  /* __expr115 = IADD(S2P, S3P) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr115[e_i] = (int64_t)((uint64_t)S2P[e_i] + (uint64_t)(S3P[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:101: IADD */
  /* N_POS = IADD(S1P, __expr115) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_POS[e_i] = (int64_t)((uint64_t)S1P[e_i] + (uint64_t)(__expr115[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:102: IADD */
  /* __expr116 = IADD(S2N, S3N) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr116[e_i] = (int64_t)((uint64_t)S2N[e_i] + (uint64_t)(S3N[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:102: IADD */
  /* N_NEG = IADD(S1N, __expr116) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_NEG[e_i] = (int64_t)((uint64_t)S1N[e_i] + (uint64_t)(__expr116[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:103: IADD */
  /* __expr117 = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr117[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:103: ISUB */
  /* N_ZERO = ISUB(THREE, __expr117) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(__expr117[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:104: IADD */
  /* RANK = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:105: ISUB */
  /* NULLITY = ISUB(N_ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:107: ISUB */
  /* POS_CLAIM = ISUB(N_POS, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)N_POS[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:108: ISUB */
  /* NEG_CLAIM = ISUB(N_NEG, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)N_NEG[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:109: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:110: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/block-pivot-zero-diag-2-kernel:111: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(Dp1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(Dp2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(Dp3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(DET_P, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(Gc13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(Gc23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(Gc33, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(M13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(M23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(CONG_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(KCOL_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(ZDIAG_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(A_ZERO_FLAG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(N_POS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(N_NEG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[34], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[35], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[36], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[37], "wb"); if (!_fp) return 3;
    fwrite(DET_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[38], "wb"); if (!_fp) return 3;
    fwrite(POS_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[39], "wb"); if (!_fp) return 3;
    fwrite(NEG_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[40], "wb"); if (!_fp) return 3;
    fwrite(ZERO_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[41], "wb"); if (!_fp) return 3;
    fwrite(RANK_CLAIM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[42], "wb"); if (!_fp) return 3;
    fwrite(NULL_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
