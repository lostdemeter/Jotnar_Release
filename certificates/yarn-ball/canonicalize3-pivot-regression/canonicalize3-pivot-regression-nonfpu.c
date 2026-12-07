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
static int64_t *ONE; static int64_t ONE_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *THREE; static int64_t THREE_N;
static int64_t *EXPECT_PERM; static int64_t EXPECT_PERM_N;
static int64_t *DET_EXPECT; static int64_t DET_EXPECT_N;
static int64_t *K1E; static int64_t K1E_N;
static int64_t *K2E; static int64_t K2E_N;
static int64_t *K3E; static int64_t K3E_N;
static int64_t *EXPECT_POS; static int64_t EXPECT_POS_N;
static int64_t *EXPECT_NEG; static int64_t EXPECT_NEG_N;
static int64_t *EXPECT_ZERO; static int64_t EXPECT_ZERO_N;
static int64_t *EXPECT_RANK; static int64_t EXPECT_RANK_N;
static int64_t *EXPECT_NULL; static int64_t EXPECT_NULL_N;
static int64_t *PERM_CODE; static int64_t PERM_CODE_N;
static int64_t *Dp1; static int64_t Dp1_N;
static int64_t *Dp2; static int64_t Dp2_N;
static int64_t *Dp3; static int64_t Dp3_N;
static int64_t *GK1; static int64_t GK1_N;
static int64_t *GK2; static int64_t GK2_N;
static int64_t *GK3; static int64_t GK3_N;
static int64_t *CONG_SCORE; static int64_t CONG_SCORE_N;
static int64_t *KCOL_SCORE; static int64_t KCOL_SCORE_N;
static int64_t *DET_P; static int64_t DET_P_N;
static int64_t *N_POS; static int64_t N_POS_N;
static int64_t *N_NEG; static int64_t N_NEG_N;
static int64_t *N_ZERO; static int64_t N_ZERO_N;
static int64_t *RANK; static int64_t RANK_N;
static int64_t *NULLITY; static int64_t NULLITY_N;
static int64_t *PERM_CLAIM; static int64_t PERM_CLAIM_N;
static int64_t *POS_CLAIM; static int64_t POS_CLAIM_N;
static int64_t *NEG_CLAIM; static int64_t NEG_CLAIM_N;
static int64_t *ZERO_CLAIM; static int64_t ZERO_CLAIM_N;
static int64_t *RANK_CLAIM; static int64_t RANK_CLAIM_N;
static int64_t *NULL_CLAIM; static int64_t NULL_CLAIM_N;
static int64_t *DET_CLAIM; static int64_t DET_CLAIM_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *D2_1; int64_t D2_1_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *D2_2; int64_t D2_2_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *D2_3; int64_t D2_3_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *D2_4; int64_t D2_4_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *D2_5; int64_t D2_5_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *D2_6; int64_t D2_6_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *NZ1_1; int64_t NZ1_1_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *NZ2_1; int64_t NZ2_1_N;
static int64_t *V1; int64_t V1_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *NZ1_2; int64_t NZ1_2_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *NZ2_2; int64_t NZ2_2_N;
static int64_t *V2; int64_t V2_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *NZ1_3; int64_t NZ1_3_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *NZ2_3; int64_t NZ2_3_N;
static int64_t *V3; int64_t V3_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *NZ1_4; int64_t NZ1_4_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *NZ2_4; int64_t NZ2_4_N;
static int64_t *V4; int64_t V4_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *NZ1_5; int64_t NZ1_5_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *NZ2_5; int64_t NZ2_5_N;
static int64_t *V5; int64_t V5_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *NZ1_6; int64_t NZ1_6_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *NZ2_6; int64_t NZ2_6_N;
static int64_t *V6; int64_t V6_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *A11; int64_t A11_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *A12; int64_t A12_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *__expr35; int64_t __expr35_N;
static int64_t *__expr36; int64_t __expr36_N;
static int64_t *A13; int64_t A13_N;
static int64_t *__expr37; int64_t __expr37_N;
static int64_t *__expr38; int64_t __expr38_N;
static int64_t *__expr39; int64_t __expr39_N;
static int64_t *__expr40; int64_t __expr40_N;
static int64_t *A22; int64_t A22_N;
static int64_t *__expr41; int64_t __expr41_N;
static int64_t *__expr42; int64_t __expr42_N;
static int64_t *__expr43; int64_t __expr43_N;
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *A23; int64_t A23_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *A33; int64_t A33_N;
static int64_t *D1; int64_t D1_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *D2; int64_t D2_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *T1; int64_t T1_N;
static int64_t *__expr54; int64_t __expr54_N;
static int64_t *__expr55; int64_t __expr55_N;
static int64_t *__expr56; int64_t __expr56_N;
static int64_t *T2; int64_t T2_N;
static int64_t *__expr57; int64_t __expr57_N;
static int64_t *__expr58; int64_t __expr58_N;
static int64_t *__expr59; int64_t __expr59_N;
static int64_t *T3; int64_t T3_N;
static int64_t *__expr60; int64_t __expr60_N;
static int64_t *D3; int64_t D3_N;
static int64_t *__expr61; int64_t __expr61_N;
static int64_t *__expr62; int64_t __expr62_N;
static int64_t *Q; int64_t Q_N;
static int64_t *__expr63; int64_t __expr63_N;
static int64_t *__expr64; int64_t __expr64_N;
static int64_t *P13; int64_t P13_N;
static int64_t *__expr65; int64_t __expr65_N;
static int64_t *P23; int64_t P23_N;
static int64_t *P33; int64_t P33_N;
static int64_t *__expr66; int64_t __expr66_N;
static int64_t *__expr67; int64_t __expr67_N;
static int64_t *__expr68; int64_t __expr68_N;
static int64_t *__expr69; int64_t __expr69_N;
static int64_t *GC21; int64_t GC21_N;
static int64_t *__expr70; int64_t __expr70_N;
static int64_t *__expr71; int64_t __expr71_N;
static int64_t *GC22; int64_t GC22_N;
static int64_t *__expr72; int64_t __expr72_N;
static int64_t *__expr73; int64_t __expr73_N;
static int64_t *GC23; int64_t GC23_N;
static int64_t *__expr74; int64_t __expr74_N;
static int64_t *__expr75; int64_t __expr75_N;
static int64_t *__expr76; int64_t __expr76_N;
static int64_t *C22; int64_t C22_N;
static int64_t *__expr77; int64_t __expr77_N;
static int64_t *__expr78; int64_t __expr78_N;
static int64_t *__expr79; int64_t __expr79_N;
static int64_t *__expr80; int64_t __expr80_N;
static int64_t *GC31; int64_t GC31_N;
static int64_t *__expr81; int64_t __expr81_N;
static int64_t *__expr82; int64_t __expr82_N;
static int64_t *__expr83; int64_t __expr83_N;
static int64_t *__expr84; int64_t __expr84_N;
static int64_t *GC32; int64_t GC32_N;
static int64_t *__expr85; int64_t __expr85_N;
static int64_t *__expr86; int64_t __expr86_N;
static int64_t *__expr87; int64_t __expr87_N;
static int64_t *__expr88; int64_t __expr88_N;
static int64_t *GC33; int64_t GC33_N;
static int64_t *__expr89; int64_t __expr89_N;
static int64_t *__expr90; int64_t __expr90_N;
static int64_t *__expr91; int64_t __expr91_N;
static int64_t *C23; int64_t C23_N;
static int64_t *__expr92; int64_t __expr92_N;
static int64_t *__expr93; int64_t __expr93_N;
static int64_t *__expr94; int64_t __expr94_N;
static int64_t *__expr95; int64_t __expr95_N;
static int64_t *C33; int64_t C33_N;
static int64_t *d11; int64_t d11_N;
static int64_t *d12; int64_t d12_N;
static int64_t *d13; int64_t d13_N;
static int64_t *d22; int64_t d22_N;
static int64_t *d23; int64_t d23_N;
static int64_t *d33; int64_t d33_N;
static int64_t *__expr96; int64_t __expr96_N;
static int64_t *A11A; int64_t A11A_N;
static int64_t *__expr97; int64_t __expr97_N;
static int64_t *A12A; int64_t A12A_N;
static int64_t *__expr98; int64_t __expr98_N;
static int64_t *A13A; int64_t A13A_N;
static int64_t *__expr99; int64_t __expr99_N;
static int64_t *A22A; int64_t A22A_N;
static int64_t *__expr100; int64_t __expr100_N;
static int64_t *A23A; int64_t A23A_N;
static int64_t *__expr101; int64_t __expr101_N;
static int64_t *A33A; int64_t A33A_N;
static int64_t *__expr102; int64_t __expr102_N;
static int64_t *__expr103; int64_t __expr103_N;
static int64_t *__expr104; int64_t __expr104_N;
static int64_t *__expr105; int64_t __expr105_N;
static int64_t *__expr106; int64_t __expr106_N;
static int64_t *__expr107; int64_t __expr107_N;
static int64_t *__expr108; int64_t __expr108_N;
static int64_t *__expr109; int64_t __expr109_N;
static int64_t *__expr110; int64_t __expr110_N;
static int64_t *__expr111; int64_t __expr111_N;
static int64_t *__expr112; int64_t __expr112_N;
static int64_t *__expr113; int64_t __expr113_N;
static int64_t *__expr114; int64_t __expr114_N;
static int64_t *__expr115; int64_t __expr115_N;
static int64_t *__expr116; int64_t __expr116_N;
static int64_t *__expr117; int64_t __expr117_N;
static int64_t *__expr118; int64_t __expr118_N;
static int64_t *KC1; int64_t KC1_N;
static int64_t *__expr119; int64_t __expr119_N;
static int64_t *__expr120; int64_t __expr120_N;
static int64_t *__expr121; int64_t __expr121_N;
static int64_t *__expr122; int64_t __expr122_N;
static int64_t *__expr123; int64_t __expr123_N;
static int64_t *__expr124; int64_t __expr124_N;
static int64_t *__expr125; int64_t __expr125_N;
static int64_t *__expr126; int64_t __expr126_N;
static int64_t *__expr127; int64_t __expr127_N;
static int64_t *KC2; int64_t KC2_N;
static int64_t *__expr128; int64_t __expr128_N;
static int64_t *__expr129; int64_t __expr129_N;
static int64_t *__expr130; int64_t __expr130_N;
static int64_t *__expr131; int64_t __expr131_N;
static int64_t *__expr132; int64_t __expr132_N;
static int64_t *__expr133; int64_t __expr133_N;
static int64_t *__expr134; int64_t __expr134_N;
static int64_t *__expr135; int64_t __expr135_N;
static int64_t *__expr136; int64_t __expr136_N;
static int64_t *KC3; int64_t KC3_N;
static int64_t *__expr137; int64_t __expr137_N;
static int64_t *__expr138; int64_t __expr138_N;
static int64_t *__expr139; int64_t __expr139_N;
static int64_t *__expr140; int64_t __expr140_N;
static int64_t *__expr141; int64_t __expr141_N;
static int64_t *__expr142; int64_t __expr142_N;
static int64_t *__expr143; int64_t __expr143_N;
static int64_t *__expr144; int64_t __expr144_N;
static int64_t *__expr145; int64_t __expr145_N;
static int64_t *__expr146; int64_t __expr146_N;
static int64_t *__expr147; int64_t __expr147_N;
static int64_t *__expr148; int64_t __expr148_N;
static int64_t *kd1; int64_t kd1_N;
static int64_t *kd2; int64_t kd2_N;
static int64_t *kd3; int64_t kd3_N;
static int64_t *__expr149; int64_t __expr149_N;
static int64_t *K1A; int64_t K1A_N;
static int64_t *__expr150; int64_t __expr150_N;
static int64_t *K2A; int64_t K2A_N;
static int64_t *__expr151; int64_t __expr151_N;
static int64_t *K3A; int64_t K3A_N;
static int64_t *__expr152; int64_t __expr152_N;
static int64_t *__expr153; int64_t __expr153_N;
static int64_t *__expr154; int64_t __expr154_N;
static int64_t *__expr155; int64_t __expr155_N;
static int64_t *__expr156; int64_t __expr156_N;
static int64_t *__expr157; int64_t __expr157_N;
static int64_t *__expr158; int64_t __expr158_N;
static int64_t *__expr159; int64_t __expr159_N;
static int64_t *__expr160; int64_t __expr160_N;
static int64_t *__expr161; int64_t __expr161_N;
static int64_t *SIGN; int64_t SIGN_N;
static int64_t *__expr162; int64_t __expr162_N;
static int64_t *__expr163; int64_t __expr163_N;
static int64_t *S1P; int64_t S1P_N;
static int64_t *S1N; int64_t S1N_N;
static int64_t *S2P; int64_t S2P_N;
static int64_t *S2N; int64_t S2N_N;
static int64_t *S3P; int64_t S3P_N;
static int64_t *S3N; int64_t S3N_N;
static int64_t *__expr164; int64_t __expr164_N;
static int64_t *__expr165; int64_t __expr165_N;
static int64_t *__expr166; int64_t __expr166_N;
int main(int argc, char **argv) {
  if (argc != 42) return 9;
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
    fseek(_fp, 0, SEEK_END); ONE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ONE = malloc(ONE_N * sizeof(int64_t)); if (fread(ONE, 8, ONE_N, _fp) != (size_t)ONE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); THREE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    THREE = malloc(THREE_N * sizeof(int64_t)); if (fread(THREE, 8, THREE_N, _fp) != (size_t)THREE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_PERM_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_PERM = malloc(EXPECT_PERM_N * sizeof(int64_t)); if (fread(EXPECT_PERM, 8, EXPECT_PERM_N, _fp) != (size_t)EXPECT_PERM_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DET_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DET_EXPECT = malloc(DET_EXPECT_N * sizeof(int64_t)); if (fread(DET_EXPECT, 8, DET_EXPECT_N, _fp) != (size_t)DET_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K1E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K1E = malloc(K1E_N * sizeof(int64_t)); if (fread(K1E, 8, K1E_N, _fp) != (size_t)K1E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K2E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K2E = malloc(K2E_N * sizeof(int64_t)); if (fread(K2E, 8, K2E_N, _fp) != (size_t)K2E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); K3E_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    K3E = malloc(K3E_N * sizeof(int64_t)); if (fread(K3E, 8, K3E_N, _fp) != (size_t)K3E_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_POS_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_POS = malloc(EXPECT_POS_N * sizeof(int64_t)); if (fread(EXPECT_POS, 8, EXPECT_POS_N, _fp) != (size_t)EXPECT_POS_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NEG_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NEG = malloc(EXPECT_NEG_N * sizeof(int64_t)); if (fread(EXPECT_NEG, 8, EXPECT_NEG_N, _fp) != (size_t)EXPECT_NEG_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_ZERO = malloc(EXPECT_ZERO_N * sizeof(int64_t)); if (fread(EXPECT_ZERO, 8, EXPECT_ZERO_N, _fp) != (size_t)EXPECT_ZERO_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_RANK_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_RANK = malloc(EXPECT_RANK_N * sizeof(int64_t)); if (fread(EXPECT_RANK, 8, EXPECT_RANK_N, _fp) != (size_t)EXPECT_RANK_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_NULL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT_NULL = malloc(EXPECT_NULL_N * sizeof(int64_t)); if (fread(EXPECT_NULL, 8, EXPECT_NULL_N, _fp) != (size_t)EXPECT_NULL_N) return 2; fclose(_fp); }
  __expr1_N = (1); __expr1 = malloc((1) * sizeof(int64_t));
  __expr2_N = (1); __expr2 = malloc((1) * sizeof(int64_t));
  D2_1_N = (1); D2_1 = malloc((1) * sizeof(int64_t));
  __expr3_N = (1); __expr3 = malloc((1) * sizeof(int64_t));
  __expr4_N = (1); __expr4 = malloc((1) * sizeof(int64_t));
  D2_2_N = (1); D2_2 = malloc((1) * sizeof(int64_t));
  __expr5_N = (1); __expr5 = malloc((1) * sizeof(int64_t));
  __expr6_N = (1); __expr6 = malloc((1) * sizeof(int64_t));
  D2_3_N = (1); D2_3 = malloc((1) * sizeof(int64_t));
  __expr7_N = (1); __expr7 = malloc((1) * sizeof(int64_t));
  __expr8_N = (1); __expr8 = malloc((1) * sizeof(int64_t));
  D2_4_N = (1); D2_4 = malloc((1) * sizeof(int64_t));
  __expr9_N = (1); __expr9 = malloc((1) * sizeof(int64_t));
  __expr10_N = (1); __expr10 = malloc((1) * sizeof(int64_t));
  D2_5_N = (1); D2_5 = malloc((1) * sizeof(int64_t));
  __expr11_N = (1); __expr11 = malloc((1) * sizeof(int64_t));
  __expr12_N = (1); __expr12 = malloc((1) * sizeof(int64_t));
  D2_6_N = (1); D2_6 = malloc((1) * sizeof(int64_t));
  __expr13_N = (1); __expr13 = malloc((1) * sizeof(int64_t));
  NZ1_1_N = (1); NZ1_1 = malloc((1) * sizeof(int64_t));
  __expr14_N = (1); __expr14 = malloc((1) * sizeof(int64_t));
  NZ2_1_N = (1); NZ2_1 = malloc((1) * sizeof(int64_t));
  V1_N = (1); V1 = malloc((1) * sizeof(int64_t));
  __expr15_N = (1); __expr15 = malloc((1) * sizeof(int64_t));
  NZ1_2_N = (1); NZ1_2 = malloc((1) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  NZ2_2_N = (1); NZ2_2 = malloc((1) * sizeof(int64_t));
  V2_N = (1); V2 = malloc((1) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  NZ1_3_N = (1); NZ1_3 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  NZ2_3_N = (1); NZ2_3 = malloc((1) * sizeof(int64_t));
  V3_N = (1); V3 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  NZ1_4_N = (1); NZ1_4 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  NZ2_4_N = (1); NZ2_4 = malloc((1) * sizeof(int64_t));
  V4_N = (1); V4 = malloc((1) * sizeof(int64_t));
  __expr21_N = (1); __expr21 = malloc((1) * sizeof(int64_t));
  NZ1_5_N = (1); NZ1_5 = malloc((1) * sizeof(int64_t));
  __expr22_N = (1); __expr22 = malloc((1) * sizeof(int64_t));
  NZ2_5_N = (1); NZ2_5 = malloc((1) * sizeof(int64_t));
  V5_N = (1); V5 = malloc((1) * sizeof(int64_t));
  __expr23_N = (1); __expr23 = malloc((1) * sizeof(int64_t));
  NZ1_6_N = (1); NZ1_6 = malloc((1) * sizeof(int64_t));
  __expr24_N = (1); __expr24 = malloc((1) * sizeof(int64_t));
  NZ2_6_N = (1); NZ2_6 = malloc((1) * sizeof(int64_t));
  V6_N = (1); V6 = malloc((1) * sizeof(int64_t));
  __expr25_N = (1); __expr25 = malloc((1) * sizeof(int64_t));
  __expr26_N = (1); __expr26 = malloc((1) * sizeof(int64_t));
  __expr27_N = (1); __expr27 = malloc((1) * sizeof(int64_t));
  __expr28_N = (1); __expr28 = malloc((1) * sizeof(int64_t));
  A11_N = (1); A11 = malloc((1) * sizeof(int64_t));
  __expr29_N = (1); __expr29 = malloc((1) * sizeof(int64_t));
  __expr30_N = (1); __expr30 = malloc((1) * sizeof(int64_t));
  __expr31_N = (1); __expr31 = malloc((1) * sizeof(int64_t));
  __expr32_N = (1); __expr32 = malloc((1) * sizeof(int64_t));
  A12_N = (1); A12 = malloc((1) * sizeof(int64_t));
  __expr33_N = (1); __expr33 = malloc((1) * sizeof(int64_t));
  __expr34_N = (1); __expr34 = malloc((1) * sizeof(int64_t));
  __expr35_N = (1); __expr35 = malloc((1) * sizeof(int64_t));
  __expr36_N = (1); __expr36 = malloc((1) * sizeof(int64_t));
  A13_N = (1); A13 = malloc((1) * sizeof(int64_t));
  __expr37_N = (1); __expr37 = malloc((1) * sizeof(int64_t));
  __expr38_N = (1); __expr38 = malloc((1) * sizeof(int64_t));
  __expr39_N = (1); __expr39 = malloc((1) * sizeof(int64_t));
  __expr40_N = (1); __expr40 = malloc((1) * sizeof(int64_t));
  A22_N = (1); A22 = malloc((1) * sizeof(int64_t));
  __expr41_N = (1); __expr41 = malloc((1) * sizeof(int64_t));
  __expr42_N = (1); __expr42 = malloc((1) * sizeof(int64_t));
  __expr43_N = (1); __expr43 = malloc((1) * sizeof(int64_t));
  __expr44_N = (1); __expr44 = malloc((1) * sizeof(int64_t));
  A23_N = (1); A23 = malloc((1) * sizeof(int64_t));
  __expr45_N = (1); __expr45 = malloc((1) * sizeof(int64_t));
  __expr46_N = (1); __expr46 = malloc((1) * sizeof(int64_t));
  __expr47_N = (1); __expr47 = malloc((1) * sizeof(int64_t));
  __expr48_N = (1); __expr48 = malloc((1) * sizeof(int64_t));
  A33_N = (1); A33 = malloc((1) * sizeof(int64_t));
  D1_N = (1); D1 = malloc((1) * sizeof(int64_t));
  __expr49_N = (1); __expr49 = malloc((1) * sizeof(int64_t));
  __expr50_N = (1); __expr50 = malloc((1) * sizeof(int64_t));
  D2_N = (1); D2 = malloc((1) * sizeof(int64_t));
  __expr51_N = (1); __expr51 = malloc((1) * sizeof(int64_t));
  __expr52_N = (1); __expr52 = malloc((1) * sizeof(int64_t));
  __expr53_N = (1); __expr53 = malloc((1) * sizeof(int64_t));
  T1_N = (1); T1 = malloc((1) * sizeof(int64_t));
  __expr54_N = (1); __expr54 = malloc((1) * sizeof(int64_t));
  __expr55_N = (1); __expr55 = malloc((1) * sizeof(int64_t));
  __expr56_N = (1); __expr56 = malloc((1) * sizeof(int64_t));
  T2_N = (1); T2 = malloc((1) * sizeof(int64_t));
  __expr57_N = (1); __expr57 = malloc((1) * sizeof(int64_t));
  __expr58_N = (1); __expr58 = malloc((1) * sizeof(int64_t));
  __expr59_N = (1); __expr59 = malloc((1) * sizeof(int64_t));
  T3_N = (1); T3 = malloc((1) * sizeof(int64_t));
  __expr60_N = (1); __expr60 = malloc((1) * sizeof(int64_t));
  D3_N = (1); D3 = malloc((1) * sizeof(int64_t));
  __expr61_N = (1); __expr61 = malloc((1) * sizeof(int64_t));
  __expr62_N = (1); __expr62 = malloc((1) * sizeof(int64_t));
  Q_N = (1); Q = malloc((1) * sizeof(int64_t));
  __expr63_N = (1); __expr63 = malloc((1) * sizeof(int64_t));
  __expr64_N = (1); __expr64 = malloc((1) * sizeof(int64_t));
  P13_N = (1); P13 = malloc((1) * sizeof(int64_t));
  __expr65_N = (1); __expr65 = malloc((1) * sizeof(int64_t));
  P23_N = (1); P23 = malloc((1) * sizeof(int64_t));
  P33_N = (1); P33 = malloc((1) * sizeof(int64_t));
  __expr66_N = (1); __expr66 = malloc((1) * sizeof(int64_t));
  __expr67_N = (1); __expr67 = malloc((1) * sizeof(int64_t));
  __expr68_N = (1); __expr68 = malloc((1) * sizeof(int64_t));
  __expr69_N = (1); __expr69 = malloc((1) * sizeof(int64_t));
  GC21_N = (1); GC21 = malloc((1) * sizeof(int64_t));
  __expr70_N = (1); __expr70 = malloc((1) * sizeof(int64_t));
  __expr71_N = (1); __expr71 = malloc((1) * sizeof(int64_t));
  GC22_N = (1); GC22 = malloc((1) * sizeof(int64_t));
  __expr72_N = (1); __expr72 = malloc((1) * sizeof(int64_t));
  __expr73_N = (1); __expr73 = malloc((1) * sizeof(int64_t));
  GC23_N = (1); GC23 = malloc((1) * sizeof(int64_t));
  __expr74_N = (1); __expr74 = malloc((1) * sizeof(int64_t));
  __expr75_N = (1); __expr75 = malloc((1) * sizeof(int64_t));
  __expr76_N = (1); __expr76 = malloc((1) * sizeof(int64_t));
  C22_N = (1); C22 = malloc((1) * sizeof(int64_t));
  __expr77_N = (1); __expr77 = malloc((1) * sizeof(int64_t));
  __expr78_N = (1); __expr78 = malloc((1) * sizeof(int64_t));
  __expr79_N = (1); __expr79 = malloc((1) * sizeof(int64_t));
  __expr80_N = (1); __expr80 = malloc((1) * sizeof(int64_t));
  GC31_N = (1); GC31 = malloc((1) * sizeof(int64_t));
  __expr81_N = (1); __expr81 = malloc((1) * sizeof(int64_t));
  __expr82_N = (1); __expr82 = malloc((1) * sizeof(int64_t));
  __expr83_N = (1); __expr83 = malloc((1) * sizeof(int64_t));
  __expr84_N = (1); __expr84 = malloc((1) * sizeof(int64_t));
  GC32_N = (1); GC32 = malloc((1) * sizeof(int64_t));
  __expr85_N = (1); __expr85 = malloc((1) * sizeof(int64_t));
  __expr86_N = (1); __expr86 = malloc((1) * sizeof(int64_t));
  __expr87_N = (1); __expr87 = malloc((1) * sizeof(int64_t));
  __expr88_N = (1); __expr88 = malloc((1) * sizeof(int64_t));
  GC33_N = (1); GC33 = malloc((1) * sizeof(int64_t));
  __expr89_N = (1); __expr89 = malloc((1) * sizeof(int64_t));
  __expr90_N = (1); __expr90 = malloc((1) * sizeof(int64_t));
  __expr91_N = (1); __expr91 = malloc((1) * sizeof(int64_t));
  C23_N = (1); C23 = malloc((1) * sizeof(int64_t));
  __expr92_N = (1); __expr92 = malloc((1) * sizeof(int64_t));
  __expr93_N = (1); __expr93 = malloc((1) * sizeof(int64_t));
  __expr94_N = (1); __expr94 = malloc((1) * sizeof(int64_t));
  __expr95_N = (1); __expr95 = malloc((1) * sizeof(int64_t));
  C33_N = (1); C33 = malloc((1) * sizeof(int64_t));
  d11_N = (1); d11 = malloc((1) * sizeof(int64_t));
  d12_N = (1); d12 = malloc((1) * sizeof(int64_t));
  d13_N = (1); d13 = malloc((1) * sizeof(int64_t));
  d22_N = (1); d22 = malloc((1) * sizeof(int64_t));
  d23_N = (1); d23 = malloc((1) * sizeof(int64_t));
  d33_N = (1); d33 = malloc((1) * sizeof(int64_t));
  __expr96_N = (1); __expr96 = malloc((1) * sizeof(int64_t));
  A11A_N = (1); A11A = malloc((1) * sizeof(int64_t));
  __expr97_N = (1); __expr97 = malloc((1) * sizeof(int64_t));
  A12A_N = (1); A12A = malloc((1) * sizeof(int64_t));
  __expr98_N = (1); __expr98 = malloc((1) * sizeof(int64_t));
  A13A_N = (1); A13A = malloc((1) * sizeof(int64_t));
  __expr99_N = (1); __expr99 = malloc((1) * sizeof(int64_t));
  A22A_N = (1); A22A = malloc((1) * sizeof(int64_t));
  __expr100_N = (1); __expr100 = malloc((1) * sizeof(int64_t));
  A23A_N = (1); A23A = malloc((1) * sizeof(int64_t));
  __expr101_N = (1); __expr101 = malloc((1) * sizeof(int64_t));
  A33A_N = (1); A33A = malloc((1) * sizeof(int64_t));
  __expr102_N = (1); __expr102 = malloc((1) * sizeof(int64_t));
  __expr103_N = (1); __expr103 = malloc((1) * sizeof(int64_t));
  __expr104_N = (1); __expr104 = malloc((1) * sizeof(int64_t));
  __expr105_N = (1); __expr105 = malloc((1) * sizeof(int64_t));
  __expr106_N = (1); __expr106 = malloc((1) * sizeof(int64_t));
  __expr107_N = (1); __expr107 = malloc((1) * sizeof(int64_t));
  __expr108_N = (1); __expr108 = malloc((1) * sizeof(int64_t));
  __expr109_N = (1); __expr109 = malloc((1) * sizeof(int64_t));
  __expr110_N = (1); __expr110 = malloc((1) * sizeof(int64_t));
  __expr111_N = (1); __expr111 = malloc((1) * sizeof(int64_t));
  __expr112_N = (1); __expr112 = malloc((1) * sizeof(int64_t));
  __expr113_N = (1); __expr113 = malloc((1) * sizeof(int64_t));
  __expr114_N = (1); __expr114 = malloc((1) * sizeof(int64_t));
  __expr115_N = (1); __expr115 = malloc((1) * sizeof(int64_t));
  __expr116_N = (1); __expr116 = malloc((1) * sizeof(int64_t));
  __expr117_N = (1); __expr117 = malloc((1) * sizeof(int64_t));
  __expr118_N = (1); __expr118 = malloc((1) * sizeof(int64_t));
  KC1_N = (1); KC1 = malloc((1) * sizeof(int64_t));
  __expr119_N = (1); __expr119 = malloc((1) * sizeof(int64_t));
  __expr120_N = (1); __expr120 = malloc((1) * sizeof(int64_t));
  __expr121_N = (1); __expr121 = malloc((1) * sizeof(int64_t));
  __expr122_N = (1); __expr122 = malloc((1) * sizeof(int64_t));
  __expr123_N = (1); __expr123 = malloc((1) * sizeof(int64_t));
  __expr124_N = (1); __expr124 = malloc((1) * sizeof(int64_t));
  __expr125_N = (1); __expr125 = malloc((1) * sizeof(int64_t));
  __expr126_N = (1); __expr126 = malloc((1) * sizeof(int64_t));
  __expr127_N = (1); __expr127 = malloc((1) * sizeof(int64_t));
  KC2_N = (1); KC2 = malloc((1) * sizeof(int64_t));
  __expr128_N = (1); __expr128 = malloc((1) * sizeof(int64_t));
  __expr129_N = (1); __expr129 = malloc((1) * sizeof(int64_t));
  __expr130_N = (1); __expr130 = malloc((1) * sizeof(int64_t));
  __expr131_N = (1); __expr131 = malloc((1) * sizeof(int64_t));
  __expr132_N = (1); __expr132 = malloc((1) * sizeof(int64_t));
  __expr133_N = (1); __expr133 = malloc((1) * sizeof(int64_t));
  __expr134_N = (1); __expr134 = malloc((1) * sizeof(int64_t));
  __expr135_N = (1); __expr135 = malloc((1) * sizeof(int64_t));
  __expr136_N = (1); __expr136 = malloc((1) * sizeof(int64_t));
  KC3_N = (1); KC3 = malloc((1) * sizeof(int64_t));
  __expr137_N = (1); __expr137 = malloc((1) * sizeof(int64_t));
  __expr138_N = (1); __expr138 = malloc((1) * sizeof(int64_t));
  __expr139_N = (1); __expr139 = malloc((1) * sizeof(int64_t));
  __expr140_N = (1); __expr140 = malloc((1) * sizeof(int64_t));
  __expr141_N = (1); __expr141 = malloc((1) * sizeof(int64_t));
  __expr142_N = (1); __expr142 = malloc((1) * sizeof(int64_t));
  __expr143_N = (1); __expr143 = malloc((1) * sizeof(int64_t));
  __expr144_N = (1); __expr144 = malloc((1) * sizeof(int64_t));
  __expr145_N = (1); __expr145 = malloc((1) * sizeof(int64_t));
  __expr146_N = (1); __expr146 = malloc((1) * sizeof(int64_t));
  __expr147_N = (1); __expr147 = malloc((1) * sizeof(int64_t));
  __expr148_N = (1); __expr148 = malloc((1) * sizeof(int64_t));
  kd1_N = (1); kd1 = malloc((1) * sizeof(int64_t));
  kd2_N = (1); kd2 = malloc((1) * sizeof(int64_t));
  kd3_N = (1); kd3 = malloc((1) * sizeof(int64_t));
  __expr149_N = (1); __expr149 = malloc((1) * sizeof(int64_t));
  K1A_N = (1); K1A = malloc((1) * sizeof(int64_t));
  __expr150_N = (1); __expr150 = malloc((1) * sizeof(int64_t));
  K2A_N = (1); K2A = malloc((1) * sizeof(int64_t));
  __expr151_N = (1); __expr151 = malloc((1) * sizeof(int64_t));
  K3A_N = (1); K3A = malloc((1) * sizeof(int64_t));
  __expr152_N = (1); __expr152 = malloc((1) * sizeof(int64_t));
  __expr153_N = (1); __expr153 = malloc((1) * sizeof(int64_t));
  __expr154_N = (1); __expr154 = malloc((1) * sizeof(int64_t));
  __expr155_N = (1); __expr155 = malloc((1) * sizeof(int64_t));
  __expr156_N = (1); __expr156 = malloc((1) * sizeof(int64_t));
  __expr157_N = (1); __expr157 = malloc((1) * sizeof(int64_t));
  __expr158_N = (1); __expr158 = malloc((1) * sizeof(int64_t));
  __expr159_N = (1); __expr159 = malloc((1) * sizeof(int64_t));
  __expr160_N = (1); __expr160 = malloc((1) * sizeof(int64_t));
  __expr161_N = (1); __expr161 = malloc((1) * sizeof(int64_t));
  SIGN_N = (1); SIGN = malloc((1) * sizeof(int64_t));
  __expr162_N = (1); __expr162 = malloc((1) * sizeof(int64_t));
  __expr163_N = (1); __expr163 = malloc((1) * sizeof(int64_t));
  S1P_N = (1); S1P = malloc((1) * sizeof(int64_t));
  S1N_N = (1); S1N = malloc((1) * sizeof(int64_t));
  S2P_N = (1); S2P = malloc((1) * sizeof(int64_t));
  S2N_N = (1); S2N = malloc((1) * sizeof(int64_t));
  S3P_N = (1); S3P = malloc((1) * sizeof(int64_t));
  S3N_N = (1); S3N = malloc((1) * sizeof(int64_t));
  __expr164_N = (1); __expr164 = malloc((1) * sizeof(int64_t));
  __expr165_N = (1); __expr165 = malloc((1) * sizeof(int64_t));
  __expr166_N = (1); __expr166 = malloc((1) * sizeof(int64_t));
  PERM_CODE_N = (1); PERM_CODE = malloc((1) * sizeof(int64_t));
  Dp1_N = (1); Dp1 = malloc((1) * sizeof(int64_t));
  Dp2_N = (1); Dp2 = malloc((1) * sizeof(int64_t));
  Dp3_N = (1); Dp3 = malloc((1) * sizeof(int64_t));
  GK1_N = (1); GK1 = malloc((1) * sizeof(int64_t));
  GK2_N = (1); GK2 = malloc((1) * sizeof(int64_t));
  GK3_N = (1); GK3 = malloc((1) * sizeof(int64_t));
  CONG_SCORE_N = (1); CONG_SCORE = malloc((1) * sizeof(int64_t));
  KCOL_SCORE_N = (1); KCOL_SCORE = malloc((1) * sizeof(int64_t));
  DET_P_N = (1); DET_P = malloc((1) * sizeof(int64_t));
  N_POS_N = (1); N_POS = malloc((1) * sizeof(int64_t));
  N_NEG_N = (1); N_NEG = malloc((1) * sizeof(int64_t));
  N_ZERO_N = (1); N_ZERO = malloc((1) * sizeof(int64_t));
  RANK_N = (1); RANK = malloc((1) * sizeof(int64_t));
  NULLITY_N = (1); NULLITY = malloc((1) * sizeof(int64_t));
  PERM_CLAIM_N = (1); PERM_CLAIM = malloc((1) * sizeof(int64_t));
  POS_CLAIM_N = (1); POS_CLAIM = malloc((1) * sizeof(int64_t));
  NEG_CLAIM_N = (1); NEG_CLAIM = malloc((1) * sizeof(int64_t));
  ZERO_CLAIM_N = (1); ZERO_CLAIM = malloc((1) * sizeof(int64_t));
  RANK_CLAIM_N = (1); RANK_CLAIM = malloc((1) * sizeof(int64_t));
  NULL_CLAIM_N = (1); NULL_CLAIM = malloc((1) * sizeof(int64_t));
  DET_CLAIM_N = (1); DET_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:22: IMUL */
  /* __expr1 = IMUL(G11, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:22: IMUL */
  /* __expr2 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:22: ISUB */
  /* D2_1 = ISUB(__expr1, __expr2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_1[e_i] = (int64_t)((uint64_t)__expr1[e_i] - (uint64_t)(__expr2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:24: IMUL */
  /* __expr3 = IMUL(G11, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:24: IMUL */
  /* __expr4 = IMUL(G13, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:24: ISUB */
  /* D2_2 = ISUB(__expr3, __expr4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_2[e_i] = (int64_t)((uint64_t)__expr3[e_i] - (uint64_t)(__expr4[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:26: IMUL */
  /* __expr5 = IMUL(G22, G11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:26: IMUL */
  /* __expr6 = IMUL(G12, G12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(G12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:26: ISUB */
  /* D2_3 = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_3[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:28: IMUL */
  /* __expr7 = IMUL(G22, G33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(G33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:28: IMUL */
  /* __expr8 = IMUL(G23, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:28: ISUB */
  /* D2_4 = ISUB(__expr7, __expr8) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_4[e_i] = (int64_t)((uint64_t)__expr7[e_i] - (uint64_t)(__expr8[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:30: IMUL */
  /* __expr9 = IMUL(G33, G11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(G11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:30: IMUL */
  /* __expr10 = IMUL(G13, G13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(G13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:30: ISUB */
  /* D2_5 = ISUB(__expr9, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_5[e_i] = (int64_t)((uint64_t)__expr9[e_i] - (uint64_t)(__expr10[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:32: IMUL */
  /* __expr11 = IMUL(G33, G22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(G22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:32: IMUL */
  /* __expr12 = IMUL(G23, G23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(G23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:32: ISUB */
  /* D2_6 = ISUB(__expr11, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2_6[e_i] = (int64_t)((uint64_t)__expr11[e_i] - (uint64_t)(__expr12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:34: IEQ */
  /* __expr13 = IEQ(G11, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr13[e_i] = (int64_t)((G11[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:34: ISUB */
  /* NZ1_1 = ISUB(ONE, __expr13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_1[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:35: IEQ */
  /* __expr14 = IEQ(D2_1, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr14[e_i] = (int64_t)((D2_1[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:35: ISUB */
  /* NZ2_1 = ISUB(ONE, __expr14) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_1[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr14[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:36: IMUL */
  /* V1 = IMUL(NZ1_1, NZ2_1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V1[e_i] = (int64_t)((uint64_t)NZ1_1[e_i] * (uint64_t)(NZ2_1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:37: IEQ */
  /* __expr15 = IEQ(G11, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr15[e_i] = (int64_t)((G11[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:37: ISUB */
  /* NZ1_2 = ISUB(ONE, __expr15) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_2[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr15[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:38: IEQ */
  /* __expr16 = IEQ(D2_2, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr16[e_i] = (int64_t)((D2_2[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:38: ISUB */
  /* NZ2_2 = ISUB(ONE, __expr16) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_2[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr16[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:39: IMUL */
  /* V2 = IMUL(NZ1_2, NZ2_2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V2[e_i] = (int64_t)((uint64_t)NZ1_2[e_i] * (uint64_t)(NZ2_2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:40: IEQ */
  /* __expr17 = IEQ(G22, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr17[e_i] = (int64_t)((G22[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:40: ISUB */
  /* NZ1_3 = ISUB(ONE, __expr17) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_3[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr17[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:41: IEQ */
  /* __expr18 = IEQ(D2_3, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr18[e_i] = (int64_t)((D2_3[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:41: ISUB */
  /* NZ2_3 = ISUB(ONE, __expr18) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_3[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr18[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:42: IMUL */
  /* V3 = IMUL(NZ1_3, NZ2_3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V3[e_i] = (int64_t)((uint64_t)NZ1_3[e_i] * (uint64_t)(NZ2_3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:43: IEQ */
  /* __expr19 = IEQ(G22, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr19[e_i] = (int64_t)((G22[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:43: ISUB */
  /* NZ1_4 = ISUB(ONE, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_4[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr19[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:44: IEQ */
  /* __expr20 = IEQ(D2_4, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr20[e_i] = (int64_t)((D2_4[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:44: ISUB */
  /* NZ2_4 = ISUB(ONE, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_4[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr20[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:45: IMUL */
  /* V4 = IMUL(NZ1_4, NZ2_4) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V4[e_i] = (int64_t)((uint64_t)NZ1_4[e_i] * (uint64_t)(NZ2_4[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:46: IEQ */
  /* __expr21 = IEQ(G33, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr21[e_i] = (int64_t)((G33[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:46: ISUB */
  /* NZ1_5 = ISUB(ONE, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_5[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:47: IEQ */
  /* __expr22 = IEQ(D2_5, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr22[e_i] = (int64_t)((D2_5[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:47: ISUB */
  /* NZ2_5 = ISUB(ONE, __expr22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_5[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:48: IMUL */
  /* V5 = IMUL(NZ1_5, NZ2_5) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V5[e_i] = (int64_t)((uint64_t)NZ1_5[e_i] * (uint64_t)(NZ2_5[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:49: IEQ */
  /* __expr23 = IEQ(G33, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr23[e_i] = (int64_t)((G33[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:49: ISUB */
  /* NZ1_6 = ISUB(ONE, __expr23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ1_6[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:50: IEQ */
  /* __expr24 = IEQ(D2_6, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr24[e_i] = (int64_t)((D2_6[e_i]) == (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:50: ISUB */
  /* NZ2_6 = ISUB(ONE, __expr24) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NZ2_6[e_i] = (int64_t)((uint64_t)ONE[e_i] - (uint64_t)(__expr24[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:51: IMUL */
  /* V6 = IMUL(NZ1_6, NZ2_6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    V6[e_i] = (int64_t)((uint64_t)NZ1_6[e_i] * (uint64_t)(NZ2_6[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:53: ISELECT */
  /* __expr25 = ISELECT(V5, G33, G33) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr25[e_i] = (V5[e_i] != 0) ? (G33[0]) : (G33[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:53: ISELECT */
  /* __expr26 = ISELECT(V4, G22, __expr25) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr26[e_i] = (V4[e_i] != 0) ? (G22[0]) : (__expr25[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:53: ISELECT */
  /* __expr27 = ISELECT(V3, G22, __expr26) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr27[e_i] = (V3[e_i] != 0) ? (G22[0]) : (__expr26[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:53: ISELECT */
  /* __expr28 = ISELECT(V2, G11, __expr27) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr28[e_i] = (V2[e_i] != 0) ? (G11[0]) : (__expr27[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:53: ISELECT */
  /* A11 = ISELECT(V1, G11, __expr28) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A11[e_i] = (V1[e_i] != 0) ? (G11[0]) : (__expr28[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:54: ISELECT */
  /* __expr29 = ISELECT(V5, G13, G23) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr29[e_i] = (V5[e_i] != 0) ? (G13[0]) : (G23[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:54: ISELECT */
  /* __expr30 = ISELECT(V4, G23, __expr29) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr30[e_i] = (V4[e_i] != 0) ? (G23[0]) : (__expr29[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:54: ISELECT */
  /* __expr31 = ISELECT(V3, G12, __expr30) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr31[e_i] = (V3[e_i] != 0) ? (G12[0]) : (__expr30[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:54: ISELECT */
  /* __expr32 = ISELECT(V2, G13, __expr31) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr32[e_i] = (V2[e_i] != 0) ? (G13[0]) : (__expr31[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:54: ISELECT */
  /* A12 = ISELECT(V1, G12, __expr32) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A12[e_i] = (V1[e_i] != 0) ? (G12[0]) : (__expr32[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:55: ISELECT */
  /* __expr33 = ISELECT(V5, G23, G13) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr33[e_i] = (V5[e_i] != 0) ? (G23[0]) : (G13[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:55: ISELECT */
  /* __expr34 = ISELECT(V4, G12, __expr33) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr34[e_i] = (V4[e_i] != 0) ? (G12[0]) : (__expr33[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:55: ISELECT */
  /* __expr35 = ISELECT(V3, G23, __expr34) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr35[e_i] = (V3[e_i] != 0) ? (G23[0]) : (__expr34[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:55: ISELECT */
  /* __expr36 = ISELECT(V2, G12, __expr35) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr36[e_i] = (V2[e_i] != 0) ? (G12[0]) : (__expr35[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:55: ISELECT */
  /* A13 = ISELECT(V1, G13, __expr36) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A13[e_i] = (V1[e_i] != 0) ? (G13[0]) : (__expr36[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:56: ISELECT */
  /* __expr37 = ISELECT(V5, G11, G22) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr37[e_i] = (V5[e_i] != 0) ? (G11[0]) : (G22[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:56: ISELECT */
  /* __expr38 = ISELECT(V4, G33, __expr37) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr38[e_i] = (V4[e_i] != 0) ? (G33[0]) : (__expr37[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:56: ISELECT */
  /* __expr39 = ISELECT(V3, G11, __expr38) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr39[e_i] = (V3[e_i] != 0) ? (G11[0]) : (__expr38[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:56: ISELECT */
  /* __expr40 = ISELECT(V2, G33, __expr39) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr40[e_i] = (V2[e_i] != 0) ? (G33[0]) : (__expr39[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:56: ISELECT */
  /* A22 = ISELECT(V1, G22, __expr40) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A22[e_i] = (V1[e_i] != 0) ? (G22[0]) : (__expr40[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:57: ISELECT */
  /* __expr41 = ISELECT(V5, G12, G12) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr41[e_i] = (V5[e_i] != 0) ? (G12[0]) : (G12[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:57: ISELECT */
  /* __expr42 = ISELECT(V4, G13, __expr41) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr42[e_i] = (V4[e_i] != 0) ? (G13[0]) : (__expr41[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:57: ISELECT */
  /* __expr43 = ISELECT(V3, G13, __expr42) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr43[e_i] = (V3[e_i] != 0) ? (G13[0]) : (__expr42[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:57: ISELECT */
  /* __expr44 = ISELECT(V2, G23, __expr43) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr44[e_i] = (V2[e_i] != 0) ? (G23[0]) : (__expr43[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:57: ISELECT */
  /* A23 = ISELECT(V1, G23, __expr44) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A23[e_i] = (V1[e_i] != 0) ? (G23[0]) : (__expr44[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:58: ISELECT */
  /* __expr45 = ISELECT(V5, G22, G11) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr45[e_i] = (V5[e_i] != 0) ? (G22[0]) : (G11[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:58: ISELECT */
  /* __expr46 = ISELECT(V4, G11, __expr45) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr46[e_i] = (V4[e_i] != 0) ? (G11[0]) : (__expr45[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:58: ISELECT */
  /* __expr47 = ISELECT(V3, G33, __expr46) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr47[e_i] = (V3[e_i] != 0) ? (G33[0]) : (__expr46[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:58: ISELECT */
  /* __expr48 = ISELECT(V2, G22, __expr47) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr48[e_i] = (V2[e_i] != 0) ? (G22[0]) : (__expr47[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:58: ISELECT */
  /* A33 = ISELECT(V1, G33, __expr48) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    A33[e_i] = (V1[e_i] != 0) ? (G33[0]) : (__expr48[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:60: ISUB */
  /* D1 = ISUB(A11, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D1[e_i] = (int64_t)((uint64_t)A11[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:61: IMUL */
  /* __expr49 = IMUL(A11, A22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)A11[e_i] * (uint64_t)(A22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:61: IMUL */
  /* __expr50 = IMUL(A12, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:61: ISUB */
  /* D2 = ISUB(__expr49, __expr50) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D2[e_i] = (int64_t)((uint64_t)__expr49[e_i] - (uint64_t)(__expr50[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:62: IMUL */
  /* __expr51 = IMUL(A22, A33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)A22[e_i] * (uint64_t)(A33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:62: IMUL */
  /* __expr52 = IMUL(A23, A23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(A23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:62: ISUB */
  /* __expr53 = ISUB(__expr51, __expr52) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)__expr51[e_i] - (uint64_t)(__expr52[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:62: IMUL */
  /* T1 = IMUL(A11, __expr53) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T1[e_i] = (int64_t)((uint64_t)A11[e_i] * (uint64_t)(__expr53[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:63: IMUL */
  /* __expr54 = IMUL(A12, A33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(A33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:63: IMUL */
  /* __expr55 = IMUL(A23, A13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr55[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(A13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:63: ISUB */
  /* __expr56 = ISUB(__expr54, __expr55) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr56[e_i] = (int64_t)((uint64_t)__expr54[e_i] - (uint64_t)(__expr55[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:63: IMUL */
  /* T2 = IMUL(A12, __expr56) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T2[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(__expr56[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:64: IMUL */
  /* __expr57 = IMUL(A12, A23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr57[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(A23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:64: IMUL */
  /* __expr58 = IMUL(A22, A13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr58[e_i] = (int64_t)((uint64_t)A22[e_i] * (uint64_t)(A13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:64: ISUB */
  /* __expr59 = ISUB(__expr57, __expr58) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr59[e_i] = (int64_t)((uint64_t)__expr57[e_i] - (uint64_t)(__expr58[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:64: IMUL */
  /* T3 = IMUL(A13, __expr59) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    T3[e_i] = (int64_t)((uint64_t)A13[e_i] * (uint64_t)(__expr59[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:65: IADD */
  /* __expr60 = IADD(T1, T3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr60[e_i] = (int64_t)((uint64_t)T1[e_i] + (uint64_t)(T3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:65: ISUB */
  /* D3 = ISUB(__expr60, T2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    D3[e_i] = (int64_t)((uint64_t)__expr60[e_i] - (uint64_t)(T2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:67: IMUL */
  /* __expr61 = IMUL(A23, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr61[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:67: IMUL */
  /* __expr62 = IMUL(A12, A13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr62[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(A13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:67: ISUB */
  /* Q = ISUB(__expr61, __expr62) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Q[e_i] = (int64_t)((uint64_t)__expr61[e_i] - (uint64_t)(__expr62[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:68: IMUL */
  /* __expr63 = IMUL(A12, Q) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr63[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(Q[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:68: IMUL */
  /* __expr64 = IMUL(A13, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr64[e_i] = (int64_t)((uint64_t)A13[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:68: ISUB */
  /* P13 = ISUB(__expr63, __expr64) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P13[e_i] = (int64_t)((uint64_t)__expr63[e_i] - (uint64_t)(__expr64[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:69: IMUL */
  /* __expr65 = IMUL(Q, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr65[e_i] = (int64_t)((uint64_t)Q[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:69: ISUB */
  /* P23 = ISUB(ZERO, __expr65) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P23[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(__expr65[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:70: IMUL */
  /* P33 = IMUL(D1, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    P33[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:72: ISUB */
  /* Dp1 = ISUB(D1, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp1[e_i] = (int64_t)((uint64_t)D1[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:73: IMUL */
  /* Dp2 = IMUL(D1, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp2[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:74: IMUL */
  /* __expr66 = IMUL(D1, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr66[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:74: IMUL */
  /* __expr67 = IMUL(D2, D3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr67[e_i] = (int64_t)((uint64_t)D2[e_i] * (uint64_t)(D3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:74: IMUL */
  /* Dp3 = IMUL(__expr66, __expr67) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    Dp3[e_i] = (int64_t)((uint64_t)__expr66[e_i] * (uint64_t)(__expr67[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:76: IMUL */
  /* __expr68 = IMUL(A12, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr68[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:76: IMUL */
  /* __expr69 = IMUL(A11, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr69[e_i] = (int64_t)((uint64_t)A11[e_i] * (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:76: ISUB */
  /* GC21 = ISUB(__expr68, __expr69) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC21[e_i] = (int64_t)((uint64_t)__expr68[e_i] - (uint64_t)(__expr69[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:77: IMUL */
  /* __expr70 = IMUL(A22, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr70[e_i] = (int64_t)((uint64_t)A22[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:77: IMUL */
  /* __expr71 = IMUL(A12, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr71[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:77: ISUB */
  /* GC22 = ISUB(__expr70, __expr71) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC22[e_i] = (int64_t)((uint64_t)__expr70[e_i] - (uint64_t)(__expr71[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:78: IMUL */
  /* __expr72 = IMUL(A23, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr72[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:78: IMUL */
  /* __expr73 = IMUL(A13, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr73[e_i] = (int64_t)((uint64_t)A13[e_i] * (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:78: ISUB */
  /* GC23 = ISUB(__expr72, __expr73) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC23[e_i] = (int64_t)((uint64_t)__expr72[e_i] - (uint64_t)(__expr73[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:79: ISUB */
  /* __expr74 = ISUB(ZERO, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr74[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:79: IMUL */
  /* __expr75 = IMUL(__expr74, GC21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr75[e_i] = (int64_t)((uint64_t)__expr74[e_i] * (uint64_t)(GC21[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:79: IMUL */
  /* __expr76 = IMUL(D1, GC22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr76[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(GC22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:79: IADD */
  /* C22 = IADD(__expr75, __expr76) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C22[e_i] = (int64_t)((uint64_t)__expr75[e_i] + (uint64_t)(__expr76[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:81: IMUL */
  /* __expr77 = IMUL(A11, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr77[e_i] = (int64_t)((uint64_t)A11[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:81: IMUL */
  /* __expr78 = IMUL(A12, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr78[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:81: IMUL */
  /* __expr79 = IMUL(A13, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr79[e_i] = (int64_t)((uint64_t)A13[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:81: IADD */
  /* __expr80 = IADD(__expr78, __expr79) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr80[e_i] = (int64_t)((uint64_t)__expr78[e_i] + (uint64_t)(__expr79[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:81: IADD */
  /* GC31 = IADD(__expr77, __expr80) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC31[e_i] = (int64_t)((uint64_t)__expr77[e_i] + (uint64_t)(__expr80[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:82: IMUL */
  /* __expr81 = IMUL(A12, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr81[e_i] = (int64_t)((uint64_t)A12[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:82: IMUL */
  /* __expr82 = IMUL(A22, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr82[e_i] = (int64_t)((uint64_t)A22[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:82: IMUL */
  /* __expr83 = IMUL(A23, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr83[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:82: IADD */
  /* __expr84 = IADD(__expr82, __expr83) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr84[e_i] = (int64_t)((uint64_t)__expr82[e_i] + (uint64_t)(__expr83[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:82: IADD */
  /* GC32 = IADD(__expr81, __expr84) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC32[e_i] = (int64_t)((uint64_t)__expr81[e_i] + (uint64_t)(__expr84[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:83: IMUL */
  /* __expr85 = IMUL(A13, P13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr85[e_i] = (int64_t)((uint64_t)A13[e_i] * (uint64_t)(P13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:83: IMUL */
  /* __expr86 = IMUL(A23, P23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr86[e_i] = (int64_t)((uint64_t)A23[e_i] * (uint64_t)(P23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:83: IMUL */
  /* __expr87 = IMUL(A33, P33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr87[e_i] = (int64_t)((uint64_t)A33[e_i] * (uint64_t)(P33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:83: IADD */
  /* __expr88 = IADD(__expr86, __expr87) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr88[e_i] = (int64_t)((uint64_t)__expr86[e_i] + (uint64_t)(__expr87[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:83: IADD */
  /* GC33 = IADD(__expr85, __expr88) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GC33[e_i] = (int64_t)((uint64_t)__expr85[e_i] + (uint64_t)(__expr88[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:84: ISUB */
  /* __expr89 = ISUB(ZERO, A12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr89[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(A12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:84: IMUL */
  /* __expr90 = IMUL(__expr89, GC31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr90[e_i] = (int64_t)((uint64_t)__expr89[e_i] * (uint64_t)(GC31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:84: IMUL */
  /* __expr91 = IMUL(D1, GC32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr91[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(GC32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:84: IADD */
  /* C23 = IADD(__expr90, __expr91) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C23[e_i] = (int64_t)((uint64_t)__expr90[e_i] + (uint64_t)(__expr91[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:85: IMUL */
  /* __expr92 = IMUL(P13, GC31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr92[e_i] = (int64_t)((uint64_t)P13[e_i] * (uint64_t)(GC31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:85: IMUL */
  /* __expr93 = IMUL(P23, GC32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr93[e_i] = (int64_t)((uint64_t)P23[e_i] * (uint64_t)(GC32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:85: IMUL */
  /* __expr94 = IMUL(P33, GC33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr94[e_i] = (int64_t)((uint64_t)P33[e_i] * (uint64_t)(GC33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:85: IADD */
  /* __expr95 = IADD(__expr93, __expr94) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr95[e_i] = (int64_t)((uint64_t)__expr93[e_i] + (uint64_t)(__expr94[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:85: IADD */
  /* C33 = IADD(__expr92, __expr95) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    C33[e_i] = (int64_t)((uint64_t)__expr92[e_i] + (uint64_t)(__expr95[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:87: ISUB */
  /* d11 = ISUB(A11, Dp1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d11[e_i] = (int64_t)((uint64_t)A11[e_i] - (uint64_t)(Dp1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:88: ISUB */
  /* d12 = ISUB(GC21, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d12[e_i] = (int64_t)((uint64_t)GC21[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:89: ISUB */
  /* d13 = ISUB(GC31, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d13[e_i] = (int64_t)((uint64_t)GC31[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:90: ISUB */
  /* d22 = ISUB(C22, Dp2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d22[e_i] = (int64_t)((uint64_t)C22[e_i] - (uint64_t)(Dp2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:91: ISUB */
  /* d23 = ISUB(C23, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d23[e_i] = (int64_t)((uint64_t)C23[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:92: ISUB */
  /* d33 = ISUB(C33, Dp3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    d33[e_i] = (int64_t)((uint64_t)C33[e_i] - (uint64_t)(Dp3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:93: ISUB */
  /* __expr96 = ISUB(ZERO, d11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr96[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d11[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:93: IMAX */
  /* A11A = IMAX(d11, __expr96) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A11A[e_i] = (d11[e_i] > (__expr96[0])) ? (d11[e_i]) : (__expr96[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:94: ISUB */
  /* __expr97 = ISUB(ZERO, d12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr97[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d12[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:94: IMAX */
  /* A12A = IMAX(d12, __expr97) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A12A[e_i] = (d12[e_i] > (__expr97[0])) ? (d12[e_i]) : (__expr97[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:95: ISUB */
  /* __expr98 = ISUB(ZERO, d13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr98[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d13[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:95: IMAX */
  /* A13A = IMAX(d13, __expr98) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A13A[e_i] = (d13[e_i] > (__expr98[0])) ? (d13[e_i]) : (__expr98[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:96: ISUB */
  /* __expr99 = ISUB(ZERO, d22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr99[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d22[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:96: IMAX */
  /* A22A = IMAX(d22, __expr99) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A22A[e_i] = (d22[e_i] > (__expr99[0])) ? (d22[e_i]) : (__expr99[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:97: ISUB */
  /* __expr100 = ISUB(ZERO, d23) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr100[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d23[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:97: IMAX */
  /* A23A = IMAX(d23, __expr100) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A23A[e_i] = (d23[e_i] > (__expr100[0])) ? (d23[e_i]) : (__expr100[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:98: ISUB */
  /* __expr101 = ISUB(ZERO, d33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr101[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(d33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:98: IMAX */
  /* A33A = IMAX(d33, __expr101) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    A33A[e_i] = (d33[e_i] > (__expr101[0])) ? (d33[e_i]) : (__expr101[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:99: IADD */
  /* __expr102 = IADD(A23A, A33A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr102[e_i] = (int64_t)((uint64_t)A23A[e_i] + (uint64_t)(A33A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:99: IADD */
  /* __expr103 = IADD(A22A, __expr102) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr103[e_i] = (int64_t)((uint64_t)A22A[e_i] + (uint64_t)(__expr102[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:99: IADD */
  /* __expr104 = IADD(A13A, __expr103) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr104[e_i] = (int64_t)((uint64_t)A13A[e_i] + (uint64_t)(__expr103[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:99: IADD */
  /* __expr105 = IADD(A12A, __expr104) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr105[e_i] = (int64_t)((uint64_t)A12A[e_i] + (uint64_t)(__expr104[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:99: IADD */
  /* CONG_SCORE = IADD(A11A, __expr105) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CONG_SCORE[e_i] = (int64_t)((uint64_t)A11A[e_i] + (uint64_t)(__expr105[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:101: ISELECT */
  /* __expr106 = ISELECT(V5, 4, 5) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr106[e_i] = (V5[e_i] != 0) ? (4LL) : (5LL);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:101: ISELECT */
  /* __expr107 = ISELECT(V4, 3, __expr106) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr107[e_i] = (V4[e_i] != 0) ? (3LL) : (__expr106[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:101: ISELECT */
  /* __expr108 = ISELECT(V3, 2, __expr107) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr108[e_i] = (V3[e_i] != 0) ? (2LL) : (__expr107[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:101: ISELECT */
  /* __expr109 = ISELECT(V2, 1, __expr108) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr109[e_i] = (V2[e_i] != 0) ? (1LL) : (__expr108[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:101: ISELECT */
  /* PERM_CODE = ISELECT(V1, 0, __expr109) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    PERM_CODE[e_i] = (V1[e_i] != 0) ? (0LL) : (__expr109[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:102: ISUB */
  /* PERM_CLAIM = ISUB(PERM_CODE, EXPECT_PERM) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    PERM_CLAIM[e_i] = (int64_t)((uint64_t)PERM_CODE[e_i] - (uint64_t)(EXPECT_PERM[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: IEQ */
  /* __expr110 = IEQ(PERM_CODE, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr110[e_i] = (int64_t)((PERM_CODE[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: IEQ */
  /* __expr111 = IEQ(PERM_CODE, 1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr111[e_i] = (int64_t)((PERM_CODE[e_i]) == (1LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: IEQ */
  /* __expr112 = IEQ(PERM_CODE, 2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr112[e_i] = (int64_t)((PERM_CODE[e_i]) == (2LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: IEQ */
  /* __expr113 = IEQ(PERM_CODE, 3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr113[e_i] = (int64_t)((PERM_CODE[e_i]) == (3LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: IEQ */
  /* __expr114 = IEQ(PERM_CODE, 4) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr114[e_i] = (int64_t)((PERM_CODE[e_i]) == (4LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: ISELECT */
  /* __expr115 = ISELECT(__expr114, P33, P33) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr115[e_i] = (__expr114[e_i] != 0) ? (P33[0]) : (P33[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: ISELECT */
  /* __expr116 = ISELECT(__expr113, P23, __expr115) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr116[e_i] = (__expr113[e_i] != 0) ? (P23[0]) : (__expr115[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: ISELECT */
  /* __expr117 = ISELECT(__expr112, P23, __expr116) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr117[e_i] = (__expr112[e_i] != 0) ? (P23[0]) : (__expr116[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: ISELECT */
  /* __expr118 = ISELECT(__expr111, P13, __expr117) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr118[e_i] = (__expr111[e_i] != 0) ? (P13[0]) : (__expr117[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:104: ISELECT */
  /* KC1 = ISELECT(__expr110, P13, __expr118) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KC1[e_i] = (__expr110[e_i] != 0) ? (P13[0]) : (__expr118[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: IEQ */
  /* __expr119 = IEQ(PERM_CODE, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr119[e_i] = (int64_t)((PERM_CODE[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: IEQ */
  /* __expr120 = IEQ(PERM_CODE, 1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr120[e_i] = (int64_t)((PERM_CODE[e_i]) == (1LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: IEQ */
  /* __expr121 = IEQ(PERM_CODE, 2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr121[e_i] = (int64_t)((PERM_CODE[e_i]) == (2LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: IEQ */
  /* __expr122 = IEQ(PERM_CODE, 3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr122[e_i] = (int64_t)((PERM_CODE[e_i]) == (3LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: IEQ */
  /* __expr123 = IEQ(PERM_CODE, 4) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr123[e_i] = (int64_t)((PERM_CODE[e_i]) == (4LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: ISELECT */
  /* __expr124 = ISELECT(__expr123, P13, P23) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr124[e_i] = (__expr123[e_i] != 0) ? (P13[0]) : (P23[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: ISELECT */
  /* __expr125 = ISELECT(__expr122, P33, __expr124) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr125[e_i] = (__expr122[e_i] != 0) ? (P33[0]) : (__expr124[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: ISELECT */
  /* __expr126 = ISELECT(__expr121, P13, __expr125) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr126[e_i] = (__expr121[e_i] != 0) ? (P13[0]) : (__expr125[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: ISELECT */
  /* __expr127 = ISELECT(__expr120, P33, __expr126) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr127[e_i] = (__expr120[e_i] != 0) ? (P33[0]) : (__expr126[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:105: ISELECT */
  /* KC2 = ISELECT(__expr119, P23, __expr127) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KC2[e_i] = (__expr119[e_i] != 0) ? (P23[0]) : (__expr127[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: IEQ */
  /* __expr128 = IEQ(PERM_CODE, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr128[e_i] = (int64_t)((PERM_CODE[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: IEQ */
  /* __expr129 = IEQ(PERM_CODE, 1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr129[e_i] = (int64_t)((PERM_CODE[e_i]) == (1LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: IEQ */
  /* __expr130 = IEQ(PERM_CODE, 2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr130[e_i] = (int64_t)((PERM_CODE[e_i]) == (2LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: IEQ */
  /* __expr131 = IEQ(PERM_CODE, 3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr131[e_i] = (int64_t)((PERM_CODE[e_i]) == (3LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: IEQ */
  /* __expr132 = IEQ(PERM_CODE, 4) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr132[e_i] = (int64_t)((PERM_CODE[e_i]) == (4LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: ISELECT */
  /* __expr133 = ISELECT(__expr132, P23, P13) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr133[e_i] = (__expr132[e_i] != 0) ? (P23[0]) : (P13[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: ISELECT */
  /* __expr134 = ISELECT(__expr131, P13, __expr133) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr134[e_i] = (__expr131[e_i] != 0) ? (P13[0]) : (__expr133[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: ISELECT */
  /* __expr135 = ISELECT(__expr130, P33, __expr134) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr135[e_i] = (__expr130[e_i] != 0) ? (P33[0]) : (__expr134[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: ISELECT */
  /* __expr136 = ISELECT(__expr129, P23, __expr135) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr136[e_i] = (__expr129[e_i] != 0) ? (P23[0]) : (__expr135[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:106: ISELECT */
  /* KC3 = ISELECT(__expr128, P33, __expr136) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KC3[e_i] = (__expr128[e_i] != 0) ? (P33[0]) : (__expr136[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:108: IMUL */
  /* __expr137 = IMUL(G11, KC1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr137[e_i] = (int64_t)((uint64_t)G11[e_i] * (uint64_t)(KC1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:108: IMUL */
  /* __expr138 = IMUL(G12, KC2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr138[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(KC2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:108: IMUL */
  /* __expr139 = IMUL(G13, KC3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr139[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(KC3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:108: IADD */
  /* __expr140 = IADD(__expr138, __expr139) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr140[e_i] = (int64_t)((uint64_t)__expr138[e_i] + (uint64_t)(__expr139[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:108: IADD */
  /* GK1 = IADD(__expr137, __expr140) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GK1[e_i] = (int64_t)((uint64_t)__expr137[e_i] + (uint64_t)(__expr140[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:109: IMUL */
  /* __expr141 = IMUL(G12, KC1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr141[e_i] = (int64_t)((uint64_t)G12[e_i] * (uint64_t)(KC1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:109: IMUL */
  /* __expr142 = IMUL(G22, KC2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr142[e_i] = (int64_t)((uint64_t)G22[e_i] * (uint64_t)(KC2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:109: IMUL */
  /* __expr143 = IMUL(G23, KC3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr143[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(KC3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:109: IADD */
  /* __expr144 = IADD(__expr142, __expr143) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr144[e_i] = (int64_t)((uint64_t)__expr142[e_i] + (uint64_t)(__expr143[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:109: IADD */
  /* GK2 = IADD(__expr141, __expr144) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GK2[e_i] = (int64_t)((uint64_t)__expr141[e_i] + (uint64_t)(__expr144[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:110: IMUL */
  /* __expr145 = IMUL(G13, KC1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr145[e_i] = (int64_t)((uint64_t)G13[e_i] * (uint64_t)(KC1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:110: IMUL */
  /* __expr146 = IMUL(G23, KC2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr146[e_i] = (int64_t)((uint64_t)G23[e_i] * (uint64_t)(KC2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:110: IMUL */
  /* __expr147 = IMUL(G33, KC3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr147[e_i] = (int64_t)((uint64_t)G33[e_i] * (uint64_t)(KC3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:110: IADD */
  /* __expr148 = IADD(__expr146, __expr147) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr148[e_i] = (int64_t)((uint64_t)__expr146[e_i] + (uint64_t)(__expr147[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:110: IADD */
  /* GK3 = IADD(__expr145, __expr148) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    GK3[e_i] = (int64_t)((uint64_t)__expr145[e_i] + (uint64_t)(__expr148[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:111: ISUB */
  /* kd1 = ISUB(GK1, K1E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd1[e_i] = (int64_t)((uint64_t)GK1[e_i] - (uint64_t)(K1E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:112: ISUB */
  /* kd2 = ISUB(GK2, K2E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd2[e_i] = (int64_t)((uint64_t)GK2[e_i] - (uint64_t)(K2E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:113: ISUB */
  /* kd3 = ISUB(GK3, K3E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    kd3[e_i] = (int64_t)((uint64_t)GK3[e_i] - (uint64_t)(K3E[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:114: ISUB */
  /* __expr149 = ISUB(ZERO, kd1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr149[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:114: IMAX */
  /* K1A = IMAX(kd1, __expr149) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K1A[e_i] = (kd1[e_i] > (__expr149[0])) ? (kd1[e_i]) : (__expr149[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:115: ISUB */
  /* __expr150 = ISUB(ZERO, kd2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr150[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:115: IMAX */
  /* K2A = IMAX(kd2, __expr150) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K2A[e_i] = (kd2[e_i] > (__expr150[0])) ? (kd2[e_i]) : (__expr150[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:116: ISUB */
  /* __expr151 = ISUB(ZERO, kd3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr151[e_i] = (int64_t)((uint64_t)ZERO[e_i] - (uint64_t)(kd3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:116: IMAX */
  /* K3A = IMAX(kd3, __expr151) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    K3A[e_i] = (kd3[e_i] > (__expr151[0])) ? (kd3[e_i]) : (__expr151[0]);
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:117: IADD */
  /* __expr152 = IADD(K2A, K3A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr152[e_i] = (int64_t)((uint64_t)K2A[e_i] + (uint64_t)(K3A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:117: IADD */
  /* KCOL_SCORE = IADD(K1A, __expr152) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    KCOL_SCORE[e_i] = (int64_t)((uint64_t)K1A[e_i] + (uint64_t)(__expr152[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: IEQ */
  /* __expr153 = IEQ(PERM_CODE, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr153[e_i] = (int64_t)((PERM_CODE[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: IEQ */
  /* __expr154 = IEQ(PERM_CODE, 1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr154[e_i] = (int64_t)((PERM_CODE[e_i]) == (1LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: IEQ */
  /* __expr155 = IEQ(PERM_CODE, 2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr155[e_i] = (int64_t)((PERM_CODE[e_i]) == (2LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: IEQ */
  /* __expr156 = IEQ(PERM_CODE, 3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr156[e_i] = (int64_t)((PERM_CODE[e_i]) == (3LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: IEQ */
  /* __expr157 = IEQ(PERM_CODE, 4) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    __expr157[e_i] = (int64_t)((PERM_CODE[e_i]) == (4LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: ISELECT */
  /* __expr158 = ISELECT(__expr157, 1, -1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr158[e_i] = (__expr157[e_i] != 0) ? (1LL) : (-1LL);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: ISELECT */
  /* __expr159 = ISELECT(__expr156, 1, __expr158) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr159[e_i] = (__expr156[e_i] != 0) ? (1LL) : (__expr158[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: ISELECT */
  /* __expr160 = ISELECT(__expr155, -1, __expr159) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr160[e_i] = (__expr155[e_i] != 0) ? (-1LL) : (__expr159[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: ISELECT */
  /* __expr161 = ISELECT(__expr154, -1, __expr160) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr161[e_i] = (__expr154[e_i] != 0) ? (-1LL) : (__expr160[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:119: ISELECT */
  /* SIGN = ISELECT(__expr153, 1, __expr161) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIGN[e_i] = (__expr153[e_i] != 0) ? (1LL) : (__expr161[0]);
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:120: IMUL */
  /* __expr162 = IMUL(D1, D1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr162[e_i] = (int64_t)((uint64_t)D1[e_i] * (uint64_t)(D1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:120: IMUL */
  /* __expr163 = IMUL(__expr162, D2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr163[e_i] = (int64_t)((uint64_t)__expr162[e_i] * (uint64_t)(D2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:120: IMUL */
  /* DET_P = IMUL(SIGN, __expr163) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_P[e_i] = (int64_t)((uint64_t)SIGN[e_i] * (uint64_t)(__expr163[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:121: ISUB */
  /* DET_CLAIM = ISUB(DET_P, DET_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DET_CLAIM[e_i] = (int64_t)((uint64_t)DET_P[e_i] - (uint64_t)(DET_EXPECT[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:123: ILT */
  /* S1P = ILT(ZERO, Dp1) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1P[e_i] = (int64_t)((ZERO[e_i]) < (Dp1[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:124: ILT */
  /* S1N = ILT(Dp1, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S1N[e_i] = (int64_t)((Dp1[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:125: ILT */
  /* S2P = ILT(ZERO, Dp2) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2P[e_i] = (int64_t)((ZERO[e_i]) < (Dp2[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:126: ILT */
  /* S2N = ILT(Dp2, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S2N[e_i] = (int64_t)((Dp2[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:127: ILT */
  /* S3P = ILT(ZERO, Dp3) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3P[e_i] = (int64_t)((ZERO[e_i]) < (Dp3[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:128: ILT */
  /* S3N = ILT(Dp3, ZERO) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    S3N[e_i] = (int64_t)((Dp3[e_i]) < (ZERO[0]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:129: IADD */
  /* __expr164 = IADD(S2P, S3P) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr164[e_i] = (int64_t)((uint64_t)S2P[e_i] + (uint64_t)(S3P[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:129: IADD */
  /* N_POS = IADD(S1P, __expr164) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_POS[e_i] = (int64_t)((uint64_t)S1P[e_i] + (uint64_t)(__expr164[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:130: IADD */
  /* __expr165 = IADD(S2N, S3N) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr165[e_i] = (int64_t)((uint64_t)S2N[e_i] + (uint64_t)(S3N[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:130: IADD */
  /* N_NEG = IADD(S1N, __expr165) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_NEG[e_i] = (int64_t)((uint64_t)S1N[e_i] + (uint64_t)(__expr165[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:131: IADD */
  /* __expr166 = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr166[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:131: ISUB */
  /* N_ZERO = ISUB(THREE, __expr166) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    N_ZERO[e_i] = (int64_t)((uint64_t)THREE[e_i] - (uint64_t)(__expr166[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:132: IADD */
  /* RANK = IADD(N_POS, N_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK[e_i] = (int64_t)((uint64_t)N_POS[e_i] + (uint64_t)(N_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:133: ISUB */
  /* NULLITY = ISUB(N_ZERO, ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULLITY[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:135: ISUB */
  /* POS_CLAIM = ISUB(N_POS, EXPECT_POS) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    POS_CLAIM[e_i] = (int64_t)((uint64_t)N_POS[e_i] - (uint64_t)(EXPECT_POS[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:136: ISUB */
  /* NEG_CLAIM = ISUB(N_NEG, EXPECT_NEG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NEG_CLAIM[e_i] = (int64_t)((uint64_t)N_NEG[e_i] - (uint64_t)(EXPECT_NEG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:137: ISUB */
  /* ZERO_CLAIM = ISUB(N_ZERO, EXPECT_ZERO) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    ZERO_CLAIM[e_i] = (int64_t)((uint64_t)N_ZERO[e_i] - (uint64_t)(EXPECT_ZERO[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:138: ISUB */
  /* RANK_CLAIM = ISUB(RANK, EXPECT_RANK) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RANK_CLAIM[e_i] = (int64_t)((uint64_t)RANK[e_i] - (uint64_t)(EXPECT_RANK[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/canonicalize3-pivot-regression:139: ISUB */
  /* NULL_CLAIM = ISUB(NULLITY, EXPECT_NULL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NULL_CLAIM[e_i] = (int64_t)((uint64_t)NULLITY[e_i] - (uint64_t)(EXPECT_NULL[0]));
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(PERM_CODE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(Dp1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(Dp2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(Dp3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(GK1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(GK2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(GK3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(CONG_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(KCOL_SCORE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(DET_P, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(N_POS, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(N_NEG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(N_ZERO, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(RANK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[34], "wb"); if (!_fp) return 3;
    fwrite(NULLITY, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[35], "wb"); if (!_fp) return 3;
    fwrite(PERM_CLAIM, 8, 1, _fp); fclose(_fp); }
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
  { FILE *_fp = fopen(argv[41], "wb"); if (!_fp) return 3;
    fwrite(DET_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
