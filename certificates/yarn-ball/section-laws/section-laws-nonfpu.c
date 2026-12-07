#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *D; static int64_t D_N;
static int64_t *U; static int64_t U_N;
static int64_t *W; static int64_t W_N;
static int64_t *G1; static int64_t G1_N;
static int64_t *G2; static int64_t G2_N;
static int64_t *R1; static int64_t R1_N;
static int64_t *R2; static int64_t R2_N;
static int64_t *MET_DIFF; static int64_t MET_DIFF_N;
static int64_t *ORTH1; static int64_t ORTH1_N;
static int64_t *ORTH2; static int64_t ORTH2_N;
static int64_t *DEC_DIFF1; static int64_t DEC_DIFF1_N;
static int64_t *DEC_DIFF2; static int64_t DEC_DIFF2_N;
static int64_t *SPLIT_DIFF1; static int64_t SPLIT_DIFF1_N;
static int64_t *SPLIT_DIFF2; static int64_t SPLIT_DIFF2_N;
static int64_t *IDEM_DIFF1; static int64_t IDEM_DIFF1_N;
static int64_t *IDEM_DIFF2; static int64_t IDEM_DIFF2_N;
static int64_t *GAUGE_DIFF1; static int64_t GAUGE_DIFF1_N;
static int64_t *GAUGE_DIFF2; static int64_t GAUGE_DIFF2_N;
static int64_t *HOM_DIFF1; static int64_t HOM_DIFF1_N;
static int64_t *HOM_DIFF2; static int64_t HOM_DIFF2_N;
static int64_t *UU1; static int64_t UU1_N;
static int64_t *UU2; static int64_t UU2_N;
static int64_t *DU1; static int64_t DU1_N;
static int64_t *DU2; static int64_t DU2_N;
static int64_t *DW1; static int64_t DW1_N;
static int64_t *RW1; static int64_t RW1_N;
static int64_t *UW1; static int64_t UW1_N;
static int64_t *DW2; static int64_t DW2_N;
static int64_t *RW2; static int64_t RW2_N;
static int64_t *UW2; static int64_t UW2_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *DEC_L1; int64_t DEC_L1_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *DEC_R1; int64_t DEC_R1_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *SPLIT_L1; int64_t SPLIT_L1_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *SPLIT_R1; int64_t SPLIT_R1_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *DUR1; int64_t DUR1_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *R_R1; int64_t R_R1_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *DGA; int64_t DGA_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *DU_GA1; int64_t DU_GA1_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *R_GA1; int64_t R_GA1_N;
static int64_t *DA; int64_t DA_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *DU_A1; int64_t DU_A1_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *R_A1; int64_t R_A1_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *__expr35; int64_t __expr35_N;
static int64_t *__expr36; int64_t __expr36_N;
static int64_t *__expr37; int64_t __expr37_N;
static int64_t *__expr38; int64_t __expr38_N;
static int64_t *__expr39; int64_t __expr39_N;
static int64_t *DEC_L2; int64_t DEC_L2_N;
static int64_t *__expr40; int64_t __expr40_N;
static int64_t *DEC_R2; int64_t DEC_R2_N;
static int64_t *__expr41; int64_t __expr41_N;
static int64_t *__expr42; int64_t __expr42_N;
static int64_t *__expr43; int64_t __expr43_N;
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *SPLIT_L2; int64_t SPLIT_L2_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *SPLIT_R2; int64_t SPLIT_R2_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *DUR2; int64_t DUR2_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *R_R2; int64_t R_R2_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *__expr54; int64_t __expr54_N;
static int64_t *DU_GA2; int64_t DU_GA2_N;
static int64_t *__expr55; int64_t __expr55_N;
static int64_t *__expr56; int64_t __expr56_N;
static int64_t *R_GA2; int64_t R_GA2_N;
static int64_t *__expr57; int64_t __expr57_N;
static int64_t *__expr58; int64_t __expr58_N;
static int64_t *DU_A2; int64_t DU_A2_N;
static int64_t *__expr59; int64_t __expr59_N;
static int64_t *__expr60; int64_t __expr60_N;
static int64_t *R_A2; int64_t R_A2_N;
static int64_t *__expr61; int64_t __expr61_N;
int main(int argc, char **argv) {
  if (argc != 31) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D = malloc(D_N * sizeof(int64_t)); if (fread(D, 8, D_N, _fp) != (size_t)D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); W_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    W = malloc(W_N * sizeof(int64_t)); if (fread(W, 8, W_N, _fp) != (size_t)W_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G1_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G1 = malloc(G1_N * sizeof(int64_t)); if (fread(G1, 8, G1_N, _fp) != (size_t)G1_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G2_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G2 = malloc(G2_N * sizeof(int64_t)); if (fread(G2, 8, G2_N, _fp) != (size_t)G2_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  DEC_L1_N = (3); DEC_L1 = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  DEC_R1_N = (3); DEC_R1 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  SPLIT_L1_N = (1); SPLIT_L1 = malloc((1) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  SPLIT_R1_N = (1); SPLIT_R1 = malloc((1) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  DUR1_N = (1); DUR1 = malloc((1) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  __expr20_N = (3); __expr20 = malloc((3) * sizeof(int64_t));
  R_R1_N = (3); R_R1 = malloc((3) * sizeof(int64_t));
  __expr21_N = (3); __expr21 = malloc((3) * sizeof(int64_t));
  __expr22_N = (3); __expr22 = malloc((3) * sizeof(int64_t));
  DGA_N = (3); DGA = malloc((3) * sizeof(int64_t));
  __expr23_N = (3); __expr23 = malloc((3) * sizeof(int64_t));
  __expr24_N = (3); __expr24 = malloc((3) * sizeof(int64_t));
  DU_GA1_N = (1); DU_GA1 = malloc((1) * sizeof(int64_t));
  __expr25_N = (3); __expr25 = malloc((3) * sizeof(int64_t));
  __expr26_N = (3); __expr26 = malloc((3) * sizeof(int64_t));
  R_GA1_N = (3); R_GA1 = malloc((3) * sizeof(int64_t));
  DA_N = (3); DA = malloc((3) * sizeof(int64_t));
  __expr27_N = (3); __expr27 = malloc((3) * sizeof(int64_t));
  __expr28_N = (3); __expr28 = malloc((3) * sizeof(int64_t));
  DU_A1_N = (1); DU_A1 = malloc((1) * sizeof(int64_t));
  __expr29_N = (3); __expr29 = malloc((3) * sizeof(int64_t));
  __expr30_N = (3); __expr30 = malloc((3) * sizeof(int64_t));
  R_A1_N = (3); R_A1 = malloc((3) * sizeof(int64_t));
  __expr31_N = (3); __expr31 = malloc((3) * sizeof(int64_t));
  __expr32_N = (3); __expr32 = malloc((3) * sizeof(int64_t));
  __expr33_N = (3); __expr33 = malloc((3) * sizeof(int64_t));
  __expr34_N = (3); __expr34 = malloc((3) * sizeof(int64_t));
  __expr35_N = (3); __expr35 = malloc((3) * sizeof(int64_t));
  __expr36_N = (3); __expr36 = malloc((3) * sizeof(int64_t));
  __expr37_N = (3); __expr37 = malloc((3) * sizeof(int64_t));
  __expr38_N = (3); __expr38 = malloc((3) * sizeof(int64_t));
  __expr39_N = (3); __expr39 = malloc((3) * sizeof(int64_t));
  DEC_L2_N = (3); DEC_L2 = malloc((3) * sizeof(int64_t));
  __expr40_N = (3); __expr40 = malloc((3) * sizeof(int64_t));
  DEC_R2_N = (3); DEC_R2 = malloc((3) * sizeof(int64_t));
  __expr41_N = (3); __expr41 = malloc((3) * sizeof(int64_t));
  __expr42_N = (3); __expr42 = malloc((3) * sizeof(int64_t));
  __expr43_N = (3); __expr43 = malloc((3) * sizeof(int64_t));
  __expr44_N = (3); __expr44 = malloc((3) * sizeof(int64_t));
  __expr45_N = (3); __expr45 = malloc((3) * sizeof(int64_t));
  __expr46_N = (3); __expr46 = malloc((3) * sizeof(int64_t));
  SPLIT_L2_N = (1); SPLIT_L2 = malloc((1) * sizeof(int64_t));
  __expr47_N = (1); __expr47 = malloc((1) * sizeof(int64_t));
  SPLIT_R2_N = (1); SPLIT_R2 = malloc((1) * sizeof(int64_t));
  __expr48_N = (3); __expr48 = malloc((3) * sizeof(int64_t));
  __expr49_N = (3); __expr49 = malloc((3) * sizeof(int64_t));
  DUR2_N = (1); DUR2 = malloc((1) * sizeof(int64_t));
  __expr50_N = (3); __expr50 = malloc((3) * sizeof(int64_t));
  __expr51_N = (3); __expr51 = malloc((3) * sizeof(int64_t));
  R_R2_N = (3); R_R2 = malloc((3) * sizeof(int64_t));
  __expr52_N = (3); __expr52 = malloc((3) * sizeof(int64_t));
  __expr53_N = (3); __expr53 = malloc((3) * sizeof(int64_t));
  __expr54_N = (3); __expr54 = malloc((3) * sizeof(int64_t));
  DU_GA2_N = (1); DU_GA2 = malloc((1) * sizeof(int64_t));
  __expr55_N = (3); __expr55 = malloc((3) * sizeof(int64_t));
  __expr56_N = (3); __expr56 = malloc((3) * sizeof(int64_t));
  R_GA2_N = (3); R_GA2 = malloc((3) * sizeof(int64_t));
  __expr57_N = (3); __expr57 = malloc((3) * sizeof(int64_t));
  __expr58_N = (3); __expr58 = malloc((3) * sizeof(int64_t));
  DU_A2_N = (1); DU_A2 = malloc((1) * sizeof(int64_t));
  __expr59_N = (3); __expr59 = malloc((3) * sizeof(int64_t));
  __expr60_N = (3); __expr60 = malloc((3) * sizeof(int64_t));
  R_A2_N = (3); R_A2 = malloc((3) * sizeof(int64_t));
  __expr61_N = (3); __expr61 = malloc((3) * sizeof(int64_t));
  R1_N = (3); R1 = malloc((3) * sizeof(int64_t));
  R2_N = (3); R2 = malloc((3) * sizeof(int64_t));
  MET_DIFF_N = (3); MET_DIFF = malloc((3) * sizeof(int64_t));
  ORTH1_N = (1); ORTH1 = malloc((1) * sizeof(int64_t));
  ORTH2_N = (1); ORTH2 = malloc((1) * sizeof(int64_t));
  DEC_DIFF1_N = (3); DEC_DIFF1 = malloc((3) * sizeof(int64_t));
  DEC_DIFF2_N = (3); DEC_DIFF2 = malloc((3) * sizeof(int64_t));
  SPLIT_DIFF1_N = (1); SPLIT_DIFF1 = malloc((1) * sizeof(int64_t));
  SPLIT_DIFF2_N = (1); SPLIT_DIFF2 = malloc((1) * sizeof(int64_t));
  IDEM_DIFF1_N = (3); IDEM_DIFF1 = malloc((3) * sizeof(int64_t));
  IDEM_DIFF2_N = (3); IDEM_DIFF2 = malloc((3) * sizeof(int64_t));
  GAUGE_DIFF1_N = (3); GAUGE_DIFF1 = malloc((3) * sizeof(int64_t));
  GAUGE_DIFF2_N = (3); GAUGE_DIFF2 = malloc((3) * sizeof(int64_t));
  HOM_DIFF1_N = (3); HOM_DIFF1 = malloc((3) * sizeof(int64_t));
  HOM_DIFF2_N = (3); HOM_DIFF2 = malloc((3) * sizeof(int64_t));
  UU1_N = (1); UU1 = malloc((1) * sizeof(int64_t));
  UU2_N = (1); UU2 = malloc((1) * sizeof(int64_t));
  DU1_N = (1); DU1 = malloc((1) * sizeof(int64_t));
  DU2_N = (1); DU2 = malloc((1) * sizeof(int64_t));
  DW1_N = (1); DW1 = malloc((1) * sizeof(int64_t));
  RW1_N = (1); RW1 = malloc((1) * sizeof(int64_t));
  UW1_N = (1); UW1 = malloc((1) * sizeof(int64_t));
  DW2_N = (1); DW2 = malloc((1) * sizeof(int64_t));
  RW2_N = (1); RW2 = malloc((1) * sizeof(int64_t));
  UW2_N = (1); UW2 = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:8: IMUL */
  /* __expr1 = IMUL(D, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:8: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:8: IREDUCE_SUM */
  /* DU1 = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:9: IMUL */
  /* __expr3 = IMUL(U, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:9: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:9: IREDUCE_SUM */
  /* UU1 = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:10: IMUL */
  /* __expr5 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:10: IMUL */
  /* __expr6 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:10: ISUB */
  /* R1 = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R1[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:11: IMUL */
  /* __expr7 = IMUL(R1, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:11: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:11: IREDUCE_SUM */
  /* ORTH1 = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    ORTH1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:12: IMUL */
  /* DEC_L1 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_L1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:13: IMUL */
  /* __expr9 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:13: IADD */
  /* DEC_R1 = IADD(R1, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_R1[e_i] = (int64_t)((uint64_t)R1[e_i] + (uint64_t)(__expr9[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:14: ISUB */
  /* DEC_DIFF1 = ISUB(DEC_L1, DEC_R1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_DIFF1[e_i] = (int64_t)((uint64_t)DEC_L1[e_i] - (uint64_t)(DEC_R1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:15: IMUL */
  /* __expr10 = IMUL(D, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:15: IMUL */
  /* __expr11 = IMUL(__expr10, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)__expr10[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:15: IREDUCE_SUM */
  /* DW1 = IREDUCE_SUM(__expr11) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr11[e_i]);
    DW1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:16: IMUL */
  /* __expr12 = IMUL(R1, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:16: IMUL */
  /* __expr13 = IMUL(__expr12, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)__expr12[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:16: IREDUCE_SUM */
  /* RW1 = IREDUCE_SUM(__expr13) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr13[e_i]);
    RW1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:17: IMUL */
  /* __expr14 = IMUL(U, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:17: IMUL */
  /* __expr15 = IMUL(__expr14, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)__expr14[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:17: IREDUCE_SUM */
  /* UW1 = IREDUCE_SUM(__expr15) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr15[e_i]);
    UW1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:18: IMUL */
  /* SPLIT_L1 = IMUL(DW1, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_L1[e_i] = (int64_t)((uint64_t)DW1[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:19: IMUL */
  /* __expr16 = IMUL(DU1, UW1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)DU1[e_i] * (uint64_t)(UW1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:19: IADD */
  /* SPLIT_R1 = IADD(RW1, __expr16) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_R1[e_i] = (int64_t)((uint64_t)RW1[e_i] + (uint64_t)(__expr16[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:20: ISUB */
  /* SPLIT_DIFF1 = ISUB(SPLIT_L1, SPLIT_R1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_DIFF1[e_i] = (int64_t)((uint64_t)SPLIT_L1[e_i] - (uint64_t)(SPLIT_R1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:21: IMUL */
  /* __expr17 = IMUL(R1, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:21: IMUL */
  /* __expr18 = IMUL(__expr17, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)__expr17[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:21: IREDUCE_SUM */
  /* DUR1 = IREDUCE_SUM(__expr18) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr18[e_i]);
    DUR1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:22: IMUL */
  /* __expr19 = IMUL(R1, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:22: IMUL */
  /* __expr20 = IMUL(U, DUR1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUR1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:22: ISUB */
  /* R_R1 = ISUB(__expr19, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_R1[e_i] = (int64_t)((uint64_t)__expr19[e_i] - (uint64_t)(__expr20[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:23: IMUL */
  /* __expr21 = IMUL(R1, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:23: ISUB */
  /* IDEM_DIFF1 = ISUB(R_R1, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    IDEM_DIFF1[e_i] = (int64_t)((uint64_t)R_R1[e_i] - (uint64_t)(__expr21[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:24: IMUL */
  /* __expr22 = IMUL(U, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:24: IADD */
  /* DGA = IADD(D, __expr22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DGA[e_i] = (int64_t)((uint64_t)D[e_i] + (uint64_t)(__expr22[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:25: IMUL */
  /* __expr23 = IMUL(DGA, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)DGA[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:25: IMUL */
  /* __expr24 = IMUL(__expr23, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)__expr23[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:25: IREDUCE_SUM */
  /* DU_GA1 = IREDUCE_SUM(__expr24) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr24[e_i]);
    DU_GA1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:26: IMUL */
  /* __expr25 = IMUL(DGA, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)DGA[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:26: IMUL */
  /* __expr26 = IMUL(U, DU_GA1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU_GA1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:26: ISUB */
  /* R_GA1 = ISUB(__expr25, __expr26) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_GA1[e_i] = (int64_t)((uint64_t)__expr25[e_i] - (uint64_t)(__expr26[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:27: ISUB */
  /* GAUGE_DIFF1 = ISUB(R_GA1, R1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_DIFF1[e_i] = (int64_t)((uint64_t)R_GA1[e_i] - (uint64_t)(R1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:28: IMUL */
  /* DA = IMUL(D, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DA[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:29: IMUL */
  /* __expr27 = IMUL(DA, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:29: IMUL */
  /* __expr28 = IMUL(__expr27, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)__expr27[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:29: IREDUCE_SUM */
  /* DU_A1 = IREDUCE_SUM(__expr28) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr28[e_i]);
    DU_A1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:30: IMUL */
  /* __expr29 = IMUL(DA, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:30: IMUL */
  /* __expr30 = IMUL(U, DU_A1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU_A1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:30: ISUB */
  /* R_A1 = ISUB(__expr29, __expr30) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_A1[e_i] = (int64_t)((uint64_t)__expr29[e_i] - (uint64_t)(__expr30[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:31: IMUL */
  /* __expr31 = IMUL(R1, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:31: ISUB */
  /* HOM_DIFF1 = ISUB(R_A1, __expr31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    HOM_DIFF1[e_i] = (int64_t)((uint64_t)R_A1[e_i] - (uint64_t)(__expr31[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:33: IMUL */
  /* __expr32 = IMUL(D, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:33: IMUL */
  /* __expr33 = IMUL(__expr32, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)__expr32[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:33: IREDUCE_SUM */
  /* DU2 = IREDUCE_SUM(__expr33) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr33[e_i]);
    DU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:34: IMUL */
  /* __expr34 = IMUL(U, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:34: IMUL */
  /* __expr35 = IMUL(__expr34, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)__expr34[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:34: IREDUCE_SUM */
  /* UU2 = IREDUCE_SUM(__expr35) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr35[e_i]);
    UU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:35: IMUL */
  /* __expr36 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:35: IMUL */
  /* __expr37 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:35: ISUB */
  /* R2 = ISUB(__expr36, __expr37) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R2[e_i] = (int64_t)((uint64_t)__expr36[e_i] - (uint64_t)(__expr37[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:36: IMUL */
  /* __expr38 = IMUL(R2, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:36: IMUL */
  /* __expr39 = IMUL(__expr38, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)__expr38[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:36: IREDUCE_SUM */
  /* ORTH2 = IREDUCE_SUM(__expr39) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr39[e_i]);
    ORTH2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:37: IMUL */
  /* DEC_L2 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_L2[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:38: IMUL */
  /* __expr40 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:38: IADD */
  /* DEC_R2 = IADD(R2, __expr40) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_R2[e_i] = (int64_t)((uint64_t)R2[e_i] + (uint64_t)(__expr40[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:39: ISUB */
  /* DEC_DIFF2 = ISUB(DEC_L2, DEC_R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_DIFF2[e_i] = (int64_t)((uint64_t)DEC_L2[e_i] - (uint64_t)(DEC_R2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:40: IMUL */
  /* __expr41 = IMUL(D, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:40: IMUL */
  /* __expr42 = IMUL(__expr41, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)__expr41[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:40: IREDUCE_SUM */
  /* DW2 = IREDUCE_SUM(__expr42) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr42[e_i]);
    DW2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:41: IMUL */
  /* __expr43 = IMUL(R2, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:41: IMUL */
  /* __expr44 = IMUL(__expr43, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)__expr43[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:41: IREDUCE_SUM */
  /* RW2 = IREDUCE_SUM(__expr44) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr44[e_i]);
    RW2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:42: IMUL */
  /* __expr45 = IMUL(U, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:42: IMUL */
  /* __expr46 = IMUL(__expr45, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)__expr45[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:42: IREDUCE_SUM */
  /* UW2 = IREDUCE_SUM(__expr46) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr46[e_i]);
    UW2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:43: IMUL */
  /* SPLIT_L2 = IMUL(DW2, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_L2[e_i] = (int64_t)((uint64_t)DW2[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:44: IMUL */
  /* __expr47 = IMUL(DU2, UW2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)DU2[e_i] * (uint64_t)(UW2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:44: IADD */
  /* SPLIT_R2 = IADD(RW2, __expr47) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_R2[e_i] = (int64_t)((uint64_t)RW2[e_i] + (uint64_t)(__expr47[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:45: ISUB */
  /* SPLIT_DIFF2 = ISUB(SPLIT_L2, SPLIT_R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_DIFF2[e_i] = (int64_t)((uint64_t)SPLIT_L2[e_i] - (uint64_t)(SPLIT_R2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:46: IMUL */
  /* __expr48 = IMUL(R2, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:46: IMUL */
  /* __expr49 = IMUL(__expr48, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)__expr48[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:46: IREDUCE_SUM */
  /* DUR2 = IREDUCE_SUM(__expr49) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr49[e_i]);
    DUR2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:47: IMUL */
  /* __expr50 = IMUL(R2, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:47: IMUL */
  /* __expr51 = IMUL(U, DUR2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUR2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:47: ISUB */
  /* R_R2 = ISUB(__expr50, __expr51) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_R2[e_i] = (int64_t)((uint64_t)__expr50[e_i] - (uint64_t)(__expr51[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:48: IMUL */
  /* __expr52 = IMUL(R2, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:48: ISUB */
  /* IDEM_DIFF2 = ISUB(R_R2, __expr52) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    IDEM_DIFF2[e_i] = (int64_t)((uint64_t)R_R2[e_i] - (uint64_t)(__expr52[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:49: IMUL */
  /* __expr53 = IMUL(DGA, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)DGA[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:49: IMUL */
  /* __expr54 = IMUL(__expr53, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)__expr53[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:49: IREDUCE_SUM */
  /* DU_GA2 = IREDUCE_SUM(__expr54) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr54[e_i]);
    DU_GA2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:50: IMUL */
  /* __expr55 = IMUL(DGA, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr55[e_i] = (int64_t)((uint64_t)DGA[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:50: IMUL */
  /* __expr56 = IMUL(U, DU_GA2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr56[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU_GA2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:50: ISUB */
  /* R_GA2 = ISUB(__expr55, __expr56) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_GA2[e_i] = (int64_t)((uint64_t)__expr55[e_i] - (uint64_t)(__expr56[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:51: ISUB */
  /* GAUGE_DIFF2 = ISUB(R_GA2, R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_DIFF2[e_i] = (int64_t)((uint64_t)R_GA2[e_i] - (uint64_t)(R2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:52: IMUL */
  /* __expr57 = IMUL(DA, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr57[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:52: IMUL */
  /* __expr58 = IMUL(__expr57, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr58[e_i] = (int64_t)((uint64_t)__expr57[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:52: IREDUCE_SUM */
  /* DU_A2 = IREDUCE_SUM(__expr58) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr58[e_i]);
    DU_A2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:53: IMUL */
  /* __expr59 = IMUL(DA, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr59[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:53: IMUL */
  /* __expr60 = IMUL(U, DU_A2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr60[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU_A2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:53: ISUB */
  /* R_A2 = ISUB(__expr59, __expr60) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_A2[e_i] = (int64_t)((uint64_t)__expr59[e_i] - (uint64_t)(__expr60[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:54: IMUL */
  /* __expr61 = IMUL(R2, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr61[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:54: ISUB */
  /* HOM_DIFF2 = ISUB(R_A2, __expr61) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    HOM_DIFF2[e_i] = (int64_t)((uint64_t)R_A2[e_i] - (uint64_t)(__expr61[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/section-laws:55: ISUB */
  /* MET_DIFF = ISUB(R1, R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    MET_DIFF[e_i] = (int64_t)((uint64_t)R1[e_i] - (uint64_t)(R2[e_i]));
  { FILE *_fp = fopen(argv[6], "wb"); if (!_fp) return 3;
    fwrite(R1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(R2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(MET_DIFF, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(ORTH1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(ORTH2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(DEC_DIFF1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(DEC_DIFF2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_DIFF1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_DIFF2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(IDEM_DIFF1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(IDEM_DIFF2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_DIFF1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_DIFF2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(HOM_DIFF1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(HOM_DIFF2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(UU1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(UU2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(DU1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(DU2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(DW1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(RW1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(UW1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(DW2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(RW2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(UW2, 8, 1, _fp); fclose(_fp); }
  return 0;
}
