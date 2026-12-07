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
static int64_t *G3; static int64_t G3_N;
static int64_t *RAW; static int64_t RAW_N;
static int64_t *UW; static int64_t UW_N;
static int64_t *R1; static int64_t R1_N;
static int64_t *R2; static int64_t R2_N;
static int64_t *R3; static int64_t R3_N;
static int64_t *SEC_1; static int64_t SEC_1_N;
static int64_t *SEC_2; static int64_t SEC_2_N;
static int64_t *SEC_3; static int64_t SEC_3_N;
static int64_t *ORTH_1; static int64_t ORTH_1_N;
static int64_t *ORTH_2; static int64_t ORTH_2_N;
static int64_t *ORTH_3; static int64_t ORTH_3_N;
static int64_t *DEC_1; static int64_t DEC_1_N;
static int64_t *DEC_2; static int64_t DEC_2_N;
static int64_t *DEC_3; static int64_t DEC_3_N;
static int64_t *SPLIT_1; static int64_t SPLIT_1_N;
static int64_t *SPLIT_2; static int64_t SPLIT_2_N;
static int64_t *SPLIT_3; static int64_t SPLIT_3_N;
static int64_t *GAUGE_1; static int64_t GAUGE_1_N;
static int64_t *GAUGE_2; static int64_t GAUGE_2_N;
static int64_t *GAUGE_3; static int64_t GAUGE_3_N;
static int64_t *SEC_GAUGE_1; static int64_t SEC_GAUGE_1_N;
static int64_t *SEC_GAUGE_2; static int64_t SEC_GAUGE_2_N;
static int64_t *SEC_GAUGE_3; static int64_t SEC_GAUGE_3_N;
static int64_t *UU1; static int64_t UU1_N;
static int64_t *UU2; static int64_t UU2_N;
static int64_t *UU3; static int64_t UU3_N;
static int64_t *DU1; static int64_t DU1_N;
static int64_t *DU2; static int64_t DU2_N;
static int64_t *DU3; static int64_t DU3_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *DAG; int64_t DAG_N;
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
static int64_t *DUG1; int64_t DUG1_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *RG1; int64_t RG1_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *SECG_1; int64_t SECG_1_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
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
static int64_t *DUG2; int64_t DUG2_N;
static int64_t *__expr41; int64_t __expr41_N;
static int64_t *__expr42; int64_t __expr42_N;
static int64_t *RG2; int64_t RG2_N;
static int64_t *__expr43; int64_t __expr43_N;
static int64_t *SECG_2; int64_t SECG_2_N;
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *__expr54; int64_t __expr54_N;
static int64_t *__expr55; int64_t __expr55_N;
static int64_t *__expr56; int64_t __expr56_N;
static int64_t *__expr57; int64_t __expr57_N;
static int64_t *__expr58; int64_t __expr58_N;
static int64_t *__expr59; int64_t __expr59_N;
static int64_t *__expr60; int64_t __expr60_N;
static int64_t *DUG3; int64_t DUG3_N;
static int64_t *__expr61; int64_t __expr61_N;
static int64_t *__expr62; int64_t __expr62_N;
static int64_t *RG3; int64_t RG3_N;
static int64_t *__expr63; int64_t __expr63_N;
static int64_t *SECG_3; int64_t SECG_3_N;
int main(int argc, char **argv) {
  if (argc != 36) return 9;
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
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G3_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G3 = malloc(G3_N * sizeof(int64_t)); if (fread(G3, 8, G3_N, _fp) != (size_t)G3_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  DAG_N = (3); DAG = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  __expr16_N = (1); __expr16 = malloc((1) * sizeof(int64_t));
  __expr17_N = (1); __expr17 = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  __expr20_N = (3); __expr20 = malloc((3) * sizeof(int64_t));
  DUG1_N = (1); DUG1 = malloc((1) * sizeof(int64_t));
  __expr21_N = (3); __expr21 = malloc((3) * sizeof(int64_t));
  __expr22_N = (3); __expr22 = malloc((3) * sizeof(int64_t));
  RG1_N = (3); RG1 = malloc((3) * sizeof(int64_t));
  __expr23_N = (3); __expr23 = malloc((3) * sizeof(int64_t));
  SECG_1_N = (1); SECG_1 = malloc((1) * sizeof(int64_t));
  __expr24_N = (3); __expr24 = malloc((3) * sizeof(int64_t));
  __expr25_N = (3); __expr25 = malloc((3) * sizeof(int64_t));
  __expr26_N = (3); __expr26 = malloc((3) * sizeof(int64_t));
  __expr27_N = (3); __expr27 = malloc((3) * sizeof(int64_t));
  __expr28_N = (3); __expr28 = malloc((3) * sizeof(int64_t));
  __expr29_N = (3); __expr29 = malloc((3) * sizeof(int64_t));
  __expr30_N = (3); __expr30 = malloc((3) * sizeof(int64_t));
  __expr31_N = (3); __expr31 = malloc((3) * sizeof(int64_t));
  __expr32_N = (3); __expr32 = malloc((3) * sizeof(int64_t));
  __expr33_N = (3); __expr33 = malloc((3) * sizeof(int64_t));
  __expr34_N = (3); __expr34 = malloc((3) * sizeof(int64_t));
  __expr35_N = (3); __expr35 = malloc((3) * sizeof(int64_t));
  __expr36_N = (1); __expr36 = malloc((1) * sizeof(int64_t));
  __expr37_N = (1); __expr37 = malloc((1) * sizeof(int64_t));
  __expr38_N = (1); __expr38 = malloc((1) * sizeof(int64_t));
  __expr39_N = (3); __expr39 = malloc((3) * sizeof(int64_t));
  __expr40_N = (3); __expr40 = malloc((3) * sizeof(int64_t));
  DUG2_N = (1); DUG2 = malloc((1) * sizeof(int64_t));
  __expr41_N = (3); __expr41 = malloc((3) * sizeof(int64_t));
  __expr42_N = (3); __expr42 = malloc((3) * sizeof(int64_t));
  RG2_N = (3); RG2 = malloc((3) * sizeof(int64_t));
  __expr43_N = (3); __expr43 = malloc((3) * sizeof(int64_t));
  SECG_2_N = (1); SECG_2 = malloc((1) * sizeof(int64_t));
  __expr44_N = (3); __expr44 = malloc((3) * sizeof(int64_t));
  __expr45_N = (3); __expr45 = malloc((3) * sizeof(int64_t));
  __expr46_N = (3); __expr46 = malloc((3) * sizeof(int64_t));
  __expr47_N = (3); __expr47 = malloc((3) * sizeof(int64_t));
  __expr48_N = (3); __expr48 = malloc((3) * sizeof(int64_t));
  __expr49_N = (3); __expr49 = malloc((3) * sizeof(int64_t));
  __expr50_N = (3); __expr50 = malloc((3) * sizeof(int64_t));
  __expr51_N = (3); __expr51 = malloc((3) * sizeof(int64_t));
  __expr52_N = (3); __expr52 = malloc((3) * sizeof(int64_t));
  __expr53_N = (3); __expr53 = malloc((3) * sizeof(int64_t));
  __expr54_N = (3); __expr54 = malloc((3) * sizeof(int64_t));
  __expr55_N = (3); __expr55 = malloc((3) * sizeof(int64_t));
  __expr56_N = (1); __expr56 = malloc((1) * sizeof(int64_t));
  __expr57_N = (1); __expr57 = malloc((1) * sizeof(int64_t));
  __expr58_N = (1); __expr58 = malloc((1) * sizeof(int64_t));
  __expr59_N = (3); __expr59 = malloc((3) * sizeof(int64_t));
  __expr60_N = (3); __expr60 = malloc((3) * sizeof(int64_t));
  DUG3_N = (1); DUG3 = malloc((1) * sizeof(int64_t));
  __expr61_N = (3); __expr61 = malloc((3) * sizeof(int64_t));
  __expr62_N = (3); __expr62 = malloc((3) * sizeof(int64_t));
  RG3_N = (3); RG3 = malloc((3) * sizeof(int64_t));
  __expr63_N = (3); __expr63 = malloc((3) * sizeof(int64_t));
  SECG_3_N = (1); SECG_3 = malloc((1) * sizeof(int64_t));
  RAW_N = (1); RAW = malloc((1) * sizeof(int64_t));
  UW_N = (1); UW = malloc((1) * sizeof(int64_t));
  R1_N = (3); R1 = malloc((3) * sizeof(int64_t));
  R2_N = (3); R2 = malloc((3) * sizeof(int64_t));
  R3_N = (3); R3 = malloc((3) * sizeof(int64_t));
  SEC_1_N = (1); SEC_1 = malloc((1) * sizeof(int64_t));
  SEC_2_N = (1); SEC_2 = malloc((1) * sizeof(int64_t));
  SEC_3_N = (1); SEC_3 = malloc((1) * sizeof(int64_t));
  ORTH_1_N = (1); ORTH_1 = malloc((1) * sizeof(int64_t));
  ORTH_2_N = (1); ORTH_2 = malloc((1) * sizeof(int64_t));
  ORTH_3_N = (1); ORTH_3 = malloc((1) * sizeof(int64_t));
  DEC_1_N = (3); DEC_1 = malloc((3) * sizeof(int64_t));
  DEC_2_N = (3); DEC_2 = malloc((3) * sizeof(int64_t));
  DEC_3_N = (3); DEC_3 = malloc((3) * sizeof(int64_t));
  SPLIT_1_N = (1); SPLIT_1 = malloc((1) * sizeof(int64_t));
  SPLIT_2_N = (1); SPLIT_2 = malloc((1) * sizeof(int64_t));
  SPLIT_3_N = (1); SPLIT_3 = malloc((1) * sizeof(int64_t));
  GAUGE_1_N = (3); GAUGE_1 = malloc((3) * sizeof(int64_t));
  GAUGE_2_N = (3); GAUGE_2 = malloc((3) * sizeof(int64_t));
  GAUGE_3_N = (3); GAUGE_3 = malloc((3) * sizeof(int64_t));
  SEC_GAUGE_1_N = (1); SEC_GAUGE_1 = malloc((1) * sizeof(int64_t));
  SEC_GAUGE_2_N = (1); SEC_GAUGE_2 = malloc((1) * sizeof(int64_t));
  SEC_GAUGE_3_N = (1); SEC_GAUGE_3 = malloc((1) * sizeof(int64_t));
  UU1_N = (1); UU1 = malloc((1) * sizeof(int64_t));
  UU2_N = (1); UU2 = malloc((1) * sizeof(int64_t));
  UU3_N = (1); UU3 = malloc((1) * sizeof(int64_t));
  DU1_N = (1); DU1 = malloc((1) * sizeof(int64_t));
  DU2_N = (1); DU2 = malloc((1) * sizeof(int64_t));
  DU3_N = (1); DU3 = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:9: IMUL */
  /* __expr1 = IMUL(D, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:9: IREDUCE_SUM */
  /* RAW = IREDUCE_SUM(__expr1) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr1[e_i]);
    RAW[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:10: IMUL */
  /* __expr2 = IMUL(U, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:10: IREDUCE_SUM */
  /* UW = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    UW[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:11: IMUL */
  /* __expr3 = IMUL(U, -3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(-3LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:11: IADD */
  /* DAG = IADD(D, __expr3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DAG[e_i] = (int64_t)((uint64_t)D[e_i] + (uint64_t)(__expr3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:13: IMUL */
  /* __expr4 = IMUL(D, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:13: IMUL */
  /* __expr5 = IMUL(__expr4, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)__expr4[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:13: IREDUCE_SUM */
  /* DU1 = IREDUCE_SUM(__expr5) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr5[e_i]);
    DU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:14: IMUL */
  /* __expr6 = IMUL(U, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:14: IMUL */
  /* __expr7 = IMUL(__expr6, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)__expr6[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:14: IREDUCE_SUM */
  /* UU1 = IREDUCE_SUM(__expr7) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr7[e_i]);
    UU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:15: IMUL */
  /* __expr8 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:15: IMUL */
  /* __expr9 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:15: ISUB */
  /* R1 = ISUB(__expr8, __expr9) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R1[e_i] = (int64_t)((uint64_t)__expr8[e_i] - (uint64_t)(__expr9[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:16: IMUL */
  /* __expr10 = IMUL(R1, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:16: IMUL */
  /* __expr11 = IMUL(__expr10, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)__expr10[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:16: IREDUCE_SUM */
  /* ORTH_1 = IREDUCE_SUM(__expr11) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr11[e_i]);
    ORTH_1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:17: IMUL */
  /* __expr12 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:17: IMUL */
  /* __expr13 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:17: IADD */
  /* __expr14 = IADD(R1, __expr13) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)R1[e_i] + (uint64_t)(__expr13[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:17: ISUB */
  /* DEC_1 = ISUB(__expr12, __expr14) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_1[e_i] = (int64_t)((uint64_t)__expr12[e_i] - (uint64_t)(__expr14[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:18: IMUL */
  /* __expr15 = IMUL(R1, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:18: IREDUCE_SUM */
  /* SEC_1 = IREDUCE_SUM(__expr15) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr15[e_i]);
    SEC_1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:19: IMUL */
  /* __expr16 = IMUL(UU1, RAW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)UU1[e_i] * (uint64_t)(RAW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:19: IMUL */
  /* __expr17 = IMUL(DU1, UW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)DU1[e_i] * (uint64_t)(UW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:19: IADD */
  /* __expr18 = IADD(SEC_1, __expr17) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)SEC_1[e_i] + (uint64_t)(__expr17[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:19: ISUB */
  /* SPLIT_1 = ISUB(__expr16, __expr18) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_1[e_i] = (int64_t)((uint64_t)__expr16[e_i] - (uint64_t)(__expr18[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:20: IMUL */
  /* __expr19 = IMUL(DAG, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:20: IMUL */
  /* __expr20 = IMUL(__expr19, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)__expr19[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:20: IREDUCE_SUM */
  /* DUG1 = IREDUCE_SUM(__expr20) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr20[e_i]);
    DUG1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:21: IMUL */
  /* __expr21 = IMUL(DAG, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:21: IMUL */
  /* __expr22 = IMUL(U, DUG1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUG1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:21: ISUB */
  /* RG1 = ISUB(__expr21, __expr22) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RG1[e_i] = (int64_t)((uint64_t)__expr21[e_i] - (uint64_t)(__expr22[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:22: ISUB */
  /* GAUGE_1 = ISUB(RG1, R1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_1[e_i] = (int64_t)((uint64_t)RG1[e_i] - (uint64_t)(R1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:23: IMUL */
  /* __expr23 = IMUL(RG1, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)RG1[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:23: IREDUCE_SUM */
  /* SECG_1 = IREDUCE_SUM(__expr23) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr23[e_i]);
    SECG_1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:24: ISUB */
  /* SEC_GAUGE_1 = ISUB(SECG_1, SEC_1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_GAUGE_1[e_i] = (int64_t)((uint64_t)SECG_1[e_i] - (uint64_t)(SEC_1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:26: IMUL */
  /* __expr24 = IMUL(D, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:26: IMUL */
  /* __expr25 = IMUL(__expr24, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)__expr24[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:26: IREDUCE_SUM */
  /* DU2 = IREDUCE_SUM(__expr25) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr25[e_i]);
    DU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:27: IMUL */
  /* __expr26 = IMUL(U, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:27: IMUL */
  /* __expr27 = IMUL(__expr26, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)__expr26[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:27: IREDUCE_SUM */
  /* UU2 = IREDUCE_SUM(__expr27) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr27[e_i]);
    UU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:28: IMUL */
  /* __expr28 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:28: IMUL */
  /* __expr29 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:28: ISUB */
  /* R2 = ISUB(__expr28, __expr29) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R2[e_i] = (int64_t)((uint64_t)__expr28[e_i] - (uint64_t)(__expr29[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:29: IMUL */
  /* __expr30 = IMUL(R2, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:29: IMUL */
  /* __expr31 = IMUL(__expr30, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)__expr30[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:29: IREDUCE_SUM */
  /* ORTH_2 = IREDUCE_SUM(__expr31) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr31[e_i]);
    ORTH_2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:30: IMUL */
  /* __expr32 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:30: IMUL */
  /* __expr33 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:30: IADD */
  /* __expr34 = IADD(R2, __expr33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)R2[e_i] + (uint64_t)(__expr33[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:30: ISUB */
  /* DEC_2 = ISUB(__expr32, __expr34) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_2[e_i] = (int64_t)((uint64_t)__expr32[e_i] - (uint64_t)(__expr34[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:31: IMUL */
  /* __expr35 = IMUL(R2, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:31: IREDUCE_SUM */
  /* SEC_2 = IREDUCE_SUM(__expr35) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr35[e_i]);
    SEC_2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:32: IMUL */
  /* __expr36 = IMUL(UU2, RAW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)UU2[e_i] * (uint64_t)(RAW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:32: IMUL */
  /* __expr37 = IMUL(DU2, UW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)DU2[e_i] * (uint64_t)(UW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:32: IADD */
  /* __expr38 = IADD(SEC_2, __expr37) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)SEC_2[e_i] + (uint64_t)(__expr37[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:32: ISUB */
  /* SPLIT_2 = ISUB(__expr36, __expr38) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_2[e_i] = (int64_t)((uint64_t)__expr36[e_i] - (uint64_t)(__expr38[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:33: IMUL */
  /* __expr39 = IMUL(DAG, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:33: IMUL */
  /* __expr40 = IMUL(__expr39, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)__expr39[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:33: IREDUCE_SUM */
  /* DUG2 = IREDUCE_SUM(__expr40) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr40[e_i]);
    DUG2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:34: IMUL */
  /* __expr41 = IMUL(DAG, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:34: IMUL */
  /* __expr42 = IMUL(U, DUG2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUG2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:34: ISUB */
  /* RG2 = ISUB(__expr41, __expr42) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RG2[e_i] = (int64_t)((uint64_t)__expr41[e_i] - (uint64_t)(__expr42[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:35: ISUB */
  /* GAUGE_2 = ISUB(RG2, R2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_2[e_i] = (int64_t)((uint64_t)RG2[e_i] - (uint64_t)(R2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:36: IMUL */
  /* __expr43 = IMUL(RG2, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)RG2[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:36: IREDUCE_SUM */
  /* SECG_2 = IREDUCE_SUM(__expr43) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr43[e_i]);
    SECG_2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:37: ISUB */
  /* SEC_GAUGE_2 = ISUB(SECG_2, SEC_2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_GAUGE_2[e_i] = (int64_t)((uint64_t)SECG_2[e_i] - (uint64_t)(SEC_2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:39: IMUL */
  /* __expr44 = IMUL(D, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:39: IMUL */
  /* __expr45 = IMUL(__expr44, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)__expr44[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:39: IREDUCE_SUM */
  /* DU3 = IREDUCE_SUM(__expr45) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr45[e_i]);
    DU3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:40: IMUL */
  /* __expr46 = IMUL(U, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:40: IMUL */
  /* __expr47 = IMUL(__expr46, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)__expr46[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:40: IREDUCE_SUM */
  /* UU3 = IREDUCE_SUM(__expr47) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr47[e_i]);
    UU3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:41: IMUL */
  /* __expr48 = IMUL(D, UU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:41: IMUL */
  /* __expr49 = IMUL(U, DU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:41: ISUB */
  /* R3 = ISUB(__expr48, __expr49) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R3[e_i] = (int64_t)((uint64_t)__expr48[e_i] - (uint64_t)(__expr49[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:42: IMUL */
  /* __expr50 = IMUL(R3, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:42: IMUL */
  /* __expr51 = IMUL(__expr50, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)__expr50[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:42: IREDUCE_SUM */
  /* ORTH_3 = IREDUCE_SUM(__expr51) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr51[e_i]);
    ORTH_3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:43: IMUL */
  /* __expr52 = IMUL(D, UU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:43: IMUL */
  /* __expr53 = IMUL(U, DU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:43: IADD */
  /* __expr54 = IADD(R3, __expr53) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)R3[e_i] + (uint64_t)(__expr53[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:43: ISUB */
  /* DEC_3 = ISUB(__expr52, __expr54) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_3[e_i] = (int64_t)((uint64_t)__expr52[e_i] - (uint64_t)(__expr54[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:44: IMUL */
  /* __expr55 = IMUL(R3, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr55[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:44: IREDUCE_SUM */
  /* SEC_3 = IREDUCE_SUM(__expr55) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr55[e_i]);
    SEC_3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:45: IMUL */
  /* __expr56 = IMUL(UU3, RAW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr56[e_i] = (int64_t)((uint64_t)UU3[e_i] * (uint64_t)(RAW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:45: IMUL */
  /* __expr57 = IMUL(DU3, UW) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr57[e_i] = (int64_t)((uint64_t)DU3[e_i] * (uint64_t)(UW[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:45: IADD */
  /* __expr58 = IADD(SEC_3, __expr57) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr58[e_i] = (int64_t)((uint64_t)SEC_3[e_i] + (uint64_t)(__expr57[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:45: ISUB */
  /* SPLIT_3 = ISUB(__expr56, __expr58) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_3[e_i] = (int64_t)((uint64_t)__expr56[e_i] - (uint64_t)(__expr58[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:46: IMUL */
  /* __expr59 = IMUL(DAG, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr59[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:46: IMUL */
  /* __expr60 = IMUL(__expr59, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr60[e_i] = (int64_t)((uint64_t)__expr59[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:46: IREDUCE_SUM */
  /* DUG3 = IREDUCE_SUM(__expr60) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr60[e_i]);
    DUG3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:47: IMUL */
  /* __expr61 = IMUL(DAG, UU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr61[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(UU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:47: IMUL */
  /* __expr62 = IMUL(U, DUG3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr62[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUG3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:47: ISUB */
  /* RG3 = ISUB(__expr61, __expr62) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RG3[e_i] = (int64_t)((uint64_t)__expr61[e_i] - (uint64_t)(__expr62[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:48: ISUB */
  /* GAUGE_3 = ISUB(RG3, R3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_3[e_i] = (int64_t)((uint64_t)RG3[e_i] - (uint64_t)(R3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:49: IMUL */
  /* __expr63 = IMUL(RG3, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr63[e_i] = (int64_t)((uint64_t)RG3[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:49: IREDUCE_SUM */
  /* SECG_3 = IREDUCE_SUM(__expr63) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr63[e_i]);
    SECG_3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/metric-sweep:50: ISUB */
  /* SEC_GAUGE_3 = ISUB(SECG_3, SEC_3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_GAUGE_3[e_i] = (int64_t)((uint64_t)SECG_3[e_i] - (uint64_t)(SEC_3[0]));
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(RAW, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(UW, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(R1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(R2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(R3, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(SEC_1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(SEC_2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(SEC_3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(ORTH_1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(ORTH_2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(ORTH_3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(DEC_1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(DEC_2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(DEC_3, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_3, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(SEC_GAUGE_1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(SEC_GAUGE_2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(SEC_GAUGE_3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(UU1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(UU2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(UU3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(DU1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[34], "wb"); if (!_fp) return 3;
    fwrite(DU2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[35], "wb"); if (!_fp) return 3;
    fwrite(DU3, 8, 1, _fp); fclose(_fp); }
  return 0;
}
