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
static int64_t *R1; static int64_t R1_N;
static int64_t *R2; static int64_t R2_N;
static int64_t *R3; static int64_t R3_N;
static int64_t *SIGNAL_1; static int64_t SIGNAL_1_N;
static int64_t *SIGNAL_2; static int64_t SIGNAL_2_N;
static int64_t *SIGNAL_3; static int64_t SIGNAL_3_N;
static int64_t *FRAME_11; static int64_t FRAME_11_N;
static int64_t *FRAME_12; static int64_t FRAME_12_N;
static int64_t *FRAME_13; static int64_t FRAME_13_N;
static int64_t *FRAME_21; static int64_t FRAME_21_N;
static int64_t *FRAME_22; static int64_t FRAME_22_N;
static int64_t *FRAME_23; static int64_t FRAME_23_N;
static int64_t *FRAME_31; static int64_t FRAME_31_N;
static int64_t *FRAME_32; static int64_t FRAME_32_N;
static int64_t *FRAME_33; static int64_t FRAME_33_N;
static int64_t *MIX_12; static int64_t MIX_12_N;
static int64_t *MIX_13; static int64_t MIX_13_N;
static int64_t *MIX_21; static int64_t MIX_21_N;
static int64_t *MIX_23; static int64_t MIX_23_N;
static int64_t *MIX_31; static int64_t MIX_31_N;
static int64_t *MIX_32; static int64_t MIX_32_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DU1; int64_t DU1_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *UU1; int64_t UU1_N;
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
static int64_t *DU2; int64_t DU2_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *UU2; int64_t UU2_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *DU3; int64_t DU3_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *UU3; int64_t UU3_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *__expr35; int64_t __expr35_N;
static int64_t *__expr36; int64_t __expr36_N;
static int64_t *__expr37; int64_t __expr37_N;
static int64_t *__expr38; int64_t __expr38_N;
static int64_t *__expr39; int64_t __expr39_N;
int main(int argc, char **argv) {
  if (argc != 28) return 9;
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
  DU1_N = (1); DU1 = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  UU1_N = (1); UU1 = malloc((1) * sizeof(int64_t));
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
  DU2_N = (1); DU2 = malloc((1) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  UU2_N = (1); UU2 = malloc((1) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  __expr19_N = (3); __expr19 = malloc((3) * sizeof(int64_t));
  __expr20_N = (3); __expr20 = malloc((3) * sizeof(int64_t));
  __expr21_N = (3); __expr21 = malloc((3) * sizeof(int64_t));
  __expr22_N = (3); __expr22 = malloc((3) * sizeof(int64_t));
  __expr23_N = (3); __expr23 = malloc((3) * sizeof(int64_t));
  __expr24_N = (3); __expr24 = malloc((3) * sizeof(int64_t));
  __expr25_N = (3); __expr25 = malloc((3) * sizeof(int64_t));
  __expr26_N = (3); __expr26 = malloc((3) * sizeof(int64_t));
  __expr27_N = (3); __expr27 = malloc((3) * sizeof(int64_t));
  __expr28_N = (3); __expr28 = malloc((3) * sizeof(int64_t));
  DU3_N = (1); DU3 = malloc((1) * sizeof(int64_t));
  __expr29_N = (3); __expr29 = malloc((3) * sizeof(int64_t));
  __expr30_N = (3); __expr30 = malloc((3) * sizeof(int64_t));
  UU3_N = (1); UU3 = malloc((1) * sizeof(int64_t));
  __expr31_N = (3); __expr31 = malloc((3) * sizeof(int64_t));
  __expr32_N = (3); __expr32 = malloc((3) * sizeof(int64_t));
  __expr33_N = (3); __expr33 = malloc((3) * sizeof(int64_t));
  __expr34_N = (3); __expr34 = malloc((3) * sizeof(int64_t));
  __expr35_N = (3); __expr35 = malloc((3) * sizeof(int64_t));
  __expr36_N = (3); __expr36 = malloc((3) * sizeof(int64_t));
  __expr37_N = (3); __expr37 = malloc((3) * sizeof(int64_t));
  __expr38_N = (3); __expr38 = malloc((3) * sizeof(int64_t));
  __expr39_N = (3); __expr39 = malloc((3) * sizeof(int64_t));
  R1_N = (3); R1 = malloc((3) * sizeof(int64_t));
  R2_N = (3); R2 = malloc((3) * sizeof(int64_t));
  R3_N = (3); R3 = malloc((3) * sizeof(int64_t));
  SIGNAL_1_N = (1); SIGNAL_1 = malloc((1) * sizeof(int64_t));
  SIGNAL_2_N = (1); SIGNAL_2 = malloc((1) * sizeof(int64_t));
  SIGNAL_3_N = (1); SIGNAL_3 = malloc((1) * sizeof(int64_t));
  FRAME_11_N = (1); FRAME_11 = malloc((1) * sizeof(int64_t));
  FRAME_12_N = (1); FRAME_12 = malloc((1) * sizeof(int64_t));
  FRAME_13_N = (1); FRAME_13 = malloc((1) * sizeof(int64_t));
  FRAME_21_N = (1); FRAME_21 = malloc((1) * sizeof(int64_t));
  FRAME_22_N = (1); FRAME_22 = malloc((1) * sizeof(int64_t));
  FRAME_23_N = (1); FRAME_23 = malloc((1) * sizeof(int64_t));
  FRAME_31_N = (1); FRAME_31 = malloc((1) * sizeof(int64_t));
  FRAME_32_N = (1); FRAME_32 = malloc((1) * sizeof(int64_t));
  FRAME_33_N = (1); FRAME_33 = malloc((1) * sizeof(int64_t));
  MIX_12_N = (1); MIX_12 = malloc((1) * sizeof(int64_t));
  MIX_13_N = (1); MIX_13 = malloc((1) * sizeof(int64_t));
  MIX_21_N = (1); MIX_21 = malloc((1) * sizeof(int64_t));
  MIX_23_N = (1); MIX_23 = malloc((1) * sizeof(int64_t));
  MIX_31_N = (1); MIX_31 = malloc((1) * sizeof(int64_t));
  MIX_32_N = (1); MIX_32 = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:9: IMUL */
  /* __expr1 = IMUL(D, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:9: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:9: IREDUCE_SUM */
  /* DU1 = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:10: IMUL */
  /* __expr3 = IMUL(U, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:10: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:10: IREDUCE_SUM */
  /* UU1 = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:11: IMUL */
  /* __expr5 = IMUL(D, UU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:11: IMUL */
  /* __expr6 = IMUL(U, DU1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU1[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:11: ISUB */
  /* R1 = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R1[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:12: IMUL */
  /* __expr7 = IMUL(R1, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:12: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:12: IREDUCE_SUM */
  /* FRAME_11 = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    FRAME_11[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:13: IMUL */
  /* __expr9 = IMUL(R1, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:13: IMUL */
  /* __expr10 = IMUL(__expr9, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:13: IREDUCE_SUM */
  /* FRAME_12 = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    FRAME_12[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:14: IMUL */
  /* __expr11 = IMUL(R1, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:14: IMUL */
  /* __expr12 = IMUL(__expr11, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)__expr11[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:14: IREDUCE_SUM */
  /* FRAME_13 = IREDUCE_SUM(__expr12) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr12[e_i]);
    FRAME_13[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:15: IMUL */
  /* __expr13 = IMUL(R1, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)R1[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:15: IREDUCE_SUM */
  /* SIGNAL_1 = IREDUCE_SUM(__expr13) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr13[e_i]);
    SIGNAL_1[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:17: IMUL */
  /* __expr14 = IMUL(D, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:17: IMUL */
  /* __expr15 = IMUL(__expr14, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)__expr14[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:17: IREDUCE_SUM */
  /* DU2 = IREDUCE_SUM(__expr15) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr15[e_i]);
    DU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:18: IMUL */
  /* __expr16 = IMUL(U, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:18: IMUL */
  /* __expr17 = IMUL(__expr16, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)__expr16[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:18: IREDUCE_SUM */
  /* UU2 = IREDUCE_SUM(__expr17) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr17[e_i]);
    UU2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:19: IMUL */
  /* __expr18 = IMUL(D, UU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:19: IMUL */
  /* __expr19 = IMUL(U, DU2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU2[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:19: ISUB */
  /* R2 = ISUB(__expr18, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R2[e_i] = (int64_t)((uint64_t)__expr18[e_i] - (uint64_t)(__expr19[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:20: IMUL */
  /* __expr20 = IMUL(R2, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:20: IMUL */
  /* __expr21 = IMUL(__expr20, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)__expr20[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:20: IREDUCE_SUM */
  /* FRAME_21 = IREDUCE_SUM(__expr21) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr21[e_i]);
    FRAME_21[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:21: IMUL */
  /* __expr22 = IMUL(R2, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:21: IMUL */
  /* __expr23 = IMUL(__expr22, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)__expr22[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:21: IREDUCE_SUM */
  /* FRAME_22 = IREDUCE_SUM(__expr23) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr23[e_i]);
    FRAME_22[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:22: IMUL */
  /* __expr24 = IMUL(R2, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:22: IMUL */
  /* __expr25 = IMUL(__expr24, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)__expr24[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:22: IREDUCE_SUM */
  /* FRAME_23 = IREDUCE_SUM(__expr25) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr25[e_i]);
    FRAME_23[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:23: IMUL */
  /* __expr26 = IMUL(R2, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)R2[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:23: IREDUCE_SUM */
  /* SIGNAL_2 = IREDUCE_SUM(__expr26) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr26[e_i]);
    SIGNAL_2[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:25: IMUL */
  /* __expr27 = IMUL(D, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:25: IMUL */
  /* __expr28 = IMUL(__expr27, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)__expr27[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:25: IREDUCE_SUM */
  /* DU3 = IREDUCE_SUM(__expr28) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr28[e_i]);
    DU3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:26: IMUL */
  /* __expr29 = IMUL(U, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:26: IMUL */
  /* __expr30 = IMUL(__expr29, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)__expr29[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:26: IREDUCE_SUM */
  /* UU3 = IREDUCE_SUM(__expr30) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr30[e_i]);
    UU3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:27: IMUL */
  /* __expr31 = IMUL(D, UU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:27: IMUL */
  /* __expr32 = IMUL(U, DU3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU3[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:27: ISUB */
  /* R3 = ISUB(__expr31, __expr32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R3[e_i] = (int64_t)((uint64_t)__expr31[e_i] - (uint64_t)(__expr32[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:28: IMUL */
  /* __expr33 = IMUL(R3, G1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(G1[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:28: IMUL */
  /* __expr34 = IMUL(__expr33, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)__expr33[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:28: IREDUCE_SUM */
  /* FRAME_31 = IREDUCE_SUM(__expr34) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr34[e_i]);
    FRAME_31[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:29: IMUL */
  /* __expr35 = IMUL(R3, G2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(G2[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:29: IMUL */
  /* __expr36 = IMUL(__expr35, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)__expr35[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:29: IREDUCE_SUM */
  /* FRAME_32 = IREDUCE_SUM(__expr36) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr36[e_i]);
    FRAME_32[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:30: IMUL */
  /* __expr37 = IMUL(R3, G3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(G3[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:30: IMUL */
  /* __expr38 = IMUL(__expr37, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)__expr37[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:30: IREDUCE_SUM */
  /* FRAME_33 = IREDUCE_SUM(__expr38) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr38[e_i]);
    FRAME_33[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:31: IMUL */
  /* __expr39 = IMUL(R3, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)R3[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:31: IREDUCE_SUM */
  /* SIGNAL_3 = IREDUCE_SUM(__expr39) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr39[e_i]);
    SIGNAL_3[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:33: IEQ */
  /* MIX_12 = IEQ(FRAME_12, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_12[e_i] = (int64_t)((FRAME_12[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:34: IEQ */
  /* MIX_13 = IEQ(FRAME_13, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_13[e_i] = (int64_t)((FRAME_13[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:35: IEQ */
  /* MIX_21 = IEQ(FRAME_21, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_21[e_i] = (int64_t)((FRAME_21[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:36: IEQ */
  /* MIX_23 = IEQ(FRAME_23, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_23[e_i] = (int64_t)((FRAME_23[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:37: IEQ */
  /* MIX_31 = IEQ(FRAME_31, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_31[e_i] = (int64_t)((FRAME_31[e_i]) == (0LL));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/frame-matrix-detector:38: IEQ */
  /* MIX_32 = IEQ(FRAME_32, 0) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    MIX_32[e_i] = (int64_t)((FRAME_32[e_i]) == (0LL));
  }}
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(R1, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(R2, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(R3, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL_1, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL_2, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL_3, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(FRAME_11, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(FRAME_12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(FRAME_13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(FRAME_21, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(FRAME_22, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(FRAME_23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(FRAME_31, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(FRAME_32, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(FRAME_33, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(MIX_12, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(MIX_13, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(MIX_21, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(MIX_23, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(MIX_31, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(MIX_32, 8, 1, _fp); fclose(_fp); }
  return 0;
}
