#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *D0; static int64_t D0_N;
static int64_t *DA; static int64_t DA_N;
static int64_t *DB; static int64_t DB_N;
static int64_t *U; static int64_t U_N;
static int64_t *G; static int64_t G_N;
static int64_t *W; static int64_t W_N;
static int64_t *DOSE_A; static int64_t DOSE_A_N;
static int64_t *DOSE_B; static int64_t DOSE_B_N;
static int64_t *R0; static int64_t R0_N;
static int64_t *RA; static int64_t RA_N;
static int64_t *RB; static int64_t RB_N;
static int64_t *R_EDIT; static int64_t R_EDIT_N;
static int64_t *E; static int64_t E_N;
static int64_t *ORTH0; static int64_t ORTH0_N;
static int64_t *ORTH_A; static int64_t ORTH_A_N;
static int64_t *ORTH_B; static int64_t ORTH_B_N;
static int64_t *ORTH_EDIT; static int64_t ORTH_EDIT_N;
static int64_t *SIG0; static int64_t SIG0_N;
static int64_t *SIGA; static int64_t SIGA_N;
static int64_t *SIGB; static int64_t SIGB_N;
static int64_t *SIG_EDIT; static int64_t SIG_EDIT_N;
static int64_t *SIG_LAW; static int64_t SIG_LAW_N;
static int64_t *N0; static int64_t N0_N;
static int64_t *NA; static int64_t NA_N;
static int64_t *NB; static int64_t NB_N;
static int64_t *N0A; static int64_t N0A_N;
static int64_t *N0B; static int64_t N0B_N;
static int64_t *NAB; static int64_t NAB_N;
static int64_t *NORM_EDIT; static int64_t NORM_EDIT_N;
static int64_t *NORM_SUM; static int64_t NORM_SUM_N;
static int64_t *NORM_LAW; static int64_t NORM_LAW_N;
static int64_t *CROSS_TERM; static int64_t CROSS_TERM_N;
static int64_t *CROSS_CLAIM; static int64_t CROSS_CLAIM_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DU0; int64_t DU0_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *UU0; int64_t UU0_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *DUA; int64_t DUA_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *UUA; int64_t UUA_N;
static int64_t *__expr11; int64_t __expr11_N;
static int64_t *__expr12; int64_t __expr12_N;
static int64_t *__expr13; int64_t __expr13_N;
static int64_t *__expr14; int64_t __expr14_N;
static int64_t *DUB; int64_t DUB_N;
static int64_t *__expr15; int64_t __expr15_N;
static int64_t *__expr16; int64_t __expr16_N;
static int64_t *UUB; int64_t UUB_N;
static int64_t *__expr17; int64_t __expr17_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *EA; int64_t EA_N;
static int64_t *EB; int64_t EB_N;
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
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *SIG_SUM; int64_t SIG_SUM_N;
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
static int64_t *__expr44; int64_t __expr44_N;
static int64_t *__expr45; int64_t __expr45_N;
static int64_t *__expr46; int64_t __expr46_N;
static int64_t *__expr47; int64_t __expr47_N;
static int64_t *DOSE_A_SQ; int64_t DOSE_A_SQ_N;
static int64_t *DOSE_B_SQ; int64_t DOSE_B_SQ_N;
static int64_t *DOSE_AB; int64_t DOSE_AB_N;
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *TERM0A; int64_t TERM0A_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *TERM0B; int64_t TERM0B_N;
static int64_t *TERM_AA; int64_t TERM_AA_N;
static int64_t *TERM_BB; int64_t TERM_BB_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *TERM_AB; int64_t TERM_AB_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *__expr52; int64_t __expr52_N;
static int64_t *__expr53; int64_t __expr53_N;
static int64_t *__expr54; int64_t __expr54_N;
int main(int argc, char **argv) {
  if (argc != 34) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D0_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D0 = malloc(D0_N * sizeof(int64_t)); if (fread(D0, 8, D0_N, _fp) != (size_t)D0_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DA_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DA = malloc(DA_N * sizeof(int64_t)); if (fread(DA, 8, DA_N, _fp) != (size_t)DA_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DB_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DB = malloc(DB_N * sizeof(int64_t)); if (fread(DB, 8, DB_N, _fp) != (size_t)DB_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); W_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    W = malloc(W_N * sizeof(int64_t)); if (fread(W, 8, W_N, _fp) != (size_t)W_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE_A_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE_A = malloc(DOSE_A_N * sizeof(int64_t)); if (fread(DOSE_A, 8, DOSE_A_N, _fp) != (size_t)DOSE_A_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DOSE_B_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DOSE_B = malloc(DOSE_B_N * sizeof(int64_t)); if (fread(DOSE_B, 8, DOSE_B_N, _fp) != (size_t)DOSE_B_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  DU0_N = (1); DU0 = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  UU0_N = (1); UU0 = malloc((1) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  DUA_N = (1); DUA = malloc((1) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  UUA_N = (1); UUA = malloc((1) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  __expr12_N = (3); __expr12 = malloc((3) * sizeof(int64_t));
  __expr13_N = (3); __expr13 = malloc((3) * sizeof(int64_t));
  __expr14_N = (3); __expr14 = malloc((3) * sizeof(int64_t));
  DUB_N = (1); DUB = malloc((1) * sizeof(int64_t));
  __expr15_N = (3); __expr15 = malloc((3) * sizeof(int64_t));
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  UUB_N = (1); UUB = malloc((1) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  __expr18_N = (3); __expr18 = malloc((3) * sizeof(int64_t));
  EA_N = (3); EA = malloc((3) * sizeof(int64_t));
  EB_N = (3); EB = malloc((3) * sizeof(int64_t));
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
  __expr29_N = (3); __expr29 = malloc((3) * sizeof(int64_t));
  __expr30_N = (3); __expr30 = malloc((3) * sizeof(int64_t));
  __expr31_N = (1); __expr31 = malloc((1) * sizeof(int64_t));
  __expr32_N = (1); __expr32 = malloc((1) * sizeof(int64_t));
  __expr33_N = (1); __expr33 = malloc((1) * sizeof(int64_t));
  SIG_SUM_N = (1); SIG_SUM = malloc((1) * sizeof(int64_t));
  __expr34_N = (3); __expr34 = malloc((3) * sizeof(int64_t));
  __expr35_N = (3); __expr35 = malloc((3) * sizeof(int64_t));
  __expr36_N = (3); __expr36 = malloc((3) * sizeof(int64_t));
  __expr37_N = (3); __expr37 = malloc((3) * sizeof(int64_t));
  __expr38_N = (3); __expr38 = malloc((3) * sizeof(int64_t));
  __expr39_N = (3); __expr39 = malloc((3) * sizeof(int64_t));
  __expr40_N = (3); __expr40 = malloc((3) * sizeof(int64_t));
  __expr41_N = (3); __expr41 = malloc((3) * sizeof(int64_t));
  __expr42_N = (3); __expr42 = malloc((3) * sizeof(int64_t));
  __expr43_N = (3); __expr43 = malloc((3) * sizeof(int64_t));
  __expr44_N = (3); __expr44 = malloc((3) * sizeof(int64_t));
  __expr45_N = (3); __expr45 = malloc((3) * sizeof(int64_t));
  __expr46_N = (3); __expr46 = malloc((3) * sizeof(int64_t));
  __expr47_N = (3); __expr47 = malloc((3) * sizeof(int64_t));
  DOSE_A_SQ_N = (1); DOSE_A_SQ = malloc((1) * sizeof(int64_t));
  DOSE_B_SQ_N = (1); DOSE_B_SQ = malloc((1) * sizeof(int64_t));
  DOSE_AB_N = (1); DOSE_AB = malloc((1) * sizeof(int64_t));
  __expr48_N = (1); __expr48 = malloc((1) * sizeof(int64_t));
  TERM0A_N = (1); TERM0A = malloc((1) * sizeof(int64_t));
  __expr49_N = (1); __expr49 = malloc((1) * sizeof(int64_t));
  TERM0B_N = (1); TERM0B = malloc((1) * sizeof(int64_t));
  TERM_AA_N = (1); TERM_AA = malloc((1) * sizeof(int64_t));
  TERM_BB_N = (1); TERM_BB = malloc((1) * sizeof(int64_t));
  __expr50_N = (1); __expr50 = malloc((1) * sizeof(int64_t));
  TERM_AB_N = (1); TERM_AB = malloc((1) * sizeof(int64_t));
  __expr51_N = (1); __expr51 = malloc((1) * sizeof(int64_t));
  __expr52_N = (1); __expr52 = malloc((1) * sizeof(int64_t));
  __expr53_N = (1); __expr53 = malloc((1) * sizeof(int64_t));
  __expr54_N = (1); __expr54 = malloc((1) * sizeof(int64_t));
  R0_N = (3); R0 = malloc((3) * sizeof(int64_t));
  RA_N = (3); RA = malloc((3) * sizeof(int64_t));
  RB_N = (3); RB = malloc((3) * sizeof(int64_t));
  R_EDIT_N = (3); R_EDIT = malloc((3) * sizeof(int64_t));
  E_N = (3); E = malloc((3) * sizeof(int64_t));
  ORTH0_N = (1); ORTH0 = malloc((1) * sizeof(int64_t));
  ORTH_A_N = (1); ORTH_A = malloc((1) * sizeof(int64_t));
  ORTH_B_N = (1); ORTH_B = malloc((1) * sizeof(int64_t));
  ORTH_EDIT_N = (1); ORTH_EDIT = malloc((1) * sizeof(int64_t));
  SIG0_N = (1); SIG0 = malloc((1) * sizeof(int64_t));
  SIGA_N = (1); SIGA = malloc((1) * sizeof(int64_t));
  SIGB_N = (1); SIGB = malloc((1) * sizeof(int64_t));
  SIG_EDIT_N = (1); SIG_EDIT = malloc((1) * sizeof(int64_t));
  SIG_LAW_N = (1); SIG_LAW = malloc((1) * sizeof(int64_t));
  N0_N = (1); N0 = malloc((1) * sizeof(int64_t));
  NA_N = (1); NA = malloc((1) * sizeof(int64_t));
  NB_N = (1); NB = malloc((1) * sizeof(int64_t));
  N0A_N = (1); N0A = malloc((1) * sizeof(int64_t));
  N0B_N = (1); N0B = malloc((1) * sizeof(int64_t));
  NAB_N = (1); NAB = malloc((1) * sizeof(int64_t));
  NORM_EDIT_N = (1); NORM_EDIT = malloc((1) * sizeof(int64_t));
  NORM_SUM_N = (1); NORM_SUM = malloc((1) * sizeof(int64_t));
  NORM_LAW_N = (1); NORM_LAW = malloc((1) * sizeof(int64_t));
  CROSS_TERM_N = (1); CROSS_TERM = malloc((1) * sizeof(int64_t));
  CROSS_CLAIM_N = (1); CROSS_CLAIM = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:10: IMUL */
  /* __expr1 = IMUL(D0, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D0[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:10: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:10: IREDUCE_SUM */
  /* DU0 = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:11: IMUL */
  /* __expr3 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:11: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:11: IREDUCE_SUM */
  /* UU0 = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:12: IMUL */
  /* __expr5 = IMUL(D0, UU0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D0[e_i] * (uint64_t)(UU0[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:12: IMUL */
  /* __expr6 = IMUL(U, DU0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU0[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:12: ISUB */
  /* R0 = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R0[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:13: IMUL */
  /* __expr7 = IMUL(DA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:13: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:13: IREDUCE_SUM */
  /* DUA = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    DUA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:14: IMUL */
  /* __expr9 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:14: IMUL */
  /* __expr10 = IMUL(__expr9, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)__expr9[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:14: IREDUCE_SUM */
  /* UUA = IREDUCE_SUM(__expr10) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr10[e_i]);
    UUA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:15: IMUL */
  /* __expr11 = IMUL(DA, UUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(UUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:15: IMUL */
  /* __expr12 = IMUL(U, DUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:15: ISUB */
  /* RA = ISUB(__expr11, __expr12) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RA[e_i] = (int64_t)((uint64_t)__expr11[e_i] - (uint64_t)(__expr12[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:16: IMUL */
  /* __expr13 = IMUL(DB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:16: IMUL */
  /* __expr14 = IMUL(__expr13, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)__expr13[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:16: IREDUCE_SUM */
  /* DUB = IREDUCE_SUM(__expr14) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr14[e_i]);
    DUB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:17: IMUL */
  /* __expr15 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:17: IMUL */
  /* __expr16 = IMUL(__expr15, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)__expr15[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:17: IREDUCE_SUM */
  /* UUB = IREDUCE_SUM(__expr16) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr16[e_i]);
    UUB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:18: IMUL */
  /* __expr17 = IMUL(DB, UUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(UUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:18: IMUL */
  /* __expr18 = IMUL(U, DUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:18: ISUB */
  /* RB = ISUB(__expr17, __expr18) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RB[e_i] = (int64_t)((uint64_t)__expr17[e_i] - (uint64_t)(__expr18[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:20: IMUL */
  /* EA = IMUL(RA, DOSE_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    EA[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(DOSE_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:21: IMUL */
  /* EB = IMUL(RB, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    EB[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:22: IADD */
  /* E = IADD(EA, EB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    E[e_i] = (int64_t)((uint64_t)EA[e_i] + (uint64_t)(EB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:23: IADD */
  /* R_EDIT = IADD(R0, E) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R_EDIT[e_i] = (int64_t)((uint64_t)R0[e_i] + (uint64_t)(E[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:25: IMUL */
  /* __expr19 = IMUL(R0, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:25: IMUL */
  /* __expr20 = IMUL(__expr19, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)__expr19[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:25: IREDUCE_SUM */
  /* ORTH0 = IREDUCE_SUM(__expr20) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr20[e_i]);
    ORTH0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:26: IMUL */
  /* __expr21 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:26: IMUL */
  /* __expr22 = IMUL(__expr21, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)__expr21[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:26: IREDUCE_SUM */
  /* ORTH_A = IREDUCE_SUM(__expr22) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr22[e_i]);
    ORTH_A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:27: IMUL */
  /* __expr23 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:27: IMUL */
  /* __expr24 = IMUL(__expr23, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)__expr23[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:27: IREDUCE_SUM */
  /* ORTH_B = IREDUCE_SUM(__expr24) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr24[e_i]);
    ORTH_B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:28: IMUL */
  /* __expr25 = IMUL(R_EDIT, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)R_EDIT[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:28: IMUL */
  /* __expr26 = IMUL(__expr25, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)__expr25[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:28: IREDUCE_SUM */
  /* ORTH_EDIT = IREDUCE_SUM(__expr26) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr26[e_i]);
    ORTH_EDIT[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:30: IMUL */
  /* __expr27 = IMUL(R0, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:30: IREDUCE_SUM */
  /* SIG0 = IREDUCE_SUM(__expr27) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr27[e_i]);
    SIG0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:31: IMUL */
  /* __expr28 = IMUL(RA, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:31: IREDUCE_SUM */
  /* SIGA = IREDUCE_SUM(__expr28) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr28[e_i]);
    SIGA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:32: IMUL */
  /* __expr29 = IMUL(RB, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:32: IREDUCE_SUM */
  /* SIGB = IREDUCE_SUM(__expr29) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr29[e_i]);
    SIGB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:33: IMUL */
  /* __expr30 = IMUL(R_EDIT, W) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)R_EDIT[e_i] * (uint64_t)(W[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:33: IREDUCE_SUM */
  /* SIG_EDIT = IREDUCE_SUM(__expr30) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr30[e_i]);
    SIG_EDIT[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:34: IMUL */
  /* __expr31 = IMUL(SIGA, DOSE_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)SIGA[e_i] * (uint64_t)(DOSE_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:34: IMUL */
  /* __expr32 = IMUL(SIGB, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)SIGB[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:34: IADD */
  /* __expr33 = IADD(__expr31, __expr32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)__expr31[e_i] + (uint64_t)(__expr32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:34: IADD */
  /* SIG_SUM = IADD(SIG0, __expr33) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIG_SUM[e_i] = (int64_t)((uint64_t)SIG0[e_i] + (uint64_t)(__expr33[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:35: ISUB */
  /* SIG_LAW = ISUB(SIG_EDIT, SIG_SUM) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIG_LAW[e_i] = (int64_t)((uint64_t)SIG_EDIT[e_i] - (uint64_t)(SIG_SUM[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:37: IMUL */
  /* __expr34 = IMUL(R0, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:37: IMUL */
  /* __expr35 = IMUL(__expr34, R0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)__expr34[e_i] * (uint64_t)(R0[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:37: IREDUCE_SUM */
  /* N0 = IREDUCE_SUM(__expr35) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr35[e_i]);
    N0[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:38: IMUL */
  /* __expr36 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:38: IMUL */
  /* __expr37 = IMUL(__expr36, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)__expr36[e_i] * (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:38: IREDUCE_SUM */
  /* NA = IREDUCE_SUM(__expr37) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr37[e_i]);
    NA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:39: IMUL */
  /* __expr38 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:39: IMUL */
  /* __expr39 = IMUL(__expr38, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)__expr38[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:39: IREDUCE_SUM */
  /* NB = IREDUCE_SUM(__expr39) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr39[e_i]);
    NB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:40: IMUL */
  /* __expr40 = IMUL(R0, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:40: IMUL */
  /* __expr41 = IMUL(__expr40, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)__expr40[e_i] * (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:40: IREDUCE_SUM */
  /* N0A = IREDUCE_SUM(__expr41) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr41[e_i]);
    N0A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:41: IMUL */
  /* __expr42 = IMUL(R0, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)R0[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:41: IMUL */
  /* __expr43 = IMUL(__expr42, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)__expr42[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:41: IREDUCE_SUM */
  /* N0B = IREDUCE_SUM(__expr43) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr43[e_i]);
    N0B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:42: IMUL */
  /* __expr44 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:42: IMUL */
  /* __expr45 = IMUL(__expr44, RB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)__expr44[e_i] * (uint64_t)(RB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:42: IREDUCE_SUM */
  /* NAB = IREDUCE_SUM(__expr45) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr45[e_i]);
    NAB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:43: IMUL */
  /* __expr46 = IMUL(R_EDIT, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)R_EDIT[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:43: IMUL */
  /* __expr47 = IMUL(__expr46, R_EDIT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)__expr46[e_i] * (uint64_t)(R_EDIT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:43: IREDUCE_SUM */
  /* NORM_EDIT = IREDUCE_SUM(__expr47) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr47[e_i]);
    NORM_EDIT[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:45: IMUL */
  /* DOSE_A_SQ = IMUL(DOSE_A, DOSE_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DOSE_A_SQ[e_i] = (int64_t)((uint64_t)DOSE_A[e_i] * (uint64_t)(DOSE_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:46: IMUL */
  /* DOSE_B_SQ = IMUL(DOSE_B, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DOSE_B_SQ[e_i] = (int64_t)((uint64_t)DOSE_B[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:47: IMUL */
  /* DOSE_AB = IMUL(DOSE_A, DOSE_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    DOSE_AB[e_i] = (int64_t)((uint64_t)DOSE_A[e_i] * (uint64_t)(DOSE_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:48: IMUL */
  /* __expr48 = IMUL(DOSE_A, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)DOSE_A[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:48: IMUL */
  /* TERM0A = IMUL(N0A, __expr48) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    TERM0A[e_i] = (int64_t)((uint64_t)N0A[e_i] * (uint64_t)(__expr48[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:49: IMUL */
  /* __expr49 = IMUL(DOSE_B, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)DOSE_B[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:49: IMUL */
  /* TERM0B = IMUL(N0B, __expr49) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    TERM0B[e_i] = (int64_t)((uint64_t)N0B[e_i] * (uint64_t)(__expr49[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:50: IMUL */
  /* TERM_AA = IMUL(NA, DOSE_A_SQ) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    TERM_AA[e_i] = (int64_t)((uint64_t)NA[e_i] * (uint64_t)(DOSE_A_SQ[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:51: IMUL */
  /* TERM_BB = IMUL(NB, DOSE_B_SQ) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    TERM_BB[e_i] = (int64_t)((uint64_t)NB[e_i] * (uint64_t)(DOSE_B_SQ[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:52: IMUL */
  /* __expr50 = IMUL(DOSE_AB, 2) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)DOSE_AB[e_i] * (uint64_t)(2LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:52: IMUL */
  /* TERM_AB = IMUL(NAB, __expr50) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    TERM_AB[e_i] = (int64_t)((uint64_t)NAB[e_i] * (uint64_t)(__expr50[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:53: ISUB */
  /* CROSS_TERM = ISUB(TERM_AB, 0) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CROSS_TERM[e_i] = (int64_t)((uint64_t)TERM_AB[e_i] - (uint64_t)(0LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:54: IADD */
  /* __expr51 = IADD(TERM_AB, TERM_BB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)TERM_AB[e_i] + (uint64_t)(TERM_BB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:54: IADD */
  /* __expr52 = IADD(TERM_AA, __expr51) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)TERM_AA[e_i] + (uint64_t)(__expr51[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:54: IADD */
  /* __expr53 = IADD(TERM0B, __expr52) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr53[e_i] = (int64_t)((uint64_t)TERM0B[e_i] + (uint64_t)(__expr52[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:54: IADD */
  /* __expr54 = IADD(TERM0A, __expr53) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr54[e_i] = (int64_t)((uint64_t)TERM0A[e_i] + (uint64_t)(__expr53[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:54: IADD */
  /* NORM_SUM = IADD(N0, __expr54) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NORM_SUM[e_i] = (int64_t)((uint64_t)N0[e_i] + (uint64_t)(__expr54[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:55: ISUB */
  /* NORM_LAW = ISUB(NORM_EDIT, NORM_SUM) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    NORM_LAW[e_i] = (int64_t)((uint64_t)NORM_EDIT[e_i] - (uint64_t)(NORM_SUM[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/edit-ball-two-strand:56: ISUB */
  /* CROSS_CLAIM = ISUB(CROSS_TERM, -80) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    CROSS_CLAIM[e_i] = (int64_t)((uint64_t)CROSS_TERM[e_i] - (uint64_t)(-80LL));
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(R0, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(RA, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(RB, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(R_EDIT, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(E, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(ORTH0, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(ORTH_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(ORTH_B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(ORTH_EDIT, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(SIG0, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(SIGA, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(SIGB, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(SIG_EDIT, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(SIG_LAW, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(N0, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(NA, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(NB, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(N0A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(N0B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(NAB, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(NORM_EDIT, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(NORM_SUM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(NORM_LAW, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(CROSS_TERM, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[33], "wb"); if (!_fp) return 3;
    fwrite(CROSS_CLAIM, 8, 1, _fp); fclose(_fp); }
  return 0;
}
