#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *DA; static int64_t DA_N;
static int64_t *UA; static int64_t UA_N;
static int64_t *WA; static int64_t WA_N;
static int64_t *DB; static int64_t DB_N;
static int64_t *UB; static int64_t UB_N;
static int64_t *WB; static int64_t WB_N;
static int64_t *G; static int64_t G_N;
static int64_t *RA; static int64_t RA_N;
static int64_t *RB; static int64_t RB_N;
static int64_t *RAW_A; static int64_t RAW_A_N;
static int64_t *SEC_A; static int64_t SEC_A_N;
static int64_t *RAW_B; static int64_t RAW_B_N;
static int64_t *SEC_B; static int64_t SEC_B_N;
static int64_t *RAW_AG; static int64_t RAW_AG_N;
static int64_t *SEC_AG; static int64_t SEC_AG_N;
static int64_t *RAW_DIFF; static int64_t RAW_DIFF_N;
static int64_t *RAW_DIFF_G; static int64_t RAW_DIFF_G_N;
static int64_t *SEC_DIFF; static int64_t SEC_DIFF_N;
static int64_t *SEC_DIFF_G; static int64_t SEC_DIFF_G_N;
static int64_t *SEC_RANK_STABLE; static int64_t SEC_RANK_STABLE_N;
static int64_t *ORTH_A; static int64_t ORTH_A_N;
static int64_t *ORTH_B; static int64_t ORTH_B_N;
static int64_t *DEC_A; static int64_t DEC_A_N;
static int64_t *DEC_B; static int64_t DEC_B_N;
static int64_t *SPLIT_A; static int64_t SPLIT_A_N;
static int64_t *SPLIT_AG; static int64_t SPLIT_AG_N;
static int64_t *SPLIT_B; static int64_t SPLIT_B_N;
static int64_t *GAUGE_A; static int64_t GAUGE_A_N;
static int64_t *SEC_GAUGE_A; static int64_t SEC_GAUGE_A_N;
static int64_t *RAW_GAUGE_A; static int64_t RAW_GAUGE_A_N;
static int64_t *UUA; static int64_t UUA_N;
static int64_t *UUB; static int64_t UUB_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DUA; int64_t DUA_N;
static int64_t *__expr3; int64_t __expr3_N;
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
static int64_t *UWA; int64_t UWA_N;
static int64_t *__expr18; int64_t __expr18_N;
static int64_t *__expr19; int64_t __expr19_N;
static int64_t *__expr20; int64_t __expr20_N;
static int64_t *__expr21; int64_t __expr21_N;
static int64_t *DAG; int64_t DAG_N;
static int64_t *__expr22; int64_t __expr22_N;
static int64_t *__expr23; int64_t __expr23_N;
static int64_t *DUAG; int64_t DUAG_N;
static int64_t *__expr24; int64_t __expr24_N;
static int64_t *__expr25; int64_t __expr25_N;
static int64_t *RAG; int64_t RAG_N;
static int64_t *__expr26; int64_t __expr26_N;
static int64_t *__expr27; int64_t __expr27_N;
static int64_t *__expr28; int64_t __expr28_N;
static int64_t *__expr29; int64_t __expr29_N;
static int64_t *__expr30; int64_t __expr30_N;
static int64_t *__expr31; int64_t __expr31_N;
static int64_t *__expr32; int64_t __expr32_N;
static int64_t *__expr33; int64_t __expr33_N;
static int64_t *__expr34; int64_t __expr34_N;
static int64_t *DUB; int64_t DUB_N;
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
static int64_t *__expr48; int64_t __expr48_N;
static int64_t *__expr49; int64_t __expr49_N;
static int64_t *UWB; int64_t UWB_N;
static int64_t *__expr50; int64_t __expr50_N;
static int64_t *__expr51; int64_t __expr51_N;
static int64_t *__expr52; int64_t __expr52_N;
int main(int argc, char **argv) {
  if (argc != 33) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DA_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DA = malloc(DA_N * sizeof(int64_t)); if (fread(DA, 8, DA_N, _fp) != (size_t)DA_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); UA_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    UA = malloc(UA_N * sizeof(int64_t)); if (fread(UA, 8, UA_N, _fp) != (size_t)UA_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); WA_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    WA = malloc(WA_N * sizeof(int64_t)); if (fread(WA, 8, WA_N, _fp) != (size_t)WA_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); DB_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    DB = malloc(DB_N * sizeof(int64_t)); if (fread(DB, 8, DB_N, _fp) != (size_t)DB_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); UB_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    UB = malloc(UB_N * sizeof(int64_t)); if (fread(UB, 8, UB_N, _fp) != (size_t)UB_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); WB_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    WB = malloc(WB_N * sizeof(int64_t)); if (fread(WB, 8, WB_N, _fp) != (size_t)WB_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  DUA_N = (1); DUA = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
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
  __expr16_N = (3); __expr16 = malloc((3) * sizeof(int64_t));
  __expr17_N = (3); __expr17 = malloc((3) * sizeof(int64_t));
  UWA_N = (1); UWA = malloc((1) * sizeof(int64_t));
  __expr18_N = (1); __expr18 = malloc((1) * sizeof(int64_t));
  __expr19_N = (1); __expr19 = malloc((1) * sizeof(int64_t));
  __expr20_N = (1); __expr20 = malloc((1) * sizeof(int64_t));
  __expr21_N = (3); __expr21 = malloc((3) * sizeof(int64_t));
  DAG_N = (3); DAG = malloc((3) * sizeof(int64_t));
  __expr22_N = (3); __expr22 = malloc((3) * sizeof(int64_t));
  __expr23_N = (3); __expr23 = malloc((3) * sizeof(int64_t));
  DUAG_N = (1); DUAG = malloc((1) * sizeof(int64_t));
  __expr24_N = (3); __expr24 = malloc((3) * sizeof(int64_t));
  __expr25_N = (3); __expr25 = malloc((3) * sizeof(int64_t));
  RAG_N = (3); RAG = malloc((3) * sizeof(int64_t));
  __expr26_N = (3); __expr26 = malloc((3) * sizeof(int64_t));
  __expr27_N = (3); __expr27 = malloc((3) * sizeof(int64_t));
  __expr28_N = (3); __expr28 = malloc((3) * sizeof(int64_t));
  __expr29_N = (3); __expr29 = malloc((3) * sizeof(int64_t));
  __expr30_N = (1); __expr30 = malloc((1) * sizeof(int64_t));
  __expr31_N = (1); __expr31 = malloc((1) * sizeof(int64_t));
  __expr32_N = (1); __expr32 = malloc((1) * sizeof(int64_t));
  __expr33_N = (3); __expr33 = malloc((3) * sizeof(int64_t));
  __expr34_N = (3); __expr34 = malloc((3) * sizeof(int64_t));
  DUB_N = (1); DUB = malloc((1) * sizeof(int64_t));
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
  __expr48_N = (3); __expr48 = malloc((3) * sizeof(int64_t));
  __expr49_N = (3); __expr49 = malloc((3) * sizeof(int64_t));
  UWB_N = (1); UWB = malloc((1) * sizeof(int64_t));
  __expr50_N = (1); __expr50 = malloc((1) * sizeof(int64_t));
  __expr51_N = (1); __expr51 = malloc((1) * sizeof(int64_t));
  __expr52_N = (1); __expr52 = malloc((1) * sizeof(int64_t));
  RA_N = (3); RA = malloc((3) * sizeof(int64_t));
  RB_N = (3); RB = malloc((3) * sizeof(int64_t));
  RAW_A_N = (1); RAW_A = malloc((1) * sizeof(int64_t));
  SEC_A_N = (1); SEC_A = malloc((1) * sizeof(int64_t));
  RAW_B_N = (1); RAW_B = malloc((1) * sizeof(int64_t));
  SEC_B_N = (1); SEC_B = malloc((1) * sizeof(int64_t));
  RAW_AG_N = (1); RAW_AG = malloc((1) * sizeof(int64_t));
  SEC_AG_N = (1); SEC_AG = malloc((1) * sizeof(int64_t));
  RAW_DIFF_N = (1); RAW_DIFF = malloc((1) * sizeof(int64_t));
  RAW_DIFF_G_N = (1); RAW_DIFF_G = malloc((1) * sizeof(int64_t));
  SEC_DIFF_N = (1); SEC_DIFF = malloc((1) * sizeof(int64_t));
  SEC_DIFF_G_N = (1); SEC_DIFF_G = malloc((1) * sizeof(int64_t));
  SEC_RANK_STABLE_N = (1); SEC_RANK_STABLE = malloc((1) * sizeof(int64_t));
  ORTH_A_N = (1); ORTH_A = malloc((1) * sizeof(int64_t));
  ORTH_B_N = (1); ORTH_B = malloc((1) * sizeof(int64_t));
  DEC_A_N = (3); DEC_A = malloc((3) * sizeof(int64_t));
  DEC_B_N = (3); DEC_B = malloc((3) * sizeof(int64_t));
  SPLIT_A_N = (1); SPLIT_A = malloc((1) * sizeof(int64_t));
  SPLIT_AG_N = (1); SPLIT_AG = malloc((1) * sizeof(int64_t));
  SPLIT_B_N = (1); SPLIT_B = malloc((1) * sizeof(int64_t));
  GAUGE_A_N = (3); GAUGE_A = malloc((3) * sizeof(int64_t));
  SEC_GAUGE_A_N = (1); SEC_GAUGE_A = malloc((1) * sizeof(int64_t));
  RAW_GAUGE_A_N = (1); RAW_GAUGE_A = malloc((1) * sizeof(int64_t));
  UUA_N = (1); UUA = malloc((1) * sizeof(int64_t));
  UUB_N = (1); UUB = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:10: IMUL */
  /* __expr1 = IMUL(DA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:10: IMUL */
  /* __expr2 = IMUL(__expr1, UA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(UA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:10: IREDUCE_SUM */
  /* DUA = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DUA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:11: IMUL */
  /* __expr3 = IMUL(UA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:11: IMUL */
  /* __expr4 = IMUL(__expr3, UA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(UA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:11: IREDUCE_SUM */
  /* UUA = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UUA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:12: IMUL */
  /* __expr5 = IMUL(DA, UUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(UUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:12: IMUL */
  /* __expr6 = IMUL(UA, DUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(DUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:12: ISUB */
  /* RA = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RA[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:13: IMUL */
  /* __expr7 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:13: IMUL */
  /* __expr8 = IMUL(__expr7, UA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(UA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:13: IREDUCE_SUM */
  /* ORTH_A = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    ORTH_A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:14: IMUL */
  /* __expr9 = IMUL(DA, UUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(UUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:14: IMUL */
  /* __expr10 = IMUL(UA, DUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(DUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:14: IADD */
  /* __expr11 = IADD(RA, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)RA[e_i] + (uint64_t)(__expr10[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:14: ISUB */
  /* DEC_A = ISUB(__expr9, __expr11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_A[e_i] = (int64_t)((uint64_t)__expr9[e_i] - (uint64_t)(__expr11[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:15: IMUL */
  /* __expr12 = IMUL(DA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr12[e_i] = (int64_t)((uint64_t)DA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:15: IMUL */
  /* __expr13 = IMUL(__expr12, WA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr13[e_i] = (int64_t)((uint64_t)__expr12[e_i] * (uint64_t)(WA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:15: IREDUCE_SUM */
  /* RAW_A = IREDUCE_SUM(__expr13) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr13[e_i]);
    RAW_A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:16: IMUL */
  /* __expr14 = IMUL(RA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr14[e_i] = (int64_t)((uint64_t)RA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:16: IMUL */
  /* __expr15 = IMUL(__expr14, WA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr15[e_i] = (int64_t)((uint64_t)__expr14[e_i] * (uint64_t)(WA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:16: IREDUCE_SUM */
  /* SEC_A = IREDUCE_SUM(__expr15) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr15[e_i]);
    SEC_A[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:17: IMUL */
  /* __expr16 = IMUL(UA, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr16[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:17: IMUL */
  /* __expr17 = IMUL(__expr16, WA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr17[e_i] = (int64_t)((uint64_t)__expr16[e_i] * (uint64_t)(WA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:17: IREDUCE_SUM */
  /* UWA = IREDUCE_SUM(__expr17) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr17[e_i]);
    UWA[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:18: IMUL */
  /* __expr18 = IMUL(UUA, RAW_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr18[e_i] = (int64_t)((uint64_t)UUA[e_i] * (uint64_t)(RAW_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:18: IMUL */
  /* __expr19 = IMUL(DUA, UWA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr19[e_i] = (int64_t)((uint64_t)DUA[e_i] * (uint64_t)(UWA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:18: IADD */
  /* __expr20 = IADD(SEC_A, __expr19) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr20[e_i] = (int64_t)((uint64_t)SEC_A[e_i] + (uint64_t)(__expr19[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:18: ISUB */
  /* SPLIT_A = ISUB(__expr18, __expr20) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_A[e_i] = (int64_t)((uint64_t)__expr18[e_i] - (uint64_t)(__expr20[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:20: IMUL */
  /* __expr21 = IMUL(UA, -3) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr21[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(-3LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:20: IADD */
  /* DAG = IADD(DA, __expr21) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DAG[e_i] = (int64_t)((uint64_t)DA[e_i] + (uint64_t)(__expr21[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:21: IMUL */
  /* __expr22 = IMUL(DAG, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr22[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:21: IMUL */
  /* __expr23 = IMUL(__expr22, UA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr23[e_i] = (int64_t)((uint64_t)__expr22[e_i] * (uint64_t)(UA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:21: IREDUCE_SUM */
  /* DUAG = IREDUCE_SUM(__expr23) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr23[e_i]);
    DUAG[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:22: IMUL */
  /* __expr24 = IMUL(DAG, UUA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr24[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(UUA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:22: IMUL */
  /* __expr25 = IMUL(UA, DUAG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr25[e_i] = (int64_t)((uint64_t)UA[e_i] * (uint64_t)(DUAG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:22: ISUB */
  /* RAG = ISUB(__expr24, __expr25) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RAG[e_i] = (int64_t)((uint64_t)__expr24[e_i] - (uint64_t)(__expr25[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:23: IMUL */
  /* __expr26 = IMUL(DAG, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr26[e_i] = (int64_t)((uint64_t)DAG[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:23: IMUL */
  /* __expr27 = IMUL(__expr26, WA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr27[e_i] = (int64_t)((uint64_t)__expr26[e_i] * (uint64_t)(WA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:23: IREDUCE_SUM */
  /* RAW_AG = IREDUCE_SUM(__expr27) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr27[e_i]);
    RAW_AG[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:24: IMUL */
  /* __expr28 = IMUL(RAG, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr28[e_i] = (int64_t)((uint64_t)RAG[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:24: IMUL */
  /* __expr29 = IMUL(__expr28, WA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr29[e_i] = (int64_t)((uint64_t)__expr28[e_i] * (uint64_t)(WA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:24: IREDUCE_SUM */
  /* SEC_AG = IREDUCE_SUM(__expr29) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr29[e_i]);
    SEC_AG[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:25: ISUB */
  /* GAUGE_A = ISUB(RAG, RA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    GAUGE_A[e_i] = (int64_t)((uint64_t)RAG[e_i] - (uint64_t)(RA[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:26: ISUB */
  /* SEC_GAUGE_A = ISUB(SEC_AG, SEC_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_GAUGE_A[e_i] = (int64_t)((uint64_t)SEC_AG[e_i] - (uint64_t)(SEC_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:27: IMUL */
  /* __expr30 = IMUL(UUA, RAW_AG) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr30[e_i] = (int64_t)((uint64_t)UUA[e_i] * (uint64_t)(RAW_AG[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:27: IMUL */
  /* __expr31 = IMUL(DUAG, UWA) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr31[e_i] = (int64_t)((uint64_t)DUAG[e_i] * (uint64_t)(UWA[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:27: IADD */
  /* __expr32 = IADD(SEC_AG, __expr31) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr32[e_i] = (int64_t)((uint64_t)SEC_AG[e_i] + (uint64_t)(__expr31[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:27: ISUB */
  /* SPLIT_AG = ISUB(__expr30, __expr32) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_AG[e_i] = (int64_t)((uint64_t)__expr30[e_i] - (uint64_t)(__expr32[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:28: ISUB */
  /* RAW_GAUGE_A = ISUB(RAW_AG, RAW_A) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RAW_GAUGE_A[e_i] = (int64_t)((uint64_t)RAW_AG[e_i] - (uint64_t)(RAW_A[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:30: IMUL */
  /* __expr33 = IMUL(DB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr33[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:30: IMUL */
  /* __expr34 = IMUL(__expr33, UB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr34[e_i] = (int64_t)((uint64_t)__expr33[e_i] * (uint64_t)(UB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:30: IREDUCE_SUM */
  /* DUB = IREDUCE_SUM(__expr34) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr34[e_i]);
    DUB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:31: IMUL */
  /* __expr35 = IMUL(UB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr35[e_i] = (int64_t)((uint64_t)UB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:31: IMUL */
  /* __expr36 = IMUL(__expr35, UB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr36[e_i] = (int64_t)((uint64_t)__expr35[e_i] * (uint64_t)(UB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:31: IREDUCE_SUM */
  /* UUB = IREDUCE_SUM(__expr36) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr36[e_i]);
    UUB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:32: IMUL */
  /* __expr37 = IMUL(DB, UUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr37[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(UUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:32: IMUL */
  /* __expr38 = IMUL(UB, DUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr38[e_i] = (int64_t)((uint64_t)UB[e_i] * (uint64_t)(DUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:32: ISUB */
  /* RB = ISUB(__expr37, __expr38) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    RB[e_i] = (int64_t)((uint64_t)__expr37[e_i] - (uint64_t)(__expr38[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:33: IMUL */
  /* __expr39 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr39[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:33: IMUL */
  /* __expr40 = IMUL(__expr39, UB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr40[e_i] = (int64_t)((uint64_t)__expr39[e_i] * (uint64_t)(UB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:33: IREDUCE_SUM */
  /* ORTH_B = IREDUCE_SUM(__expr40) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr40[e_i]);
    ORTH_B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:34: IMUL */
  /* __expr41 = IMUL(DB, UUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr41[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(UUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:34: IMUL */
  /* __expr42 = IMUL(UB, DUB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr42[e_i] = (int64_t)((uint64_t)UB[e_i] * (uint64_t)(DUB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:34: IADD */
  /* __expr43 = IADD(RB, __expr42) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr43[e_i] = (int64_t)((uint64_t)RB[e_i] + (uint64_t)(__expr42[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:34: ISUB */
  /* DEC_B = ISUB(__expr41, __expr43) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_B[e_i] = (int64_t)((uint64_t)__expr41[e_i] - (uint64_t)(__expr43[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:35: IMUL */
  /* __expr44 = IMUL(DB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr44[e_i] = (int64_t)((uint64_t)DB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:35: IMUL */
  /* __expr45 = IMUL(__expr44, WB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr45[e_i] = (int64_t)((uint64_t)__expr44[e_i] * (uint64_t)(WB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:35: IREDUCE_SUM */
  /* RAW_B = IREDUCE_SUM(__expr45) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr45[e_i]);
    RAW_B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:36: IMUL */
  /* __expr46 = IMUL(RB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr46[e_i] = (int64_t)((uint64_t)RB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:36: IMUL */
  /* __expr47 = IMUL(__expr46, WB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr47[e_i] = (int64_t)((uint64_t)__expr46[e_i] * (uint64_t)(WB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:36: IREDUCE_SUM */
  /* SEC_B = IREDUCE_SUM(__expr47) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr47[e_i]);
    SEC_B[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:37: IMUL */
  /* __expr48 = IMUL(UB, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr48[e_i] = (int64_t)((uint64_t)UB[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:37: IMUL */
  /* __expr49 = IMUL(__expr48, WB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr49[e_i] = (int64_t)((uint64_t)__expr48[e_i] * (uint64_t)(WB[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:37: IREDUCE_SUM */
  /* UWB = IREDUCE_SUM(__expr49) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr49[e_i]);
    UWB[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:38: IMUL */
  /* __expr50 = IMUL(UUB, RAW_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr50[e_i] = (int64_t)((uint64_t)UUB[e_i] * (uint64_t)(RAW_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:38: IMUL */
  /* __expr51 = IMUL(DUB, UWB) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr51[e_i] = (int64_t)((uint64_t)DUB[e_i] * (uint64_t)(UWB[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:38: IADD */
  /* __expr52 = IADD(SEC_B, __expr51) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    __expr52[e_i] = (int64_t)((uint64_t)SEC_B[e_i] + (uint64_t)(__expr51[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:38: ISUB */
  /* SPLIT_B = ISUB(__expr50, __expr52) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SPLIT_B[e_i] = (int64_t)((uint64_t)__expr50[e_i] - (uint64_t)(__expr52[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:40: ISUB */
  /* RAW_DIFF = ISUB(RAW_A, RAW_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RAW_DIFF[e_i] = (int64_t)((uint64_t)RAW_A[e_i] - (uint64_t)(RAW_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:41: ISUB */
  /* RAW_DIFF_G = ISUB(RAW_AG, RAW_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    RAW_DIFF_G[e_i] = (int64_t)((uint64_t)RAW_AG[e_i] - (uint64_t)(RAW_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:42: ISUB */
  /* SEC_DIFF = ISUB(SEC_A, SEC_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_DIFF[e_i] = (int64_t)((uint64_t)SEC_A[e_i] - (uint64_t)(SEC_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:43: ISUB */
  /* SEC_DIFF_G = ISUB(SEC_AG, SEC_B) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_DIFF_G[e_i] = (int64_t)((uint64_t)SEC_AG[e_i] - (uint64_t)(SEC_B[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/gauge-stable-rank:44: ISUB */
  /* SEC_RANK_STABLE = ISUB(SEC_DIFF_G, SEC_DIFF) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SEC_RANK_STABLE[e_i] = (int64_t)((uint64_t)SEC_DIFF_G[e_i] - (uint64_t)(SEC_DIFF[0]));
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(RA, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(RB, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(RAW_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(SEC_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[12], "wb"); if (!_fp) return 3;
    fwrite(RAW_B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[13], "wb"); if (!_fp) return 3;
    fwrite(SEC_B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[14], "wb"); if (!_fp) return 3;
    fwrite(RAW_AG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[15], "wb"); if (!_fp) return 3;
    fwrite(SEC_AG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[16], "wb"); if (!_fp) return 3;
    fwrite(RAW_DIFF, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[17], "wb"); if (!_fp) return 3;
    fwrite(RAW_DIFF_G, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[18], "wb"); if (!_fp) return 3;
    fwrite(SEC_DIFF, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[19], "wb"); if (!_fp) return 3;
    fwrite(SEC_DIFF_G, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[20], "wb"); if (!_fp) return 3;
    fwrite(SEC_RANK_STABLE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[21], "wb"); if (!_fp) return 3;
    fwrite(ORTH_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[22], "wb"); if (!_fp) return 3;
    fwrite(ORTH_B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[23], "wb"); if (!_fp) return 3;
    fwrite(DEC_A, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[24], "wb"); if (!_fp) return 3;
    fwrite(DEC_B, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[25], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[26], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_AG, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[27], "wb"); if (!_fp) return 3;
    fwrite(SPLIT_B, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[28], "wb"); if (!_fp) return 3;
    fwrite(GAUGE_A, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[29], "wb"); if (!_fp) return 3;
    fwrite(SEC_GAUGE_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[30], "wb"); if (!_fp) return 3;
    fwrite(RAW_GAUGE_A, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[31], "wb"); if (!_fp) return 3;
    fwrite(UUA, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[32], "wb"); if (!_fp) return 3;
    fwrite(UUB, 8, 1, _fp); fclose(_fp); }
  return 0;
}
