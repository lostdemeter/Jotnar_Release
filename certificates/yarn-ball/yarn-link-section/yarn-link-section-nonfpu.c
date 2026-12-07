#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *D; static int64_t D_N;
static int64_t *U; static int64_t U_N;
static int64_t *G; static int64_t G_N;
static int64_t *R; static int64_t R_N;
static int64_t *ORTH; static int64_t ORTH_N;
static int64_t *DEC_DIFF; static int64_t DEC_DIFF_N;
static int64_t *DU; static int64_t DU_N;
static int64_t *UU; static int64_t UU_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
static int64_t *__expr8; int64_t __expr8_N;
static int64_t *__expr9; int64_t __expr9_N;
static int64_t *__expr10; int64_t __expr10_N;
static int64_t *__expr11; int64_t __expr11_N;
int main(int argc, char **argv) {
  if (argc != 9) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D = malloc(D_N * sizeof(int64_t)); if (fread(D, 8, D_N, _fp) != (size_t)D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G = malloc(G_N * sizeof(int64_t)); if (fread(G, 8, G_N, _fp) != (size_t)G_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  __expr8_N = (3); __expr8 = malloc((3) * sizeof(int64_t));
  __expr9_N = (3); __expr9 = malloc((3) * sizeof(int64_t));
  __expr10_N = (3); __expr10 = malloc((3) * sizeof(int64_t));
  __expr11_N = (3); __expr11 = malloc((3) * sizeof(int64_t));
  R_N = (3); R = malloc((3) * sizeof(int64_t));
  ORTH_N = (1); ORTH = malloc((1) * sizeof(int64_t));
  DEC_DIFF_N = (3); DEC_DIFF = malloc((3) * sizeof(int64_t));
  DU_N = (1); DU = malloc((1) * sizeof(int64_t));
  UU_N = (1); UU = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:5: IMUL */
  /* __expr1 = IMUL(D, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:5: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:5: IREDUCE_SUM */
  /* DU = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:6: IMUL */
  /* __expr3 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:6: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:6: IREDUCE_SUM */
  /* UU = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:7: IMUL */
  /* __expr5 = IMUL(D, UU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:7: IMUL */
  /* __expr6 = IMUL(U, DU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:7: ISUB */
  /* R = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:8: IMUL */
  /* __expr7 = IMUL(R, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:8: IMUL */
  /* __expr8 = IMUL(__expr7, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr8[e_i] = (int64_t)((uint64_t)__expr7[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:8: IREDUCE_SUM */
  /* ORTH = IREDUCE_SUM(__expr8) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr8[e_i]);
    ORTH[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:9: IMUL */
  /* __expr9 = IMUL(D, UU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr9[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:9: IMUL */
  /* __expr10 = IMUL(U, DU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr10[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:9: IADD */
  /* __expr11 = IADD(R, __expr10) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr11[e_i] = (int64_t)((uint64_t)R[e_i] + (uint64_t)(__expr10[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-section:9: ISUB */
  /* DEC_DIFF = ISUB(__expr9, __expr11) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    DEC_DIFF[e_i] = (int64_t)((uint64_t)__expr9[e_i] - (uint64_t)(__expr11[e_i]));
  { FILE *_fp = fopen(argv[4], "wb"); if (!_fp) return 3;
    fwrite(R, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "wb"); if (!_fp) return 3;
    fwrite(ORTH, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "wb"); if (!_fp) return 3;
    fwrite(DEC_DIFF, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(DU, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(UU, 8, 1, _fp); fclose(_fp); }
  return 0;
}
