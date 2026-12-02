#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *FRAME; static int64_t FRAME_N;
static int64_t *CONCEPT; static int64_t CONCEPT_N;
static int64_t *D; static int64_t D_N;
static int64_t *U; static int64_t U_N;
static int64_t *GTABLE; static int64_t GTABLE_N;
static int64_t *EXPECTED_SIGNAL; static int64_t EXPECTED_SIGNAL_N;
static int64_t *G; static int64_t G_N;
static int64_t *R; static int64_t R_N;
static int64_t *SIGNAL; static int64_t SIGNAL_N;
static int64_t *SIGNAL_DIFF; static int64_t SIGNAL_DIFF_N;
/* intermediates */
static int64_t *__expr1; int64_t __expr1_N;
static int64_t *__expr2; int64_t __expr2_N;
static int64_t *DU; int64_t DU_N;
static int64_t *__expr3; int64_t __expr3_N;
static int64_t *__expr4; int64_t __expr4_N;
static int64_t *UU; int64_t UU_N;
static int64_t *__expr5; int64_t __expr5_N;
static int64_t *__expr6; int64_t __expr6_N;
static int64_t *__expr7; int64_t __expr7_N;
int main(int argc, char **argv) {
  if (argc != 11) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME = malloc(FRAME_N * sizeof(int64_t)); if (fread(FRAME, 8, FRAME_N, _fp) != (size_t)FRAME_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); CONCEPT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    CONCEPT = malloc(CONCEPT_N * sizeof(int64_t)); if (fread(CONCEPT, 8, CONCEPT_N, _fp) != (size_t)CONCEPT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); D_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    D = malloc(D_N * sizeof(int64_t)); if (fread(D, 8, D_N, _fp) != (size_t)D_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); U_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    U = malloc(U_N * sizeof(int64_t)); if (fread(U, 8, U_N, _fp) != (size_t)U_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); GTABLE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    GTABLE = malloc(GTABLE_N * sizeof(int64_t)); if (fread(GTABLE, 8, GTABLE_N, _fp) != (size_t)GTABLE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECTED_SIGNAL_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECTED_SIGNAL = malloc(EXPECTED_SIGNAL_N * sizeof(int64_t)); if (fread(EXPECTED_SIGNAL, 8, EXPECTED_SIGNAL_N, _fp) != (size_t)EXPECTED_SIGNAL_N) return 2; fclose(_fp); }
  __expr1_N = (3); __expr1 = malloc((3) * sizeof(int64_t));
  __expr2_N = (3); __expr2 = malloc((3) * sizeof(int64_t));
  DU_N = (1); DU = malloc((1) * sizeof(int64_t));
  __expr3_N = (3); __expr3 = malloc((3) * sizeof(int64_t));
  __expr4_N = (3); __expr4 = malloc((3) * sizeof(int64_t));
  UU_N = (1); UU = malloc((1) * sizeof(int64_t));
  __expr5_N = (3); __expr5 = malloc((3) * sizeof(int64_t));
  __expr6_N = (3); __expr6 = malloc((3) * sizeof(int64_t));
  __expr7_N = (3); __expr7 = malloc((3) * sizeof(int64_t));
  G_N = (3); G = malloc((3) * sizeof(int64_t));
  R_N = (3); R = malloc((3) * sizeof(int64_t));
  SIGNAL_N = (1); SIGNAL = malloc((1) * sizeof(int64_t));
  SIGNAL_DIFF_N = (1); SIGNAL_DIFF = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:8: GATHER */
  /* G = GATHER(GTABLE, FRAME) materialized rows */
  for (int64_t g_i = 0; g_i < FRAME_N; ++g_i)
    memcpy(&G[g_i * 3], &GTABLE[FRAME[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:9: IMUL */
  /* __expr1 = IMUL(D, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr1[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:9: IMUL */
  /* __expr2 = IMUL(__expr1, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr2[e_i] = (int64_t)((uint64_t)__expr1[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:9: IREDUCE_SUM */
  /* DU = IREDUCE_SUM(__expr2) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr2[e_i]);
    DU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:10: IMUL */
  /* __expr3 = IMUL(U, G) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr3[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(G[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:10: IMUL */
  /* __expr4 = IMUL(__expr3, U) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr4[e_i] = (int64_t)((uint64_t)__expr3[e_i] * (uint64_t)(U[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:10: IREDUCE_SUM */
  /* UU = IREDUCE_SUM(__expr4) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr4[e_i]);
    UU[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:11: IMUL */
  /* __expr5 = IMUL(D, UU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr5[e_i] = (int64_t)((uint64_t)D[e_i] * (uint64_t)(UU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:11: IMUL */
  /* __expr6 = IMUL(U, DU) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr6[e_i] = (int64_t)((uint64_t)U[e_i] * (uint64_t)(DU[0]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:11: ISUB */
  /* R = ISUB(__expr5, __expr6) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    R[e_i] = (int64_t)((uint64_t)__expr5[e_i] - (uint64_t)(__expr6[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:12: IMUL */
  /* __expr7 = IMUL(R, CONCEPT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    __expr7[e_i] = (int64_t)((uint64_t)R[e_i] * (uint64_t)(CONCEPT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:12: IREDUCE_SUM */
  /* SIGNAL = IREDUCE_SUM(__expr7) exact 64-bit wrap over 3 elements */
  { int64_t _acc = 0;
    for (int64_t e_i = 0; e_i < 3; ++e_i)
      _acc = (int64_t)((uint64_t)_acc + (uint64_t)__expr7[e_i]);
    SIGNAL[0] = _acc; }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-query:13: ISUB */
  /* SIGNAL_DIFF = ISUB(SIGNAL, EXPECTED_SIGNAL) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIGNAL_DIFF[e_i] = (int64_t)((uint64_t)SIGNAL[e_i] - (uint64_t)(EXPECTED_SIGNAL[0]));
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(G, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(R, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL_DIFF, 8, 1, _fp); fclose(_fp); }
  return 0;
}
