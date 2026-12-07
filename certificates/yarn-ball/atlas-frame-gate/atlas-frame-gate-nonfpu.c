#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *FRAME_SAME_A; static int64_t FRAME_SAME_A_N;
static int64_t *FRAME_SAME_B; static int64_t FRAME_SAME_B_N;
static int64_t *FRAME_CROSS_A; static int64_t FRAME_CROSS_A_N;
static int64_t *FRAME_CROSS_B; static int64_t FRAME_CROSS_B_N;
static int64_t *SAME_GATE; static int64_t SAME_GATE_N;
static int64_t *SAME_OK; static int64_t SAME_OK_N;
static int64_t *CROSS_GATE; static int64_t CROSS_GATE_N;
int main(int argc, char **argv) {
  if (argc != 8) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_SAME_A_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME_SAME_A = malloc(FRAME_SAME_A_N * sizeof(int64_t)); if (fread(FRAME_SAME_A, 8, FRAME_SAME_A_N, _fp) != (size_t)FRAME_SAME_A_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_SAME_B_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME_SAME_B = malloc(FRAME_SAME_B_N * sizeof(int64_t)); if (fread(FRAME_SAME_B, 8, FRAME_SAME_B_N, _fp) != (size_t)FRAME_SAME_B_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_CROSS_A_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME_CROSS_A = malloc(FRAME_CROSS_A_N * sizeof(int64_t)); if (fread(FRAME_CROSS_A, 8, FRAME_CROSS_A_N, _fp) != (size_t)FRAME_CROSS_A_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_CROSS_B_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME_CROSS_B = malloc(FRAME_CROSS_B_N * sizeof(int64_t)); if (fread(FRAME_CROSS_B, 8, FRAME_CROSS_B_N, _fp) != (size_t)FRAME_CROSS_B_N) return 2; fclose(_fp); }
  SAME_GATE_N = (1); SAME_GATE = malloc((1) * sizeof(int64_t));
  SAME_OK_N = (1); SAME_OK = malloc((1) * sizeof(int64_t));
  CROSS_GATE_N = (1); CROSS_GATE = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-gate:6: IEQ */
  /* SAME_GATE = IEQ(FRAME_SAME_A, FRAME_SAME_B) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    SAME_GATE[e_i] = (int64_t)((FRAME_SAME_A[e_i]) == (FRAME_SAME_B[e_i]));
  }}
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-gate:7: ISUB */
  /* SAME_OK = ISUB(SAME_GATE, 1) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SAME_OK[e_i] = (int64_t)((uint64_t)SAME_GATE[e_i] - (uint64_t)(1LL));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/atlas-frame-gate:8: IEQ */
  /* CROSS_GATE = IEQ(FRAME_CROSS_A, FRAME_CROSS_B) exact */
  for (int64_t e_i = 0; e_i < 1; ++e_i) {{
    CROSS_GATE[e_i] = (int64_t)((FRAME_CROSS_A[e_i]) == (FRAME_CROSS_B[e_i]));
  }}
  { FILE *_fp = fopen(argv[5], "wb"); if (!_fp) return 3;
    fwrite(SAME_GATE, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "wb"); if (!_fp) return 3;
    fwrite(SAME_OK, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "wb"); if (!_fp) return 3;
    fwrite(CROSS_GATE, 8, 1, _fp); fclose(_fp); }
  return 0;
}
