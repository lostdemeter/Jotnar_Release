#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *R; static int64_t R_N;
static int64_t *W; static int64_t W_N;
static int64_t *EXPECT; static int64_t EXPECT_N;
static int64_t *WCOL; static int64_t WCOL_N;
static int64_t *SIGNAL; static int64_t SIGNAL_N;
static int64_t *SIGNAL_DIFF; static int64_t SIGNAL_DIFF_N;
int main(int argc, char **argv) {
  if (argc != 7) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); R_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    R = malloc(R_N * sizeof(int64_t)); if (fread(R, 8, R_N, _fp) != (size_t)R_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); W_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    W = malloc(W_N * sizeof(int64_t)); if (fread(W, 8, W_N, _fp) != (size_t)W_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT = malloc(EXPECT_N * sizeof(int64_t)); if (fread(EXPECT, 8, EXPECT_N, _fp) != (size_t)EXPECT_N) return 2; fclose(_fp); }
  WCOL_N = (3); WCOL = malloc((3) * sizeof(int64_t));
  SIGNAL_N = (1); SIGNAL = malloc((1) * sizeof(int64_t));
  SIGNAL_DIFF_N = (1); SIGNAL_DIFF = malloc((1) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-signal:5: RESHAPE2 */
  /* WCOL = RESHAPE2(W) */
  memcpy(WCOL, W, 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-signal:6: IMATMUL */
  /* SIGNAL = IMATMUL(R, WCOL) exact 64-bit wrap, [1x3] * [3x1] */
  for (int64_t i_i = 0; i_i < 1; ++i_i) {
    for (int64_t j_i = 0; j_i < 1; ++j_i) {
      int64_t _acc = 0;
      for (int64_t k_i = 0; k_i < 3; ++k_i)
        _acc = (int64_t)((uint64_t)_acc + (uint64_t)((int64_t)((uint64_t)R[i_i * 3 + k_i] * (uint64_t)WCOL[k_i * 1 + j_i])));
      SIGNAL[i_i * 1 + j_i] = _acc;
    }
  }
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-signal:7: ISUB */
  /* SIGNAL_DIFF = ISUB(SIGNAL, EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 1; ++e_i)
    SIGNAL_DIFF[e_i] = (int64_t)((uint64_t)SIGNAL[e_i] - (uint64_t)(EXPECT[e_i]));
  { FILE *_fp = fopen(argv[4], "wb"); if (!_fp) return 3;
    fwrite(WCOL, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL, 8, 1, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "wb"); if (!_fp) return 3;
    fwrite(SIGNAL_DIFF, 8, 1, _fp); fclose(_fp); }
  return 0;
}
