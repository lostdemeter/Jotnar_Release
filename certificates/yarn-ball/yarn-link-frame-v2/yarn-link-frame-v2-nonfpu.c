#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>



/* inputs: argv files, order below */
static int64_t *FRAME; static int64_t FRAME_N;
static int64_t *GTABLE; static int64_t GTABLE_N;
static int64_t *WTABLE; static int64_t WTABLE_N;
static int64_t *G_EXPECT; static int64_t G_EXPECT_N;
static int64_t *W_EXPECT; static int64_t W_EXPECT_N;
static int64_t *EXPECT; static int64_t EXPECT_N;
static int64_t *ZERO; static int64_t ZERO_N;
static int64_t *G; static int64_t G_N;
static int64_t *W; static int64_t W_N;
static int64_t *G_DIFF; static int64_t G_DIFF_N;
static int64_t *W_DIFF; static int64_t W_DIFF_N;
int main(int argc, char **argv) {
  if (argc != 12) return 9;
  { FILE *_fp = fopen(argv[1], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); FRAME_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    FRAME = malloc(FRAME_N * sizeof(int64_t)); if (fread(FRAME, 8, FRAME_N, _fp) != (size_t)FRAME_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[2], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); GTABLE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    GTABLE = malloc(GTABLE_N * sizeof(int64_t)); if (fread(GTABLE, 8, GTABLE_N, _fp) != (size_t)GTABLE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[3], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); WTABLE_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    WTABLE = malloc(WTABLE_N * sizeof(int64_t)); if (fread(WTABLE, 8, WTABLE_N, _fp) != (size_t)WTABLE_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[4], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); G_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    G_EXPECT = malloc(G_EXPECT_N * sizeof(int64_t)); if (fread(G_EXPECT, 8, G_EXPECT_N, _fp) != (size_t)G_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[5], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); W_EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    W_EXPECT = malloc(W_EXPECT_N * sizeof(int64_t)); if (fread(W_EXPECT, 8, W_EXPECT_N, _fp) != (size_t)W_EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[6], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); EXPECT_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    EXPECT = malloc(EXPECT_N * sizeof(int64_t)); if (fread(EXPECT, 8, EXPECT_N, _fp) != (size_t)EXPECT_N) return 2; fclose(_fp); }
  { FILE *_fp = fopen(argv[7], "rb"); if (!_fp) return 1;
    fseek(_fp, 0, SEEK_END); ZERO_N = ftell(_fp)/sizeof(int64_t); fseek(_fp, 0, SEEK_SET);
    ZERO = malloc(ZERO_N * sizeof(int64_t)); if (fread(ZERO, 8, ZERO_N, _fp) != (size_t)ZERO_N) return 2; fclose(_fp); }
  G_N = (3); G = malloc((3) * sizeof(int64_t));
  W_N = (3); W = malloc((3) * sizeof(int64_t));
  G_DIFF_N = (3); G_DIFF = malloc((3) * sizeof(int64_t));
  W_DIFF_N = (3); W_DIFF = malloc((3) * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-frame-v2:9: GATHER */
  /* G = GATHER(GTABLE, FRAME) materialized rows */
  for (int64_t g_i = 0; g_i < FRAME_N; ++g_i)
    memcpy(&G[g_i * 3], &GTABLE[FRAME[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-frame-v2:10: GATHER */
  /* W = GATHER(WTABLE, FRAME) materialized rows */
  for (int64_t g_i = 0; g_i < FRAME_N; ++g_i)
    memcpy(&W[g_i * 3], &WTABLE[FRAME[g_i] * 3], 3 * sizeof(int64_t));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-frame-v2:11: ISUB */
  /* G_DIFF = ISUB(G, G_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    G_DIFF[e_i] = (int64_t)((uint64_t)G[e_i] - (uint64_t)(G_EXPECT[e_i]));
  /* L/home/balrog/jotnar-integration/mcp-v2/repo/runs/yarn-link-frame-v2:12: ISUB */
  /* W_DIFF = ISUB(W, W_EXPECT) 64-bit wrap */
  for (int64_t e_i = 0; e_i < 3; ++e_i)
    W_DIFF[e_i] = (int64_t)((uint64_t)W[e_i] - (uint64_t)(W_EXPECT[e_i]));
  { FILE *_fp = fopen(argv[8], "wb"); if (!_fp) return 3;
    fwrite(G, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[9], "wb"); if (!_fp) return 3;
    fwrite(W, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[10], "wb"); if (!_fp) return 3;
    fwrite(G_DIFF, 8, 3, _fp); fclose(_fp); }
  { FILE *_fp = fopen(argv[11], "wb"); if (!_fp) return 3;
    fwrite(W_DIFF, 8, 3, _fp); fclose(_fp); }
  return 0;
}
