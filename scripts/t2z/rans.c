/*
 * rans.c — static rANS for uint16 symbol streams.
 *
 * Encoded file layout (little-endian):
 *   magic "RANS"
 *   u32 K              symbol count (1..65536)
 *   u64 N              number of symbols
 *   u32 freq[K]        normalized frequencies, sum == 65536
 *   u8  payload[]      rANS bytes
 *
 * Usage:
 *   rans encode <raw_u16> <K> <N> <out>
 *   rans decode <in> <out_u16>
 *
 * The model is static per stream.  Symbols are encoded in reverse order so
 * the decoder reads forward.  This is a storage codec only; it does not touch
 * the T2 arithmetic.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOT (1u << 16)
#define RANS_L (1u << 23)

static void die(const char *msg) {
    fprintf(stderr, "rans: %s\n", msg);
    exit(1);
}

typedef struct {
    uint64_t cnt;
    uint32_t s;
} Pair;

static int cmp_pair(const void *a, const void *b) {
    const Pair *x = (const Pair *)a;
    const Pair *y = (const Pair *)b;
    if (x->cnt != y->cnt) return x->cnt < y->cnt ? 1 : -1;
    return x->s < y->s ? -1 : (x->s > y->s);
}

/* Normalize counts to TOT, every used symbol gets at least 1. */
static uint32_t *normalize(const uint64_t *cnt, uint32_t k, uint64_t n) {
    if (k == 0 || k > TOT || n == 0) die("bad model size");
    uint32_t *freq = (uint32_t *)calloc(k, sizeof(uint32_t));
    if (!freq) die("oom");
    uint64_t slack = (uint64_t)TOT - k;
    uint64_t sum = 0;
    for (uint32_t s = 0; s < k; s++) {
        uint64_t f = 1 + (cnt[s] * slack) / n;
        freq[s] = (uint32_t)f;
        sum += f;
    }
    uint64_t rem = (uint64_t)TOT - sum;
    if (rem > 0) {
        Pair *p = (Pair *)malloc(sizeof(Pair) * k);
        if (!p) die("oom");
        for (uint32_t s = 0; s < k; s++) {
            p[s].cnt = cnt[s];
            p[s].s = s;
        }
        qsort(p, k, sizeof(Pair), cmp_pair);
        for (uint64_t i = 0; i < rem; i++) freq[p[i % k].s]++;
        free(p);
    }
    uint64_t check = 0;
    for (uint32_t s = 0; s < k; s++) check += freq[s];
    if (check != TOT) die("normalization failed");
    return freq;
}

static void encode(const char *raw_path, uint32_t k, uint64_t n, const char *out_path) {
    FILE *f = fopen(raw_path, "rb");
    if (!f) die("open raw");
    uint16_t *in = (uint16_t *)malloc((size_t)n * 2);
    if (!in) die("oom");
    if (fread(in, 2, (size_t)n, f) != (size_t)n) die("short raw");
    fclose(f);

    uint64_t *cnt = (uint64_t *)calloc(k, sizeof(uint64_t));
    if (!cnt) die("oom");
    for (uint64_t i = 0; i < n; i++) {
        if (in[i] >= k) die("symbol out of range");
        cnt[in[i]]++;
    }
    uint32_t *freq = normalize(cnt, k, n);
    uint32_t *start = (uint32_t *)malloc((size_t)k * 4);
    if (!start) die("oom");
    uint32_t acc = 0;
    for (uint32_t s = 0; s < k; s++) {
        start[s] = acc;
        acc += freq[s];
    }
    if (acc != TOT) die("freq sum");

    size_t cap = (size_t)n * 2 + 64;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) die("oom");
    uint8_t *ptr = buf + cap;
    uint32_t x = RANS_L;
    for (uint64_t ii = n; ii-- > 0;) {
        uint32_t s = in[ii];
        uint32_t fq = freq[s];
        uint32_t x_max = (uint32_t)(((uint64_t)(RANS_L >> 16) << 8) * fq);
        while (x >= x_max) {
            if (ptr == buf) die("output underflow");
            *--ptr = (uint8_t)(x & 0xFF);
            x >>= 8;
        }
        x = ((x / fq) << 16) + (x % fq) + start[s];
    }
    for (int i = 0; i < 4; i++) {
        if (ptr == buf) die("output underflow");
        *--ptr = (uint8_t)(x & 0xFF);
        x >>= 8;
    }
    size_t clen = (size_t)(buf + cap - ptr);

    FILE *o = fopen(out_path, "wb");
    if (!o) die("open out");
    fwrite("RANS", 1, 4, o);
    fwrite(&k, 4, 1, o);
    fwrite(&n, 8, 1, o);
    fwrite(freq, 4, (size_t)k, o);
    fwrite(ptr, 1, clen, o);
    fclose(o);

    free(in);
    free(cnt);
    free(freq);
    free(start);
    free(buf);
}

static void decode(const char *in_path, const char *out_path) {
    FILE *f = fopen(in_path, "rb");
    if (!f) die("open in");
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "RANS", 4) != 0) die("bad magic");
    uint32_t k;
    uint64_t n;
    if (fread(&k, 4, 1, f) != 1 || fread(&n, 8, 1, f) != 1) die("short header");
    if (k == 0 || k > TOT || n == 0) die("bad header");
    uint32_t *freq = (uint32_t *)malloc((size_t)k * 4);
    if (!freq) die("oom");
    if (fread(freq, 4, (size_t)k, f) != (size_t)k) die("short freq");
    uint64_t sum = 0;
    for (uint32_t s = 0; s < k; s++) sum += freq[s];
    if (sum != TOT) die("bad freq sum");

    uint32_t *start = (uint32_t *)malloc((size_t)k * 4);
    if (!start) die("oom");
    uint16_t *sym = (uint16_t *)malloc((size_t)TOT * 2);
    if (!sym) die("oom");
    uint32_t acc = 0;
    for (uint32_t s = 0; s < k; s++) {
        start[s] = acc;
        for (uint32_t j = 0; j < freq[s]; j++) sym[acc + j] = (uint16_t)s;
        acc += freq[s];
    }
    if (acc != TOT) die("bad table");

    long pos = ftell(f);
    fseek(f, 0, SEEK_END);
    long end = ftell(f);
    fseek(f, pos, SEEK_SET);
    size_t clen = (size_t)(end - pos);
    uint8_t *buf = (uint8_t *)malloc(clen ? clen : 1);
    if (!buf) die("oom");
    if (clen && fread(buf, 1, clen, f) != clen) die("short payload");
    fclose(f);
    uint8_t *ptr = buf;
    uint8_t *lim = buf + clen;

    uint32_t x = 0;
    for (int i = 0; i < 4; i++) {
        if (ptr >= lim) die("state underflow");
        x = (x << 8) | *ptr++;
    }
    uint16_t *out = (uint16_t *)malloc((size_t)n * 2);
    if (!out) die("oom");
    for (uint64_t i = 0; i < n; i++) {
        uint32_t slot = x & 0xFFFF;
        uint16_t s = sym[slot];
        out[i] = s;
        x = freq[s] * (x >> 16) + slot - start[s];
        while (x < RANS_L) {
            if (ptr >= lim) die("payload underflow");
            x = (x << 8) | *ptr++;
        }
    }
    FILE *o = fopen(out_path, "wb");
    if (!o) die("open out");
    fwrite(out, 2, (size_t)n, o);
    fclose(o);

    free(freq);
    free(start);
    free(sym);
    free(buf);
    free(out);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: rans encode <raw_u16> <K> <N> <out>\n       rans decode <in> <out_u16>\n");
        return 2;
    }
    if (strcmp(argv[1], "encode") == 0) {
        if (argc != 6) die("encode: want <raw> <K> <N> <out>");
        uint32_t k = (uint32_t)strtoul(argv[3], NULL, 10);
        uint64_t n = (uint64_t)strtoull(argv[4], NULL, 10);
        encode(argv[2], k, n, argv[5]);
        return 0;
    }
    if (strcmp(argv[1], "decode") == 0) {
        if (argc != 4) die("decode: want <in> <out>");
        decode(argv[2], argv[3]);
        return 0;
    }
    die("unknown mode");
    return 2;
}
