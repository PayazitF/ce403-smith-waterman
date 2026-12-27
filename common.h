#ifndef COMMON_H
#define COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline uint32_t fmix32(uint32_t x) { /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
static inline char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

typedef struct { int n, m, match, mismatch, gap; uint32_t seed; } Params;

/* Command line: N M k [extra options]. Personal parameters follow Section 3. */
static inline Params parse_params(int argc, char **argv) {
    static const int MA[8] = { 2, 3, 2, 3, 2, 3, 2, 3};
    static const int MI[8] = {-3,-3,-2,-4,-4,-3,-3,-4};
    static const int GA[8] = {-4,-5,-4,-5,-3,-6,-5,-6};
    Params p;
    if (argc < 4) { fprintf(stderr, "usage: %s N M k [options]\n", argv[0]); exit(1); }
    p.n = atoi(argv[1]); p.m = atoi(argv[2]);
    int k = atoi(argv[3]);
    if (p.n < 1 || p.m < 1 || k < 0) { fprintf(stderr, "need N,M >= 1 and k >= 0\n"); exit(1); }
    p.seed = 1000u * (uint32_t)k + 17u;
    p.match = MA[k % 8]; p.mismatch = MI[k % 8]; p.gap = GA[k % 8];
    return p;
}

/* Characters first..first+len-1 of stream sid (first is 1-based). */
static inline char *gen_seq(uint32_t sid, int first, int len) {
    char *s = (char *)malloc(len > 0 ? len : 1);
    if (!s) { perror("malloc"); exit(1); }
    for (int k = 0; k < len; k++) s[k] = seq_char(sid, (uint32_t)(first + k));
    return s;
}

typedef struct { int best, i, j; uint32_t sum; } Result;

static inline Result result_init(void) { Result r = {-1, 0, 0, 0u}; return r; }

/* Keep the larger score; on a tie keep the first cell in row-major order. */
static inline void result_cell(Result *r, int v, int i, int j) {
    if (v > r->best || (v == r->best && (i < r->i || (i == r->i && j < r->j)))) {
        r->best = v; r->i = i; r->j = j;
    }
}
static inline void result_merge(Result *a, const Result *b) {
    result_cell(a, b->best, b->i, b->j);
    a->sum += b->sum;
}
static inline void result_print(const Result *r, double t) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", r->best, r->i, r->j, r->sum, t);
}
static inline int max2(int a, int b) { return a > b ? a : b; }
static inline int min2(int a, int b) { return a < b ? a : b; }
#endif
