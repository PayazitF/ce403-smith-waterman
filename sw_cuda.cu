/* CUDA wavefront. Usage: N M k mode [T]   mode = naive | tiled | opt
 * naive: one launch per anti-diagonal, one thread per cell, global memory.
 * tiled: one block per tile, T threads walk the tile's anti-diagonals in shared memory.
 * opt  : like tiled, but left/diagonal stay in registers (only "up" is shared). */
#include <string.h>
#include "common.h"

typedef unsigned long long u64;
#define POSMASK ((1ULL << 40) - 1)   /* row-major cell index; score in the top 24 bits */

/* Larger key = larger score, then smaller row-major index. One atomicMax does the tie-break. */
__host__ __device__ static inline u64 make_key(int v, int i, int j, int m) {
    u64 pos = (u64)(i - 1) * (u64)m + (u64)(j - 1);
    return ((u64)v << 40) | (POSMASK - pos);
}
__device__ static inline int score(const Params &p, char a, char b, int diag, int up, int left) {
    int v = diag + (a == b ? p.match : p.mismatch);
    v = max(v, up + p.gap);
    v = max(v, left + p.gap);
    return max(v, 0);
}

/* ---------- naive ---------- */
__global__ void naive_kernel(Params p, const char *A, const char *B, int d, int lo, int count,
                             const int *d2, const int *d1, int *cur,
                             unsigned *rowSum, u64 *rowKey) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    int i = lo + t, j = d - i;
    int v = score(p, A[i - 1], B[j - 1], d2[i - 1], d1[i - 1], d1[i]);
    cur[i] = v;
    rowSum[i] += (unsigned)v;                 /* one cell per row per diagonal: no race */
    u64 key = make_key(v, i, j, p.m);
    if (key > rowKey[i]) rowKey[i] = key;
}
__global__ void reduce_rows(int n, const unsigned *rowSum, const u64 *rowKey,
                            unsigned *sum, u64 *best) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > n) return;
    atomicAdd(sum, rowSum[i]);
    atomicMax(best, rowKey[i]);
}

/* ---------- tiled ---------- */
/* Thread r owns row r of the tile. REG selects the optimized variant. */
template <bool REG>
__global__ void tile_kernel(Params p, const char *A, const char *B, int T, int firstTi, int d,
                            int ntj, int *top, int *left, int *cor,
                            unsigned *sum, u64 *best) {
    extern __shared__ int sm[];
    int *sTop = sm, *sLeft = sm + T, *sH = sm + 2 * T;       /* sH: 3*T (2*T used if REG) */
    unsigned *sSum = (unsigned *)(sm + 5 * T);
    u64 *sKey = (u64 *)(sm + 6 * T);                          /* 6*T is even: aligned */

    int r = threadIdx.x;
    int ti = firstTi + blockIdx.x, tj = d - ti;
    int r0 = ti * T, c0 = tj * T;
    int h = min(T, p.n - r0), w = min(T, p.m - c0);
    int slot = ti - tj + ntj;

    if (r < w) sTop[r] = top[c0 + r];
    if (r < h) sLeft[r] = left[r0 + r];
    int corner = cor[slot];
    __syncthreads();                  /* all borders read before anything is overwritten */

    char a = r < h ? A[r0 + r] : 0;
    unsigned mySum = 0;
    u64 myKey = 0;
    /* register copies (REG): my left neighbour and my diagonal neighbour */
    int regLeft = r < h ? sLeft[r] : 0;
    int regDiag = r == 0 ? corner : (r < h ? sLeft[r - 1] : 0);

    for (int k = 0; k < h + w - 1; k++) {
        int c = k - r;
        if (r < h && c >= 0 && c < w) {
            int up, diag, lf;
            if (REG) {
                up = r == 0 ? sTop[c] : sH[((k + 1) & 1) * T + r - 1];
                diag = regDiag;
                lf = regLeft;
            } else {
                const int *p1 = sH + ((k + 2) % 3) * T, *p2 = sH + ((k + 1) % 3) * T;
                up = r == 0 ? sTop[c] : p1[r - 1];
                lf = c == 0 ? sLeft[r] : p1[r];
                if (c == 0) diag = r == 0 ? corner : sLeft[r - 1];
                else        diag = r == 0 ? sTop[c - 1] : p2[r - 1];
            }
            int v = score(p, a, B[c0 + c], diag, up, lf);
            if (REG) { sH[(k & 1) * T + r] = v; regLeft = v; regDiag = up; }
            else     { sH[(k % 3) * T + r] = v; }
            mySum += (unsigned)v;
            u64 key = make_key(v, r0 + r + 1, c0 + c + 1, p.m);
            if (key > myKey) myKey = key;
            if (r == h - 1) top[c0 + c] = v;               /* bottom border */
            if (c == w - 1) left[r0 + r] = v;              /* right border  */
            if (r == h - 1 && c == w - 1) cor[slot] = v;
        }
        __syncthreads();
    }

    sSum[r] = mySum; sKey[r] = myKey;                      /* block-level reduction */
    __syncthreads();
    if (r == 0) {
        unsigned s = 0; u64 kmax = 0;
        for (int t = 0; t < T; t++) { s += sSum[t]; if (sKey[t] > kmax) kmax = sKey[t]; }
        atomicAdd(sum, s);
        atomicMax(best, kmax);
    }
}

/* ---------- host ---------- */
#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

template <typename X> static X *dalloc(size_t count) {
    X *d = NULL;
    CK(cudaMalloc((void **)&d, count * sizeof(X)));
    CK(cudaMemset(d, 0, count * sizeof(X)));
    return d;
}

int main(int argc, char **argv) {
    Params p = parse_params(argc, argv);
    const char *mode = argc > 4 ? argv[4] : "opt";
    int T = argc > 5 ? atoi(argv[5]) : 256;
    if (T < 1 || T > 1024) { fprintf(stderr, "T must be 1..1024\n"); return 1; }
    int n = p.n, m = p.m;
    if ((u64)max2(p.match, 1) * (u64)min2(n, m) >= (1ULL << 24)) { fprintf(stderr, "input too large for key\n"); return 1; }

    char *A = gen_seq(2u * p.seed, 1, n), *B = gen_seq(2u * p.seed + 1u, 1, m);
    char *dA = dalloc<char>(n), *dB = dalloc<char>(m);
    CK(cudaMemcpy(dA, A, n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, B, m, cudaMemcpyHostToDevice));
    unsigned *dSum = dalloc<unsigned>(1);
    u64 *dBest = dalloc<u64>(1);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    if (strcmp(mode, "naive") == 0) {
        int *buf[3];
        for (int k = 0; k < 3; k++) buf[k] = dalloc<int>((size_t)n + 1);
        unsigned *rowSum = dalloc<unsigned>((size_t)n + 1);
        u64 *rowKey = dalloc<u64>((size_t)n + 1);
        CK(cudaEventRecord(e0));
        for (int d = 2; d <= n + m; d++) {
            int lo = max2(1, d - m), count = min2(n, d - 1) - lo + 1;
            naive_kernel<<<(count + 255) / 256, 256>>>(p, dA, dB, d, lo, count,
                buf[(d + 1) % 3], buf[(d + 2) % 3], buf[d % 3], rowSum, rowKey);
        }
        reduce_rows<<<(n + 255) / 256, 256>>>(n, rowSum, rowKey, dSum, dBest);
        CK(cudaEventRecord(e1));
    } else {
        int reg = strcmp(mode, "opt") == 0;
        if (!reg && strcmp(mode, "tiled") != 0) { fprintf(stderr, "unknown mode\n"); return 1; }
        int nti = (n + T - 1) / T, ntj = (m + T - 1) / T;
        int *top = dalloc<int>(m), *left = dalloc<int>(n);
        int *cor = dalloc<int>((size_t)nti + ntj + 1);     /* table borders are all 0 */
        size_t smem = (size_t)6 * T * sizeof(int) + (size_t)T * sizeof(u64);
        CK(cudaEventRecord(e0));
        for (int d = 0; d < nti + ntj - 1; d++) {
            int lo = max2(0, d - ntj + 1), cnt = min2(nti - 1, d) - lo + 1;
            if (reg) tile_kernel<true><<<cnt, T, smem>>>(p, dA, dB, T, lo, d, ntj, top, left, cor, dSum, dBest);
            else     tile_kernel<false><<<cnt, T, smem>>>(p, dA, dB, T, lo, d, ntj, top, left, cor, dSum, dBest);
        }
        CK(cudaEventRecord(e1));
    }
    CK(cudaGetLastError());
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));

    unsigned sum; u64 key;
    CK(cudaMemcpy(&sum, dSum, sizeof sum, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&key, dBest, sizeof key, cudaMemcpyDeviceToHost));
    u64 pos = POSMASK - (key & POSMASK);
    Result res = {(int)(key >> 40), (int)(pos / (u64)m) + 1, (int)(pos % (u64)m) + 1, sum};
    result_print(&res, ms / 1000.0);
    free(A); free(B);
    return 0;
}
