#ifndef TILE_H
#define TILE_H
#include <string.h>
#include "common.h"

/* Compute the h x w block whose first cell is (i0, j0).
 * a[0..h-1], b[0..w-1] : characters of the block
 * corner  : H[i0-1][j0-1]
 * top[w]  : in  H[i0-1][j0..]   out H[i0+h-1][j0..]
 * left[h] : in  H[i0..][j0-1]   out H[i0..][j0+w-1]        */
static void tile_compute(const Params *p, const char *a, const char *b,
                         int i0, int j0, int h, int w, int corner,
                         int *top, int *left, Result *res) {
    Result loc = *res;
    for (int r = 0; r < h; r++) {
        int diag = corner, l = left[r];
        corner = l;                       /* diagonal value for the next row */
        for (int c = 0; c < w; c++) {
            int up = top[c];
            int v = diag + (a[r] == b[c] ? p->match : p->mismatch);
            v = max2(v, up + p->gap);
            v = max2(v, l + p->gap);
            v = max2(v, 0);
            diag = up; top[c] = v; l = v;
            loc.sum += (uint32_t)v;
            if (v >= loc.best) result_cell(&loc, v, i0 + r, j0 + c);
        }
        left[r] = l;
    }
    *res = loc;
}

/* Same contract as tile_compute, but split into T x T tiles that are
 * processed as an OpenMP wavefront. */
static void rect_tiled(const Params *p, const char *a, const char *b,
                       int i0, int j0, int h, int w, int corner,
                       int *top, int *left, int T, Result *res) {
    int nti = (h + T - 1) / T, ntj = (w + T - 1) / T;
    /* One corner slot per tile diagonal ti - tj; tiles that run at the same
     * time have different ti - tj, so there is no race. */
    int *cor = (int *)malloc((size_t)(nti + ntj + 1) * sizeof(int));
    if (!cor) { perror("malloc"); exit(1); }
    cor[ntj] = corner;
    for (int tj = 1; tj < ntj; tj++) cor[ntj - tj] = top[tj * T - 1];
    for (int ti = 1; ti < nti; ti++) cor[ntj + ti] = left[ti * T - 1];

    #pragma omp parallel
    {
        Result loc = result_init();
        for (int d = 0; d < nti + ntj - 1; d++) {
            int lo = max2(0, d - ntj + 1), hi = min2(nti - 1, d);
            #pragma omp for schedule(dynamic, 1)
            for (int ti = lo; ti <= hi; ti++) {
                int tj = d - ti, r0 = ti * T, c0 = tj * T;
                int th = min2(T, h - r0), tw = min2(T, w - c0);
                int slot = ti - tj + ntj;
                tile_compute(p, a + r0, b + c0, i0 + r0, j0 + c0, th, tw,
                             cor[slot], top + c0, left + r0, &loc);
                cor[slot] = top[c0 + tw - 1];
            }   /* implicit barrier: one per tile diagonal */
        }
        #pragma omp critical
        result_merge(res, &loc);
    }
    free(cor);
}
#endif
