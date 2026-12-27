/* OpenMP anti-diagonal wavefront. Three diagonals, indexed by row i. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Params p = parse_params(argc, argv);
    int n = p.n, m = p.m;
    char *A = gen_seq(2u * p.seed, 1, n), *B = gen_seq(2u * p.seed + 1u, 1, m);
    int *buf[3];
    for (int k = 0; k < 3; k++)
        if (!(buf[k] = calloc((size_t)n + 1, sizeof(int)))) { perror("calloc"); return 1; }
    Result res = result_init();
    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result loc = result_init();
        for (int d = 2; d <= n + m; d++) {
            /* private pointers, rotated identically by every thread */
            int *cur = buf[d % 3], *d1 = buf[(d + 2) % 3], *d2 = buf[(d + 1) % 3];
            int lo = max2(1, d - m), hi = min2(n, d - 1);
            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                int j = d - i;
                int v = d2[i - 1] + (A[i - 1] == B[j - 1] ? p.match : p.mismatch);
                v = max2(v, d1[i - 1] + p.gap);   /* up   */
                v = max2(v, d1[i] + p.gap);       /* left */
                v = max2(v, 0);
                cur[i] = v;
                loc.sum += (uint32_t)v;
                if (v >= loc.best) result_cell(&loc, v, i, j);
            }
        }
        #pragma omp critical
        result_merge(&res, &loc);
    }
    result_print(&res, omp_get_wtime() - t0);
    for (int k = 0; k < 3; k++) free(buf[k]);
    free(A); free(B);
    return 0;
}
