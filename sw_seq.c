/* Sequential baseline: two row buffers, O(M) memory. */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Params p = parse_params(argc, argv);
    char *A = gen_seq(2u * p.seed, 1, p.n), *B = gen_seq(2u * p.seed + 1u, 1, p.m);
    int *prev = calloc((size_t)p.m + 1, sizeof(int)), *cur = calloc((size_t)p.m + 1, sizeof(int));
    if (!prev || !cur) { perror("calloc"); return 1; }
    Result res = result_init();
    double t0 = omp_get_wtime();
    for (int i = 1; i <= p.n; i++) {
        for (int j = 1; j <= p.m; j++) {
            int v = prev[j - 1] + (A[i - 1] == B[j - 1] ? p.match : p.mismatch);
            v = max2(v, prev[j] + p.gap);
            v = max2(v, cur[j - 1] + p.gap);
            v = max2(v, 0);
            cur[j] = v;
            res.sum += (uint32_t)v;
            if (v > res.best) { res.best = v; res.i = i; res.j = j; }  /* row-major: first wins */
        }
        int *t = prev; prev = cur; cur = t;
    }
    result_print(&res, omp_get_wtime() - t0);
    free(A); free(B); free(prev); free(cur);
    return 0;
}
