/* OpenMP tiled wavefront. Usage: N M k [T] */
#include <omp.h>
#include "tile.h"

int main(int argc, char **argv) {
    Params p = parse_params(argc, argv);
    int T = argc > 4 ? atoi(argv[4]) : 256;
    if (T < 1) T = 256;
    char *A = gen_seq(2u * p.seed, 1, p.n), *B = gen_seq(2u * p.seed + 1u, 1, p.m);
    int *top = calloc((size_t)p.m, sizeof(int)), *left = calloc((size_t)p.n, sizeof(int));
    if (!top || !left) { perror("calloc"); return 1; }
    Result res = result_init();
    double t0 = omp_get_wtime();
    rect_tiled(&p, A, B, 1, 1, p.n, p.m, 0, top, left, T, &res);
    result_print(&res, omp_get_wtime() - t0);
    free(A); free(B); free(top); free(left);
    return 0;
}
