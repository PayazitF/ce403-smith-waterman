/* MPI pipelined wavefront: columns over ranks, block rows of height Bh.
 * Usage: N M k [Bh] [T]
 * With -DHYBRID each block is computed with OpenMP tiles of size T (part D2). */
#include <mpi.h>
#include "tile.h"

int main(int argc, char **argv) {
    int prov;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    Params p = parse_params(argc, argv);
    int Bh = argc > 4 ? atoi(argv[4]) : 256;
    if (Bh < 1) Bh = 256;
#ifdef HYBRID
    int T = argc > 5 ? atoi(argv[5]) : 128;
    if (T < 1) T = 128;
#endif
    int wrank, wsize;
    MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    MPI_Comm_size(MPI_COMM_WORLD, &wsize);

    /* if P > M, the extra ranks stay idle */
    int P = wsize < p.m ? wsize : p.m;
    MPI_Comm comm;
    MPI_Comm_split(MPI_COMM_WORLD, wrank < P ? 0 : MPI_UNDEFINED, wrank, &comm);
    if (wrank >= P) { MPI_Finalize(); return 0; }
    int rank = wrank;

    int c0 = (int)((long long)rank * p.m / P), c1 = (int)((long long)(rank + 1) * p.m / P);
    int w = c1 - c0;
    char *A = gen_seq(2u * p.seed, 1, p.n);
    char *B = gen_seq(2u * p.seed + 1u, c0 + 1, w);   /* only my part of B */
    int *top = calloc((size_t)w, sizeof(int));
    int *left = malloc((size_t)Bh * sizeof(int));
    int *rbuf = malloc(((size_t)Bh + 1) * sizeof(int));
    int *sbuf = malloc(((size_t)Bh + 1) * sizeof(int));
    if (!top || !left || !rbuf || !sbuf) { perror("malloc"); MPI_Abort(MPI_COMM_WORLD, 1); }

    Result res = result_init();
    MPI_Request sreq = MPI_REQUEST_NULL;
    MPI_Barrier(comm);
    double t0 = MPI_Wtime();
    for (int row = 0; row < p.n; row += Bh) {
        int h = min2(Bh, p.n - row), corner = 0;
        if (rank > 0) {                 /* message: corner, then h border values */
            MPI_Recv(rbuf, h + 1, MPI_INT, rank - 1, 0, comm, MPI_STATUS_IGNORE);
            corner = rbuf[0];
            memcpy(left, rbuf + 1, (size_t)h * sizeof(int));
        } else {
            memset(left, 0, (size_t)h * sizeof(int));
        }
        int next_corner = top[w - 1];   /* H[row][c1], before top is overwritten */
#ifdef HYBRID
        rect_tiled(&p, A + row, B, row + 1, c0 + 1, h, w, corner, top, left, T, &res);
#else
        tile_compute(&p, A + row, B, row + 1, c0 + 1, h, w, corner, top, left, &res);
#endif
        if (rank < P - 1) {
            MPI_Wait(&sreq, MPI_STATUS_IGNORE);
            sbuf[0] = next_corner;
            memcpy(sbuf + 1, left, (size_t)h * sizeof(int));
            MPI_Isend(sbuf, h + 1, MPI_INT, rank + 1, 0, comm, &sreq);
        }
    }
    MPI_Wait(&sreq, MPI_STATUS_IGNORE);

    /* MPI_MAXLOC cannot express "smallest i, then smallest j" across column
     * strips, so: (1) global maximum, (2) smallest row-major index among the
     * ranks that hold it. */
    Result out = result_init();
    MPI_Reduce(&res.sum, &out.sum, 1, MPI_UINT32_T, MPI_SUM, 0, comm);
    MPI_Allreduce(&res.best, &out.best, 1, MPI_INT, MPI_MAX, comm);
    uint64_t key = UINT64_MAX, kmin = 0;
    if (res.best == out.best)
        key = (uint64_t)(res.i - 1) * (uint64_t)p.m + (uint64_t)(res.j - 1);
    MPI_Reduce(&key, &kmin, 1, MPI_UINT64_T, MPI_MIN, 0, comm);

    double t = MPI_Wtime() - t0, tmax;
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
    if (rank == 0) {
        out.i = (int)(kmin / (uint64_t)p.m) + 1;
        out.j = (int)(kmin % (uint64_t)p.m) + 1;
        result_print(&out, tmax);
    }
    free(A); free(B); free(top); free(left); free(rbuf); free(sbuf);
    MPI_Comm_free(&comm);
    MPI_Finalize();
    return 0;
}
