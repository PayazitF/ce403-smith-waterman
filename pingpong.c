/* Ping-pong between ranks 0 and 1. Output: bytes,seconds (one-way). */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) { fprintf(stderr, "need 2 ranks\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int max = 16 * 1024 * 1024;
    char *buf = calloc(max, 1);
    if (rank == 0) printf("bytes,seconds\n");
    for (int n = 1; n <= max; n *= 2) {
        int reps = n < 65536 ? 2000 : 50;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = 0;
        for (int r = -10; r < reps; r++) {      /* 10 warm-up rounds */
            if (r == 0) t0 = MPI_Wtime();
            if (rank == 0) {
                MPI_Send(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_CHAR, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else if (rank == 1) {
                MPI_Recv(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, n, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
            }
        }
        if (rank == 0) printf("%d,%.9e\n", n, (MPI_Wtime() - t0) / (2.0 * reps));
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
