# Parallel Smith-Waterman (CE-403 term project)

| File | Contents |
|---|---|
| common.h | sequence generator, personal parameters, tie-break |
| tile.h | tile kernel and OpenMP tile wavefront |
| sw_seq.c | sequential baseline |
| sw_omp_diag.c, sw_omp_tiled.c | part A |
| sw_mpi.c, pingpong.c | part B (and D2 with -DHYBRID) |
| sw_cuda.cu | part C: naive, tiled, opt |

## Build and run
    make                  # CPU programs
    make cuda             # needs nvcc
    ./sw_seq N M k
    OMP_NUM_THREADS=8 ./sw_omp_diag N M k
    OMP_NUM_THREADS=8 ./sw_omp_tiled N M k T
    mpirun -np 4 ./sw_mpi N M k Bh
    OMP_NUM_THREADS=4 mpirun -np 1 --bind-to none ./sw_hybrid N M k Bh T
    ./sw_cuda N M k naive|tiled|opt T

## Measurements
    ./run_all.sh k        # CPU: logs/ and plots/
    ./run_gpu.sh k        # GPU: logs/ and plots/

Needs: gcc, OpenMPI, python3-matplotlib, GNU time.

## Profiling (part C)
    ./run_profile.sh k      # writes logs/profile.log
