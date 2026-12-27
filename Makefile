CC ?= gcc
MPICC ?= mpicc
CFLAGS = -O3 -march=native -fopenmp -Wall

CPU = sw_seq sw_omp_diag sw_omp_tiled sw_mpi sw_hybrid pingpong

all: $(CPU)

sw_seq sw_omp_diag: %: %.c common.h
	$(CC) $(CFLAGS) $< -o $@

sw_omp_tiled: sw_omp_tiled.c common.h tile.h
	$(CC) $(CFLAGS) $< -o $@

sw_mpi: sw_mpi.c common.h tile.h
	$(MPICC) $(CFLAGS) $< -o $@

sw_hybrid: sw_mpi.c common.h tile.h
	$(MPICC) $(CFLAGS) -DHYBRID $< -o $@

pingpong: pingpong.c
	$(MPICC) $(CFLAGS) $< -o $@

cuda: sw_cuda

sw_cuda: sw_cuda.cu common.h
	nvcc -O3 -arch=native $< -o $@

clean:
	rm -f $(CPU) sw_cuda
