#!/usr/bin/env bash
# CPU experiments (parts A, B, D2).  Usage: ./run_all.sh <your k>
# QUICK=1 ./run_all.sh <k>  runs small sizes, only to check that everything works.
K=${1:?usage: ./run_all.sh <personal ID k>}
source "$(dirname "$0")/lib.sh"
make all
CORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)   # physical cores
if [ "${QUICK:-0}" = 1 ]; then RUNS=1; BIG=4000; MID=3000; else BIG=100000; MID=40000; fi
MPIRUN="mpirun"
[ "$(id -u)" = 0 ] && MPIRUN="mpirun --allow-run-as-root"
rm -f logs/{public,omp,mpi_bh,mpi_strong,mpi_weak,hybrid,summary}.log

PS=(); p=1; while [ $p -lt "$CORES" ]; do PS+=($p); p=$((p * 2)); done; PS+=("$CORES")

{ date; uname -a; lscpu; free -h; gcc --version | head -1; mpirun --version | head -1
  grep '^CFLAGS' Makefile; echo "k=$K physical_cores=$CORES"; } > logs/hardware.log

# public tests (ID 0)
for s in "10 10" "1000 1000" "2000 3000" "20000 20000"; do
    for v in sw_seq sw_omp_diag sw_omp_tiled; do echo "$v $s $(./$v $s 0)"; done
    echo "sw_mpi $s $($MPIRUN -np "$CORES" ./sw_mpi $s 0)"
done | tee logs/public.log

# A: tile size, then speedup
for T in 32 64 128 256 512 1024; do
    OMP_NUM_THREADS=$CORES run omp tiled_T $MID $MID $T "$CORES" ./sw_omp_tiled $MID $MID "$K" $T
done
BEST_T=$(python3 plot.py best-t)
echo "best_T=$BEST_T" >> logs/hardware.log
run omp seq $MID $MID 0 1 ./sw_seq $MID $MID "$K"
for t in "${PS[@]}"; do
    OMP_NUM_THREADS=$t run omp diag $MID $MID 0 "$t" ./sw_omp_diag $MID $MID "$K"
    OMP_NUM_THREADS=$t run omp tiled $MID $MID "$BEST_T" "$t" ./sw_omp_tiled $MID $MID "$K" "$BEST_T"
done

# B: ping-pong, block height, scaling
$MPIRUN -np 2 ./pingpong > logs/pingpong.csv
for bh in 4 16 64 256 1024 4096 8192; do
    run mpi_bh mpi $MID $MID $bh "$CORES" $MPIRUN -np "$CORES" ./sw_mpi $MID $MID "$K" $bh
done
for p in "${PS[@]}"; do
    run mpi_strong mpi $MID $MID 256 "$p" $MPIRUN -np "$p" ./sw_mpi $MID $MID "$K" 256
    W=$(python3 -c "print(round($MID * $p ** 0.5))")
    run mpi_weak mpi "$W" "$W" 256 "$p" $MPIRUN -np "$p" ./sw_mpi "$W" "$W" "$K" 256
done

# D2: pure MPI vs hybrid on the same number of cores
run hybrid mpi $MID $MID 256 "$CORES" $MPIRUN -np "$CORES" ./sw_mpi $MID $MID "$K" 256
for bh in 512 1024 2048; do
    OMP_NUM_THREADS=$CORES run hybrid hybrid $MID $MID $bh "$CORES" \
        $MPIRUN -np 1 --bind-to none ./sw_hybrid $MID $MID "$K" $bh 128
done

# summary at the graded size
run summary seq $BIG $BIG 0 1 ./sw_seq $BIG $BIG "$K"
OMP_NUM_THREADS=$CORES run summary omp_diag $BIG $BIG 0 "$CORES" ./sw_omp_diag $BIG $BIG "$K"
OMP_NUM_THREADS=$CORES run summary omp_tiled $BIG $BIG "$BEST_T" "$CORES" ./sw_omp_tiled $BIG $BIG "$K" "$BEST_T"
run summary mpi $BIG $BIG 256 "$CORES" $MPIRUN -np "$CORES" ./sw_mpi $BIG $BIG "$K" 256
for v in sw_seq sw_omp_tiled; do
    echo "== $v"; /usr/bin/time -v ./$v $BIG $BIG "$K" 2>&1 | grep -E 'best=|Maximum resident'
done > logs/memory.log
{ echo "== sw_mpi (one line per rank)"; $MPIRUN -np "$CORES" /usr/bin/time -f "max_rss_kb=%M" ./sw_mpi $BIG $BIG "$K" 256; } >> logs/memory.log 2>&1
python3 plot.py
