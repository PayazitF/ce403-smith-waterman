#!/usr/bin/env bash
# GPU experiments (part C), e.g. on Google Colab.  Usage: ./run_gpu.sh <your k>
K=${1:?usage: ./run_gpu.sh <personal ID k>}
source "$(dirname "$0")/lib.sh"
make cuda sw_seq
rm -f logs/{gpu,gpu_tile,gpu_public}.log
{ date; nvidia-smi; nvcc --version; lscpu | grep 'Model name'; echo "k=$K"; } > logs/hardware_gpu.log
for s in "10 10" "1000 1000" "2000 3000" "20000 20000"; do
    for mode in naive tiled opt; do echo "$mode $s $(./sw_cuda $s 0 $mode 256)"; done
done | tee logs/gpu_public.log
N=100000
run gpu seq $N $N 0 1 ./sw_seq $N $N "$K"
for T in 32 64 128 256 512 1024; do
    run gpu_tile tiled $N $N $T 1 ./sw_cuda $N $N "$K" tiled $T
    run gpu_tile opt $N $N $T 1 ./sw_cuda $N $N "$K" opt $T
done
for mode in naive tiled opt; do run gpu $mode $N $N 256 1 ./sw_cuda $N $N "$K" $mode 256; done
python3 plot.py
