#!/usr/bin/env bash
# Profiler evidence for part C (run on the GPU machine after run_gpu.sh).  Usage: ./run_profile.sh <k>
K=${1:?usage: ./run_profile.sh <personal ID k>}
(nsys profile --stats=true -o /tmp/p ./sw_cuda 100000 100000 "$K" opt 256
 ncu --launch-skip 70 --launch-count 1 ./sw_cuda 20000 20000 "$K" opt 256) > logs/profile.log 2>&1
