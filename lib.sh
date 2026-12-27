# Shared helpers. Every measurement goes to logs/<experiment>.log
set -euo pipefail
export LC_ALL=C
mkdir -p logs
RUNS=${RUNS:-5}
# run EXP VERSION N M PARAM WORKERS command...
run() {
    local exp=$1 ver=$2 n=$3 m=$4 param=$5 w=$6; shift 6
    for r in $(seq "$RUNS"); do
        local out
        out=$("$@")
        echo "version=$ver N=$n M=$m param=$param workers=$w run=$r $out" | tee -a "logs/$exp.log"
    done
}
