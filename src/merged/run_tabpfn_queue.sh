#!/bin/bash
set -eu

project="$(cd "$(dirname "$0")" && pwd)"
python="$project/../structural_baseline/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export TZ=Asia/Shanghai
trap 'status=$?; printf "TabPFN queue exit=%s at %s\n" "$status" "$(date "+%Y-%m-%d %H:%M:%S %Z")"' EXIT

printf 'TabPFN queue starting at %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
"$python" -B "$project/run_predictions.py" tabpfn --groups B_spot15 --max-batches 1
"$python" -B "$project/summarize_results.py"

printf 'Starting the primary opening-time comparison\n'
"$python" -B "$project/run_predictions.py" tabpfn --groups B0 B_spot4 B_fut4
"$python" -B "$project/summarize_results.py"

printf 'Completing the remaining TabPFN specifications\n'
"$python" -B "$project/run_predictions.py" tabpfn
"$python" -B "$project/summarize_results.py"
