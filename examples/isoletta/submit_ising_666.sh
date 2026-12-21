#!/usr/bin/env bash
# Submit from a shared filesystem. A dry run is the default.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash $0 ENGINE OUTPUT [--submit]" >&2
    exit 2
fi
mode=${3:---dry-run}
[[ $mode == --submit || $mode == --dry-run ]] || exit 2
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
engine=$(cd "$1" && pwd -P)
[[ -f $engine/trial.py && -f $engine/SHA256SUMS ]] || exit 1
py=$(command -v "${PYTHON:-python3}")
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1 LETTA_PROGRESS_SECONDS=30
script="$repo/examples/isoletta/ising_666.py"
# Check the exact engine revision, Python dependencies and the PyQED mover before queueing.
tmp=$(mktemp -d)
"$py" "$script" --engine "$engine" --shape 222 --trips 1 --rank 32 \
    --output "$tmp/check" > "$tmp/check.log" || { tail -n 20 "$tmp/check.log"; exit 1; }
echo "Small cube preflight log: $tmp/check.log"
mkdir -p "$2/logs"
output=$(cd "$2" && pwd -P)
if [[ $mode == --submit ]]; then
    exec 9>"$output/.submission.lock"
    flock -n 9 || exit 1
fi
for r in 32 64 128; do
    memory=96
    trips=3
    if [[ $r == 32 ]]; then trips=4; fi
    if [[ $r == 128 ]]; then memory=160; fi
    job="ising666_r$r"
    if [[ -s "$output/$job.id" ]]; then
        echo "$job already submitted as $(cat "$output/$job.id")"
        continue
    fi
    cmd=(sbatch --parsable --job-name="$job" --nodes=1 --ntasks=1 --cpus-per-task=1
         --mem="${memory}G" --time=0 --output="$output/logs/%j.out" --error="$output/logs/%j.err")
    # Configure the account, partition and QoS via Slurm's SBATCH_* environment variables.
    printf -v line '%q ' "$py" "$script" --engine "$engine" --output "$output/r$r" \
        --shape 666 --rank "$r" --trips "$trips"
    if [[ $mode == --dry-run ]]; then
        printf '%q ' "${cmd[@]}"
        printf ' < batch script running %s\n' "$line"
        continue
    fi
    jid=$("${cmd[@]}" <<< $'#!/bin/bash\nset -euo pipefail\nexec '"$line")
    jid=${jid%%;*}
    [[ $jid =~ ^[0-9]+$ ]] || exit 1
    echo "$jid" > "$output/$job.id"
    printf '%s\t%s\n' "$job" "$jid" | tee -a "$output/submitted.tsv"
done
