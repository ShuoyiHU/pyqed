#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
geometry=${1:-afm}
mode=${2:-cuda}
case "$geometry" in afm|bonding|edge_localized) ;; *) echo "Invalid geometry" >&2; exit 2;; esac
case "$mode" in
    cuda) queue=(--gres="${GDVR_GRES:-gpu:1}" --mem=128G) ;;
    cpu|check) queue=(--mem=128G) ;;
    original) queue=(--mem=256G) ;;
    *) echo "Expected cuda, cpu, check or original" >&2; exit 2;;
esac
mkdir -p "$GDVR_RESULTS/logs"
cd "$GDVR_BASE"
revision=$(git rev-parse HEAD)
sbatch --parsable -N 1 -n 1 -c "$threads" "${queue[@]}" \
    --job-name="h10_${geometry}_${mode}" --output="$GDVR_RESULTS/logs/%j.out" \
    --error="$GDVR_RESULTS/logs/%j.err" "${@:3}" \
    "$GDVR_SCRIPTS/job.sh" "$geometry" "$mode" "$GDVR_SCRIPTS" "$revision"
