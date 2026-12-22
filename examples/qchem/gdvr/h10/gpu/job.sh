#!/usr/bin/env bash
# Slurm copies this file into its spool. submit.sh passes the checkout path.
set -eo pipefail
geometry=${1:-afm}
mode=${2:-cuda}
case "$geometry" in afm|bonding|edge_localized) ;; *) echo "Invalid geometry" >&2; exit 2;; esac
case "$mode" in original|cpu|check|cuda) ;; *) echo "Invalid mode" >&2; exit 2;; esac
if [[ "$mode" == cuda && -n "${GDVR_CUDA_MODULE:-}" ]]; then
    module load "$GDVR_CUDA_MODULE"
fi
set -u
source "${3:-$(dirname -- "$0")}/env.sh"
cd "$GDVR_BASE"
revision=$(git rev-parse HEAD)
if [[ -n "${4:-}" && "$revision" != "$4" ]]; then
    echo "Checkout changed since submission" >&2
    exit 1
fi
if [[ ! -x "$GDVR_PYTHON" ]] || { [[ "$mode" != original ]] &&
    [[ ! -f "$GDVR_GPU/.revision" || "$(cat "$GDVR_GPU/.revision")" != "$GDVR_SOLVER_REV" ]]; }; then
    echo "Run bash $GDVR_SCRIPTS/setup.sh before launching a job" >&2
    exit 1
fi
mkdir -p "$GDVR_RESULTS"
out=$(mktemp -d "$GDVR_RESULTS/${geometry}_${mode}_${SLURM_JOB_ID:-local}_XXXXXX")
echo "Run directory: $out"
{
    echo "$revision"
    echo "$GDVR_SOLVER_REV"
    echo "threads=$OMP_NUM_THREADS"
    git diff --no-ext-diff HEAD -- pyqed examples/qchem/gdvr/h10 | git hash-object --stdin
    git hash-object "$GDVR_SCRIPTS"/*.py "$GDVR_SCRIPTS"/*.sh
    "$GDVR_PYTHON" -VV
} > "$out/sources.txt"
"$GDVR_PYTHON" -I -m pip list --format=freeze --disable-pip-version-check > "$out/packages.txt"
export PYTHONPATH="$GDVR_BASE:$GDVR_SCRIPTS/.."
if [[ "$mode" == original ]]; then
    exec "$GDVR_PYTHON" -P "$GDVR_SCRIPTS/../h10_bg_dmrg_prep.py" \
        --geometry "$geometry" --nz 64 --output-root "$out" --bond-dim 40 \
        --newton-cycles 200 --dmrg-sweeps 20 --cap-width 3.5 --cap-strength 0.1 --cap-order 2
fi
"$GDVR_PYTHON" -P "$GDVR_SCRIPTS/export_h10.py" "$geometry" "$out" \
    ${GDVR_REFERENCE:+--reference "$GDVR_REFERENCE"}
export PYTHONPATH="$GDVR_GPU:$GDVR_SCRIPTS"
if [[ "$mode" == cuda ]]; then
    "$GDVR_PYTHON" -P -c 'import cupy as cp; cp.show_config(); cp.cuda.Device().synchronize()'
fi
if [[ "$mode" != check ]]; then
    "$GDVR_PYTHON" -P "$GDVR_SCRIPTS/benchmark.py" "$out" "$mode" --small
fi
exec "$GDVR_PYTHON" -P "$GDVR_SCRIPTS/benchmark.py" "$out" "$mode"
