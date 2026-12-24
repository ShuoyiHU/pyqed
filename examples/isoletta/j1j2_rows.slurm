#!/usr/bin/env bash
# Submit from the repository root. Supply the partition and wall time at submission.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7
#SBATCH --output=j1j2_rows_%A_%a.log
set -euo pipefail

r=${1:?Pass the boundary rank as the first argument}
out=${2:?Pass the scan output directory as the second argument}
ratios=(0.70 0.725 0.65 0.50 0.55 0.60 0.75 0.80)
g=${ratios[SLURM_ARRAY_TASK_ID]}
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" VECLIB_MAXIMUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -u examples/isoletta/j1j2_rows.py --size 10 --j2 "$g" \
    --rank "$r" --rounds 20 --output "$out/r${r}_g${g}"
