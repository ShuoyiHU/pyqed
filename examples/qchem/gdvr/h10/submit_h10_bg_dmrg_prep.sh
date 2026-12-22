#!/bin/bash
#SBATCH --job-name=h10_bg_dmrg
#SBATCH --output=/storage/gubingLab/hushuoyi/gdvr_tddmrg_bg_branch/July_2nd_H10/logs/h10_bg_dmrg_%A_%a_out.txt
#SBATCH --error=/storage/gubingLab/hushuoyi/gdvr_tddmrg_bg_branch/July_2nd_H10/logs/h10_bg_dmrg_%A_%a_err.txt
#SBATCH --partition=gubing
#SBATCH -q huge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --array=0-2

set -euo pipefail

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1

source ~/.bashrc

CONDA_ENV=${CONDA_ENV:-pyqed-bg}
PYQED_REPO=${PYQED_REPO:-/share/home/gubingLab/hushuoyi/software/pyqed_bg}
RUN_ROOT=${RUN_ROOT:-/storage/gubingLab/hushuoyi/gdvr_tddmrg_bg_branch/July_2nd_H10}

conda activate "${CONDA_ENV}"
export PYTHONPATH="${PYQED_REPO}:${RUN_ROOT}:${PYTHONPATH:-}"
export MPLCONFIGDIR="/tmp/mplconfig_${USER}"
mkdir -p "${MPLCONFIGDIR}" "${RUN_ROOT}/logs" "${RUN_ROOT}/benchmark_results"

GEOMETRIES=(afm bonding edge_localized)
TASK_ID=${SLURM_ARRAY_TASK_ID}
N_TASKS=3

if [ "${TASK_ID}" -lt 0 ] || [ "${TASK_ID}" -ge "${N_TASKS}" ]; then
    echo "TASK_ID=${TASK_ID} outside valid range [0, $((N_TASKS - 1))]."
    exit 1
fi

GEOMETRY=${GEOMETRIES[$TASK_ID]}
D=40
NEWTON_CYCLES=200
DMRG_SWEEPS=20
CAP_WIDTH=3.5
CAP_STRENGTH=0.1
CAP_ORDER=2

echo "============================================================"
echo "H10 BG GDVR DMRG prep task"
echo "SLURM_ARRAY_JOB_ID = ${SLURM_ARRAY_JOB_ID:-none}"
echo "SLURM_ARRAY_TASK_ID = ${SLURM_ARRAY_TASK_ID}"
echo "geometry = ${GEOMETRY}"
echo "RUN_ROOT = ${RUN_ROOT}"
echo "D/newton/dmrg_sweeps = ${D}/${NEWTON_CYCLES}/${DMRG_SWEEPS}"
echo "CAP width/strength/order = ${CAP_WIDTH}/${CAP_STRENGTH}/${CAP_ORDER}"
echo "============================================================"

python "${RUN_ROOT}/h10_bg_dmrg_prep.py" \
    --geometry "${GEOMETRY}" \
    --output-root "${RUN_ROOT}/benchmark_results" \
    --bond-dim "${D}" \
    --newton-cycles "${NEWTON_CYCLES}" \
    --dmrg-sweeps "${DMRG_SWEEPS}" \
    --cap-width "${CAP_WIDTH}" \
    --cap-strength "${CAP_STRENGTH}" \
    --cap-order "${CAP_ORDER}"

echo "Finished H10 BG DMRG prep geometry=${GEOMETRY}"
