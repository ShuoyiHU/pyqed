#!/bin/bash
#SBATCH --job-name=h10_eta1_td
#SBATCH --output=h10_eta1_td_%A_%a_out.txt
#SBATCH --error=h10_eta1_td_%A_%a_err.txt
#SBATCH --partition=gubing
#SBATCH -q huge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --mail-type=BEGIN,END
#SBATCH --array=0-8

set -euo pipefail
source "${SLURM_SUBMIT_DIR:?Submit from the repository root}/examples/qchem/gdvr/h10/job_env.sh"

GEOMETRIES=(afm afm afm bonding bonding bonding edge_localized edge_localized edge_localized)
INTENSITIES=(off I1e13 I5e14 off I1e13 I5e14 off I1e13 I5e14)
AMPLITUDES=(0.0 0.016880323915389028 0.11936191509197033 0.0 0.016880323915389028 0.11936191509197033 0.0 0.016880323915389028 0.11936191509197033)

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
N_TASKS=9

if [ "${TASK_ID}" -lt 0 ] || [ "${TASK_ID}" -ge "${N_TASKS}" ]; then
    echo "TASK_ID=${TASK_ID} outside valid range [0, $((N_TASKS - 1))]."
    exit 1
fi

GEOMETRY=${GEOMETRIES[$TASK_ID]}
INTENSITY=${INTENSITIES[$TASK_ID]}
AMPLITUDE=${AMPLITUDES[$TASK_ID]}

echo "============================================================"
echo "H10 eta=1 representative GDVR-TDDMRG CAP TD-only task"
echo "SLURM_ARRAY_JOB_ID = ${SLURM_ARRAY_JOB_ID:-none}"
echo "SLURM_ARRAY_TASK_ID = ${TASK_ID}"
echo "geometry = ${GEOMETRY}"
echo "intensity = ${INTENSITY}"
echo "drive amplitude = ${AMPLITUDE}"
echo "CAP = width 3.5, eta 1.0, order 2"
echo "TD = dt 0.1, save_every 1, D $GDVR_D, Nz $GDVR_NZ"
echo "DMRG cache = required; static DMRG will not be recomputed"
echo "============================================================"

"$GDVR_PYTHON" "${RUN_ROOT}/run_h10_eta1_representative_tdonly.py" --task-index "${TASK_ID}"

echo "Finished H10 eta=1 representative CAP geometry=${GEOMETRY}, intensity=${INTENSITY}"
