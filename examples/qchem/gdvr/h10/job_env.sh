# Source from a Slurm array job submitted from the PyQED checkout root.
: "${GDVR_RESULTS:?Set GDVR_RESULTS to an absolute output directory outside the repository}"
: "${GDVR_PYTHON:?Set GDVR_PYTHON to the absolute path of the Python interpreter}"
[[ "$GDVR_RESULTS" == /* && "$GDVR_PYTHON" == /* && -x "$GDVR_PYTHON" ]] || {
    echo "Expected absolute paths and an executable Python" >&2
    exit 2
}
cd "$SLURM_SUBMIT_DIR"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export GDVR_NZ=${GDVR_NZ:-64} GDVR_D=${GDVR_D:-40}
[[ "$GDVR_NZ" =~ ^[1-9][0-9]*$ && "$GDVR_D" =~ ^[1-9][0-9]*$ ]] || exit 2
RUN_ROOT="$PWD/examples/qchem/gdvr/h10"
revision=$(git rev-parse --verify HEAD)
export GDVR_RESULTS="${GDVR_RESULTS%/}/$revision/Nz${GDVR_NZ}_D${GDVR_D}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/gdvr_mpl_${USER}"
export PYQED_MPS_CPP_BUILD="${TMPDIR:-/tmp}/gdvr_cpp_${USER}_${revision}"
mkdir -p "$MPLCONFIGDIR" "$GDVR_RESULTS"
echo "PyQED revision $revision, results $GDVR_RESULTS"
"$GDVR_PYTHON" - <<'PY'
import sys
from pathlib import Path
import pyqed
from pyqed.qchem.gdvr import AtomicChain, force_mpo
if Path(pyqed.__file__).resolve() != (Path.cwd() / "pyqed/__init__.py").resolve():
    raise SystemExit(f"Unexpected PyQED path {pyqed.__file__}")
print(sys.executable, sys.version, pyqed.__file__)
PY
