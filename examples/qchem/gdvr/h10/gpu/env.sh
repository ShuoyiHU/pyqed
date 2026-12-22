# Source from Bash. Keep the two versions of pyqed in separate processes.
GDVR_SCRIPTS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
GDVR_BASE=$(cd "$GDVR_SCRIPTS/../../../../.." && pwd -P)
GDVR_SOLVER_REV=152bc95d6bce40e87264c408823b2884e9d0c9b7
export GDVR_HOME=${GDVR_HOME:-"$HOME/.local/share/pyqed-gdvr"}
export GDVR_RESULTS=${GDVR_RESULTS:-"$GDVR_HOME/runs"}
export GDVR_PYTHON=${GDVR_PYTHON:-"$GDVR_HOME/venv/bin/python"}
GDVR_GPU="$GDVR_HOME/solver-$GDVR_SOLVER_REV"
for path in "$GDVR_HOME" "$GDVR_RESULTS" "$GDVR_PYTHON"; do
    if [[ "$path" != /* ]]; then
        echo "Use absolute paths for GDVR_HOME, GDVR_RESULTS and GDVR_PYTHON" >&2
        return 2
    fi
done
# Resolve existing symlinks and .. before accepting a destination.
checker=python3
if [[ -x "$GDVR_PYTHON" ]]; then checker="$GDVR_PYTHON"; fi
"$checker" -I - "$GDVR_BASE" "$GDVR_HOME" "$GDVR_RESULTS" <<'PY' || return 2
import sys
from pathlib import Path
repo, *outputs = [Path(p).resolve() for p in sys.argv[1:]]
if any(p == repo or repo in p.parents for p in outputs):
    sys.exit("Choose GDVR_HOME and GDVR_RESULTS outside the PyQED checkout")
PY
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$GDVR_HOME/cache/plots" CUPY_CACHE_DIR="$GDVR_HOME/cache/cupy"
export NUMBA_CACHE_DIR="$GDVR_HOME/cache/numba" PYQED_MPS_CPP_BUILD="$GDVR_HOME/cache/cpp"
threads=${GDVR_THREADS:-4}
if [[ ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
    echo "GDVR_THREADS must be a positive integer" >&2
    return 2
fi
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export NUMEXPR_NUM_THREADS=$threads VECLIB_MAXIMUM_THREADS=$threads
