#!/usr/bin/env bash
# Run once before submitting jobs. No edits to the GDVR checkout.
set -euo pipefail
existing_python=${GDVR_PYTHON:-}
source "$(dirname -- "$0")/env.sh"
cd "$GDVR_BASE"
mkdir -p "$GDVR_HOME"/cache/{plots,cupy,numba,cpp}
if [[ -z "$existing_python" ]]; then
    if [[ ! -x "$GDVR_PYTHON" ]]; then
        python3 -m venv "$GDVR_HOME/venv"
    fi
    packages=(-r "$GDVR_SCRIPTS/requirements.txt")
    if [[ "${GDVR_CUPY:-cupy-cuda12x==13.5.1}" != none ]]; then
        packages+=("${GDVR_CUPY:-cupy-cuda12x==13.5.1}")
    fi
    "$GDVR_PYTHON" -I -m pip install "${packages[@]}"
fi
if ! "$GDVR_PYTHON" -I -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "Python 3.11+ required" >&2
    exit 1
fi
if ! git cat-file -e "$GDVR_SOLVER_REV^{commit}" 2>/dev/null; then
    git fetch --no-tags "${GDVR_REMOTE:-origin}" "$GDVR_SOLVER_REV"
fi
if [[ ! -d "$GDVR_GPU" ]]; then
    mkdir "$GDVR_GPU"
fi
if [[ ! -f "$GDVR_GPU/.revision" ]]; then
    git archive "$GDVR_SOLVER_REV" pyqed LICENSE | tar -x -C "$GDVR_GPU"
    echo "$GDVR_SOLVER_REV" > "$GDVR_GPU/.revision"
fi
[[ "$(cat "$GDVR_GPU/.revision")" == "$GDVR_SOLVER_REV" ]]
(cd "$GDVR_GPU" && "$GDVR_PYTHON" -I "$GDVR_SCRIPTS/build_su2.py")
for tree in "$GDVR_BASE" "$GDVR_GPU"; do
    PYTHONPATH="$tree" "$GDVR_PYTHON" -P - "$GDVR_BASE" <<'PY'
import os, sys
from pathlib import Path
import pyqed
root = Path(os.environ["PYTHONPATH"])
if Path(pyqed.__file__).resolve() != (root/"pyqed/__init__.py").resolve():
    sys.exit(f"Unexpected PyQED import: {pyqed.__file__}")
if root == Path(sys.argv[1]):
    from pyqed.qchem.gdvr import AtomicChain, force_mpo
else:
    from pyqed.mps.nonabelian.spin_sweep import run_cuda_spin_sweeps, run_spin_sweeps
    from pyscf.fci.direct_spin1 import kernel
print(pyqed.__file__)
PY
done
