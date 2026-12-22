# H10 ground-state DMRG on CPU and CUDA

This example exports the 64-site HF-TOO Hamiltonian from the GDVR checkout
and runs a separate PyQED process for the SU(2) ground-state solver. Setup
extracts [revision 152bc95d](https://github.com/binggu56/pyqed/commit/152bc95d6bce40e87264c408823b2884e9d0c9b7)
outside the checkout. This preserves the GDVR and TDVP code in the current
branch. The new state is a list of reduced SU(2) tensors. The original
charge and spin-projection TDVP driver cannot use this pickle directly.

## Setup

Use a Git clone, Bash, Python 3.11+, pip, tar and a C++17 compiler on Linux.
CUDA runs require a compatible NVIDIA driver and CUDA runtime. Use a
shared filesystem accessible to the compute nodes. Run setup once before
submitting jobs. The examples assume the repository root as the working directory.

```bash
jobs=examples/qchem/gdvr/h10/gpu
export GDVR_HOME="$HOME/software/gdvr-h10"
export GDVR_RESULTS="${SCRATCH:-$HOME}/gdvr-h10-runs"
bash "$jobs/setup.sh"
```

- Setup creates its own virtual environment by default. To use an existing
  environment instead, export an absolute **GDVR_PYTHON** executable before
  setup and keep it set for jobs. In this mode install the packages in
  [requirements.txt](requirements.txt) and CuPy yourself. Setup does not
  modify that Python environment.
- The default CuPy package is `cupy-cuda12x==13.5.1`. Set **GDVR_CUPY** to
  another compatible pip requirement, or `none` for CPU-only use. For
  offline installation use **PIP_NO_INDEX** and **PIP_FIND_LINKS** with a
  complete wheelhouse. If the solver commit is missing from the clone,
  setup fetches it from **GDVR_REMOTE** (default `origin`). For offline
  setup ensure the pinned commit is already present.
- Both **GDVR_HOME** and **GDVR_RESULTS** must be absolute paths outside
  the project. Use a dedicated GDVR_HOME per Python ABI and solver build.
  Use the same environment and **GDVR_THREADS** (default 4) for a matched
  CPU and CUDA comparison.

## Running

```bash
# On an allocated node, test the Hamiltonian without full sweeps.
bash "$jobs/job.sh" afm check

# Submit individual Slurm jobs. Extra arguments go to sbatch.
bash "$jobs/submit.sh" afm cuda --partition=my_gpu_partition
bash "$jobs/submit.sh" afm cpu  --partition=my_cpu_partition
bash "$jobs/submit.sh" afm original --partition=my_cpu_partition
```

Replace the example partitions with local options. CUDA requests one GPU
via **GDVR_GRES** (default `gpu:1`). If needed, set **GDVR_CUDA_MODULE** to
a module name available to the batch shell. Set scheduler time, account and
QoS through the trailing sbatch options. The original CPU mode also accepts
resource overrides, e.g. `--cpus-per-task=32`. Keep the checkout fixed
while jobs are queued. For local execution replace `submit.sh` with
`job.sh` and omit scheduler flags. All modes accept `afm`, `bonding`
and `edge_localized`.

- **check** rebuilds the HF-TOO integrals and verifies the ten-electron
  determinant energy against an analytic expression.
- **cpu** and **cuda** first solve a four-slice, four-electron test against
  PySCF FCI. They then solve the full problem from the same singlet product
  state, with five doubly occupied slices nearest the H-pair centers.
  Each executes 20 alternating half sweeps, with a cap of 40 magnetic
  states, residual tolerance 1e-8 and cutoff 1e-12.
- **original** runs the [original GDVR preparation driver](../h10_bg_dmrg_prep.py)
  with the original initialization and early stopping. Check its convergence
  log. The symmetry, starting state and timer differ from the matched runs.

For optional historical checks, set **GDVR_REFERENCE** to the absolute path
of an external JSON file keyed by geometry. Each entry must contain
`atom_z`, `hf_initial_energy`, `hf_too_final_energy` and `dmrg_energy`.
The exporter checks coordinates and HF energies and the benchmark reports
the ground-state energy difference. No external results are required.

## Comparing results

Each invocation prints a unique run directory. Slurm logs go under
`$GDVR_RESULTS/logs`. Compare completed full runs using their actual paths.

```bash
"${GDVR_PYTHON:-$GDVR_HOME/venv/bin/python}" "$jobs/compare.py" \
    "$GDVR_RESULTS/afm_cpu_JOB_SUFFIX" "$GDVR_RESULTS/afm_cuda_JOB_SUFFIX"
```

The comparison checks source versions, dependencies, input arrays, solver
settings, pass counts, residuals, norm and final energy agreement. The solve
timer includes state import and export and synchronizes CUDA at both ends.
HF-TOO, integral conversion, operator construction and final recontraction
are timed separately. Per-pass records include local parameter counts,
matrix-vector products, residuals and discarded weights. These fixed-pass
checks do not establish convergence with bond dimension.

The adapter retains all density interactions as (ii|jj) in the solver's
general integral format. This uses a 128 MiB array for 64 sites before
copies. A vector of on-site interactions would discard intersite terms.
No time propagation is performed.
