# GDVR H10 production baseline

The July 11–14 Slurm array 11438886 used a manually synchronized copy of PyQED in `/share/home/gubingLab/hushuoyi/software/pyqed_bg`. Its package metadata says 0.1.3. All nine setup records have null Git fields. The last local ShuoyiHU/pyqed `bg` commit before those runs was `496bf11e`, including upstream `binggu56/pyqed` revision `10e160b0`.

- `33e963c8` restores the surviving cluster sources on top of that base. The 123 source files checked under pyqed/mps, pyqed/qchem/dmrg and pyqed/qchem/gdvr matched the cluster. The copy includes July 21 state-averaged DMRG, checkpoint and spin-penalty work. The exact July 11 tree cannot be inferred from the package version. The later unrelated LETTA and VUMPS directories were excluded.
- `96a39897` preserves the five original launch and driver files from `/storage/gubingLab/hushuoyi/gdvr_tddmrg_bg_branch/July_2nd_H10`. Those scripts hard-code historical locations. Use the branch tip for a new output tree.
- The branch launchers keep the CPU Slurm resource requests, physical model and solver settings. GPU porting and a new DMRG solver are separate work.

## Run layout

Submit from a clean checkout root. Set `GDVR_PYTHON` to the Python executable in the desired environment. The original environment was `pyqed-bg` with Python 3.11.15 and NumPy 2.4.6. The package comes from this checkout, regardless of the installed PyQED version. The jobs print and verify the import path. Choose a new absolute `GDVR_RESULTS` parent for each independent run. The jobs append the Git commit and grid/bond dimensions. Keep the checkout fixed while the arrays are queued or running.

Example for the historical **CPU** settings, assuming the original cluster directory layout

```bash
export GDVR_PYTHON=/share/home/gubingLab/hushuoyi/miniconda3/envs/pyqed-bg/bin/python
export GDVR_RESULTS=/storage/gubingLab/hushuoyi/gdvr_dec22/baseline_01
export GDVR_NZ=64 GDVR_D=40
jobs=examples/qchem/gdvr/h10
"$GDVR_PYTHON" "$jobs/run_h10_eta1_representative_tdonly.py" --list
```

The list command checks the nine case names only. The Slurm environment adds the revision and dimensions to the parent at job startup. For an actual submission, run the two stages from the same checkout and environment. The following commands spend cluster resources.

```bash
mkdir -p "$GDVR_RESULTS/logs"
logs=(--output="$GDVR_RESULTS/logs/%x_%A_%a.out" --error="$GDVR_RESULTS/logs/%x_%A_%a.err")
prep=$(sbatch --parsable "${logs[@]}" "$jobs/submit_h10_bg_dmrg_prep.sh") &&
    sbatch "${logs[@]}" --dependency="afterok:${prep%%;*}" "$jobs/submit_h10_eta1_representative_tdonly.sh"
```

Preparation optimizes one field-free state per geometry with 20 DMRG sweeps and at most 200 HF-TOO cycles. The TD script requires these new states. Old cache metadata lacks the Git revision and interpreter fields. The wrapper also refuses nonempty TD histories by default. Give changed implementations and changed environments separate output parents.

The default grid has 64 interior sine-DVR points in [−18,18] bohr, one transverse orbital per slice and one four-state spatial MPS site per slice. The absorber is inside this grid. Its quadratic profile is 3.5 bohr wide with strength 1.0 during TDVP. The 0.1 in the preparation script does not enter the field-free optimization. The three geometries are afm, bonding (Peierls) and edge_localized. Each has an off trajectory and drives at 1e13 and 5e14 W/cm². All 2,152 time steps of 0.1 a.u. are saved. Subtract the corresponding field-free trace for every response.

For a local regression of the saved-state TDVP path, run the following command from the repository root.

```bash
PYTHONPATH=. python -m pytest -q tests/test_gdvr_tddmrg.py::test_gdvr_block_sparse_cap_restarts_from_explicit_state
```

This small test compares two consecutive steps with two one-step calls using the saved state. Agreement here does not establish convergence for H10.

## SU(2) ground-state benchmark

See the [portable CPU and CUDA workflow](gpu/README.md) for a matched
ground-state comparison. Its reduced SU(2) states require conversion before
use with the original TDVP jobs.
