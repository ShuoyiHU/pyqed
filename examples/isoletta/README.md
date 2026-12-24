# isoLETTA for open spin lattices

Start from the PyQED repository root with NumPy, SciPy and opt-einsum installed.
The fixed-center example also needs the `torch` extra and the plot uses the `plot` extra.

```bash
PYTHONPATH=. python examples/isoletta/j1j2.py
PYTHONPATH=. python examples/isoletta/ising.py
PYTHONPATH=. python examples/isoletta/fixed.py
PYTHONPATH=. python examples/isoletta/compare_moves.py isometric_sweeps.png
```

## Fitted row environments for the square J₁–J₂ model

Use `IsoLETTA((10, 10), D=4, j2=0.7, boundary_rank=64)` to run the linked-W
move with a compressed environment. Omitting `boundary_rank` selects the
original real, exact-environment sweep. The fitted method is specific to
2D rectangles with the built-in nearest-neighbor ties. Diagonal Hamiltonian
bonds are included independently of the ties. The examples use open
boundaries, $J_1=1$, spin-half operators, a Néel state, seed 7, and caps of
four for the backbone, linked W bond, and restored tie.

Frozen rows carry the completed Hamiltonian and the pending spin terms across
each cut. The contraction keeps physical column order and reuses unchanged
rows. The rank $r$ caps the operator MPS. It does not change $D$. After a
nontrivial cut the solver fits the entire row sum by alternating least squares
in a Hermitian basis. It stops when the relative change in captured squared
norm is at most $10^{-8}$ and raises if 1,000 sweeps are insufficient.
The active row uses a complex Hermitian local solve with iterative tolerance
$10^{-12}$. Parameter counts for this mode include both real and imaginary
degrees of freedom. As in the exact sweep, they include gauge freedom.

This is a project-specific extension of the linked-W move. The fitted
environment gives **energy estimates** with no variational bound. Check
rank sensitivity by measuring the same tensors again at a larger $r$.
The fit tolerance measures the captured row norm. Energy errors need a separate check.

### Local check and continuation

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python examples/isoletta/j1j2_rows.py --output check4 --plot
python examples/isoletta/j1j2_rows.py --state check4/best.npz --rank 128 --measure-only
python examples/isoletta/j1j2_rows.py --state check4/current.npz --resume-step 31 --rounds 2 --output continued4
```

The default $4\times4$ run makes 31 solves at $J_2/J_1=0.70$.
Each run writes a new directory containing `steps.csv`, `current.npz`,
`best.npz`, and optionally `energy.png` (requires Matplotlib).
Use `--state` alone for a warm start with a new solve on the saved center.
For a continuation, `--resume-step` is the completed solve count of the
chosen state. The driver checks its center and restores the sweep direction.
The next update moves first. The round count is the total target.
Each new directory tracks the imported state's remeasured energy and
subsequent updates. Earlier minima stay in the source directory.

### 10 × 10 Slurm scan

Run these commands from the repository root on shared storage. Set the
account, partition, and time limit for your site. Each array covers eight
couplings and requests 20 round trips (3,961 solves per task).

```bash
sbatch --cpus-per-task=4 --mem=64G examples/isoletta/j1j2_rows.slurm 64 scan
sbatch --cpus-per-task=8 --mem=128G examples/isoletta/j1j2_rows.slurm 128 scan
```

## Linked W and Moses moves at $J_2/J_1=0.50$

```bash
PYTHONPATH=. python examples/isoletta/j1j2_4x4_compare_moves.py
```

This example compares moving centers on the open $4\times4$ square with
exact environments. Both methods start from the same Néel product state
and run three round trips at $D=4$ for each seed (7, 17, 27). The seeds
vary the initial isometric bases. Each run makes 91 linked-$W$ or 96 Moses
updates. The CSV records the energy and tensor sizes at every update.
The figure shows the percentage error $100(E-E_0)/|E_0|$ relative to
exact diagonalization, with $E_0/J_1=-7.505556950081073$.
Both files use the stem `j1j2_4x4_moves_half`.

| Moving center | Median best energy | Median final energy | Free at best | Peak free |
|---|---:|---:|---:|---:|
| isoLETTA, linked $W$ | −7.353592 | −7.179788 | 951 | 4,342 |
| isoPEPS, balanced Moses | −7.083834 | −7.079293 | 981 | 981 |

We selected this coupling to illustrate a case where linked $W$ reaches
a lower energy for all three seeds. Its temporary links increase the
parameter count during transport. The table compares equal round trips
and different peak capacities. The fixed-center runs at the same coupling
and seed 7 favor the larger raster isoPEPS layout (−7.448707 with 1,199
free parameters versus −7.395069 with 663 for isoLETTA).

## Four runs on the same open 4 × 4 lattice

Run the scripts from the same directory. Each writes an energy history to a
separate CSV. The plotting script reads the four files and writes
`j1j2_4x4.png`. The two fixed-center scripts require Torch.

```bash
PYTHONPATH=. python examples/isoletta/j1j2_4x4_fixed.py
PYTHONPATH=. python examples/isoletta/j1j2_4x4_linked_w.py
PYTHONPATH=. python examples/isopeps/j1j2_4x4_fixed.py
PYTHONPATH=. python examples/isopeps/j1j2_4x4_moses.py
PYTHONPATH=. python examples/isoletta/plot_j1j2_4x4.py
```

All four use $D=4$, $J_2/J_1=0.70$, seed 7 and the same physical Néel
state with energy $-2.85J_1$. Equal caps allow different parameter counts.
The fixed-center CSV records accepted L-BFGS iterations up to 1,500 or an
earlier stop. Each moving-center run covers three complete round trips.
The initial measurement is update zero. The remaining 91 linked-$W$ or
96 Moses rows include both the energy and time by stage in seconds.
Each minimum belongs to a single run. The two types of update have
different costs and the moving state can lose accuracy during transport.

## Moving the isometric center

[solver.py](../../pyqed/isoletta/solver.py) implements real single-site sweeps.
The square model has spin one-half, nearest-neighbor exchange $J_1=1$,
and exchange `j2` along both diagonals of each plaquette.
For the Ising model, setting `field=h` selects
$H=-\sum_{\langle ij\rangle}Z_iZ_j-h\sum_i X_i$ with Pauli operators.
The initial state is Néel for exchange and all-up in the $Z$ basis for Ising.

[geometry.py](../../pyqed/isoletta/geometry.py) orders sites along a snake.
Each site can send one extra tie and receive one. Ties connect nearest
neighbors that are nonadjacent on the snake. Each receiving spin lives on
its $W$ tensor. The $6\times6$ graph has 23 ties. The Hamiltonian still
contains all 60 nearest-neighbor and 50 diagonal bonds.

The linked-$W$ move adapts the isometric-center construction of
[Zaletel and Pollmann (2020)](https://doi.org/10.1103/PhysRevLett.124.037201)
to the [leg-tied ansatz](https://arxiv.org/abs/2609.30101).
[move.py](../../pyqed/isoletta/move.py) splits the old center into an isometry
and a residual. [split.py](../../pyqed/isoletta/split.py) alternates a polar
update with a truncated SVD of the reshaped residual. One factor enters
the next center and the other enters $W$. Successive $W$ tensors on the same
interface share an internal link. At the far endpoint the move contracts
both shared legs, then splits off a new $W$ before the next solve.

| Input or bond | Meaning in the December 20 runs |
|---|---|
| `D` | Maximum backbone dimension |
| `chi=4` | Maximum residual rank linking successive $W$ tensors |
| `reverse_cap=4` | Maximum restored tie dimension on the return through a tie |
| Forward opening and reverse opening | Each requests dimension 2 before allocating the backbone |
| Internal $A$–$W$ bond | At most 4 after the endpoint merge |

With $m$ incoming rows an opening reserves $v=\min(2,m)$ and retains
$\min(D,\lfloor m/v\rfloor)$ backbone columns. Caps are upper bounds.
Transfer truncation can raise the energy even when each local solve lowers it.

One call to `step()` solves at the current center on the first call, then
moves and solves on subsequent calls. From a fresh state, `run(rounds=20)`
performs $1+20\times 2(N-1)$ solves for $N$ sites. Each history entry records
the center, energies before and after the solve, move and solve deltas, times,
isometry error, and actual parameter counts. `stored` counts real entries.
`free` subtracts $k(k+1)/2$ constraints per real isometry with $k$ columns,
including one normalization constraint at the center. Gauge freedom remains.

```python
from pyqed.isoletta import ChainState, IsoLETTA

run = IsoLETTA((3, 3), D=4, j2=0.75).run()
run.best_state.save("best.npz")
state = ChainState.load("best.npz")
next_run = IsoLETTA((3, 3), D=4, j2=0.725, state=state)
print(next_run.measure(reverse=True))
next_run.run()
```

This starts a new optimization at the saved center with an empty history.
Checkpoints written here store the sweep direction. For older checkpoints
supply `direction=1` if the snake index was increasing and `-1` otherwise.

## Cost and scope

Both moving-center packages share [exact spin environments](../../pyqed/isoletta/environment.py).
A cut with product dimension $F$ and $c$ operator channels needs $8cF^2$ bytes
for its real double layer. Each dense local spin block of size $b$ needs
$8b^2$ bytes. When no spectator bonds cross a large local problem the solver
keeps exact Kronecker factors. `max_cut_bytes` defaults to 2 GiB for each
cut or set of dense spin blocks. `cache_bytes` defaults to 256 MiB of retained
cuts. Peak process memory also includes both sides, temporaries and solver
vectors. A guard failure raises an exception without reducing ranks. For
large cubes this exact path can be prohibitive.

## Fixed-center optimization

[fixed.py](../../pyqed/isoletta/fixed.py) uses a separate fixed layout with
dimension-two ties and the center at the penultimate site on a square.
It optimizes all tensors with a real metric-preconditioned Riemannian L-BFGS
method adapted from [Hauru, Van Damme and Haegeman (2021)](https://doi.org/10.21468/SciPostPhys.10.2.040).
The polar retraction preserves the isometries. One iteration means one
accepted global update. The optimizer supports `start="neel"` and, for even
side lengths, `start="dimer"`. Calling `run` again reuses the current tensors
and resets the optimizer history. Inspect `message` for the stopping reason.
The short examples demonstrate the API and do not establish convergence.

## Provenance and validation

The linked move comes from `j1j2_6x6_aw4_20261220`, the common transfer
from `j1j2_6x6_p8_exact_20261220`, and the fixed layouts and optimizer from
`j1j2_6x6_iso_large_20261217`. These are source snapshots. No job directory,
Slurm installation or working-directory import is required. The cubic
isoLETTA example adapts the exact solver to small Ising lattices. This port
excludes the large-cube finite-boundary solver and experimental crossed ties.

See the [isoPEPS examples](../isopeps/README.md) for the column and cubic methods.
Run the focused tests with

```bash
PYTHONPATH=. python -m pytest -q tests/test_isometric_sweeps.py tests/test_isometric_fixed.py
```

## Reproducing the 6 × 6 × 6 Ising runs

The historical benchmark uses open boundaries and the Pauli Hamiltonian
$H=-\sum_{\langle ij\rangle} Z_iZ_j-3.5\sum_i X_i$. The 216 spins have 540
nearest-neighbor bonds. The initial state is all up along Z, with seed 7
for the unused columns. The backbone cap is 4, the forward and opening
legs have cap 2, and the restored ties have cap 4. The temporary linked-W
cap is **2**, overriding the current default of 4.

The script uses PyQED's IsoLETTA state and linked-W mover. It requires the
**engine** directory from the Ising666 handoff, or the unpacked December 13
tiled production directory with the same SHA256SUMS. That dependency supplies
the finite-r row contractions, local eigensolver, sweep scheduler and original
checkpoint format. It is distributed with the data, separately from GitHub.
The ordinary small-cube example uses an exact environment.

Run from the PyQED root, with Python 3.11 or 3.12, NumPy and SciPy.
The engine includes opt_einsum and threadpoolctl. Use a trusted copy on a
shared filesystem, with an empty output directory for each fresh run.

```bash
export PYTHONPATH=.
engine=/path/to/Ising666/engine
python3 examples/isoletta/check_ising_666.py --engine "$engine" --output small-check
bash examples/isoletta/submit_ising_666.sh "$engine" "$PWD/ising-jobs"
# Set SBATCH_ACCOUNT, SBATCH_PARTITION and SBATCH_QOS for your cluster if needed.
bash examples/isoletta/submit_ising_666.sh "$engine" "$PWD/ising-jobs" --submit
```

The comparison runs both drivers on 2×2×2 and 2×2×3 at each boundary
rank, compares every update, and checks physical energies and fidelities
of the initial, best and final states. The Slurm launcher first checks
a small cube. Without --submit it only prints the proposed submissions.
Set PYTHON to select a Python executable. The launcher skips recorded job
IDs. To restart an interrupted run, first confirm the original job has
stopped, then move its .id file aside and repeat the same submission.
The driver resumes from the matching current.npz in that output directory.

| Boundary rank | Round trips | Updates | CPU cores | Slurm memory |
|---:|---:|---:|---:|---:|
| 32 | 4 | 1,721 | 1 | 96 GiB |
| 64 | 3 | 1,291 | 1 | 96 GiB |
| 128 | 3 | 1,291 | 1 | 160 GiB |

The original runs resumed across several engine versions. The example
runs the tiled version from the beginning. Compare at update 1,291 for
equal sweep counts. Finite-r estimates in steps.jsonl select best.npz.
Remeasure that specific state independently before quoting its energy.
Floating-point order, solver degeneracies and truncations can change the
trajectory. Full-cube numerical identity has not been tested.
