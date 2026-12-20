# isoLETTA for open spin lattices

Start from the PyQED repository root with NumPy, SciPy and opt-einsum installed.
The fixed-center example also needs the `torch` extra and the plot uses the `plot` extra.

```bash
PYTHONPATH=. python examples/isoletta/j1j2.py
PYTHONPATH=. python examples/isoletta/ising.py
PYTHONPATH=. python examples/isoletta/fixed.py
PYTHONPATH=. python examples/isoletta/compare_moves.py isometric_sweeps.png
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
