# Isometric PEPS examples

Run these scripts from the PyQED root. The moving-center examples need NumPy,
SciPy and opt-einsum. The fixed-center example also needs the `torch` extra.

```bash
PYTHONPATH=. python examples/isopeps/j1j2.py
PYTHONPATH=. python examples/isopeps/fixed.py
PYTHONPATH=. python examples/isopeps/ising.py
```

## Open 4 × 4 examples

```bash
PYTHONPATH=. python examples/isopeps/j1j2_4x4_fixed.py
PYTHONPATH=. python examples/isopeps/j1j2_4x4_moses.py
```

These runs start from the same Néel product at $D=4$ and $J_2/J_1=0.70$.
The fixed-center example optimizes the raster layout with Torch.
The Moses example performs three round trips with balanced bond dimensions
and exact environments. Both write CSV histories in the current directory.
See [the four-run comparison](../isoletta/README.md#four-runs-on-the-same-open-4--4-lattice)
for the matching isoLETTA scripts and plotting command.

## Square lattice

[IsoPEPS](../../pyqed/isopeps/solver.py) implements an adaptation of the
column algorithm of [Lin, Zaletel and Pollmann (2022)](https://doi.org/10.1103/PhysRevB.106.245102)
using the Moses move of [Zaletel and Pollmann (2020)](https://doi.org/10.1103/PhysRevLett.124.037201).
The model is the open spin-half Heisenberg square with nearest exchange
$J_1=1$ and both diagonal exchanges $J_2$. The initial state is Néel.
The center moves by QR within a column. Between columns the sequential
Moses split maximizes the allowed product of the two bond dimensions,
prefers the most balanced pair and breaks remaining ties horizontally.
The bond cap is `D` and the center-column cap `eta` defaults to `D`.
The solver reflects the lattice at a boundary. History coordinates always
refer to the original lattice.

The source is the exact `j1j2_6x6_p8_exact_20261220` solver. One round
trip consists of $2N$ local solves for $N$ sites. The environment is exact
for the current state. The Moses move itself can lose information. Inspect
`history`, `best_energy` and `energy` separately. To start at a new coupling,
pass `state=run.best_state` to a new solver. `IsoTNS.load` reads a state
written with `run.best_state.save(path)`.

See the [shared memory limits and parameter conventions](../isoletta/README.md).
The $6\times6$, $D=8$ exact run can require many GiB per cut. The small
examples use the default guard. The solver never switches to a finite
boundary rank on its own.

[FixedIsoPEPS](../../pyqed/isopeps/fixed.py) uses the raster layout from
`j1j2_6x6_iso_large_20261217`. It keeps vertical bonds of dimension four in
the penultimate column and a center column at the right edge. Other
vertical bonds have dimension one. This is a distinct fixed-center
experiment with the real polar L-BFGS optimizer adapted from
[Hauru, Van Damme and Haegeman (2021)](https://doi.org/10.21468/SciPostPhys.10.2.040).
The moving-center sweep has no global gradient refinement.

## Cubic Ising lattice

[Cube](../../pyqed/isopeps/tebd3.py) implements the imaginary-time TEBD³
adaptation from `isopeps666_tebd3_20261216` based on
[Tepaske and Luitz (2021)](https://doi.org/10.1103/PhysRevResearch.3.023236).
It evolves a real all-up state under
$H=-\sum_{\langle ij\rangle} Z_iZ_j-h\sum_i X_i$ with open boundaries.
Here `D` and `chi` cap bulk and enhanced bonds. Time discretization, finite
bond dimensions and local disentangling all affect the result.
`estimate_energy` uses three scan orders on separate copies. The median is
an estimate and the spread measures order sensitivity only. This package
does not include the experimental DMRG³ solver.
