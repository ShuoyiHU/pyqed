"""Common single-site updates for the two isometric networks."""

from time import perf_counter

import numpy as np

from .environment import Sides


class Sweep:
    def __init__(self, coords, j2, field, seed, cache_bytes, max_cut_bytes):
        if not np.isfinite(j2) or field is not None and (j2 or not np.isfinite(field)):
            raise ValueError("Use a finite j2 or field, with j2=0 for the Ising model")
        if cache_bytes < 0 or max_cut_bytes < 1:
            raise ValueError("Invalid environment storage limit")
        self.seed = seed
        self.energy = None
        self.history = []
        self.best_state = None
        self.best_energy = np.inf
        self._sides = Sides(coords, j2, cache_bytes, field, max_cut_bytes)

    @property
    def stored(self):
        """Number of real entries in all current tensors."""
        return self._parameters()[0]

    @property
    def free(self):
        """Entries minus isometry constraints and normalization, including gauge freedom."""
        return self._parameters()[1]

    def _operator(self, reverse=False):
        seq, i = self.sequence(self.state)
        if any(t.dtype != np.float64 for t, _, _ in seq):
            raise TypeError("The real sweep requires float64 tensors")
        op = (
            self._sides.build(seq[::-1], len(seq) - 1 - i) if reverse else self._sides.build(seq, i)
        )
        return op, seq[i][0]

    def measure(self, *, reverse=False):
        """Contract the current normalized state without any center moves."""
        op, a = self._operator(reverse)
        v = op.flat(a)
        value = np.vdot(v, op.action(v)) / np.vdot(v, v)
        if not np.isfinite(value) or abs(value.imag) > 1e-10 * max(1.0, abs(value)):
            raise ArithmeticError("Invalid center expectation")
        return float(value.real)

    def step(self):
        """Perform one local solve, moving first except at the initial center."""
        t0 = perf_counter()
        move, coordinate, seed = self._advance()
        t1 = perf_counter()
        op, a = self._operator()
        t2 = perf_counter()
        update, row = op.solve(a, seed)
        t3 = perf_counter()
        if (
            move["kind"] in ("QR", "reflect")
            and self.energy is not None
            and "boundary_rank" not in row
            and abs(row["energy_before_solve"] - self.energy) > 1e-8
        ):
            raise ArithmeticError("Gauge move changed the energy")
        error = self._update(update)
        if not np.isfinite(error) or error > 1e-9 or abs(np.linalg.norm(update) - 1) > 1e-9:
            raise ArithmeticError("Isometry or normalization lost")
        row["solve_delta"] = row["energy"] - row["energy_before_solve"]
        row["move_delta"] = 0.0 if self.energy is None else row["energy_before_solve"] - self.energy
        self.energy = row["energy"]
        row["stored"], row["free"] = self._parameters()
        if hasattr(self.state, "energy"):
            self.state.energy = self.energy
        row.update(
            step=len(self.history) + 1,
            coordinate=coordinate,
            move=move,
            max_isometry_error=error,
            move_seconds=t1 - t0,
            preparation_seconds=t2 - t1,
            solve_seconds=t3 - t2,
        )
        if "boundary_rank" not in row:
            row.update(
                reused_tensors=self._sides.reused,
                transfer_flops=sum(t["flops"] for t in self._sides.stats),
            )
        self.history.append(row)
        if self.energy < self.best_energy:
            self.best_energy = self.energy
            self.best_step = row["step"]
            self.best_state = self.state.copy()
        row["seconds"] = perf_counter() - t0
        return row

    def run(self, rounds=1):
        """Advance by complete round trips. Return the solver with its full history."""
        if not isinstance(rounds, int) or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        for _ in range(self.trip_length * rounds + int(self.initial_solve and not self.history)):
            self.step()
        return self
