"""Moving-center isoLETTA sweeps with physical spins on W."""

from math import prod

import numpy as np

from ._sweep import Sweep
from .geometry import tie_graph
from .move import WChainMover
from .state import product_state


def transfer_order(n):
    # This permutes only the double-layer contraction, never isometry arrows.
    # A closed W is adjacent to the end with the larger bond, leaving the
    # smaller bond to cross the cut. Keep each active W chain on one side.
    center_row = n.site_of[n.center] // n.shape[-1]
    partner = {r: (j, k) for k, (j, r) in enumerate(n.ties)}

    def key(node):
        i = n.site_of[node]
        if node.startswith("A"):
            return i, 0
        j, k = partner[i]
        active = any(e.startswith("z") for e in n.labels[node])
        near = (
            (i // n.shape[-1] == center_row)
            if active
            else n.dimensions[f"t{k}"] <= n.dimensions[f"v{i}"]
        )
        return (i, -1) if near else (j, 1)

    return sorted(n.nodes, key=key)


def sequence(n):
    seq = []
    for name in transfer_order(n):
        if name == n.center:
            index = len(seq)
        a = n.arrays[name]
        legs = list(n.labels[name])
        site = n.site_of[name]
        if f"p{site}" in legs:
            i = legs.index(f"p{site}")
            legs.pop(i)
            a = np.moveaxis(a, i, 0)
        else:
            a = a[None]
            site = None
        seq.append((a, legs, site))
    return seq, index


class IsoLETTA(Sweep):
    """Moving-center spin sweeps with linked W tensors.

    The graph split adapts the isometric approach of Zaletel and Pollmann,
    Phys. Rev. Lett. 124, 037201 (2020). The single-site linked residual
    and endpoint merge are specific to isoLETTA. Transfers truncate the state.
    Use j2 for the square Heisenberg model, or field for the Pauli Ising model.
    D caps the backbone, chi the linked residual and reverse_cap the restored u.

    The default contracts the environment exactly. For a rectangle, set
    boundary_rank to cap the operator MPS on frozen rows. This project-specific
    variant fits row sums by alternating least squares in a Hermitian basis.
    The resulting energies are estimates and need not bound the ground energy.
    The active row uses complex tensors with the same linked-W moves.
    Pass resume=True with an optimized state to move before the next solve.
    A fresh history starts at the first new update.
    """

    sequence = staticmethod(sequence)
    initial_solve = True

    def __init__(
        self,
        shape,
        D,
        *,
        j2=0.0,
        field=None,
        chi=4,
        reverse_cap=4,
        seed=7,
        cache_bytes=256 << 20,
        max_cut_bytes=2 << 30,
        boundary_rank=None,
        state=None,
        direction=None,
        resume=False,
    ):
        shape = tuple(shape)
        if resume and state is None:
            raise ValueError("resume requires an already optimized state")
        self.initial_solve = not resume
        if direction is None:
            direction = -1 if state is None else state.direction
        if len(shape) not in (2, 3) or min(shape) < 2 or (len(shape) == 3 and field is None):
            raise ValueError("Use a rectangle or a cuboid with an Ising field")
        if D < 1 or chi < 1 or reverse_cap < 2 or direction not in (-1, 1):
            raise ValueError("Expected positive D and chi, reverse_cap >= 2 and direction +/-1")
        if boundary_rank is not None and (
            len(shape) != 2 or type(boundary_rank) is not int or boundary_rank < 1
        ):
            raise ValueError("boundary_rank requires a rectangle and a positive integer")
        self.boundary_rank = boundary_rank
        geometry = tie_graph(shape, guard=len(shape) - 1)
        if state is None:
            state = product_state(shape, D, geometry["ties"], seed, polarized=field is not None)
        else:
            state = state.copy()
            if state.shape != shape or state.ties != geometry["ties"]:
                raise ValueError("Different lattice or tie layout")
        state.energy = None
        self.state = state
        state.caps.update(backbone=D, tie=reverse_cap, aux=chi)
        self.direction = state.direction = direction
        self.trip_length = 2 * (state.nsites - 1)
        self.mover = WChainMover(
            dict(
                requested_v=2,
                forward_u=2,
                zip_groups=geometry["zip_groups"],
                max_center_aux=2 * (len(shape) - 1),
            ),
            chi,
        )
        self._check()
        super().__init__(state.coordinates, j2, field, seed, cache_bytes, max_cut_bytes)

        if boundary_rank is not None:
            from ._rows import RowEngine

            self._rows = RowEngine(state, boundary_rank, j2, field, max_cut_bytes, cache_bytes)

    def _operator(self, reverse=False):
        if self.boundary_rank is None:
            return super()._operator(reverse)
        if reverse:
            raise ValueError("reverse is only available with exact environments")
        return self._rows.operator(), self.state.arrays[self.state.center]

    def _advance(self):
        n = self.state
        i = n.site_of[n.center]
        move = {"kind": "start"}
        if self.history or not self.initial_solve:
            if i == 0:
                self.direction = 1
            elif i == n.nsites - 1:
                self.direction = -1
            i += self.direction
            move = self.mover(n, i)
            n.direction = self.direction
        return move, n.coordinates[i], self.seed + i

    def _check(self):
        n = self.state
        if any(n.dimensions[e] > n.caps[k] for e, k in n.kinds.items()):
            raise ValueError("State has a bond larger than its cap")
        if not all(np.isfinite(x).all() for x in n.arrays.values()):
            raise ArithmeticError("Nonfinite tensor")
        defect = max(n.isometry_errors().values())
        if defect > 1e-9:
            raise ArithmeticError("Invalid isometric state")
        return defect

    def _parameters(self):
        n = self.state
        stored = sum(a.size for a in n.arrays.values())
        columns = [prod(n.dimensions[e] for e in n.groups(node)[1]) for node in n.nodes]
        if self.boundary_rank is not None:
            # Complex Stiefel constraints remove k^2 real coordinates per tensor.
            return 2 * stored, 2 * stored - sum(k * k for k in columns)
        return stored, stored - sum(k * (k + 1) // 2 for k in columns)

    def _update(self, update):
        n = self.state
        if self.boundary_rank is not None:
            n.arrays[n.center] = update
            return self._check()
        key = f"p{n.site_of[n.center]}"
        legs = n.labels[n.center]
        n.arrays[n.center] = np.moveaxis(update, 0, legs.index(key)) if key in legs else update[0]
        return self._check()
