"""Column sweeps with balanced Moses splits."""

from pyqed.isoletta._sweep import Sweep

from .state import IsoTNS


def sequence(n):
    seq = []
    for y, row in enumerate(n.arrays):
        for x, a in enumerate(row):
            if (x, y) == (n.center_column, n.center_row):
                index = len(seq)
            edges = [("h", y, x - 1), ("h", y, x), ("v", y - 1, x), ("v", y, x)]
            seq.append(
                (
                    a.reshape(2, *[k for k in a.shape[1:] if k > 1]),
                    [e for e, k in zip(edges, a.shape[1:]) if k > 1],
                    len(seq),
                )
            )
    return seq, index


class IsoPEPS(Sweep):
    """Column DMRG² adaptation with exact double-layer environments.

    Based on S.-H. Lin, M. P. Zaletel and F. Pollmann, Phys. Rev. B
    106, 245102 (2022), doi:10.1103/PhysRevB.106.245102. Uses a balanced
    sequential Moses split and one-site solves. Column moves can truncate.
    """

    sequence = staticmethod(sequence)
    initial_solve = False

    def __init__(
        self,
        shape,
        D,
        *,
        j2=0.0,
        eta=None,
        seed=7,
        cache_bytes=256 << 20,
        max_cut_bytes=2 << 30,
        state=None,
    ):
        h, w = shape
        if min(h, w) < 2 or D < 1 or (eta is not None and eta < 1):
            raise ValueError("Use a rectangle with sides >= 2 and positive bond dimensions")
        self.trip_length = 2 * h * w
        if state is None:
            state = IsoTNS.product(h, w, D, eta=eta, seed=seed, cap_center_edges=True)
        else:
            if (
                (state.height, state.width) != (h, w)
                or state.eta != (D if eta is None else eta)
                or state.hcaps.max() > D
                or state.vcaps.max() > D
            ):
                raise ValueError("Incompatible state dimensions")
            state = state.copy()
        self.state = state
        state.check()
        super().__init__(
            [(y, x) for y in range(h) for x in range(w)], j2, None, seed, cache_bytes, max_cut_bytes
        )

    def _advance(self):
        n = self.state
        move = {}
        if not self.history:
            kind = "start"
        elif n.center_row + 1 < n.height:
            n.move_down()
            kind = "QR"
        elif n.center_column + 1 < n.width:
            move = n.move_right()
            kind = "Moses"
        else:
            n.center_to_top()
            n.reflect()
            kind = "reflect"
        x, y = n.center_column, n.center_row
        return (
            dict(move, kind=kind),
            (y, n.width - 1 - x if n.reflected else x),
            self.seed + 100 * x + y,
        )

    def _parameters(self):
        n = self.state
        stored = constraints = 0
        for y, row in enumerate(n.arrays):
            for x, a in enumerate(row):
                stored += a.size
                _, left, right, up, down = a.shape
                if x != n.center_column:
                    k = up * (right if x < n.center_column else left)
                elif y == n.center_row:
                    k = 1
                else:
                    k = down if y < n.center_row else up
                constraints += k * (k + 1) // 2
        return stored, stored - constraints

    def _update(self, update):
        n = self.state
        row = n.arrays[n.center_row]
        row[n.center_column] = update.reshape(row[n.center_column].shape)
        return n.check()
