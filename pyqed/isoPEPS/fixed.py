"""Fixed-center real variational optimization on an open square."""

from pyqed.isoletta._fixed import FixedNetwork


class FixedIsoPEPS(FixedNetwork):
    """Raster isoPEPS with a dimension-four vertical link in the penultimate column.

    Adapted from Hauru, Van Damme and Haegeman, SciPost Phys. 10, 040
    (2021), doi:10.21468/SciPostPhys.10.2.040. Uses a regularized norm
    metric and polar retraction for real spin-half J1-J2 states. No center moves.
    """

    raster = True

    def _bonds(self, L, D):
        self.coords = [(y, x) for y in range(L) for x in range(L)]
        for y in reversed(range(L)):
            for x in range(L - 1):
                down = self.dims.get(("v", y, x), 1)
                up = 4 if y and x == L - 2 else 1
                left = self.dims.get(("h", y, x - 1), 1)
                if y:
                    self.dims["v", y - 1, x] = up
                self.dims["h", y, x] = min(D, 2 * left * down // up)
        for y in range(L - 1):
            self.dims["v", y, L - 1] = min(
                D, 2 * self.dims["h", y, L - 2] * self.dims.get(("v", y - 1, L - 1), 1)
            )

    def _legs(self, i, y, x, p):
        L = self.L
        h = ("h", y, x)
        l = ("h", y, x - 1)
        u = ("v", y - 1, x)
        d = ("v", y, x)
        inc, out = ([p, l, d], [u, h]) if x < L - 1 else ([p, l, u], [d])
        inc = [e for e in inc if e in self.dims]
        out = [e for e in out if e in self.dims]

        return inc, out, None
