"""Fixed-center real variational optimization on an open square."""

from pyqed.isoletta._fixed import FixedNetwork

from .geometry import snake, tie_graph


class FixedIsoLETTA(FixedNetwork):
    """Snake isoLETTA with dimension-two ties and the center on the penultimate site.

    Adapted from Hauru, Van Damme and Haegeman, SciPost Phys. 10, 040
    (2021), doi:10.21468/SciPostPhys.10.2.040. Uses a regularized norm
    metric and polar retraction for real spin-half J1-J2 states. No center moves.
    """

    raster = False

    def _bonds(self, L, D):
        self.coords = snake((L, L))
        N = L * L
        self.ties = dict(tie_graph((L, L), guard=1)["ties"])
        self.receive = {j: i for i, j in self.ties.items()}
        for i in self.ties:
            self.dims["t", i] = 2
        for i in range(N - 1):
            rows = self.dims.get(("b", i - 1), 1) * (4 if i in self.receive else 2)
            self.dims["b", i] = 2 if i == N - 2 else min(D, rows // (2 if i in self.ties else 1))

    def _legs(self, i, y, x, p):
        N = self.L**2
        inc, out = [p], []
        if i > 0:
            (out if i == N - 1 else inc).append(("b", i - 1))
        if i < N - 1:
            (inc if i == N - 2 else out).append(("b", i))
        if i in self.ties:
            out.append(("t", i))
        return inc, out, ("t", self.receive[i]) if i in self.receive else None
