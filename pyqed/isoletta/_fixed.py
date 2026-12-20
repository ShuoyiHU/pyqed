"""Common coordinates for a product of real isometry manifolds."""

from math import prod

import numpy as np
import torch as t

from ._lbfgs import minimize
from ._transfer import energy, maps, observe


class FixedNetwork:
    def matrices(self, x):
        return [a.view(-1, p[-1]) for a, p in zip(x.split(self.parts), self.plan)]

    def project(self, x, g):
        out = []
        for q, a in zip(self.matrices(x), self.matrices(g)):
            u = q.mH @ a
            out.append((a - q @ ((u + u.mH) * 0.5)).flatten())
        return t.cat(out)

    def defect(self, x):
        return max(
            float((q.mH @ q - t.eye(q.size(1), dtype=q.dtype)).norm()) for q in self.matrices(x)
        )

    def __init__(self, L, D, *, seed=7, start="neel"):
        if L < 3 or D < 4:
            raise ValueError("Fixed networks require side >=3 and D>=4")
        if start not in ("neel", "dimer") or (start == "dimer" and L % 2):
            raise ValueError("Use neel or, for even lengths, dimer")
        self.L = L
        self.D = D
        self.dims = {}
        self.plan = []
        self.meta = []
        self.sites = []
        self.history = []
        self.energy = None
        self._bonds(L, D)
        rng = np.random.default_rng(seed)
        init = []

        def dim(e):
            return self.dims[e]

        def add(name, inc, out, spin):
            axes = inc + out
            shape = tuple(dim(e) for e in axes)
            m = prod(map(dim, inc))
            n = prod(map(dim, out))
            assert m >= n > 0, (name, m, n)
            if name[0] == "W":
                q = np.eye(4)
            else:
                q = rng.normal(size=(m, n))
                q[:, 0] = 0
                index = np.ravel_multi_index(
                    [spin if e[0] in ("p", "u") else 0 for e in inc], shape[: len(inc)]
                )
                q[index, 0] = 1.0
                q = np.linalg.qr(q)[0]
                q[:, 0] = 0
                q[index, 0] = 1.0
            self.plan.append((m * n, shape, n))
            self.meta.append((name, axes, len(inc)))
            init.append(q.flatten())
            return len(init) - 1

        for i, (y, x) in enumerate(self.coords):
            p = ("p", i)
            self.dims[p] = 2
            s = (x + y) % 2
            inc, out, tie = self._legs(i, y, x, p)
            w = None
            if tie is not None:
                v = ("u", i)
                self.dims[v] = 4
                w = add(("W", i), [p, tie], [v], s)
                inc = [v] + inc[1:]
                s *= 2
            a = add(("A", i), inc, out, s)
            labs = inc + out if w is None else [p, tie] + inc[1:] + out
            self.sites.append((w, a, labs))
        self.parts = [a[0] for a in self.plan]
        self.x = t.from_numpy(np.concatenate(init))
        self.stored = len(self.x)
        self.free = self.stored - sum(n * (n + 1) // 2 for *_, n in self.plan)
        self.seq = []
        active = []
        for w, a, labs in self.sites:
            inside = [e for e in labs[1:] if e in active]
            keep = [e for e in active if e not in inside]
            outside = [e for e in labs[1:] if e not in active]
            perm = [active.index(e) for e in keep + inside]
            order = [0] + [labs.index(e) for e in inside + outside]
            shape = tuple(map(dim, active))
            self.seq.append(
                (
                    w,
                    a,
                    order,
                    shape,
                    perm,
                    prod(map(dim, keep)),
                    prod(map(dim, inside)),
                    prod(map(dim, outside)),
                )
            )
            active = keep + outside
        assert not active

        if start == "dimer":
            self.x = singlets(self, seed)

    def tensors(self, x):
        return [a.reshape(p[1]) for a, p in zip(x.split(self.parts), self.plan)]

    def local(self, ts):
        for w, a, order, shape, perm, r, i, o in self.seq:
            z = ts[a] if w is None else t.tensordot(ts[w], ts[a], dims=([-1], [0]))
            yield z.permute(order).reshape(2, i, o)

    def measure(self, j2):
        """Evaluate the total energy of the current state."""
        with t.no_grad():
            return energy(self, self.x, maps(self, j2)).item()

    def observables(self, j2):
        """Energy, norm, and staggered dimer means and variances along each axis."""
        return observe(self, self.x, j2)

    def run(self, j2, *, iterations=1500):
        """Optimize from the current state, resetting the curvature history."""
        if iterations < 1 or not np.isfinite(j2):
            raise ValueError("Expected positive iterations and finite j2")
        self.history = []
        self.x, self.message = minimize(self, self.x, maps(self, j2), iterations)
        self.energy = self.history[-1]["energy"]
        self.success = self.message == "gradient"
        return self


def singlets(n, seed=7):
    rng = np.random.default_rng(seed)
    qs = []
    for (name, labs, k), mat in zip(n.meta, n.matrices(n.x)):
        i = name[1]
        if name[0] == "W":
            qs.append(mat.flatten())
            continue
        y, x = n.coords[i]
        e = ("h", y, x // 2 * 2) if n.raster else ("b", i // 2 * 2)
        q = np.zeros(mat.shape)

        def index(ls, s):
            return np.ravel_multi_index(
                [
                    s if a[0] == "p" else (2 * s if a[0] == "u" else (s if a == e else 0))
                    for a in ls
                ],
                [n.dims[a] for a in ls],
            )

        for s in (0, 1):
            if e in labs[k:]:
                q[index(labs[:k], s), index(labs[k:], s)] = 1.0
            else:
                loc = [
                    s if a[0] == "p" else (2 * s if a[0] == "u" else (1 - s if a == e else 0))
                    for a in labs[:k]
                ]
                q[np.ravel_multi_index(loc, [n.dims[a] for a in labs[:k]]), 0] = (
                    2 * s - 1
                ) / 2**0.5
        used = list(np.flatnonzero(np.linalg.norm(q, axis=0) > 0))
        rest = [j for j in range(q.shape[1]) if j not in used]
        if rest:
            Y = np.column_stack([q[:, used], rng.normal(size=(q.shape[0], len(rest)))])
            q[:, rest] = np.linalg.qr(Y)[0][:, len(used) :]
        qs.append(t.from_numpy(q.ravel()))
    return t.cat(qs)
