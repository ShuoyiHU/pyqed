"""Exact open-boundary spin transfer in real arithmetic.

Each side retains its identity, internal Hamiltonian and S^z, S^+ for sites
that still couple across the cut. S^- is the transpose of S^+. No boundary
MPS rank, physical-basis expansion or Hamiltonian-channel truncation.
"""

import hashlib
from collections import OrderedDict
from math import prod
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigsh

from .geometry import couplings

Z = np.diag([0.5, -0.5])
P = np.array([[0.0, 1.0], [0.0, 0.0]])


def bonds(coords, g, field):
    graph = {i: {} for i in range(len(coords))}
    # Transfer channels use Sz rather than Pauli Z.
    pairs = couplings(coords, 1.0, g) if field is None else couplings(coords, -4.0, 0.0)
    for i, j, weight in pairs:
        graph[i][j] = graph[j][i] = weight
    return graph


def permute(a, dims, order):
    if list(dims) == order:
        return a
    d = list(dims.values())
    perm = [list(dims).index(e) for e in order]
    return a.reshape(d + d).transpose(perm + [i + len(d) for i in perm]).reshape(a.shape)


# One dictionary owns a large cut. Only the small, immutable cache entries
# are shared. Retire each old channel once its last consumer has used it.
TILE = 2**23
MAX_ENTRY = 2 * 2**30


def weighted(env, weights, key):
    if len(weights) == 1 and weights[0][1] == 1:
        return env[weights[0][0], key]
    y = np.empty_like(env[weights[0][0], key])
    for index, (j, w) in enumerate(weights):
        x = env[j, key]
        if not index:
            np.multiply(x, w, out=y)
        elif w == 1:
            y += x
        else:
            step = max(1, TILE // len(y))
            for b in range(0, len(y), step):
                y[b : b + step] += w * x[b : b + step]
    return y


def advance(env, dims, seen, tensor, legs, site, graph, field, limit, stats):
    start = perf_counter()
    inc = [e for e in legs if e in dims]
    old = [e for e in dims if e not in inc]
    new = [e for e in legs if e not in dims]
    rem = {e: dims[e] for e in old}
    s = prod(rem.values())
    i = prod(dims[e] for e in inc)
    z = tensor.transpose([0] + [1 + legs.index(e) for e in inc + new]).reshape(len(tensor), i, -1)
    o = z.shape[-1]
    rem.update({e: tensor.shape[1 + legs.index(e)] for e in new})
    added = seen if site is None else seen | {site}
    live = sorted(j for j in added if graph[j].keys() - added)
    pair = [(j, graph[j][site]) for j in sorted(seen) if site in graph[j]]
    operators = ("z", "p") if field is None else ("z",)
    n0, n1 = len(env), 2 + len(operators) * len(live)
    if n1 * (s * o) ** 2 * 8 > limit:
        raise MemoryError(
            f"Exact cut after site {site} requires {n1 * (s * o) ** 2 * 8} bytes, exceeding max_cut_bytes={limit}"
        )
    if n0 * (s * i) ** 2 * 8 <= MAX_ENTRY:
        env = env.copy()
    tile = max(1, min(s, TILE // (s * o * max(i, o))))
    flops = 0

    def push(x, op=None):
        nonlocal flops
        a = permute(x, dims, old + inc).reshape(s, i, s, i)
        b = np.empty((s * o, s * o))
        first = True
        for q in range(len(z)):
            if op is None:
                k = z[q]
            elif not np.any(op[q]):
                continue
            else:
                k = op[q, 0] * z[0] + op[q, 1] * z[1]
            flops += 2 * s * s * i * o * (i + o)
            for h in range(0, s, tile):
                t = min(tile, s - h)
                u = (a[h : h + t].reshape(-1, i) @ k).reshape(t, i, s * o)
                v = (z[q].T @ u).reshape(t * o, s * o)
                dst = b[h * o : (h + t) * o]
                if first:
                    dst[:] = v
                else:
                    dst += v
                del u, v
            first = False
        return b

    H = push(env.pop("H"))
    if pair:
        # All incident ZZ or flip terms have the same site map.
        # By linearity we can sum the sources first.
        H += push(weighted(env, pair, "z"), Z)
        if field is None:
            c = push(weighted(env, pair, "p"), P.T)
            c *= 0.5
            H += c
            H += c.T
            del c
    for j in seen:
        if j not in live:
            env.pop((j, "z"), None)
            env.pop((j, "p"), None)
    res = {"H": H}
    for j in live:
        if j != site:
            for key in operators:
                res[j, key] = push(env.pop((j, key)))
    identity = env.pop("I")
    res["I"] = push(identity)
    if field is not None and site is not None:
        H += push(identity, -field * (P + P.T))
    if site in live:
        res[site, "z"] = push(identity, Z)
        if field is None:
            res[site, "p"] = push(identity, P)
    assert not env and len(res) == n1
    if stats is not None:
        stats.append(
            dict(
                site=site,
                old=s * i,
                new=s * o,
                channels_in=n0,
                channels_out=n1,
                spectator=s,
                inc=i,
                out=o,
                tile=tile,
                flops=flops,
                seconds=perf_counter() - start,
            )
        )
    return res, rem, added


class Sides:
    def __init__(self, coords, g, budget, field, limit):
        self.field = field
        self.limit = limit
        self.graph = bonds(coords, g, field)
        self.budget = budget
        self.cache = OrderedDict()
        self.used = 0

    def side(self, seq):
        h = hashlib.sha256()
        keys = []
        for a, legs, site in seq:
            h.update(repr((legs, a.shape, site)).encode())
            h.update(a.tobytes())
            keys.append(h.digest())
        start = len(seq)
        while start and keys[start - 1] not in self.cache:
            start -= 1
        if start:
            key = keys[start - 1]
            self.cache.move_to_end(key)
            state = self.cache[key][0]
        else:
            state = ({"H": np.zeros((1, 1)), "I": np.ones((1, 1))}, {}, set())
        self.reused += start
        for key, (a, legs, site) in zip(keys[start:], seq[start:]):
            state = advance(*state, a, legs, site, self.graph, self.field, self.limit, self.stats)
            size = sum(x.nbytes for x in state[0].values())
            self.peak = max(self.peak, len(state[0]["I"]))
            if size > min(MAX_ENTRY, self.budget):
                continue
            while size + self.used > self.budget:
                self.used -= self.cache.popitem(last=False)[1][1]
            self.cache[key] = (state, size)
            self.used += size
        return state

    def build(self, seq, index):
        self.reused = self.peak = 0
        self.stats = []
        left = self.side(seq[:index])
        right = self.side(seq[index + 1 :][::-1])
        a, legs, site = seq[index]
        return Local(left, right, a, legs, site, self.graph, self.field, self.limit)


class Local:
    def __init__(self, left, right, a, legs, site, graph, field, limit):
        operators = ("z", "p") if field is None else ("z",)
        L, ld, ls = left
        R, rd, rs = right
        common = [e for e in ld if e in rd]
        le = [e for e in legs if e in ld]
        re = [e for e in legs if e in rd]
        assert set(le + re) == set(legs) and len(le + re) == len(legs)
        assert all(ld[e] == rd[e] for e in common)
        self.axes = [0] + [legs.index(e) + 1 for e in le + re]
        self.shape = a.transpose(self.axes).shape
        self.n = a.size
        self.l = l = prod(ld[e] for e in le)
        self.r = r = prod(rd[e] for e in re)
        self.p = p = prod(ld[e] for e in common)
        self.d = d = len(a)
        assert self.n == d * l * r and (site is None) == (d == 1)
        self.calls = 0
        # Contract shared noncentral legs once. When no such legs remain,
        # store large operators exactly as a sum of Kronecker products.
        self.K = None
        self.factors = []
        if p > 1 or l * r <= 1024:
            if (l * r) ** 2 * 8 * (3 if d == 2 else 1) > limit:
                raise MemoryError("Local spin blocks exceed max_cut_bytes")
            self.K = np.zeros((l, r, l, r))

        def pack(x, dims, local, m):
            return (
                permute(x, dims, common + local)
                .reshape(p, m, p, m)
                .transpose(0, 2, 1, 3)
                .reshape(p * p, m * m)
            )

        def term(x, y, spin=None, transpose=False):
            u = pack(x, ld, le, l)
            v = pack(y, rd, re, r)
            if self.K is None:
                self.factors.append((u.reshape(l, l), v.reshape(r, r), spin, transpose))
                return
            if spin is None:
                target = self.K
            else:
                target = self.spin[spin]
            # Exact row blocks of a single GEMM, bounded temporary storage.
            tile = max(1, 2**24 // (l * r * r))
            for b in range(0, l, tile):
                k = min(l - b, tile)
                temp = (u[:, b * l : (b + k) * l].T @ v).reshape(k, l, r, r).transpose(0, 2, 1, 3)
                target[b : b + k] += temp
                if transpose:
                    target[:, :, b : b + k] += temp.transpose(2, 3, 0, 1)

        if self.K is not None:
            self.spin = {k: np.zeros_like(self.K) for k in ("z", "p")} if d == 2 else {}
        term(L["H"], R["I"])
        term(L["I"], R["H"])
        for j in sorted(ls):
            paired = sorted(graph[j].keys() & rs)
            if paired:
                for key in operators:
                    y = weighted(R, [(k, graph[j][k]) for k in paired], key)
                    if key == "z":
                        term(L[j, key], y)
                    else:
                        term(0.5 * L[j, key], y.T, transpose=True)
                    del y
        if site is not None:
            if field is not None:
                # action() includes the spin-flip factor 1/2.
                term(-2 * field * L["I"], R["I"], "p")
            for key in operators:
                for group, env, isleft in [(ls, L, True), (rs, R, False)]:
                    paired = sorted(graph[site].keys() & group)
                    if not paired:
                        continue
                    x = weighted(env, [(k, graph[site][k]) for k in paired], key)
                    if isleft:
                        term(x, R["I"], key)
                    else:
                        term(L["I"], x, key)
                    del x
        if self.K is not None:
            self.K = self.K.reshape(l * r, l * r)
            self.spin = {k: v.reshape(l * r, l * r) for k, v in self.spin.items()}
            self.nbytes = self.K.nbytes * (1 + len(self.spin))
        else:
            self.nbytes = sum(x.nbytes + y.nbytes for x, y, _, _ in self.factors)

    def flat(self, x):
        return x.transpose(self.axes).reshape(-1)

    def tensor(self, v):
        return v.reshape(self.shape).transpose(np.argsort(self.axes)).copy()

    def action(self, v):
        self.calls += 1
        if self.K is not None:
            x = v.reshape(self.d, -1)
            y = x @ self.K.T
            if self.d == 2:
                z = self.spin["z"]
                q = self.spin["p"]
                y[0] += 0.5 * (z @ x[0] + q.T @ x[1])
                y[1] += 0.5 * (q @ x[0] - z @ x[1])
        else:
            x = v.reshape(self.d, self.l, self.r)
            y = np.zeros_like(x)
            for a, b, spin, transpose in self.factors:
                if spin is None:
                    y += a @ x @ b.T
                    if transpose:
                        y += a.T @ x @ b
                elif spin == "z":
                    y[0] += 0.5 * (a @ x[0] @ b.T)
                    y[1] -= 0.5 * (a @ x[1] @ b.T)
                else:
                    y[0] += 0.5 * (a.T @ x[1] @ b)
                    y[1] += 0.5 * (a @ x[0] @ b.T)
        return y.reshape(-1)

    def solve(self, a, seed):
        old = self.flat(a)
        before = float(old @ self.action(old))
        rng = np.random.default_rng(seed)
        x, y = rng.normal(size=(2, self.n))
        hx, hy = self.action(x), self.action(y)
        skew = abs(x @ hy - y @ hx) / max(linalg.norm(hx) * linalg.norm(y), 1e-100)
        if skew > 1e-10:
            raise ArithmeticError(("Hermiticity", skew))
        if self.n <= 64:
            # These small operators already have explicit spin blocks.
            # Assemble them directly instead of applying H to every basis vector.
            m = self.K
            if self.d == 2:
                z, q = self.spin["z"], self.spin["p"]
                m = np.block([[self.K + 0.5 * z, 0.5 * q.T], [0.5 * q, self.K - 0.5 * z]])
            vals, vecs = linalg.eigh(m, subset_by_index=(0, 0))
        else:
            op = LinearOperator((self.n, self.n), matvec=self.action, dtype=float)
            vals, vecs = eigsh(
                op,
                k=1,
                which="SA",
                v0=old + 1.0e-4 * x / linalg.norm(x),
                tol=1e-12,
                maxiter=max(1000, 10 * self.n),
                ncv=min(32, self.n),
            )
        v = vecs[:, 0]
        hv = self.action(v)
        energy = float(v @ hv)
        residual = float(linalg.norm(hv - energy * v))
        if (
            not np.isfinite([energy, before, residual, skew]).all()
            or residual > 1e-9
            or energy > before + 1e-10
        ):
            raise ArithmeticError(("local solve", energy, before, residual, skew))
        return self.tensor(v), dict(
            energy=energy,
            energy_before_solve=before,
            residual=residual,
            skew=skew,
            matvecs=self.calls,
            center_dimension=self.n,
            blocks=[self.d, self.l, self.r, self.p],
            operator_bytes=self.nbytes,
            storage="spin_blocks" if self.K is not None else "Kronecker",
        )
