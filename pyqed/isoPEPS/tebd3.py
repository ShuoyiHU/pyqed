"""Real open cubic isoTNS. Axes: spin, -x,+x,-y,+y,-z,+z.
x labels slices, y columns and z the evolved sites within a column.
All arrows initially point to decreasing coordinates. No flattened-site MPS.
"""

import warnings
from collections import Counter
from functools import lru_cache
from itertools import product
from math import prod
from time import perf_counter

import numpy as np
import scipy.linalg as la


def svd(a, full_matrices=True, compute_uv=True):
    try:
        return np.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        if not np.isfinite(a).all():
            raise FloatingPointError(("nonfinite SVD input", a.shape))
        u, s, v = la.svd(a, full_matrices=full_matrices, lapack_driver="gesvd")
        err = la.norm((u[:, : len(s)] * s) @ v[: len(s)] - a) / max(
            la.norm(a), np.finfo(float).tiny
        )
        if not err < 1.0e-10:
            raise ArithmeticError(("SVD recovery", a.shape, err))
        warnings.warn(f"Used gesvd for {a.shape}, residual {err:g}", RuntimeWarning)
        return (u, s, v) if compute_uv else s


X = np.array([[0.0, 1.0], [1.0, 0.0]])
Z = np.diag([1.0, -1.0])
I = np.eye(2)


@lru_cache(None)
def gate(dt, h, a, b):
    # share every onsite term equally among incident bonds
    return la.expm(dt * (np.kron(Z, Z) + h / a * np.kron(X, I) + h / b * np.kron(I, X)))


def unfold(a, axes):
    return a.transpose(*axes, *[j for j in range(a.ndim) if j not in axes]).reshape(
        prod(a.shape[i] for i in axes), -1
    )


def truncated(a, k, stats, where):
    u, s, v = svd(a, full_matrices=False)
    stats[where] += 1
    stats[where + "_loss"] += float(s[k:] @ s[k:])
    return u[:, :k], s[:k, None] * v[:k]


@lru_cache(None)
def sizes(allowed, caps):
    # At a surface there may be too few rows for all outgoing dimensions.
    return max(
        (v for v in product(*(range(1, k + 1) for k in caps)) if prod(v) <= allowed),
        key=lambda v: (prod(v), -sum(q * q for q in v), v),
    )


def entropy(p, alpha):
    p = p / p.sum()
    if alpha == 1:
        return -p @ np.log(np.maximum(p, 1.0e-300))
    return np.log(np.sum(p**alpha)) / (1 - alpha)


def one_cut(t, i, alpha):
    """Entropy and its Euclidean gradient before projection to the group."""
    n = t.ndim // 2
    order = [i, i + n] + [k for k in range(t.ndim) if k not in (i, i + n)]
    u = t.transpose(order)
    m = u.reshape(u.shape[0] * u.shape[1], -1)
    a, s, b = svd(m, full_matrices=False)
    p = s * s
    norm = p.sum()
    if alpha == 1:
        w = -2 * s * np.log(np.maximum(p / norm, 1e-28)) / norm
    else:
        w = (
            (2 * alpha / (1 - alpha))
            * (s * np.maximum(p, 1.0e-28) ** (alpha - 1))
            / np.sum(p**alpha)
        )
    grad = ((a * w) @ b).reshape(u.shape).transpose(np.argsort(order))
    return entropy(p, alpha), grad


def disentangle(r, q, alpha, cycles):
    """A real orthogonal on outgoing virtual legs. Cycle over the cuts in Eq. 9."""
    n = r.ndim // 2
    k = prod(r.shape[:n])
    if cycles == 0 or sum(d > 1 for d in r.shape[:n]) < 2:
        return q, r
    t = r.reshape(k, -1)
    rot = np.eye(k)
    cuts = [0] if n == 2 else [0, 1, 2]
    # A single manifold gradient step per partition with a bounded line search.
    for _ in range(cycles):
        changed = False
        for i in cuts:
            if r.shape[i] * r.shape[i + n] == 1:
                continue
            val, g = one_cut(t.reshape(r.shape), i, alpha)
            f = g.reshape(k, -1) @ t.T
            skew = (f - f.T) * 0.5
            sn = la.norm(skew, check_finite=False)
            if sn < 1e-11 or val < 1e-13:
                continue
            step = min(0.35, 0.23 / sn)
            ident = np.eye(k)
            for j in range(9):
                a = (step * 0.5) * skew
                o = np.linalg.solve(ident + a, ident - a)
                trial = o @ t
                s = svd(unfold(trial.reshape(r.shape), (i, i + n)), compute_uv=False)
                if entropy(s * s, alpha) < val - 1.0e-4 * step * sn**2:
                    rot = o @ rot
                    t = trial
                    changed = True
                    break
                step *= 0.25
        if not changed:
            break
    return q @ rot.T, t.reshape(r.shape)


class Cube:
    """Open cubic Ising TEBD³ adapted from Tepaske & Luitz, Phys. Rev.
    Research 3, 023236 (2021), doi:10.1103/PhysRevResearch.3.023236.
    Finite-D truncation, local disentangling, and Trotter steps introduce
    errors. The moving-center measurement is an estimate.
    """

    def __init__(self, L=3, D=2, chi=4, h=1.0, alpha=0.75, cycles=3):
        self.shape = (int(L),) * 3 if np.isscalar(L) else tuple(map(int, L))
        if (
            len(self.shape) != 3
            or min(self.shape) < 2
            or D < 1
            or chi < D
            or not (0 < alpha <= 1)
            or cycles < 0
        ):
            raise ValueError("Require L >= 2, chi >= D >= 1, 0 < alpha <= 1 and nonnegative cycles")
        self.L = self.shape[0] if len(set(self.shape)) == 1 else self.shape
        self.D = D
        self.chi = chi
        self.h = h
        self.alpha = alpha
        self.cycles = cycles
        self.sites = {
            s: np.array([1.0, 0.0]).reshape(2, 1, 1, 1, 1, 1, 1)
            for s in product(*map(range, self.shape))
        }
        self.axes = (0, 1, 2)
        self.stats = Counter()
        self.clock = Counter()
        self.update_degrees()

    def update_degrees(self):
        self.deg = {
            s: sum(1 + int(0 < i < length - 1) for i, length in zip(s, self.shape))
            for s in self.sites
        }

    def permute(self, order, reverse=()):
        # New axis i is the old axis order[i]. Negative signs reflect that axis.
        axes = [0]
        for i, j in enumerate(order):
            a = [2 * j + 1, 2 * j + 2]
            axes.extend(a[::-1] if i in reverse else a)
        self.sites = {
            tuple(
                (self.shape[j] - 1 - s[j] if i in reverse else s[j]) for i, j in enumerate(order)
            ): t.transpose(axes)
            for s, t in self.sites.items()
        }
        self.axes = tuple(self.axes[i] for i in order)
        self.shape = tuple(self.shape[i] for i in order)
        self.update_degrees()

    def canonical_error(self):
        err = 0.0
        for s, t in self.sites.items():
            for i, z in enumerate(s):
                if not z:
                    assert t.shape[2 * i + 1] == 1
                if z == self.shape[i] - 1:
                    assert t.shape[2 * i + 2] == 1
                if z:
                    p = list(s)
                    p[i] -= 1
                    assert self.sites[tuple(p)].shape[2 * i + 2] == t.shape[2 * i + 1]
            m = unfold(t, (1, 3, 5))
            err = max(err, float(np.linalg.norm(m @ m.T - np.eye(len(m)))))
        return err

    def norm(self, s):
        n = np.linalg.norm(self.sites[s])
        if not 0 < n < 1e100:
            raise ArithmeticError("Invalid center")
        self.sites[s] /= n
        return n

    def move(self, s, i, sign, cap=None):
        # Move on a strand. Other legs are incoming at the center.
        j = list(s)
        j[i] += sign
        j = tuple(j)
        a = 2 * i + 1 + (sign == 1)
        b = 2 * i + 1 + (sign == -1)
        c = np.moveaxis(self.sites[s], a, -1)
        m = c.reshape(-1, c.shape[-1])
        if cap and cap < min(m.shape):
            q, r = truncated(m, cap, self.stats, "strand")
        else:
            q, r = np.linalg.qr(m)
        self.sites[s] = np.moveaxis(q.reshape(c.shape[:-1] + (-1,)), -1, a)
        self.sites[j] = np.moveaxis(np.tensordot(r, self.sites[j], (1, b)), 0, b)
        return j

    def sweep(self, s, i, sign, cap=None):
        for _ in range(self.shape[i] - 1):
            s = self.move(s, i, sign, cap)
        return s

    def compress(self, s, i):
        j = self.sweep(s, i, 1, self.chi)
        self.sweep(j, i, -1)
        self.norm(s)

    def apply(self, s, sign, dt):
        # Fig. 7, QR on the two spectators followed by the two-spin gate
        j = (*s[:2], s[2] + sign)

        def prepare(t, axis):
            a = np.moveaxis(t, (0, axis), (-2, -1))
            q, r = np.linalg.qr(a.reshape(-1, 2 * a.shape[-1]))
            return q, r.reshape(-1, 2, a.shape[-1]), a.shape[:-2]

        a, b = (6, 5) if sign == 1 else (5, 6)
        q, l, sl = prepare(self.sites[s], a)
        p, r, sr = prepare(self.sites[j], b)
        th = l.reshape(-1, l.shape[2]) @ r.reshape(-1, r.shape[2]).T
        g = gate(dt, self.h, self.deg[s], self.deg[j])
        block = th.reshape(len(l), 2, len(r), 2).transpose(0, 2, 1, 3).reshape(-1, 4) @ g.T
        m = block.reshape(len(l), len(r), 2, 2).transpose(0, 2, 1, 3).reshape(len(l) * 2, -1)
        u, v = truncated(m, self.chi, self.stats, "gate")
        self.sites[s] = np.moveaxis(
            (q @ u.reshape(len(l), -1)).reshape(*sl, 2, -1), (-2, -1), (0, a)
        )
        self.sites[j] = np.moveaxis(
            (p @ v.T.reshape(len(r), -1)).reshape(*sr, 2, -1), (-2, -1), (0, b)
        )
        self.norm(j)
        return j

    def split(self, m, old):
        """Split center with active legs [z,y,x], [z,x] or [y,x].
        Returns Q, A (new center), optional B, C (transient).
        For three legs C points to A and B. B points to A.
        """
        n = len(old)
        cap = self.chi if n == 1 else self.D
        dims = sizes(m.shape[0], (cap,) * n)
        k = prod(dims)
        t0 = perf_counter()
        if m.shape[1] < k:
            u, s, v = svd(m, full_matrices=True)
            q = u[:, :k]
            r = q.T @ m
        else:
            q, r = truncated(m, k, self.stats, "project" + str(n))
        self.stats["split" + str(n)] += 1
        w = r.reshape(*dims, *old)
        self.clock["project"] += perf_counter() - t0
        t0 = perf_counter()
        if n == 1:
            return q, r.reshape(k, -1), None, None
        q, w = disentangle(w, q, self.alpha, self.cycles)
        self.clock["gauge"] += perf_counter() - t0
        t0 = perf_counter()
        if n == 2:
            a, c = dims
            C, A = truncated(unfold(w, (1, 3)), self.chi, self.stats, "triangle")
            ret = (
                q.reshape(-1, a, c),
                A.reshape(-1, a, old[0]).transpose(1, 2, 0),
                None,
                C.reshape(c, old[1], -1),
            )
        else:
            a, b, c = dims
            d, e = sizes(min(c * old[2], a * b * old[0] * old[1]), (self.D,) * 2)
            C, R = truncated(unfold(w, (2, 5)), d * e, self.stats, "tetra_C")
            # C -> A dimension d, C -> B dimension e
            R = R.reshape(d, e, a, b, old[0], old[1])
            B, A = truncated(unfold(R, (3, 5, 1)), self.chi, self.stats, "tetra_B")
            ret = (
                q.reshape(-1, a, b, c),
                A.reshape(-1, d, a, old[0]).transpose(2, 3, 0, 1),
                B.reshape(b, old[1], e, -1),
                C.reshape(c, old[2], d, e),
            )
        self.clock["separate"] += perf_counter() - t0
        return ret

    def shift(self, x, y, plane):
        """Move a column (positive y) or slice (positive x). Start at bottom.
        Satellite B enters the previous y column. C enters the next slice.
        Keep new and old indices distinct until both endpoints have fused.
        """
        L = self.shape[2]
        tx = 2 if plane else 4
        keep = [0, 1, 4, 6] if plane else [0, 1, 2, 3, 6]
        order = keep + [5] + ([3] if plane else []) + [tx]
        inv = np.argsort(order)
        from_y = [1] * L
        for j in range(y, -1, -1) if plane else [y]:
            towards_y = plane and j > 0
            from_z = to_B = 1
            for z in range(L - 1, -1, -1):
                s = (x, j, z)
                t = self.sites[s]
                # xp (or yp for a column) already includes the transient y leg.
                old_x = t.shape[tx] // (from_y[z] * from_z)
                assert t.shape[tx] == old_x * from_y[z] * from_z
                old_y = t.shape[3] // to_B if plane else 1
                stay = tuple(t.shape[p] for p in keep)
                active = (
                    ([t.shape[5]] if z else [])
                    + ([t.shape[3]] if towards_y else [])
                    + [t.shape[tx]]
                )
                m = t.transpose(order).reshape(prod(stay), -1)
                q, A, B, C = self.split(m, active)
                az = A.shape[0] if z else 1
                by = (B if z else A).shape[0] if towards_y else 1
                if C is None:
                    C = A
                cx = C.shape[0]
                self.sites[s] = q.reshape(*stay, az, *([by] if plane else []), cx).transpose(inv)
                if z:
                    nz = (x, j, z - 1)
                    if towards_y:
                        # A[az,zm,B->A,C->A] enters next center along z
                        v = np.tensordot(self.sites[nz], A, (6, 1)).transpose(
                            0, 1, 2, 8, 3, 7, 4, 5, 6
                        )
                        d = v.shape
                        self.sites[nz] = v.reshape(d[0], d[1], d[2] * d[3], d[4] * d[5], *d[6:])
                    else:
                        v = np.tensordot(self.sites[nz], A, (6, 1))
                        v = np.moveaxis(v, -1, tx + 1)
                        self.sites[nz] = v.reshape(*v.shape[:tx], -1, *v.shape[tx + 2 :])
                if towards_y:
                    if not z:
                        B = A.reshape(by, -1, A.shape[2], 1)
                    # B[by,ym*prev_B,C->B,B->A]
                    ny = (x, j - 1, z)
                    v = np.tensordot(
                        self.sites[ny], B.reshape(by, old_y, to_B, *B.shape[2:]), (4, 1)
                    )
                    v = v.transpose(0, 1, 2, 8, 3, 6, 4, 9, 5, 7)
                    d = v.shape
                    self.sites[ny] = v.reshape(
                        d[0], d[1], d[2] * d[3], d[4], d[5], d[6] * d[7], d[8] * d[9]
                    )
                    to_B = B.shape[-1]
                if not z and not towards_y:
                    nzout = nyout = 1
                elif z and towards_y:
                    nzout, nyout = C.shape[-2:]
                elif z:
                    nzout, nyout = C.shape[-1], 1
                else:
                    nzout, nyout = 1, C.shape[-1]
                # C has no spin. Absorb it into the destination at the same
                # coordinates. No other split reads that destination beforehand.
                dest = (x + 1, j, z) if plane else (x, j + 1, z)
                if plane:
                    cm = C.reshape(cx, old_x, from_y[z], from_z, nzout, nyout)
                    v = np.tensordot(self.sites[dest], cm, (1, 1)).transpose(
                        0, 6, 1, 2, 10, 3, 7, 4, 9, 5, 8
                    )
                    d = v.shape
                    self.sites[dest] = v.reshape(
                        *d[:3], d[3] * d[4], d[5] * d[6], d[7] * d[8], d[9] * d[10]
                    )
                else:
                    cm = C.reshape(cx, old_x, from_z, nzout)
                    v = np.tensordot(self.sites[dest], cm, (3, 1)).transpose(
                        0, 1, 2, 6, 3, 4, 8, 5, 7
                    )
                    d = v.shape
                    self.sites[dest] = v.reshape(*d[:5], d[5] * d[6], d[7] * d[8])
                from_y[z] = nyout
                from_z = nzout
            if towards_y:
                bot = self.sweep((x, j - 1, 0), 2, 1, self.chi)
                self.norm(bot)
        start = (x + 1, 0, 0) if plane else (x, y + 1, 0)
        self.norm(start)
        if plane:
            self.compress(start, 1)
        self.compress(start, 2)

    def line(self, x, y, dt, order):
        s = (x, y, 0)
        if not dt:
            self.sweep(s, 2, 1)
            return
        for z in range(self.shape[2] - 1):
            s = self.apply(s, 1, dt if order == 1 or z == self.shape[2] - 2 else dt / 2)
        if order == 2 and self.shape[2] > 2:
            s = self.move(s, 2, -1)
            for z in range(self.shape[2] - 2):
                s = self.apply(s, -1, dt / 2)
            self.sweep(s, 2, 1)

    def direction(self, dt, order=2):
        nx, ny, _ = self.shape
        # Evolve every active vertical strand, carrying the TTN to the last slice.
        for x in range(nx):
            for y in range(ny):
                self.line(x, y, dt, order)
                if y < ny - 1:
                    self.shift(x, y, False)
            if x < nx - 1:
                self.shift(x, ny - 1, True)
        # Restore the vertical strand at the common corner of the other two.
        self.permute((0, 1, 2), (1,))
        for y in range(ny - 1):
            if y:
                self.line(nx - 1, y, 0, order)
            self.shift(nx - 1, y, False)
        self.permute((0, 1, 2), (0, 1))

    def step(self, dt, order=2, debug=False):
        if order not in (1, 2):
            raise ValueError("Trotter order must be 1 or 2")
        sched = (
            [(2, 1), (0, 1), (1, 1)]
            if order == 1
            else [(2, 0.5), (0, 0.5), (1, 1), (0, 0.5), (2, 0.5)]
        )
        for k, (z, f) in enumerate(sched):
            x = sched[(k + 1) % len(sched)][0]
            if x == z:
                x = (z + 1) % 3
            self.permute([self.axes.index(j) for j in (x, 3 - x - z, z)])
            self.direction(dt * f, order)
            if debug:
                err = self.canonical_error()
                if err > 1.0e-9:
                    raise AssertionError(err)

    def save(self, name, **extra):
        np.savez(
            name,
            params=[*self.shape, self.D, self.chi, self.h, self.alpha, self.cycles],
            axes=self.axes,
            **extra,
            **{"a%d_%d_%d" % s: t for s, t in self.sites.items()},
        )

    @classmethod
    def load(cls, name):
        with np.load(name, allow_pickle=False) as a:
            *dims, d, c, h, alpha, it = a["params"]
            net = cls(
                int(dims[0]) if len(dims) == 1 else tuple(map(int, dims)),
                int(d),
                int(c),
                h,
                alpha,
                int(it),
            )
            net.axes = tuple(a["axes"])
            net.sites = {s: a["a%d_%d_%d" % s] for s in net.sites}
            return net


class Readout(Cube):
    def apply(self, s, sign, dt):
        # The current two sites are canonical on their common bond. Insert no gate.
        assert sign == 1
        j = (*s[:2], s[2] + 1)
        a = self.sites[s]
        b = np.moveaxis(self.sites[j], 5, -1)

        def part(t, op):
            t = t.reshape(2, -1, t.shape[-1])
            return np.einsum("svi,st,tvj->ij", t, op, t)

        ia = part(a, I)
        norm = float(np.sum(ia * part(b, I)))
        if not abs(norm - 1) < 1e-9:
            raise ArithmeticError(("two-site norm", norm))
        self.zz += float(np.sum(part(a, Z) * part(b, Z)))
        self.x += float(np.trace(part(a, X)) / self.deg[s] + np.sum(ia * part(b, X)) / self.deg[j])
        self.count += 1
        return self.move(s, 2, 1)


def estimate_energy(n):
    """Estimate energy on three copies. The scan spread is not an error bound."""
    rows = []
    for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        v = Readout(n.shape, n.D, n.chi, n.h, n.alpha, n.cycles)
        v.sites = {k: t.copy() for k, t in n.sites.items()}
        v.permute(perm)
        v.axes = (0, 1, 2)
        v.zz = v.x = 0.0
        v.count = 0
        # Nonzero argument selects forward traversal. Readout.apply only evaluates and moves.
        v.step(1.0, order=1, debug=True)
        assert v.count == sum(n.deg.values()) // 2
        rows.append(
            dict(
                scan_axes=[int(n.axes[perm[j]]) for j in (2, 0, 1)],
                bonds=v.count,
                E_est=-v.zz - v.h * v.x,
                mx_est=v.x / prod(n.shape),
            )
        )
    e = [r["E_est"] for r in rows]
    return dict(
        scans=rows,
        E_est_median=float(np.median(e)),
        E_per_site_est=float(np.median(e)) / prod(n.shape),
        spread=max(e) - min(e),
        mx_est_median=float(np.median([r["mx_est"] for r in rows])),
        measurement="moving-center estimates on copies, subject to truncation, spread is not an error bound",
    )
