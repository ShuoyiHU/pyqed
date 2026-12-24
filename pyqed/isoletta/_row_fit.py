"""Rank-capped TT sum and one-site variational sweeps in a real orthonormal basis.

A target is a list of MPSs. Never materialize the block-diagonal sum.
A small frontier may first be contracted exactly, with a hard volume limit.
"""

from math import prod
from time import perf_counter

import numpy as np

from ._linalg import thin_svd


def dense(cores):
    z = cores[0][0]
    for c in cores[1:]:
        z = np.tensordot(z, c, axes=1)
    return z[..., 0]


def right_split(matrix, cap, stats):
    m, n = matrix.shape
    stats["factor_calls"] += 1
    stats["peak_factor_elements"] = max(stats["peak_factor_elements"], m * n)
    stats["factor_work_scale"] += m * n * min(m, n)
    if min(m, n) <= cap:
        q, r = np.linalg.qr(matrix.T)
        return r.T, q.T, False
    u, s, v = thin_svd(matrix)
    return u[:, :cap] * s[:cap], v[:cap], bool(s[cap] > s[0] * 1e-14)


def project_left(env, a):
    # [target_left, fit_left] x target -> [fit_left, physical, target_right]
    return (env.T @ a.reshape(a.shape[0], -1)).reshape(env.shape[1], *a.shape[1:])


def project_right(a, env):
    return (a.reshape(-1, a.shape[-1]) @ env).reshape(*a.shape[:2], env.shape[1])


def norm2(a):
    return float(np.vdot(a, a).real)


def refine(terms, x, stats, tol=1e-8, max_sweeps=1000):
    """Mixed canonical ALS. The new QR center is the orthogonal projection
    of the full target. Squared residual = constant - captured norm squared.
    Only environments on the unchanged side of the current site are reused.
    """
    n = len(x)
    edge = [np.ones((1, 1)) for _ in terms]
    right = [None] * n + [edge]
    left = [edge] + [None] * n
    for j in range(n - 1, 0, -1):
        q = x[j].reshape(x[j].shape[0], -1)
        right[j] = [
            project_right(t[j], e).reshape(t[j].shape[0], -1) @ q.T
            for t, e in zip(terms, right[j + 1])
        ]
    old = norm2(x[0])
    for it in range(max_sweeps):
        for j in range(n - 1):
            b = [project_left(e, t[j]) for e, t in zip(left[j], terms)]
            z = sum(project_right(c, e) for c, e in zip(b, right[j + 1]))
            q = np.linalg.qr(z.reshape(-1, z.shape[2]))[0]
            x[j] = q.reshape(*z.shape[:2], -1)
            left[j + 1] = [c.reshape(q.shape[0], -1).T @ q for c in b]
        for j in range(n - 1, 0, -1):
            b = [project_right(t[j], e) for t, e in zip(terms, right[j + 1])]
            z = sum(project_left(e, c) for e, c in zip(left[j], b))
            q = np.linalg.qr(z.reshape(z.shape[0], -1).T)[0]
            x[j] = q.T.reshape(-1, *z.shape[1:])
            right[j] = [c.reshape(-1, q.shape[0]) @ q for c in b]
        x[0] = sum(project_right(t[0], e) for t, e in zip(terms, right[1]))
        new = norm2(x[0])
        stats["sweeps"] += 1
        stats["fit_qr"] += 2 * (n - 1)
        if not np.isfinite(new) or new < old - 1e-11 * max(1, old):
            raise ArithmeticError(("projection lost norm", old, new))
        if abs(new - old) <= tol * max(new, 1e-300):
            stats["max_sweeps"] = max(stats["max_sweeps"], it + 1)
            return
        old = new
    raise ArithmeticError("boundary fit did not converge")


def compress(terms, cap, fit, stats, limit=65536):
    if not terms:
        return None
    dims = [a.shape[1] for a in terms[0]]
    n = len(dims)
    stats["target_terms"] += len(terms)
    if len(terms) == 1 and all(c.shape[-1] <= cap for c in terms[0]):
        return tuple(terms[0])
    start = perf_counter()
    x = [None] * n
    cut = False
    if prod(dims) <= limit:
        stats["short"] += 1
        z = sum(dense(t) for t in terms)
        for j in range(n - 1, 0, -1):
            z, v, lost = right_split(z.reshape(prod(dims[:j]), -1), cap, stats)
            x[j] = v.reshape(len(v), dims[j], -1)
            cut |= lost
        x[0] = z.reshape(1, dims[0], -1)
    else:
        stats["stream"] += 1
        carry = [np.ones((1, 1)) for _ in terms]
        for j in range(n - 1, 0, -1):
            mats = [project_right(t[j], e).reshape(t[j].shape[0], -1) for t, e in zip(terms, carry)]
            u, v, lost = right_split(np.concatenate(mats), cap, stats)
            x[j] = v.reshape(len(v), dims[j], -1)
            carry = np.split(u, np.cumsum([len(m) for m in mats[:-1]], dtype=int))
            cut |= lost
        x[0] = sum(project_right(t[0], e) for t, e in zip(terms, carry))
    stats["seed_seconds"] += perf_counter() - start
    if cut:
        stats["cuts"] += 1
        if fit:
            start = perf_counter()
            refine(terms, x, stats)
            stats["fit_seconds"] += perf_counter() - start
    if any(not np.isfinite(a).all() for a in x):
        raise FloatingPointError("nonfinite row operator")
    return tuple(x)
