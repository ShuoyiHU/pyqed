"""Metric-preconditioned Riemannian L-BFGS with polar retraction."""

from time import perf_counter

import numpy as np
import torch as t

from ._transfer import energy, normtree


def dot(a, b):
    return t.vdot(a, b).real.item()


def update(chart, x, tree, eps=1e-4):
    a = x.detach().requires_grad_(True)
    _, norm = tree(chart.tensors(a))
    (g,) = t.autograd.grad(norm, a)
    bases = []
    for q, dq in zip(chart.matrices(x), chart.matrices(g)):
        m = q.mH @ dq * 0.5
        assert (q @ m - dq * 0.5).norm() < 1.0e-9 and (m - m.mH).norm() < 1.0e-9
        e, v = t.linalg.eigh((m + m.mH) * 0.5)
        assert e.min() > -1.0e-10 and abs(e.sum().item() - 1) < 1.0e-9
        e = e.clamp_min(0) + eps
        bases.append((v, e, 2 / (e[None, :] + e[:, None])))
    return bases


def apply(chart, x, g, bases):
    out = []
    for q, dq, (v, e, r) in zip(chart.matrices(x), chart.matrices(g), bases):
        # In the eigenbasis of the reduced density, invert normal and skew blocks.
        Q = q @ v
        D = dq @ v
        a = Q.mH @ D
        z = (D - Q @ a) / e + Q @ ((a - a.mH) * (0.5 * r))
        out.append((z @ v.mH).flatten())
    return t.cat(out)


def polar_step(chart, x, dx):
    # For tangent steps (x+dx)^T(x+dx)=I+dx^T dx. Use the identical
    # polar map via symmetric diagonalization to avoid gesdd failures.
    result = []
    for y in chart.matrices(x + dx):
        b = y.T @ y
        if b.shape[0] == 1:
            q = y / y.norm()
        else:
            w, u = t.linalg.eigh(b)
            assert w[0] > 0.99
            q = y @ ((u * w.rsqrt()) @ u.T)
            q = q @ (1.5 * t.eye(b.shape[0], dtype=y.dtype) - 0.5 * (q.T @ q))
        result.append(q.flatten())
    return t.cat(result)


def minimize(net, x, ops, limit):
    start = perf_counter()
    calls = 0
    timing = dict(forward_s=0.0, backward_s=0.0, metric_s=0.0)

    def tree(ts):
        return normtree(net, ts)

    def evalgrad(z):
        nonlocal calls
        v = z.detach().requires_grad_(True)
        tick = perf_counter()
        E = energy(net, v, ops)
        mid = perf_counter()
        E.backward()
        timing["forward_s"] += mid - tick
        timing["backward_s"] += perf_counter() - mid
        calls += 1
        return E.item(), net.project(z, v.grad)

    e, grad = evalgrad(x)

    hist = []
    reason = "limit"
    it = 0

    def record():
        defect = net.defect(x)
        if defect > 1e-9 or not np.isfinite(e + defect):
            raise ArithmeticError("Invalid fixed-center state")
        net.history.append(
            dict(
                energy=e,
                iteration=it,
                grad_norm=grad.norm().item(),
                defect=defect,
                elapsed=perf_counter() - start,
                evaluations=calls,
                **timing,
            )
        )

    record()
    while it < limit:
        if grad.norm().item() < 1e-7:
            reason = "gradient"
            break
        if it % 10 == 0:
            tick = perf_counter()
            bases = update(net, x, tree, eps=(1e-4 if it < 500 else 2e-5 if it < 1000 else 2e-6))
            timing["metric_s"] += perf_counter() - tick
        tmp = grad.clone()
        coefs = []
        for s, y, rho in reversed(hist):
            c = rho * dot(s, tmp)
            tmp -= c * y
            coefs.append(c)
        gamma = 0.03
        if hist:
            y = hist[-1][1]
            gamma = (1 / hist[-1][2]) / max(1e-30, dot(y, apply(net, x, y, bases)))
        tmp = apply(net, x, tmp, bases) * gamma
        for (s, y, rho), c in zip(hist, reversed(coefs)):
            tmp += s * (c - rho * dot(y, tmp))
        p = -net.project(x, tmp)
        slope = dot(grad, p)
        assert slope < 0
        for trial in range(32):
            alpha = 2.0**-trial
            xn = polar_step(net, x, alpha * p)
            en, gn = evalgrad(xn)
            if en < e and en - e <= 1e-4 * alpha * slope:
                break
        else:
            reason = "line search"
            break
        s = net.project(xn, xn - x)
        y = gn - net.project(xn, grad)
        delta = dot(s, y)
        if delta > 1e-10 * s.norm() * y.norm():
            hist.append((s, y, 1 / delta))
            hist = hist[-24:]
        x, e, grad = xn, en, gn
        it += 1

        record()
    return x, reason
