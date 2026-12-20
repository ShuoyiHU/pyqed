"""Exact real double-layer contractions for fixed-center spin networks."""

import numpy as np
import torch as t
from torch.utils.checkpoint import checkpoint

I = np.eye(2)
S = np.array([[[0, 1], [1, 0]], [[0, -1], [1, 0]], [[1, 0], [0, -1]]]) * 0.5


def maps(net, g, axis=None, square=False):
    edges = []
    L = net.L
    for j, (y, x) in enumerate(net.coords):
        for i, (v, u) in enumerate(net.coords[:j]):
            dist = (v - y) ** 2 + (u - x) ** 2
            if axis is None:
                if dist in (1, 2):
                    edges.append((i, j, 1.0 if dist == 1 else g))
            elif dist == 1 and (int(y != v) == axis):
                k = min(v, y) if axis else min(u, x)
                edges.append((i, j, (-1.0) ** k / (L * (L - 1))))
    n = L * L
    assert len(edges) == (2 * L * (L - 1) + 2 * (L - 1) ** 2 if axis is None else L * (L - 1))

    def cut(k):
        active = sorted({i for i, j, _ in edges if i < k <= j})
        return (
            ["id", "done"] + [(z, a) for z in active for a in range(3)] if k < n else ["done", "id"]
        )

    src = ["id"]
    ops = []
    for k in range(n):
        dst = cut(k + 1)
        w = np.zeros((len(dst), len(src), 2, 2))
        for a in src:
            if a in dst:
                w[dst.index(a), src.index(a)] = I
        for a, s in enumerate(S):
            if (k, a) in dst:
                w[dst.index((k, a)), src.index("id")] = s
            for i, j, c in edges:
                if j == k:
                    w[dst.index("done"), src.index((i, a))] += c * (-1 if a == 1 else 1) * s
        if square:
            w = np.einsum("abst,cdtu->acbdsu", w, w, optimize=True).reshape(
                len(dst) ** 2, len(src) ** 2, 2, 2
            )
        # Very sparse identity propagation and the few open/closed spin paths.
        ops.append(t.from_numpy(w.reshape(len(w), -1)).to_sparse().coalesce())
        src = dst
    return ops


def _advance_tile(env, z, p, w):
    _, _, _, shape, perm, r, i, o = p
    l = len(shape)
    order = [0] + [1 + k for k in perm] + [1 + l + k for k in perm]
    x = env.reshape((len(env),) + shape + shape).permute(order).reshape(len(env), r, i, r, i)
    # Contract each layer separately. Leave both physical indices for the local MPO.
    ket = x.reshape(-1, i) @ z.permute(1, 0, 2).reshape(i, 2 * o)
    ket = ket.reshape(len(env), r, i, r, 2, o).permute(0, 1, 3, 4, 5, 2)
    pair = ket.reshape(-1, i) @ z.permute(1, 0, 2).reshape(i, 2 * o)
    pair = pair.reshape(len(env), r, r, 2, o, 2, o).permute(0, 5, 3, 1, 6, 2, 4)
    return t.sparse.mm(w, pair.reshape(len(env) * 4, -1)).reshape(w.shape[0], r * o, r * o)


def advance_tiled(env, z, p, w, block=16):
    # The transfer is linear in the input operator channels. Accumulate all
    # contributions to each output channel, without dropping any singular values.
    assert not t.is_grad_enabled()
    size = p[-1] * p[-3]
    out = env.new_zeros((w.shape[0], size, size))
    dst, src = w.indices()
    for lo in range(0, len(env), block):
        hi = min(lo + block, len(env))
        mask = (src >= lo * 4) & (src < hi * 4)
        if not mask.any():
            continue
        rows, indices = t.unique(dst[mask], sorted=True, return_inverse=True)
        tile = t.sparse_coo_tensor(
            t.stack((indices, src[mask] - 4 * lo)), w.values()[mask], (len(rows), 4 * (hi - lo))
        ).coalesce()
        part = _advance_tile(env[lo:hi], z, p, tile)
        out.index_add_(0, rows, part)
        del part
    return out


def normtree(net, ts):
    env = t.ones(1, 1, 1, dtype=t.float64)
    for p, z in zip(net.seq, net.local(ts)):
        _, _, _, shape, perm, r, i, o = p
        l = len(shape)
        x = env.reshape(shape + shape).permute(perm + [l + k for k in perm]).reshape(r, i, r, i)
        env = t.einsum("arbi,sio,srp->apbo", x, z, z)
    return None, env.reshape(())


class Mix(t.autograd.Function):
    # The fixed sparse map acts on (channel,spin) pairs, before closing
    # the second physical leg. Never save the large ket buffer for backward.
    @staticmethod
    def forward(ctx, x, items, nout):
        ctx.items = items
        ctx.nin = x.size(0)
        y = x.new_empty((nout, *x.shape[1:]))
        seen = set()
        for b, a, q, p, c in items:
            to = y[b, ..., q, :]
            src = x[a, ..., p, :]
            if (b, q) in seen:
                to.add_(src, alpha=c)
            else:
                if c == 1.0:
                    to.copy_(src)
                else:
                    t.mul(src, c, out=to)
                seen.add((b, q))
        for b in range(nout):
            for q in range(2):
                if (b, q) not in seen:
                    y[b, ..., q, :].zero_()
        return y

    @staticmethod
    def backward(ctx, dy):
        rev = [(a, b, p, q, c) for b, a, q, p, c in ctx.items]
        return Mix.apply(dy, rev, ctx.nin), None, None


def plan(w):
    if not hasattr(w, "edges"):
        w.edges = [
            (b, k // 4, (k // 2) % 2, k % 2, c)
            for (b, k), c in zip(w.indices().T.tolist(), w.values().tolist())
        ]
    return w.edges


def advance(env, z, p, w):
    _, _, _, shape, perm, s, i, o = p
    n = len(env)
    order = [0] + [1 + k for k in perm] + [1 + len(shape) + k for k in perm]
    x = env.reshape((n,) + shape + shape).permute(order).reshape(-1, i)
    ket = (x @ z.permute(1, 0, 2).reshape(i, 2 * o)).view(n, s, i, s, 2, o)
    del x
    d = w.shape[0]
    mixed = Mix.apply(ket, plan(w), d)
    del ket
    m = mixed.permute(0, 3, 5, 1, 4, 2).reshape(-1, 2 * i)
    del mixed
    out = m @ z.reshape(2 * i, o)
    return out.view(d, s * o, s * o).transpose(1, 2)


def contract(net, ts, ops):
    env = t.ones(1, 1, 1, dtype=t.float64)
    for p, z, w in zip(net.seq, net.local(ts), ops):
        if (
            t.is_grad_enabled()
            and z.requires_grad
            and max(env.numel(), w.shape[0] * (p[-3] * p[-1]) ** 2) > 2**20
        ):
            # Save just the exact incoming cut. Rebuild this site's two
            # layer products in backward, without making any rank cut.
            env = checkpoint(advance, env, z, p, w, use_reentrant=False, preserve_rng_state=False)
        elif not t.is_grad_enabled() and (len(env) > 32 or w.shape[0] > 32):
            # Limit the dense spin-pair tile, especially for B_mu squared.
            env = advance_tiled(env, z, p, w, block=4 if net.D >= 64 else 8)
        else:
            env = advance(env, z, p, w)
    return env[:, 0, 0]


def energy(net, x, ops):
    h, n = contract(net, net.tensors(x), ops)
    if abs(n.item() - 1) > 1.0e-8:
        raise ArithmeticError(("norm", n.item()))
    return h / n


def observe(net, x, g):
    with t.no_grad():
        ts = net.tensors(x)
        e, n = contract(net, ts, maps(net, g))
        res = dict(energy=(e / n).item(), norm=n.item(), dimer=0.0)
        for a, k in enumerate(["x", "y"]):
            mean, mn = contract(net, ts, maps(net, g, a))
            m2 = contract(net, ts, maps(net, g, a, True))
            assert (
                max(
                    abs((mn - n).item()),
                    abs((m2[-1] - n).item()),
                    abs((m2[1] - mean).item()),
                    abs((m2[2] - mean).item()),
                )
                < 1e-9
            )
            var = (m2[0] / n - (mean / n) ** 2).item()
            assert var >= -1e-10
            res["mean_" + k] = (mean / n).item()
            res["dimer_" + k] = var
            res["dimer"] += var
        return res
