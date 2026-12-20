"""Higher-rank extension of the original alternating polar/product split."""

from math import prod

import numpy as np
from scipy import linalg


def polar(matrix):
    left, _, right = linalg.svd(matrix, full_matrices=False, check_finite=False)
    return left @ right


def product_factors(remainder, new_shape, old_shape):
    a, b = new_shape
    c, d = old_shape
    rearranged = remainder.reshape(a, b, c, d).transpose(0, 2, 1, 3).reshape(a * c, b * d)
    left, singular, right = linalg.svd(rearranged, full_matrices=False, check_finite=False)
    weight = np.sqrt(singular[0])
    x = (weight * left[:, 0]).reshape(a, c)
    y = (weight * right[0]).reshape(b, d)
    return x, y, float(singular[0] ** 2)


def complete_isometry(matrix, old_shape, new_shape):
    new_count = prod(new_shape)
    positions = np.ravel_multi_index(np.indices(old_shape).reshape(len(old_shape), -1), new_shape)
    q = np.zeros((matrix.shape[0], new_count), dtype=matrix.dtype)
    q[:, positions] = matrix
    remaining = np.setdiff1d(np.arange(new_count), positions)
    if len(remaining):
        complement = linalg.null_space(matrix.conj().T)
        q[:, remaining] = complement[:, : len(remaining)]
    factors = []
    for old, new in zip(old_shape, new_shape):
        factor = np.zeros((new, old), dtype=matrix.dtype)
        factor[:old, :] = np.eye(old)
        factors.append(factor)
    return q, factors


def separate(matrix, old_shape, choices, *, max_iterations=512, tolerance=1e-12):
    rows = matrix.shape[0]
    weight = float(np.vdot(matrix, matrix).real)
    if weight <= 1e-28:
        raise FloatingPointError("A local tensor lost all weight")
    gram = matrix.conj().T @ matrix
    scalar = weight / matrix.shape[1]
    gram_error = np.linalg.norm(gram - scalar * np.eye(len(gram)))
    expandable = [
        shape for shape in choices if all(new >= old for new, old in zip(shape, old_shape))
    ]
    if gram_error <= 1e-11 * weight and expandable:
        shape = max(
            expandable, key=lambda s: (prod(s), -sum(abs(a - b) for a, b in zip(s, old_shape)))
        )
        q, factors = complete_isometry(matrix / np.sqrt(scalar), old_shape, shape)
        factors[0] *= np.sqrt(scalar)
        return (
            q,
            factors,
            dict(method="isometry_completion", shape=shape, relative_error=0.0, candidates=[]),
        )
    left, singular, right = linalg.svd(matrix, full_matrices=True, check_finite=False)
    if len(old_shape) == 1:
        keep = choices[0][0]
        q = left[:, :keep]
        factor = q.conj().T @ matrix
        error = float(np.linalg.norm(matrix - q @ factor) ** 2 / weight)
        return q, [factor], dict(method="svd", shape=(keep,), relative_error=error, candidates=[])
    candidates = []
    best = None
    for shape in choices:
        count = prod(shape)
        seeds = [("left_singular_vectors", left[:, :count])]
        if count == matrix.shape[1] and rows >= count:
            seeds.append(("polar", left[:, :count] @ right))
        if shape == old_shape and rows >= count:
            seeds.append(("qr", linalg.qr(matrix, mode="economic", check_finite=False)[0]))
        # A singleton outgoing factor admits a direct best rank-one split of
        # the original tensor before canonicalizing its remaining matrix.
        for side in range(2):
            if shape[side] != 1:
                continue
            tensor = matrix.reshape(rows, *old_shape)
            other = 1 - side
            unfolded = tensor.transpose(0, other + 1, side + 1).reshape(
                rows * old_shape[other], old_shape[side]
            )
            u, s, vh = linalg.svd(unfolded, full_matrices=False, check_finite=False)
            remaining = (u[:, 0] * s[0]).reshape(rows, old_shape[other])
            qseed = linalg.svd(remaining, full_matrices=True, check_finite=False)[0][:, :count]
            seeds.append(("singleton_direct", qseed))
        candidate_best = None
        for name, q in seeds:
            previous = None
            converged = False
            for iteration in range(max_iterations + 1):
                x, y, retained = product_factors(q.conj().T @ matrix, shape, old_shape)
                error = max(0.0, weight - retained)
                if previous is not None and abs(previous - error) <= tolerance * weight:
                    converged = True
                    break
                if iteration == max_iterations:
                    break
                previous = error
                q = polar(matrix @ np.kron(x, y).conj().T)
            # Calculate the residual directly to avoid cancellation near zero.
            error = float(np.linalg.norm(matrix - q @ np.kron(x, y)) ** 2 / weight)
            result = (
                error,
                q.copy(),
                [x, y],
                dict(seed=name, iterations=iteration, converged=converged),
            )
            if candidate_best is None or error < candidate_best[0]:
                candidate_best = result
        error, q, factors, details = candidate_best
        candidates.append(dict(shape=shape, relative_error=error, **details))
        # Numerical ties favor more retained columns, then the existing split.
        preferred = (prod(shape), -sum(abs(a - b) for a, b in zip(shape, old_shape)))
        if (
            best is None
            or error < best[0] - 1e-12
            or (abs(error - best[0]) <= 1e-12 and preferred > best[1])
        ):
            best = (error, preferred, q, factors, shape, details)
    error, _, q, factors, shape, details = best
    return (
        q,
        factors,
        dict(
            method="separate_product",
            shape=shape,
            relative_error=error,
            candidates=candidates,
            **details,
        ),
    )


MAX_ITERATIONS = 4096


def split(
    M,
    oldshape,
    carry_count,
    choices,
    chi,
    refine,
    prefer_backbone=False,
    max_iterations=None,
    *,
    require_convergence=False,
):
    """Fit the unchanged product split; optionally reject an iteration-cap exit.

    The default retains the existing capped algorithm and reports convergence.
    Callers requiring a certified tolerance can request an explicit failure;
    increasing the cap must be an intentional caller choice.
    """
    if max_iterations is None:
        max_iterations = MAX_ITERATIONS
    weight = float(np.vdot(M, M).real)
    results = []
    # All dimension candidates share this matrix and its leading bases.
    # Preserve the original decomposition, seeds and tie-breaking order.
    initial_u, _, initial_vh = linalg.svd(M, full_matrices=False, check_finite=False)
    completed_u = None
    for nb, secondary in choices:
        count = nb * secondary
        if count > initial_u.shape[1]:
            if completed_u is None:
                completed_u = linalg.qr(
                    np.concatenate([initial_u, np.eye(M.shape[0], dtype=M.dtype)], axis=1),
                    mode="economic",
                )[0]
            q0 = completed_u[:, :count]
        else:
            q0 = initial_u[:, :count]
        dims = [nb, secondary] + oldshape
        nx = 1 + carry_count
        xx = [0] + list(range(2, 2 + nx))
        yy = [1] + list(range(2 + nx, len(dims)))
        xd = [dims[i] for i in xx]
        yd = [dims[i] for i in yy]
        inverse_order = np.argsort(xx + yy)
        fitted_seeds = []
        fit_records = []

        def residual(q, rank):
            R = (q.conj().T @ M).reshape(dims)
            F = R.transpose(xx + yy).reshape(prod(xd), prod(yd))
            u, s, vh = linalg.svd(F, full_matrices=False, check_finite=False)
            keep = min(rank, len(s))
            X = (u[:, :keep] * s[:keep]).reshape(*xd, keep)
            Y = vh[:keep].T.reshape(*yd, keep)
            Rcut = (
                ((u[:, :keep] * s[:keep]) @ vh[:keep])
                .reshape(*xd, *yd)
                .transpose(inverse_order)
                .reshape(count, -1)
            )
            return Rcut, X, Y, s, F.shape

        def improve(q, rank):
            # Repeated seeds occasionally are exactly identical (not merely close).
            # Reuse only that identical problem, keeping the original seed ordering.
            for cached_rank, cached_seed, cached_result in fitted_seeds:
                if rank == cached_rank and np.array_equal(q, cached_seed):
                    fit_records.append(
                        dict(
                            rank=rank,
                            iterations=cached_result[7],
                            converged=cached_result[8],
                            reused=True,
                        )
                    )
                    return cached_result
            seed = q.copy()
            previous = None
            converged = not refine
            for iteration in range(max_iterations + 1 if refine else 1):
                R, X, Y, s, shape = residual(q, rank)
                err = float(np.linalg.norm(M - q @ R) ** 2)
                if previous is not None:
                    assert err <= previous + 1e-10 * weight
                    if abs(previous - err) <= 1e-12 * weight:
                        converged = True
                        break
                if not refine or iteration == max_iterations:
                    break
                previous = err
                u, _, vh = linalg.svd(M @ R.conj().T, full_matrices=False, check_finite=False)
                q = u @ vh
            result = q, R, X, Y, s, shape, err, iteration, converged
            fitted_seeds.append((rank, seed, result))
            fit_records.append(
                dict(rank=rank, iterations=iteration, converged=converged, reused=False)
            )
            return result

        seeds = [q0]
        if refine and count == M.shape[1] and M.shape[0] >= count:
            seeds.extend([initial_u @ initial_vh, linalg.qr(M, mode="economic")[0]])
        warm = []
        if refine:
            warm = [improve(q.copy(), 1) for q in seeds]
            if len(oldshape) == 2:
                legacy_q, _, _ = separate(M, tuple(oldshape), [(nb, secondary)])
                warm.append(improve(legacy_q.copy(), 1))
            seeds.extend(r[0].copy() for r in warm)
        best = min((improve(q.copy(), chi) for q in seeds), key=lambda r: r[6])
        if warm:
            assert best[6] <= min(w[6] for w in warm) + 1e-10 * weight
        q, R, X, Y, s, shape, error, iterations, converged = best
        projection = float(np.linalg.norm(M - q @ (q.conj().T @ M)) ** 2)
        info = dict(
            residual_shape=list(shape),
            projection_error=projection,
            separation_error=float(sum(s[Y.shape[-1] :] ** 2)),
            iterations=iterations,
            max_iterations=max_iterations,
            converged=converged,
            relative_error=error / weight,
            seed_fits=fit_records,
            warm_rank1_error=min((w[6] for w in warm), default=None),
            retained_singular_values=s[: Y.shape[-1]].tolist(),
            discarded_singular_values=s[Y.shape[-1] :].tolist(),
        )
        results.append((error, q, X, Y, nb, secondary, info))
    best = min(r[0] for r in results)
    near = [r for r in results if r[0] <= best + 1e-12 * weight]
    oldb = oldshape[0]
    oldv = oldshape[1 + carry_count]
    chosen = max(
        near,
        key=lambda r: (
            (r[4], -r[5])
            if prefer_backbone
            else (r[4] * r[5], -abs(r[4] - oldb) - abs(r[5] - oldv))
        ),
    )
    _, q, X, Y, nb, secondary, info = chosen
    if require_convergence and not info["converged"]:
        raise ArithmeticError(
            "Center split reached its iteration cap without the unchanged 1e-12 convergence tolerance; increase max_iterations explicitly"
        )
    info["candidates"] = [
        dict(
            backbone=r[4],
            secondary=r[5],
            relative_error=r[6]["relative_error"],
            converged=r[6]["converged"],
        )
        for r in results
    ]
    return q, X, Y, nb, secondary, info
