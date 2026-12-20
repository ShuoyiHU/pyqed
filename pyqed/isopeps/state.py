"""Independent column-DMRG / sequential-Moses reference implementation.

Site axes: (physical, left, right, up, down). Outside the center column,
horizontal arrows point toward the column and vertical arrows point up.
The center column is an ordinary canonical MPS with grouped physical legs.
No dense physical wavefunction is used by optimization or transport.
"""

import json
import warnings
from dataclasses import dataclass
from math import prod
from time import perf_counter

import numpy as np
from scipy import linalg

from pyqed.isoletta._linalg import thin_svd as _thin_svd
from pyqed.isoletta.state import Contractions


def norm(a):
    return float(linalg.norm(np.asarray(a).ravel()))


def thin_svd(matrix, *, context="svd"):
    """Same thin SVD; retry finite matrices with scaled QR-driver LAPACK.

    No rank cut, perturbation, or tolerance change happens here. Callers retain
    their existing truncation rules. The usual gesdd path is unchanged.
    """
    a = np.asarray(matrix)
    if a.ndim != 2:
        raise ValueError(f"{context}: SVD requires a matrix, got {a.shape}")
    if not np.isfinite(a).all():
        raise FloatingPointError(
            f"{context}: nonfinite SVD input, shape={a.shape}, dtype={a.dtype}"
        )
    try:
        return _thin_svd(a)
    except linalg.LinAlgError as first:
        scale = float(np.max(np.abs(a))) if a.size else 0.0
        warnings.warn(
            json.dumps(
                dict(
                    stage="svd_driver_fallback",
                    context=context,
                    shape=list(a.shape),
                    dtype=str(a.dtype),
                    max_abs=scale,
                    driver="gesvd",
                    original_error=str(first),
                )
            ),
            RuntimeWarning,
        )
        scaled = a / scale if scale else a
        try:
            u, s, v = linalg.svd(
                scaled, full_matrices=False, check_finite=False, lapack_driver="gesvd"
            )
        except linalg.LinAlgError as second:
            raise linalg.LinAlgError(
                f"{context}: gesdd and scaled gesvd failed; shape={a.shape}, "
                f"dtype={a.dtype}, max_abs={scale}: {second}"
            ) from first
        if scale:
            s = s * scale
        if not all(np.isfinite(x).all() for x in (u, s, v)):
            raise FloatingPointError(f"{context}: nonfinite gesvd output, shape={a.shape}")
        return u, s, v


def product_isometry(rows, cols, first_row, rng):
    if cols > rows:
        raise ValueError("isometry dimensions do not fit")
    q = np.zeros((rows, cols))
    q[first_row, 0] = 1.0
    if cols > 1:
        inds = np.delete(np.arange(rows), first_row)
        q[inds, 1:] = linalg.qr(rng.normal(size=(rows - 1, cols - 1)), mode="economic")[0]
    return q


def split_dimensions(rows, vertical_cap, horizontal_cap):
    # Keep the largest isometric product. Among ties choose the pair
    # closest to equal dimensions, then horizontal for a mirrored tie.
    choices = [
        (v * h, min(v, h), h, v)
        for h in range(1, min(horizontal_cap, rows) + 1)
        for v in [min(vertical_cap, rows // h)]
    ]
    _, _, h, v = max(choices)
    return v, h


def column_compress(column, cap):
    """Right-canonical input -> SVD truncations downward -> exact QR upward."""
    arrays = [a.copy() for a in column]
    errors = []
    for y in range(len(arrays) - 1):
        a = arrays[y]
        m = a.reshape(-1, a.shape[-1])
        u, s, v = thin_svd(m, context=f"column_compress row={y}")
        edge_cap = cap if cap is None or np.isscalar(cap) else cap[y]
        k = len(s) if edge_cap is None else min(edge_cap, len(s))
        errors.append(float(np.dot(s[k:], s[k:])))
        arrays[y] = u[:, :k].reshape(a.shape[:-1] + (k,))
        arrays[y + 1] = np.einsum(
            "ka,slrad->slrkd", s[:k, None] * v[:k], arrays[y + 1], optimize=True
        )
    for y in range(len(arrays) - 1, 0, -1):
        a = arrays[y]
        p = a.transpose(0, 1, 2, 4, 3)
        q, r = linalg.qr(p.reshape(-1, a.shape[3]), mode="economic", check_finite=False)
        arrays[y] = q.reshape(p.shape[:-1] + (q.shape[1],)).transpose(0, 1, 2, 4, 3)
        arrays[y - 1] = np.einsum("slrua,ka->slruk", arrays[y - 1], r, optimize=True)
    return arrays, errors


def entropy_objective(rotation, theta, v, h):
    """Nuclear norm, equivalent to Renyi-half entropy for fixed norm.

    theta axes (joint v*h, old_up, old_right, auxiliary_down).
    Return the real Euclidean gradient, for real or complex tensors.
    """
    z = (rotation @ theta.reshape(v * h, -1)).reshape((v, h) + theta.shape[1:])
    m = z.transpose(0, 2, 1, 3, 4).reshape(v * theta.shape[1], -1)
    a, s, b = thin_svd(m, context="Renyi_half_objective")
    gm = (a @ b).reshape(v, theta.shape[1], h, theta.shape[2], theta.shape[3])
    gz = gm.transpose(0, 2, 1, 3, 4).reshape(v * h, -1)
    g = gz @ theta.reshape(v * h, -1).conj().T
    return float(s.sum()), g


def disentangle(theta, v, h, maxiter=100, tol=1e-8):
    """Riemannian nonlinear CG with polar retraction and Armijo line search."""
    k = v * h
    rot = np.eye(k, dtype=theta.dtype)
    if v == 1 or h == 1:
        return rot, dict(iterations=0, evaluations=0, status="no_partition_gauge")
    f, g = entropy_objective(rot, theta, v, h)
    evaluations = 1
    initial = f

    def tangent(q, g):
        z = q.conj().T @ g
        return g - q @ ((z + z.conj().T) / 2)

    grad = tangent(rot, g)
    direction = -grad
    status = "iteration_limit"
    n = 0
    for n in range(maxiter):
        gnorm = norm(grad)
        if gnorm < tol:
            status = "gradient_converged"
            break
        slope = float(np.vdot(grad, direction).real)
        if slope >= 0:
            direction = -grad
            slope = -(gnorm**2)
        step = min(1.0, 1 / max(norm(direction), 1e-30))
        accepted = False
        for _ in range(30):
            trial_matrix = rot + step * direction
            a, _, b = thin_svd(trial_matrix, context="disentangler_polar_retraction")
            trial = a @ b
            ft, gt = entropy_objective(trial, theta, v, h)
            evaluations += 1
            if ft <= f + 1e-4 * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            status = "line_search_stalled"
            break
        oldgrad = tangent(trial, grad)
        newgrad = tangent(trial, gt)
        beta = max(0.0, float(np.vdot(newgrad, newgrad - oldgrad).real) / max(gnorm**2, 1e-30))
        direction = -newgrad + beta * tangent(trial, direction)
        rot, f, grad = trial, ft, newgrad
    return rot, dict(
        iterations=n,
        evaluations=evaluations,
        status=status,
        initial_objective=initial,
        final_objective=f,
        gradient_norm=norm(grad),
        unitary_error=norm(rot.conj().T @ rot - np.eye(k)),
    )


def moses_column(column, horizontal_caps, vertical_caps, eta, *, gauge_maxiter=100, gauge_tol=1e-8):
    """Bottom-center column -> up/right isometric column and top-center auxiliary MPS.

    Auxiliary axes: (up, new_horizontal, old_horizontal, down).
    F is propagated upward; it is never expanded over the whole column.
    """
    height = len(column)
    iso = [None] * height
    aux = [None] * height
    carry = np.ones((1, 1, 1), dtype=column[-1].dtype)
    records = []
    gauge_seconds = 0.0
    for y in range(height - 1, -1, -1):
        c = column[y]
        # physical,left,new_A_down,old_up,old_right,aux_down
        z = np.einsum("slrud,dab->slabru", c, carry, optimize=True)
        # Correct explicit order: s,l,a,u,r,b.
        z = z.transpose(0, 1, 2, 5, 4, 3)
        sdim, ldim, adown, old_up, old_right, tdown = z.shape
        m = z.reshape(sdim * ldim * adown, -1)
        v, h = split_dimensions(
            m.shape[0], 1 if y == 0 else vertical_caps[y - 1], horizontal_caps[y]
        )
        k = v * h
        uu, ss, vv = thin_svd(m, context=f"moses_projection row={y}")
        if k <= len(ss):
            q = uu[:, :k]
        else:
            null = linalg.null_space(uu.conj().T)
            q = np.concatenate([uu, null[:, : k - len(ss)]], axis=1)
        rem = (q.conj().T @ m).reshape(k, old_up, old_right, tdown)
        first_discard = norm(m - q @ rem.reshape(k, -1)) ** 2
        begin = perf_counter()
        if y and gauge_maxiter:
            rot, gauge = disentangle(rem, v, h, maxiter=gauge_maxiter, tol=gauge_tol)
            q = q @ rot.conj().T
            rem = (rot @ rem.reshape(k, -1)).reshape(rem.shape)
        else:
            gauge = dict(iterations=0, evaluations=0, status="disabled_or_boundary")
        elapsed = perf_counter() - begin
        gauge_seconds += elapsed
        iso[y] = q.reshape(sdim, ldim, adown, v, h).transpose(0, 1, 4, 3, 2)
        theta = rem.reshape(v, h, old_up, old_right, tdown)
        if y == 0:
            if v != 1 or old_up != 1:
                raise ValueError("top boundary dimensions")
            aux[y] = theta[0, :, 0, :, :][None]
            second_discard = 0.0
            shape = [1, prod(aux[y].shape)]
        else:
            mat = theta.transpose(0, 2, 1, 3, 4).reshape(v * old_up, h * old_right * tdown)
            a, b, c = thin_svd(mat, context=f"moses_auxiliary_split row={y}")
            chi = len(b) if eta is None else min(eta, len(b))
            carry = (a[:, :chi] * b[:chi]).reshape(v, old_up, chi).transpose(1, 0, 2)
            aux[y] = c[:chi].reshape(chi, h, old_right, tdown)
            second_discard = float(np.dot(b[chi:], b[chi:]))
            shape = list(mat.shape)
        records.append(
            dict(
                row=y,
                first_shape=list(m.shape),
                second_shape=shape,
                outgoing_vertical=v,
                outgoing_horizontal=h,
                first_discarded_weight=first_discard,
                second_discarded_weight=second_discard,
                gauge=gauge,
                gauge_seconds=elapsed,
            )
        )
    return iso, aux, dict(rows=records, gauge_seconds=gauge_seconds)


@dataclass
class IsoTNS:
    arrays: list
    hcaps: np.ndarray
    vcaps: np.ndarray
    eta: int
    center_column: int = 0
    center_row: int = 0
    reflected: bool = False

    @property
    def height(self):
        return len(self.arrays)

    @property
    def width(self):
        return len(self.arrays[0])

    @classmethod
    def product(
        cls, height, width, D, eta=None, d=2, seed=0, hcaps=None, vcaps=None, cap_center_edges=False
    ):
        eta = D if eta is None else eta
        hc = (
            np.full((height, width - 1), D, dtype=int)
            if hcaps is None
            else np.asarray(hcaps).copy()
        )
        vc = (
            np.full((height - 1, width), D, dtype=int)
            if vcaps is None
            else np.asarray(vcaps).copy()
        )
        a = [[None] * width for _ in range(height)]
        rng = np.random.default_rng(seed)
        for x in range(width - 1, 0, -1):
            for y in range(height - 1, -1, -1):
                r = 1 if x == width - 1 else a[y][x + 1].shape[1]
                b = 1 if y == height - 1 else a[y + 1][x].shape[3]
                u, l = split_dimensions(d * r * b, 1 if y == 0 else vc[y - 1, x], hc[y, x - 1])
                q = product_isometry(d * r * b, u * l, ((x + y) % d) * r * b, rng)
                # incoming s,r,down; outgoing up,left
                a[y][x] = q.reshape(d, r, b, u, l).transpose(0, 4, 1, 3, 2)
        for y in range(height - 1, 0, -1):
            r = 1 if width == 1 else a[y][1].shape[1]
            b = 1 if y == height - 1 else a[y + 1][0].shape[3]
            u = min(eta, d * r * b, vc[y - 1, 0]) if cap_center_edges else min(eta, d * r * b)
            q = product_isometry(d * r * b, u, (y % d) * r * b, rng)
            a[y][0] = q.reshape(d, 1, r, b, u).transpose(0, 1, 2, 4, 3)
        r = 1 if width == 1 else a[0][1].shape[1]
        b = 1 if height == 1 else a[1][0].shape[3]
        a[0][0] = np.zeros((d, 1, r, 1, b))
        a[0][0][0, 0, 0, 0, 0] = 1.0
        result = cls(a, hc, vc, eta)
        result.check()
        return result

    def copy(self):
        return IsoTNS(
            [[a.copy() for a in row] for row in self.arrays],
            self.hcaps.copy(),
            self.vcaps.copy(),
            self.eta,
            self.center_column,
            self.center_row,
            self.reflected,
        )

    def column(self, x):
        return [self.arrays[y][x] for y in range(self.height)]

    def check(self):
        errors = []
        for y, row in enumerate(self.arrays):
            for x, a in enumerate(row):
                if x < self.width - 1:
                    assert a.shape[2] == self.arrays[y][x + 1].shape[1]
                if y < self.height - 1:
                    assert a.shape[4] == self.arrays[y + 1][x].shape[3]
                if x == self.center_column and y == self.center_row:
                    errors.append(abs(norm(a) - 1))
                    continue
                if x < self.center_column:
                    incoming = [0, 1, 4]
                    outgoing = [3, 2]
                elif x > self.center_column:
                    incoming = [0, 2, 4]
                    outgoing = [3, 1]
                elif y < self.center_row:
                    incoming = [0, 1, 2, 3]
                    outgoing = [4]
                else:
                    incoming = [0, 1, 2, 4]
                    outgoing = [3]
                m = a.transpose(incoming + outgoing).reshape(prod(a.shape[j] for j in incoming), -1)
                errors.append(norm(m.conj().T @ m - np.eye(m.shape[1])))
        error = max(errors, default=0.0)
        if not np.isfinite(errors).all() or error > 1e-9:
            raise ArithmeticError("isometry error " + str(error))
        return error

    def dense(self, work=None):
        if self.height * self.width > 16:
            raise ValueError("dense only for small validation")
        if work is None:
            work = Contractions()
        arrays = []
        labels = []
        for y, row in enumerate(self.arrays):
            for x, a in enumerate(row):
                p = "p%d_%d" % (y, self.width - 1 - x if self.reflected else x)
                labs = [
                    p,
                    "h%d_%d" % (y, x - 1),
                    "h%d_%d" % (y, x),
                    "v%d_%d" % (y - 1, x),
                    "v%d_%d" % (y, x),
                ]
                arr = a
                keep = []
                axes = []
                for j, e in enumerate(labs):
                    boundary = (
                        (j == 1 and x == 0)
                        or (j == 2 and x == self.width - 1)
                        or (j == 3 and y == 0)
                        or (j == 4 and y == self.height - 1)
                    )
                    axes.append(0 if boundary else slice(None))
                    if not boundary:
                        keep.append(e)
                arrays.append(arr[tuple(axes)])
                labels.append(keep)
        out = ["p%d_%d" % (y, x) for y in range(self.height) for x in range(self.width)]
        return work.contract(arrays, labels, out, stage="independent_dense").reshape(-1)

    def move_down(self):
        x, y = self.center_column, self.center_row
        a = self.arrays[y][x]
        q, r = linalg.qr(a.reshape(-1, a.shape[4]), mode="economic", check_finite=False)
        self.arrays[y][x] = q.reshape(a.shape[:-1] + (q.shape[1],))
        self.arrays[y + 1][x] = np.einsum(
            "ka,slrad->slrkd", r, self.arrays[y + 1][x], optimize=True
        )
        self.center_row += 1

    def center_to_top(self):
        x = self.center_column
        for y in range(self.center_row, 0, -1):
            a = self.arrays[y][x]
            p = a.transpose(0, 1, 2, 4, 3)
            q, r = linalg.qr(p.reshape(-1, a.shape[3]), mode="economic", check_finite=False)
            self.arrays[y][x] = q.reshape(p.shape[:-1] + (q.shape[1],)).transpose(0, 1, 2, 4, 3)
            self.arrays[y - 1][x] = np.einsum(
                "slrua,ka->slruk", self.arrays[y - 1][x], r, optimize=True
            )
        self.center_row = 0

    def move_right(
        self, *, gauge_maxiter=100, gauge_tol=1e-8, auxiliary_cap="eta", column_cap="eta"
    ):
        x = self.center_column
        if self.center_row != self.height - 1 or x >= self.width - 1:
            raise ValueError("Moses starts at column bottom")
        auxcap = self.eta if auxiliary_cap == "eta" else auxiliary_cap
        colcap = self.eta if isinstance(column_cap, str) and column_cap == "eta" else column_cap
        start = perf_counter()
        iso, aux, report = moses_column(
            self.column(x),
            self.hcaps[:, x],
            self.vcaps[:, x],
            auxcap,
            gauge_maxiter=gauge_maxiter,
            gauge_tol=gauge_tol,
        )
        report["split_seconds"] = perf_counter() - start
        start = perf_counter()
        merged = []
        for y in range(self.height):
            a = self.arrays[y][x + 1]
            v = aux[y]
            t = np.einsum("thrb,srqud->shqtubd", v, a, optimize=True)
            merged.append(
                t.reshape(
                    a.shape[0],
                    v.shape[1],
                    a.shape[2],
                    v.shape[0] * a.shape[3],
                    v.shape[3] * a.shape[4],
                )
            )
            self.arrays[y][x] = iso[y]
        report["merge_seconds"] = perf_counter() - start
        report["merged_shapes"] = [list(a.shape) for a in merged]
        start = perf_counter()
        compressed, discard = column_compress(merged, colcap)
        report["compression_seconds"] = perf_counter() - start
        report["compression_discarded_weights"] = discard
        n = norm(compressed[0])
        compressed[0] /= n
        report["retained_norm"] = n
        for y in range(self.height):
            self.arrays[y][x + 1] = compressed[y]
        self.center_column += 1
        self.center_row = 0
        self.check()
        return report

    def reflect(self):
        self.arrays = [
            [a.transpose(0, 2, 1, 3, 4).copy() for a in row[::-1]] for row in self.arrays
        ]
        self.hcaps = self.hcaps[:, ::-1].copy()
        self.vcaps = self.vcaps[:, ::-1].copy()
        self.center_column = self.width - 1 - self.center_column
        self.reflected = not self.reflected

    def statistics(self):
        return dict(
            stored_entries=sum(a.size for row in self.arrays for a in row),
            largest_site_entries=max(a.size for row in self.arrays for a in row),
            site_shapes=[[list(a.shape) for a in row] for row in self.arrays],
            isometry_error=self.check(),
            center=[self.center_column, self.center_row],
        )

    def save(self, path, *, checkpoint_record=None):
        metadata = dict(
            height=self.height,
            width=self.width,
            hcaps=self.hcaps.tolist(),
            vcaps=self.vcaps.tolist(),
            eta=self.eta,
            center_column=self.center_column,
            center_row=self.center_row,
            reflected=self.reflected,
        )
        if checkpoint_record is not None:
            metadata["checkpoint_record"] = checkpoint_record
        np.savez_compressed(
            path,
            metadata=np.array(json.dumps(metadata)),
            **{
                "site_%d_%d" % (y, x): a
                for y, row in enumerate(self.arrays)
                for x, a in enumerate(row)
            },
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            m = json.loads(str(data["metadata"]))
            result = cls(
                [
                    [data["site_%d_%d" % (y, x)].copy() for x in range(m["width"])]
                    for y in range(m["height"])
                ],
                np.array(m["hcaps"]),
                np.array(m["vcaps"]),
                m["eta"],
                m["center_column"],
                m["center_row"],
                m["reflected"],
            )
        result.check()
        return result
