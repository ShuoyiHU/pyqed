"""Small dense factorizations shared by linked-W and Moses moves."""

import warnings
from functools import lru_cache

import numpy as np
from scipy import linalg
from scipy.linalg.lapack import dgesdd, dgesdd_lwork


@lru_cache(maxsize=128)
def _thin_workspace(rows, cols):
    # Only the optimal workspace length depends on shape. Never reuse tensor data.
    size, info = dgesdd_lwork(rows, cols, compute_uv=1, full_matrices=0)
    if info:
        raise ValueError(f"DGESDD workspace query failed with info={info}")
    return int(size)


def _gesdd(a):
    """Thin SVD for repeated real splits, retaining all singular directions."""
    # Use the same LAPACK driver as scipy.linalg.svd. For large matrices
    # the wrapper cost is negligible and SciPy also checks for index overflow.
    if a.dtype != np.float64 or not a.size or max(a.shape) > 256:
        return linalg.svd(a, full_matrices=False, check_finite=False)
    u, s, vh, info = dgesdd(a, compute_uv=1, full_matrices=0, lwork=_thin_workspace(*a.shape))
    if info > 0:
        raise linalg.LinAlgError("SVD did not converge")
    if info < 0:
        raise ValueError(f"DGESDD failed at argument {-info}")
    return u, s, vh


def thin_svd(a):
    """Retry a failed finite split with the QR driver, preserving all directions."""
    if not np.isfinite(a).all():
        raise FloatingPointError("Nonfinite SVD input")
    try:
        return _gesdd(a)
    except linalg.LinAlgError:
        warnings.warn(f"gesdd failed at {a.shape}, retrying gesvd", RuntimeWarning, stacklevel=2)
        u, s, vh = linalg.svd(a, full_matrices=False, lapack_driver="gesvd")
        error = linalg.norm((u * s) @ vh - a)
        if not np.isfinite(error) or error > 1e-11 * max(linalg.norm(a), 1e-300):
            raise ArithmeticError("Invalid SVD reconstruction on retry")
        return u, s, vh
