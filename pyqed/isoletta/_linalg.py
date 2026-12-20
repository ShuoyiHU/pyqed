"""Small dense factorizations shared by linked-W and Moses moves."""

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


def thin_svd(a):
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
