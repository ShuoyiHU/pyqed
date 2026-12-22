"""Device-independent input and validation for the matched SU(2) solves."""
import numpy as np


def expand_interactions(v):
    """Chemists' integrals (ii|jj), including every intersite Coulomb pair."""
    n = len(v)
    eri = np.zeros((n,) * 4, dtype=float)
    p, q = np.indices((n, n))
    eri[p, p, q, q] = v
    return eri


def read_inputs(path, small=False):
    with np.load(path) as f:
        h, v, core = f["h"], f["v"], float(f["core"])
        z, atom_z, geometry = f["z"].ravel(), f["atom_z"], str(f["geometry"])
    if h.shape != (64, 64) or v.shape != h.shape or z.size != 64 or atom_z.size != 10:
        raise ValueError("Expected H10 with 64 longitudinal sites")
    if small:
        # A separate four-slice, four-electron test for comparison with FCI.
        return geometry, h[30:34, 30:34].copy(), v[30:34, 30:34].copy(), 0., np.array([1, 2])
    centers = atom_z.reshape(5, 2).mean(axis=1)
    occ = np.argmin(abs(z[:, None] - centers), axis=0)
    if len(set(occ)) != 5:
        raise ValueError("The five H-pair centers must occupy distinct sites")
    return geometry, h, v, core, occ


def validate_solve(row):
    history = row["history"]
    if len(history) != 20 or row["half_sweeps"] != 20:
        raise ValueError("Incomplete sweep history")
    if row["device"] == "cuda" and row["resident_passes"] != 20:
        raise ValueError("Expected all twenty half sweeps to execute on CUDA")
    if row["bond_mode"] != "states" or row["max_states"] > 40:
        raise ValueError("Incorrect full-state bond budget")
    for i, step in enumerate(history):
        if (step["pairs"] != row["sites"] - 1 or step["direction"] != ("lr", "rl")[i % 2]
                or not 0 <= step["max_residual"] <= 1e-8):
            raise ValueError(f"Invalid half sweep {i + 1}")
    np.testing.assert_allclose([row["energy"], row["final_norm"]], [row["best"], 1.],
                               atol=1e-8, rtol=0, equal_nan=False)
    if "fci" in row:
        np.testing.assert_allclose(row["energy"], row["fci"], atol=1e-8, rtol=0, equal_nan=False)
