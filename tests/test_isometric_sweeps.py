"""Check full center trajectories independently in the spin basis."""

from itertools import combinations

import numpy as np
import pytest

from pyqed.isoletta import ChainState, IsoLETTA
from pyqed.isopeps import Cube, IsoPEPS, IsoTNS, estimate_energy


def spin_action(v, shape, j2=0.0, field=None):
    sites = list(np.ndindex(shape))
    states = np.arange(len(v))
    masks = [1 << (len(sites) - 1 - i) for i in range(len(sites))]
    out = np.zeros_like(v)
    for i, j in combinations(range(len(sites)), 2):
        distance = sum((a - b) ** 2 for a, b in zip(sites[i], sites[j]))
        different = ((states & masks[i]) != 0) != ((states & masks[j]) != 0)
        zz = 1 - 2 * different
        if field is not None:
            if distance == 1:
                out -= zz * v
        elif distance in (1, 2):
            coupling = 1.0 if distance == 1 else j2
            out += coupling * 0.25 * zz * v
            out[different] += coupling * 0.5 * v[states[different] ^ masks[i] ^ masks[j]]
    if field is not None:
        for m in masks:
            out -= field * v[states ^ m]
    return out


@pytest.mark.parametrize(
    "cls,shape,D,kwargs,steps",
    [
        (IsoLETTA, (3, 3), 4, dict(j2=0.7), 17),
        (IsoPEPS, (3, 3), 4, dict(j2=0.7), 18),
        (IsoLETTA, (2, 2, 2), 2, dict(field=3.5), 15),
        (IsoLETTA, (3, 4), 6, dict(j2=0.5), 23),
    ],
)
def test_sweep(cls, shape, D, kwargs, steps):
    solver = cls(shape, D, **kwargs)
    for i in range(steps):
        row = solver.step()
        state = solver.state
        v = state.dense()
        np.testing.assert_allclose(v @ v, 1, rtol=0, atol=1e-10)
        energy = v @ spin_action(v, shape, **kwargs)
        np.testing.assert_allclose(energy, row["energy"], rtol=0, atol=1e-9)
        assert row["energy"] <= row["energy_before_solve"] + 1e-10
        assert row["max_isometry_error"] < 1e-9
        if i in (0, steps // 2, steps - 2):
            op, a = solver._operator()
            trial = np.random.default_rng(i).normal(size=a.shape)
            trial /= np.linalg.norm(trial)
            saved = a.copy()
            a[:] = trial
            psi = state.dense()
            a[:] = saved
            hv = spin_action(psi, shape, **kwargs)
            action = op.action(op.flat(trial))
            np.testing.assert_allclose(
                [op.flat(a) @ action, op.flat(trial) @ action],
                [v @ hv, psi @ hv],
                rtol=0,
                atol=1e-9,
            )
    assert abs(solver.measure(reverse=True) - energy) < 1e-9
    best = solver.best_state.dense()
    assert abs(best @ spin_action(best, shape, **kwargs) - solver.best_energy) < 1e-9


@pytest.mark.parametrize("cls,network", [(IsoLETTA, ChainState), (IsoPEPS, IsoTNS)])
def test_continuation(tmp_path, cls, network):
    run = cls((3, 3), 4, j2=0.75)
    for _ in range(6):
        run.step()
    path = tmp_path / "state.npz"
    run.state.save(path)
    state = network.load(path)
    psi = state.dense()
    new = cls((3, 3), 4, j2=0.725, state=state, cache_bytes=0)
    expected = psi @ spin_action(psi, (3, 3), j2=0.725)
    assert abs(new.measure() - expected) < 1e-10
    new.run()
    np.testing.assert_array_equal(state.dense(), psi)
    assert len(new.history) == (17 if cls == IsoLETTA else 18)
    with pytest.raises(MemoryError):
        cls((3, 3), 4, max_cut_bytes=1).measure()


def test_cube(tmp_path):
    state = Cube(2, 2, 4, h=3.5)
    assert estimate_energy(state)["E_est_median"] == pytest.approx(-12)
    state.step(0.1, debug=True)
    state.save(tmp_path / "cube.npz")
    loaded = Cube.load(tmp_path / "cube.npz")
    estimate = estimate_energy(loaded)
    assert estimate["E_est_median"] < -12
    assert all(r["bonds"] == 12 for r in estimate["scans"])
    for k, a in state.sites.items():
        np.testing.assert_array_equal(a, loaded.sites[k])


def test_production_layout():
    run = IsoLETTA((6, 6), 8, j2=0.7)
    assert len(run.state.ties) == 23
    assert run.trip_length == 70
    assert (run.stored, run.free) == (11156, 8028)
    assert run.state.caps == dict(backbone=8, tie=4, internal=4, aux=4)
    peps = IsoPEPS((6, 6), 8, j2=0.7)
    assert peps.trip_length == 72
    assert (peps.stored, peps.free) == (51240, 36267)


def test_saved_direction(tmp_path):
    run = IsoLETTA((3, 3), 4, j2=0.7)
    for _ in range(12):
        run.step()
    path = tmp_path / "forward.npz"
    run.state.save(path)
    state = ChainState.load(path)
    assert state.direction == 1
    assert state.energy == run.energy
    continued = IsoLETTA((3, 3), 4, j2=0.725, state=state)
    continued.step()
    assert continued.step()["coordinate"] == run.step()["coordinate"]


@pytest.mark.parametrize("shape", [(16, 8), (8, 32), (16, 16), (257, 4)])
def test_thin_svd(shape):
    from scipy import linalg

    from pyqed.isoletta._linalg import thin_svd

    rng = np.random.default_rng(23)
    for _ in range(2):
        a = rng.normal(size=shape[::-1]).T
        u, s, vh = thin_svd(a)
        np.testing.assert_allclose((u * s) @ vh, a, atol=1e-12)
        np.testing.assert_allclose(s, linalg.svdvals(a), rtol=1e-12)


@pytest.mark.parametrize("cls", [IsoLETTA, IsoPEPS])
def test_small_solve_uses_spin_blocks(cls):
    run = cls((3, 3), D=4, j2=0.7)
    op, a = run._operator()
    assert op.n <= 64
    _, row = op.solve(a, 7)
    # Starting energy, two symmetry probes, and the final residual.
    assert row["matvecs"] == 4
    dense = np.column_stack([op.action(q) for q in np.eye(op.n)])
    assert row["energy"] == pytest.approx(np.linalg.eigvalsh(dense)[0], abs=1e-11, rel=0)
