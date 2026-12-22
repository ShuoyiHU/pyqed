"""Fast checks for the H10 adapter and Slurm launcher, without CUDA or Slurm."""
import importlib.util
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "examples/qchem/gdvr/h10/gpu"
spec = importlib.util.spec_from_file_location("h10_benchmark", SCRIPTS / "h10_benchmark.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_intersite_terms_survive_expansion():
    v = np.array([[1., .25], [.25, 2.]])
    eri = adapter.expand_interactions(v)
    assert eri.shape == (2,) * 4
    assert np.count_nonzero(eri) == 4
    for i, j in np.ndindex(v.shape):
        assert eri[i, i, j, j] == v[i, j]
    assert eri[0, 1, 0, 1] == 0.


def test_same_initial_state_and_small_slice(tmp_path):
    path = tmp_path / "input.npz"
    h = np.diag(np.arange(64))
    np.savez(path, geometry="example", z=np.arange(64), atom_z=np.arange(10)*2,
             h=h, v=np.eye(64), core=1.)
    np.testing.assert_array_equal(adapter.read_inputs(path)[-1], [1, 5, 9, 13, 17])
    _, small, _, core, occ = adapter.read_inputs(path, small=True)
    np.testing.assert_array_equal(small, h[30:34, 30:34])
    np.testing.assert_array_equal(occ, [1, 2])
    assert core == 0.


def test_reject_partial_gpu_run():
    row = dict(device="cuda", sites=64, resident_passes=19, half_sweeps=20,
               max_states=40, bond_mode="states", energy=0., best=0., final_norm=1.,
               history=[dict(direction=d, max_residual=0., pairs=63)
                        for d in ("lr", "rl") * 10])
    with pytest.raises(ValueError, match="CUDA"):
        adapter.validate_solve(row)
    row["resident_passes"] = 20
    adapter.validate_solve(row)
    row["history"][1]["pairs"] -= 1
    with pytest.raises(ValueError, match="half sweep"):
        adapter.validate_solve(row)


@pytest.mark.parametrize("mode", ["check", "cpu", "original", "cuda"])
def test_submit_uses_checkout_and_passes_options(tmp_path, mode):
    stub = tmp_path / "sbatch"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
               GDVR_HOME=str(tmp_path / "software"), GDVR_RESULTS=str(tmp_path / "run data"),
               GDVR_GRES="gpu:1", GDVR_THREADS="2")
    result = subprocess.run(
        ["bash", str(SCRIPTS / "submit.sh"), "afm", mode, "--partition=test"],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=True,
    )
    args = result.stdout.splitlines()
    assert args[-5:-1] == [str(SCRIPTS / "job.sh"), "afm", mode, str(SCRIPTS)]
    assert "--partition=test" in args
    assert ("--gres=gpu:1" in args) == (mode == "cuda")
    assert f"--output={tmp_path}/run data/logs/%j.out" in args


def test_results_must_stay_outside_checkout():
    env = dict(os.environ, GDVR_RESULTS=str(SCRIPTS / ".." / "unwanted-results"))
    result = subprocess.run(["bash", "-c", 'source "$1"', "bash", str(SCRIPTS / "env.sh")],
                            env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "outside the PyQED checkout" in result.stderr


def test_compare_rejects_different_hamiltonians(tmp_path):
    import json
    import sys

    paths = [tmp_path / name for name in ("cpu", "cuda")]
    for path in paths:
        path.mkdir()
        record = dict(device=path.name, host="test", geometry="example", occupied_sites=[1],
                      options={}, sites=64, electrons=10, resident_passes=20, half_sweeps=20,
                      max_states=40, bond_mode="states", energy=0., best=0., final_norm=1.,
                      solve_s=1., history=[dict(direction=d, max_residual=0., pairs=63,
                                                total_energy=0., matvecs=1)
                                           for d in ("lr", "rl") * 10])
        (path / f"{path.name}.json").write_text(json.dumps(record))
        for name in ("sources.txt", "packages.txt"):
            (path / name).write_text("test")
        np.savez(path / "gdvr.npz", h=np.eye(64), v=np.eye(64), core=0.,
                 atom_z=np.arange(10), z=np.arange(64))
    command = [sys.executable, str(SCRIPTS / "compare.py"), *map(str, paths)]
    good = subprocess.run(command, text=True, capture_output=True, check=True)
    assert "CPU / CUDA" in good.stdout
    np.savez(paths[1] / "gdvr.npz", h=np.eye(64), v=np.ones((64, 64)), core=0.,
             atom_z=np.arange(10), z=np.arange(64))
    bad = subprocess.run(command, text=True, capture_output=True)
    assert bad.returncode != 0
    assert "CPU / CUDA" not in bad.stdout
