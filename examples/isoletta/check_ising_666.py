"""Compare archived and PyQED trajectories and measure small states independently."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def physical(path):
    from pyqed.isoletta import ChainState

    state = ChainState.load(path)
    spin = state.dense()
    np.testing.assert_allclose(np.vdot(spin, spin), 1., atol=1e-10, rtol=0)
    # Dense amplitudes are in C coordinate order. Apply Z pairs and X flips directly.
    grid = np.arange(state.nsites).reshape(state.shape)
    bits = np.arange(spin.size)
    masks = 1 << np.arange(state.nsites - 1, -1, -1)
    z = 1 - 2 * ((bits & masks[:, None]) != 0).astype(int)
    hpsi = -3.5 * sum(spin[bits ^ m] for m in masks)
    for axis in range(grid.ndim):
        a = np.moveaxis(grid, axis, 0)
        for i, j in zip(a[:-1].flat, a[1:].flat):
            hpsi -= z[i] * z[j] * spin
    return spin, float(np.vdot(spin, hpsi).real)


def check(engine, output):
    script = Path(__file__).with_name("ising_666.py").resolve()
    sys.path.insert(0, str(engine / "source/vendor"))
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    rows = []
    for shape, sites in [("222", 8), ("223", 12)]:
        for rank in (32, 64, 128):
            case = output / f"{shape}_r{rank}"
            case.mkdir(parents=True, exist_ok=False)
            series = []
            for name in ("reference", "pyqed"):
                folder = case / name
                cmd = [sys.executable, str(script), "--engine", str(engine),
                       "--shape", shape, "--rank", str(rank), "--trips", "3",
                       "--output", str(folder)]
                if name == "reference":
                    cmd.append("--reference")
                with (case / f"{name}.log").open("w") as log:
                    subprocess.run(cmd, check=True, stdout=log, env=env)
                steps = [json.loads(s) for s in (folder / "steps.jsonl").read_text().splitlines()]
                if len(steps) != 1 + 6 * (sites - 1):
                    raise AssertionError("Incomplete run")
                series.append(steps)
            a, b = series
            for x, y in zip(a, b):
                for k in ("step", "center", "dimensions"):
                    if x[k] != y[k]:
                        raise AssertionError(f"{k} differs at {x['step']}")
            error = max(abs(x["energy"] - y["energy"]) for x, y in zip(a, b))
            if not error < 1e-9:
                raise AssertionError(f"Energy difference {error}")
            row = dict(shape=shape, rank=rank, updates=len(a), max_step_difference=error,
                       old_final=a[-1]["energy"], new_final=b[-1]["energy"])
            for key in ("initial", "best", "current"):
                u, e1 = physical(case / "reference" / f"{key}.npz")
                v, e2 = physical(case / "pyqed" / f"{key}.npz")
                fidelity = float(abs(np.vdot(u, v)) ** 2)
                np.testing.assert_allclose([e1, fidelity], [e2, 1.], rtol=0, atol=1e-9)
                row[key + "_exact"] = e2
                row[key + "_fidelity"] = fidelity
            print(row, flush=True)
            rows.append(row)
    with (output / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.engine.resolve(), args.output.resolve())
