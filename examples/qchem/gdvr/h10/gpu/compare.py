"""Compare the same SU(2) solver and Hamiltonian on CPU and CUDA."""
import argparse
import json
from pathlib import Path

import numpy as np

from h10_benchmark import validate_solve


def compare(cpu_folder, cuda_folder):
    cpu = json.loads((cpu_folder / "cpu.json").read_text())
    gpu = json.loads((cuda_folder / "cuda.json").read_text())
    for name in ("sources.txt", "packages.txt"):
        if (cpu_folder / name).read_bytes() != (cuda_folder / name).read_bytes():
            raise ValueError(f"Different {name}")
    for key in ("geometry", "occupied_sites", "options", "bond_mode", "half_sweeps",
                "sites", "electrons"):
        if cpu[key] != gpu[key]:
            raise ValueError(f"Different {key}")
    with np.load(cpu_folder / "gdvr.npz") as x, np.load(cuda_folder / "gdvr.npz") as y:
        for key in ("h", "v", "core", "z", "atom_z"):
            np.testing.assert_allclose(x[key], y[key], atol=1e-11, rtol=0, equal_nan=False)
    for row, device in ((cpu, "cpu"), (gpu, "cuda")):
        if row["device"] != device or row["sites"] != 64 or row["electrons"] != 10:
            raise ValueError(f"Expected a full H10 {device} run")
        validate_solve(row)
        print(device, row["host"], "energy Eh", row["energy"], "solve s", row["solve_s"],
              "matvecs", sum(s["matvecs"] for s in row["history"]))
    largest = max(abs(c["total_energy"] - g["total_energy"])
                  for c, g in zip(cpu["history"], gpu["history"]))
    print("Max absolute half-sweep energy difference Eh", largest)
    np.testing.assert_allclose(cpu["energy"], gpu["energy"], atol=1e-8, rtol=0, equal_nan=False)
    print("CPU / CUDA solve wall time", cpu["solve_s"] / gpu["solve_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path)
    args = parser.parse_args()
    compare(args.cpu, args.cuda)
