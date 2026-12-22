"""Export the H10 HF-TOO Hamiltonian from the GDVR checkout."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyqed
from h10_bg_tdvp_cap import GEOMETRIES, ORIGINAL_LZ, ORIGINAL_NZ
from pyqed.qchem.gdvr import AtomicChain


def export(geometry, folder, reference=None):
    atom_z = np.asarray(GEOMETRIES[geometry]["atom_z"])
    start = time.perf_counter()
    mol = AtomicChain(["H"] * 10, coords=[(0., 0., z) for z in atom_z])
    mol.build(Lz=ORIGINAL_LZ, Nz=ORIGINAL_NZ, M=1, verbose=False)
    built = time.perf_counter()
    mf = mol.RHF().run(conv=1e-8, verbose=False)
    rhf = time.perf_counter()
    initial = float(mf.e_tot)
    mf.newton(max_cycles=200, sweep_iterations=1, tol=1e-6, ridge=0.5,
              trust_step=0.5, trust_radius=1., verbose=False)
    final = float(mf.info["newton_energy_history"][-1])
    optimized = time.perf_counter()
    h = np.asarray(mol.hcore, dtype=float)
    v = np.asarray(mol.eri_j, dtype=float).reshape(ORIGINAL_NZ, ORIGINAL_NZ)
    core = float(mol.nuclear_repulsion_energy())
    for matrix in (h, v):
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-11, equal_nan=False)

    report = dict(geometry=geometry, package=pyqed.__file__, hf=initial, hf_too=final,
                  nuclear=core, bytes=h.nbytes + v.nbytes, shape=h.shape,
                  build_s=built-start, rhf_s=rhf-built, newton_s=optimized-rhf)
    if reference is not None:
        row = json.loads(reference.read_text())[geometry]
        np.testing.assert_allclose(atom_z, row["atom_z"], rtol=0, atol=1e-12)
        np.testing.assert_allclose([initial, final],
                                   [row["hf_initial_energy"], row["hf_too_final_energy"]],
                                   rtol=0, atol=1e-8, equal_nan=False)
        report["reference_energy"] = float(row["dmrg_energy"])
        report["hf_too_error"] = final - row["hf_too_final_energy"]
    folder.mkdir(exist_ok=True, parents=True)
    np.savez(folder / "gdvr.npz", h=h, v=v, core=core, geometry=geometry,
             z=mol.z, atom_z=atom_z)
    (folder / "export.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=tuple(GEOMETRIES))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional external reference JSON")
    args = parser.parse_args()
    export(args.geometry, args.folder, args.reference)
