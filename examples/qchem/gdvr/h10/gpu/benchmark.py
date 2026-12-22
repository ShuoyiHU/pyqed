"""Use the pinned SU(2) solver for a matched H10 CPU or CUDA benchmark."""
import argparse
import json
import os
import pickle
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import pyqed
from h10_benchmark import expand_interactions, read_inputs, validate_solve
from pyqed.mps.nonabelian._su2_kernel import SU2MovingEnvironment
from pyqed.mps.nonabelian.hubbard import normalized_energy
from pyqed.mps.nonabelian.spin_sweep import run_cuda_spin_sweeps, run_spin_sweeps
from pyqed.mps.nonabelian.states import build_reduced_product_spatial_mps
from pyqed.mps.nonabelian.sweep_control import SweepControl
from pyqed.qchem.dmrg.backends.reduced import build_su2_normal_complementary_mpo


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def solve(owner, sites, info):
    passes = 20
    control = SweepControl(passes, max_bond_mode="states")
    options = dict(
        start_direction="lr", alternate=True, max_bond=40, cutoff=1e-12,
        retain_sector_topology=False, local_solver_schedule=None, measure=None,
        local_solver_kwargs=dict(tol_residual=1e-8, itermax=500, max_space=96),
        converge_on_full_sweeps=True, cbe_expansion=2, cbe_preselection=None, verbose=0,
    )
    info.update(options=options, half_sweeps=passes, bond_mode=control.max_bond_mode)
    t = clock()
    if info["device"] == "cuda":
        import cupy as cp
        from pyqed.tensor_execution import tensor_execution

        with tensor_execution("cuda") as ctx:
            gpu = cp.cuda.Device()
            info.update(gpu=str(cp.cuda.runtime.getDeviceProperties(gpu.id)["name"]),
                        cupy=cp.__version__)
            gpu.synchronize()
            info["cuda_setup_s"] = clock() - t
            t = clock()
            result = run_cuda_spin_sweeps(owner, sites, control, initial_root_sites=None,
                                          **options)
            gpu.synchronize()
            info.update(solve_s=clock()-t, cuda_pool_reserved=cp.get_default_memory_pool().total_bytes(),
                        resident_passes=int(ctx.operations["resident_su2_half_sweeps"]))
    else:
        result = run_spin_sweeps(owner, sites, control, np, **options)
        info["solve_s"] = clock() - t
    return result


def summarize(row, core):
    local = [u["local_objective"] for u in row["updates"]]
    return dict(
        total_energy=float(row["energy"] + core), direction=row["direction"],
        seconds=float(row["seconds"]), pairs=len(local),
        max_parameters=max(int(r["parameters"]) for r in local),
        matvecs=sum(int(r["matvec_calls"]) for r in local),
        iterations=sum(int(r["iterations"]) for r in local),
        max_residual=max(float(r["residual"]) for r in local),
        max_discarded=max(float(u["trunc_err"]) for u in row["updates"]),
    )


def benchmark(folder, device, small):
    start = clock()
    geom, h, v, core, occ = read_inputs(folder / "gdvr.npz", small)
    n = len(h)
    ne = len(occ) * 2
    sites = build_reduced_product_spatial_mps(["double" if i in occ else "empty" for i in range(n)])
    info = dict(
        geometry=geom, device=device, package=pyqed.__file__, host=platform.node(),
        sites=n, electrons=ne, occupied_sites=occ.tolist(), core=core,
        slurm=os.getenv("SLURM_JOB_ID"), compact_bytes=h.nbytes + v.nbytes,
        rss_initial=rss(), input_s=clock()-start,
    )
    t = clock()
    eri = expand_interactions(v)
    info.update(eri_bytes=eri.nbytes, eri_nonzero=int(np.count_nonzero(v)), expand_s=clock()-t)
    t = clock()
    owner = SU2MovingEnvironment(h, eri, ne, two_s=0, cutoff=1e-12, include_half=True)
    owner.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    info.update(owner_s=clock()-t, rss_owner=rss())
    if small:
        from pyscf.fci.direct_spin1 import kernel
        info["fci"] = float(kernel(h, eri, n, ne, tol=1e-13)[0])
    del eri

    t = clock()
    mpo = build_su2_normal_complementary_mpo(owner, fully_reduced=True,
                                             materialize_reduced_terms=False)
    for factor in mpo:
        object.__setattr__(factor, "normal_complementary_right_dual", True)
    info.update(mpo_s=clock()-t, rss_mpo=rss())
    t = clock()
    initial, norm = normalized_energy(sites, mpo, moving_environment=owner)
    analytic = 2*h[occ, occ].sum() + 2*v[np.ix_(occ, occ)].sum() - v[occ, occ].sum()
    info.update(initial=initial+core, initial_error=initial-analytic, norm=norm,
                check_s=clock()-t, rss_check=rss())
    np.testing.assert_allclose([initial, norm], [analytic, 1.], atol=1e-9, rtol=0, equal_nan=False)
    print(info, flush=True)

    prefix = ("small-" if small else "") + device
    if device != "check":
        result = solve(owner, sites, info)
        final = result["sites"]
        dims = [site.legs[2].dims for site in final[:-1]]
        t = clock()
        energy, norm = normalized_energy(final, mpo, moving_environment=owner)
        info.update(
            validate_s=clock()-t, energy=energy+core, best=float(result["best_energy"])+core,
            history=[summarize(row, core) for row in result["history"]],
            max_states=int(max(sum(q.irrep.dim*d for q, d in bond.items()) for bond in dims)),
            max_multiplets=int(max(sum(bond.values()) for bond in dims)), final_norm=norm,
            rss_peak=rss(), total_s=clock()-start,
        )
        validate_solve(info)
        if not small:
            reference = json.loads((folder / "export.json").read_text()).get("reference_energy")
            if reference is not None:
                info["delta_vs_reference_Eh"] = info["energy"] - reference
            with (folder / f"{prefix}-su2.pkl").open("wb") as out:
                pickle.dump(final, out, protocol=5)
    (folder / f"{prefix}.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in info.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("device", choices=["cpu", "cuda", "check"])
    parser.add_argument("--small", action="store_true", help="Four central slices with four electrons")
    args = parser.parse_args()
    benchmark(args.folder, args.device, args.small)
