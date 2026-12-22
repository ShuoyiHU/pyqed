#!/usr/bin/env python3
"""Prepare one shared H10 GDVR-DMRG ground state per geometry."""

from __future__ import annotations

import argparse
import datetime as _datetime
import os
import platform
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from h10_bg_tdvp_cap import (
    CAP_ORDER,
    CAP_STRENGTH,
    CAP_WIDTH,
    GEOMETRIES,
    AtomicChain,
    expanded_grid,
    load_dmrg_cache,
    make_dmrg_cache_metadata,
    remove_stale_lock_if_needed,
    safe_float,
    save_dmrg_cache,
    write_json,
    write_lock_heartbeat,
)

SCRIPT_PATH = Path(__file__).resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=sorted(GEOMETRIES), required=True)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_PATH.with_name("benchmark_results"))
    parser.add_argument("--nz", type=int, default=64)
    parser.add_argument("--bond-dim", type=int, default=40)
    parser.add_argument("--newton-cycles", type=int, default=200)
    parser.add_argument("--newton-tol", type=float, default=1.0e-6)
    parser.add_argument("--dmrg-sweeps", type=int, default=20)
    parser.add_argument("--cap-width", type=float, default=CAP_WIDTH)
    parser.add_argument("--cap-strength", type=float, default=CAP_STRENGTH)
    parser.add_argument("--cap-order", type=int, default=CAP_ORDER)
    parser.add_argument("--dmrg-lock-stale-minutes", type=float, default=180.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    geometry = GEOMETRIES[args.geometry]
    grid = expanded_grid(original_nz=args.nz, cap_width=args.cap_width)
    atom_z = np.asarray(geometry["atom_z"], dtype=float)
    coords = [(0.0, 0.0, float(z)) for z in atom_z]

    build_params = {"Lz": grid["lz"], "Nz": grid["nz"], "M": 1, "verbose": False}
    rhf_params = {"conv": 1.0e-8, "verbose": False}
    newton_params = {
        "max_cycles": int(args.newton_cycles),
        "sweep_iterations": 1,
        "tol": float(args.newton_tol),
        "ridge": 0.5,
        "trust_step": 0.5,
        "trust_radius": 1.0,
        "verbose": True,
    }
    dmrg_params = {
        "D": int(args.bond_dim),
        "nsweeps": int(args.dmrg_sweeps),
        "symmetry_list": ["charge", "sz"],
        "not_conv_err": False,
    }

    metadata_args = SimpleNamespace(geometry=args.geometry)
    expected_metadata = make_dmrg_cache_metadata(
        metadata_args, geometry, atom_z, grid, build_params, newton_params, dmrg_params
    )

    output_root = Path(args.output_root).resolve()
    cache_root = output_root / "dmrg_ground_states"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_state = cache_root / f"{expected_metadata['cache_key']}.pkl"
    cache_json = cache_root / f"{expected_metadata['cache_key']}.json"
    cache_lock = cache_root / f"{expected_metadata['cache_key']}.lock"
    summary_path = cache_root / f"{expected_metadata['cache_key']}_prep_summary.json"
    lock_stale_seconds = float(args.dmrg_lock_stale_minutes) * 60.0

    cached = load_dmrg_cache(cache_state, cache_json, expected_metadata)
    if cached is not None:
        summary = {
            "status": "cache_exists",
            "geometry": args.geometry,
            "cache_state": str(cache_state),
            "cache_metadata": str(cache_json),
            "dmrg_energy": safe_float(cached.get("dmrg_energy")),
            "checked_at": _datetime.datetime.now().isoformat(timespec="seconds"),
        }
        write_json(summary_path, summary)
        print("[H10 BG DMRG PREP] cache already exists", flush=True)
        print(summary, flush=True)
        return 0

    while True:
        remove_stale_lock_if_needed(cache_lock, lock_stale_seconds)
        try:
            cache_lock.mkdir()
            break
        except FileExistsError:
            print(f"[H10 BG DMRG PREP] waiting for existing cache lock: {cache_lock}", flush=True)
            while cache_lock.exists():
                cached = load_dmrg_cache(cache_state, cache_json, expected_metadata)
                if cached is not None:
                    print(f"[H10 BG DMRG PREP] cache appeared while waiting: {cache_state}", flush=True)
                    return 0
                time.sleep(60.0)
                if remove_stale_lock_if_needed(cache_lock, lock_stale_seconds):
                    break
            cached = load_dmrg_cache(cache_state, cache_json, expected_metadata)
            if cached is not None:
                print(f"[H10 BG DMRG PREP] cache appeared after lock release: {cache_state}", flush=True)
                return 0

    lock_payload = {
        "host": platform.node(),
        "pid": os.getpid(),
        "geometry": args.geometry,
        "cache_state": str(cache_state),
        "cache_key": expected_metadata["cache_key"],
        "created_at": _datetime.datetime.now().isoformat(timespec="seconds"),
    }
    write_lock_heartbeat(cache_lock, lock_payload)

    started = time.time()
    done = threading.Event()

    def heartbeat():
        while not done.wait(60.0):
            write_lock_heartbeat(cache_lock, lock_payload)
            print(
                f"[H10 BG DMRG PREP] still running geometry={args.geometry} "
                f"elapsed={time.time() - started:.2f}s",
                flush=True,
            )

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()

    try:
        print("=" * 72, flush=True)
        print("[H10 BG DMRG PREP] setup", flush=True)
        print(f"geometry        : {args.geometry}", flush=True)
        print(f"simulation grid : Lz={grid['lz']:.8f}, Nz={grid['nz']}, CAP |z|>={grid['cap_start_abs_z']:.8f}", flush=True)
        print(f"D/nsweeps       : {dmrg_params['D']}/{dmrg_params['nsweeps']}", flush=True)
        print(f"cache state     : {cache_state}", flush=True)
        print("=" * 72, flush=True)

        mol = AtomicChain(["H"] * len(atom_z), coords=coords)
        mol.build(**build_params)

        print("[H10 BG DMRG PREP] running RHF...", flush=True)
        mf = mol.RHF().run(**rhf_params)
        hf_initial = safe_float(mf.e_tot)
        print(f"[H10 BG DMRG PREP] RHF energy = {hf_initial:.12f} Ha", flush=True)

        print("[H10 BG DMRG PREP] running HF Newton orbital optimization...", flush=True)
        mf.newton(**newton_params)
        hf_history = [safe_float(x) for x in mf.info.get("newton_energy_history", [])]
        hf_final = hf_history[-1] if hf_history else None
        print(f"[H10 BG DMRG PREP] HF-TOO final = {hf_final:.12f} Ha", flush=True)

        td = mf.TDDMRG().build()
        td.verbose = max(int(getattr(td, "verbose", 0) or 0), 1)
        print(
            f"[H10 BG DMRG PREP] running static DMRG: D={dmrg_params['D']}, "
            f"nsweeps={dmrg_params['nsweeps']}...",
            flush=True,
        )
        td.optimize_ground_state(
            D=dmrg_params["D"],
            nsweeps=dmrg_params["nsweeps"],
            symmetry_list=dmrg_params["symmetry_list"],
            initial_guess=td.init_guess,
            not_conv_err=dmrg_params["not_conv_err"],
        )

        dmrg_energy = safe_float(getattr(td, "e_tot", None))
        psi = td.dmrg.ground_state.copy()
        save_dmrg_cache(cache_state, cache_json, expected_metadata, psi, dmrg_energy)
        summary = {
            "status": "created",
            "geometry": args.geometry,
            "elapsed_seconds": time.time() - started,
            "hf_initial_energy": hf_initial,
            "hf_too_final_energy": hf_final,
            "hf_too_energy_history": hf_history,
            "dmrg_energy": dmrg_energy,
            "cache_state": str(cache_state),
            "cache_metadata": str(cache_json),
            "setup": expected_metadata,
            "completed_at": _datetime.datetime.now().isoformat(timespec="seconds"),
        }
        write_json(summary_path, summary)
        print("[H10 BG DMRG PREP] saved shared DMRG ground-state cache", flush=True)
        print(summary, flush=True)
        return 0
    finally:
        done.set()
        heartbeat_thread.join(timeout=1.0)
        try:
            shutil.rmtree(cache_lock)
        except OSError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
