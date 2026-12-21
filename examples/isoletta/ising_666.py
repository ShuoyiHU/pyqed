"""Reproduce the open 6³ Pauli Ising sweep with PyQED and a saved row engine.

The Ising666 handoff supplies the December 13 finite-r contraction code. This
example uses PyQED for the tensor graph, seeded state and linked-W moves. It
uses the original job's Hamiltonian preparation, eigensolver, update schedule
and checkpoint writer. Energies in steps.jsonl are finite-r estimates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

MANIFEST = "f84e712196546f925591ce93b34d0963e984afd58f464e129c9dd48b1bec8208"


def load_engine(path):
    """Load the historical CPU modules in this standalone process only."""
    path = path.resolve()
    manifest = (path / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Expected the December 13 tiled engine from Ising666/engine")
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ")
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Row engine file changed: {name}")
    os.environ.update(
        TFI_SOURCE=str(path / "source"), ISOLETTA_SOURCE=str(path / "source"),
        LETTA_DEVICE="cpu", LETTA_REUSE="reuse", LETTA_SHARED_MODE="shared",
        LETTA_STACK="1", LETTA_PROFILE="0", LETTA_EXACT_REUSE="1",
        LETTA_SPLIT_MEMO="0", LETTA_VERIFY_NULL="0", LETTA_CANCEL_IDENTITY="0",
        LETTA_ACTION_POLICY="auto", LETTA_PACK_BYTES=str(128 << 20),
        LETTA_MATRIX_BYTES=str(512 << 20), LETTA_CONSTANT_BYTES=str(1 << 30),
        LETTA_ROTATE="1", LETTA_TILE_UPGRADE="1", LETTA_CACHE_UPGRADE="1",
    )
    sys.path.insert(0, str(path))
    import trial

    return trial


def run(trial, shape, rank, trips, output, *, reference=False):
    from pyqed.isoletta import IsoLETTA

    row = trial.b
    solver = IsoLETTA(shape, D=4, field=3.5, chi=2, reverse_cap=4, seed=7)
    state = solver.state
    key = f"isoletta_666_r{rank}"
    spec = dict(trial.JOBS[key], shape=list(shape), ties=len(state.ties), sweeps=trips,
                bonds=sum(state.nsites // n * (n - 1) for n in shape))
    case = trial.case(key, spec)
    if reference:
        if state.nsites > 12:
            raise ValueError("Reference comparison is only for small tests")
        return trial.run(key, spec, output)

    if state.nsites > 12 and int(os.getenv("SLURM_MEM_PER_NODE", "0")) < spec["memory_gib"] * 1024:
        raise RuntimeError("Use submit_ising_666.sh for the full cube")
    if state.ties != list(map(tuple, case["ties"])) or case["chi"] != 2:
        raise ValueError("Historical and PyQED layouts differ")
    case["id"] += "_pyqed"
    output.mkdir(parents=True, exist_ok=True)
    config = output / "case.json"
    settings = json.dumps(case, indent=2) + "\n"
    if config.exists() and config.read_text() != settings:
        raise ValueError("Use a new output directory for changed settings")
    config.write_text(settings)

    def initialize(_):
        # Retain the original model metadata and NPZ format for the exact audit.
        net = row.TFIState(shape, ties=state.ties, J=1., h=3.5)
        if net.labels != state.labels or net.coordinates != state.coordinates:
            raise ValueError("Incompatible physical index order")
        net.arrays, net.order = state.arrays, state.order
        net.dimensions, net.caps, net.work = state.dimensions, state.caps, state.work
        return net

    def move(net, target, index):
        net.environment_move_direction = 1 if target > net.site_of[net.center] else -1
        return solver.mover(net, target, index)

    def setup(net, handle, folder):
        if (net.J, net.h, net.caps["backbone"], net.caps["tie"]) != (1., 3.5, 4, 4):
            raise ValueError("Wrong model or bond dimensions")
        return row.install(net, handle, rank, max_bytes=spec["local_gib"] << 30)

    def audit(net, handle, previous):
        setup(net, handle, None)
        op = row.operator(net, handle)
        x = net.arrays[net.center]
        energy = float(np.vdot(x, op.action(x)).real)
        if not np.isfinite(energy):
            raise ArithmeticError("Nonfinite boundary estimate")
        return energy, dict(rebuilt_energy=energy, difference_from_local_energy=energy-previous,
                            interpretation="same-rank rebuild, approximate contraction")

    metadata = dict(case_sha256=hashlib.sha256(settings.encode()).hexdigest(),
                    mode="cubic_row_boundary", model="Pauli_TFIM", J=1., h=3.5, chi=2,
                    boundary_rank=rank, solver_tolerance=1e-12, seed=7, tie_cap=4,
                    engine_sha256=MANIFEST, energy_status="finite-r estimate")
    print(case["id"], "ties", len(state.ties), "updates", case["total_updates"], flush=True)
    os.environ["LETTA_GRAPH_RETRY_BYTES"] = str(spec["local_gib"] << 30)
    row.original_driver.separation.MAX_ITERATIONS = 4096
    row.worker.TiedState = row.TFIState
    with trial.threadpool_limits(1), trial.enabled(rank):
        row.worker.run(case, 1, output, initializer=initialize, mover=move,
                       control_metadata=metadata, environment_setup=setup,
                       operator_factory=row.operator, energy_verifier=audit,
                       approximate_environment=True, best_after_update=0,
                       mpo_factory=lambda net, case: object())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=(32, 64, 128), required=True)
    parser.add_argument("--shape", choices=("222", "223", "666"), default="666")
    parser.add_argument("--trips", type=int, choices=(1, 3, 4))
    parser.add_argument("--reference", action="store_true", help="original small-system driver")
    args = parser.parse_args()
    trips = args.trips or (4 if args.rank == 32 and args.shape == "666" else 3)
    run(load_engine(args.engine), tuple(map(int, args.shape)), args.rank,
        trips, args.output.resolve(), reference=args.reference)
