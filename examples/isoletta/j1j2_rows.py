"""Linked-W sweeps with fitted boundary MPSs on open J1-J2 squares.

Energies are finite-r estimates. See README.md for the 10x10 scan and
for instructions on resuming from an optimized center.
"""

import argparse
import csv
from pathlib import Path

from pyqed.isoletta import ChainState, IsoLETTA


def save(state, path):
    # Publish only complete NPZ files so a preemption leaves a valid state.
    tmp = path.with_suffix(".tmp.npz")
    state.save(tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4)
    parser.add_argument("--j2", type=float, default=0.70)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=1, help="Total target round trips")
    parser.add_argument(
        "--state", type=Path, help="A linked-W NPZ for measurement or initialization"
    )
    parser.add_argument("--resume-step", type=int, help="Completed solve count for --state")
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("j1j2_rows"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    state = ChainState.load(args.state) if args.state else None
    n = args.size**2
    target = 1 + 2 * (n - 1) * args.rounds
    start = args.resume_step or 0
    if args.rounds < 1 or args.size < 2:
        parser.error("Use a positive number of rounds and size >= 2")
    if args.resume_step is not None:
        if state is None or not 1 <= start < target:
            parser.error("Use --state and a completed step between 1 and target-1")
        # Legacy cluster states record the center but omit the sweep direction.
        offset = (start - 1) % (2 * (n - 1))
        if state.center != f"A{abs(offset - (n - 1))}":
            parser.error("The saved center does not match --resume-step")
        state.direction = -1 if offset <= n - 1 else 1

    solver = IsoLETTA(
        (args.size, args.size),
        D=4,
        j2=args.j2,
        seed=7,
        chi=4,
        reverse_cap=4,
        boundary_rank=args.rank,
        state=state,
        resume=bool(start),
        cache_bytes=576 << 20,
        max_cut_bytes=8 << 30,
    )
    if args.measure_only:
        print(f"r={args.rank}  E_est={solver.measure():.14f}")
        return

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    if state is not None:
        best = solver.measure()
        print(f"Imported state at r={args.rank}  E_est={best:.14f}", flush=True)
        solver.state.energy = best
        save(solver.state, out / "best.npz")
    fields = (
        "step",
        "j2",
        "boundary_rank",
        "energy",
        "best_estimate",
        "move_seconds",
        "preparation_seconds",
        "solve_seconds",
        "residual",
        "max_isometry_error",
    )
    with (out / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for step in range(start + 1, target + 1):
            row = solver.step()
            if solver.energy < best:
                best = solver.energy
                save(solver.state, out / "best.npz")
            save(solver.state, out / "current.npz")
            writer.writerow(dict(row, step=step, j2=args.j2, best_estimate=best))
            stream.flush()
            print(f"{step}/{target}  E_est={solver.energy:.12f}  best={best:.12f}", flush=True)
    if args.plot:
        import matplotlib.pyplot as plt

        with (out / "steps.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        for column, label, color in (
            ("energy", "Current", "#1a62a0"),
            ("best_estimate", "Best so far", "#c34313"),
        ):
            ax.plot(
                [int(v["step"]) for v in rows],
                [float(v[column]) for v in rows],
                color=color,
                label=label,
                lw=1.8,
            )
        ax.set(
            xlabel="Center update",
            ylabel="Estimated total energy / $J_1$",
            title=rf"{args.size} × {args.size} isoLETTA     $J_2/J_1={args.j2:g}$     $D=4$, $r={args.rank}$",
        )
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(out / "energy.png", dpi=150)


if __name__ == "__main__":
    main()
