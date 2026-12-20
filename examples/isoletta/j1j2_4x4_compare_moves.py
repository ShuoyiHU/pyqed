"""Compare linked W and balanced Moses sweeps at J2/J1 = 1/2 on an open square."""

import csv

import numpy as np
from matplotlib.figure import Figure

from pyqed.isoletta import IsoLETTA
from pyqed.isopeps import IsoPEPS

# Lowest eigenvalue in the total Sz = 0 sector for 24 edges and 18 diagonals.
E0 = -7.505556950081073
SEEDS = (7, 17, 27)
COLORS = {"isoLETTA": "#006a76", "isoPEPS": "#b04a13"}


def main():
    histories = {name: [] for name in COLORS}
    with open("j1j2_4x4_moves_half.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "seed", "update", "energy", "stored", "free"])
        for seed in SEEDS:
            solvers = {
                "isoLETTA": IsoLETTA((4, 4), D=4, j2=0.5, chi=4, reverse_cap=4, seed=seed),
                "isoPEPS": IsoPEPS((4, 4), D=4, j2=0.5, eta=4, seed=seed),
            }
            for name, solver in solvers.items():
                initial = solver.measure()
                np.testing.assert_allclose(initial, -3.75, rtol=0, atol=1e-10)
                writer.writerow([name, seed, 0, initial, solver.stored, solver.free])
                solver.run(rounds=3)
                np.testing.assert_allclose(
                    solver.measure(reverse=True), solver.energy, rtol=0, atol=1e-9
                )
                for r in solver.history:
                    writer.writerow([name, seed, r["step"], r["energy"], r["stored"], r["free"]])
                best = solver.history[solver.best_step - 1]
                print(
                    name,
                    seed,
                    "best",
                    solver.best_energy,
                    "at",
                    solver.best_step,
                    "free at best",
                    best["free"],
                    "peak free",
                    max(r["free"] for r in solver.history),
                    "last",
                    solver.energy,
                )
                histories[name].append([initial] + [r["energy"] for r in solver.history])
    plot(histories)


def plot(histories):
    fig = Figure(figsize=(10, 4.4))
    ax, points = fig.subplots(1, 2, width_ratios=(1.6, 1))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.75, bottom=0.16, wspace=0.28)
    fig.text(
        0.09,
        0.91,
        "Moving the isometric center on the open 4 × 4 square",
        fontsize=16,
        weight="bold",
        color="#14283d",
    )
    fig.text(
        0.09, 0.83, r"$J_2/J_1=0.50$    •    $D=4$    •    Néel start    •    Three round trips"
    )
    for (name, runs), offset in zip(histories.items(), (-0.09, 0.09)):
        color = COLORS[name]
        best = np.minimum.accumulate(runs, axis=1)
        gap = 100 * (best - E0) / abs(E0)
        x = np.arange(gap.shape[1])
        ax.fill_between(x, gap.min(axis=0), gap.max(axis=0), color=color, alpha=0.15, step="post")
        ax.step(x, np.median(gap, axis=0), where="post", color=color, label=name, lw=2)
        pos = np.arange(len(SEEDS)) + offset
        last = 100 * (np.asarray(runs)[:, -1] - E0) / abs(E0)
        points.vlines(pos, gap[:, -1], last, color=color)
        points.scatter(pos, last, facecolors="white", edgecolors=color, s=65, zorder=3)
        points.scatter(pos, gap[:, -1], color=color, s=23, zorder=4)
    ax.set(title="Best so far · median and range", xlabel="Local update", yscale="log")
    ax.set_ylabel("Energy error relative to ED (%)")
    ax.set_yticks([2, 5, 10, 20, 50], labels=["2", "5", "10", "20", "50"])
    ax.legend(frameon=False)
    points.set(title="Best (filled) and final (open)", xlabel="Seed", ylim=(0, None))
    points.set_xticks(range(len(SEEDS)), SEEDS)
    points.set_ylabel("Energy error relative to ED (%)")
    for panel in (ax, points):
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y", color="#dce4eb", lw=0.7)
        panel.set_axisbelow(True)
    fig.savefig("j1j2_4x4_moves_half.png", dpi=180)


if __name__ == "__main__":
    main()
