"""Plot one round trip for each implementation on the same small spin model."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from pyqed.isoletta import IsoLETTA
from pyqed.isoPEPS import IsoPEPS


def plot(path):
    fig, ax = plt.subplots(figsize=(7.4, 3.9), layout="constrained")
    for cls, color, marker in [(IsoLETTA, "#006A76", "o"), (IsoPEPS, "#BC5114", "s")]:
        run = cls((3, 3), D=4, j2=0.7, seed=7)
        initial = run.measure()
        run.run()
        energies = [initial] + [r["energy"] for r in run.history]
        ax.plot(
            range(len(energies)),
            energies,
            color=color,
            label=cls.__name__.replace("Iso", "iso"),
            marker=marker,
            ms=4,
            lw=1.7,
        )
        print(cls.__name__, len(run.history), run.best_energy, run.energy)
    ax.set_title(
        "One round trip on the open 3 × 3 Heisenberg lattice", loc="left", weight="bold", pad=13
    )
    ax.text(0.98, 0.72, r"$J_2/J_1=0.70\quad D=4$", ha="right", transform=ax.transAxes)
    ax.set(
        xlabel="Local updates   (0 = initial Néel state)",
        ylabel=r"Total energy  $E/J_1$",
        xticks=range(0, 19, 2),
    )
    ax.grid(axis="y", color="#dce4eb")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, loc="upper right", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("isometric_sweeps.png"))
