"""Plot the four 4 x 4 CSV files in the current directory, without rerunning any solver."""

import matplotlib.pyplot as plt
import numpy as np


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), height_ratios=(1, 1.4), sharey="row")

    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.11, hspace=0.46, wspace=0.14)
    fig.text(
        0.09, 0.935, "Open 4 × 4 Heisenberg model", fontsize=17, weight="bold", color="#14283d"
    )
    fig.text(0.09, 0.875, r"$J_2/J_1 = 0.70$     •     $D = 4$     •     Néel start", fontsize=11)
    for col, title in enumerate(["Fixed center", "Moving center"]):
        top, zoom = axes[:, col]
        top.set_title(title, loc="left", weight="bold")
        for name, move, label, color in [
            ("isoletta", "linked_w", "isoLETTA", "#086b78"),
            ("isopeps", "moses", "isoPEPS", "#b04a13"),
        ]:
            method = move if col else "fixed"
            data = np.loadtxt(f"{name}_4x4_{method}.csv", delimiter=",", skiprows=1)
            x, y = data[:, 0], data[:, 1]
            top.plot(x, y, color=color, lw=1.7, label=label)
            zoom.plot(x, y, color=color, lw=1.5)
            k = np.argmin(y)
            zoom.scatter(x[k], y[k], c=color, s=36, edgecolor="white", zorder=3)
        top.set_ylim(-7.1, -2.6)
        top.set_xticks(np.arange(0, 101, 20) if col else np.arange(0, 551, 100))
        zoom.set_ylim(-6.96, -6.39)
        zoom.set_xlim((15, x.max() + 1) if col else (20, max(top.get_xlim()[1], x.max())))
        zoom.set_title("Detail  ·  dots mark minima", loc="left", fontsize=10)
        for ax in (top, zoom):
            ax.grid(axis="y", color="#d6e1e9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            if not col:
                ax.set_ylabel(r"Total energy  $E/J_1$")
        zoom.set_xlabel("Local center update" if col else "Accepted gradient iteration")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.97),
        ncol=2,
        frameon=False,
    )
    fig.savefig("j1j2_4x4.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
