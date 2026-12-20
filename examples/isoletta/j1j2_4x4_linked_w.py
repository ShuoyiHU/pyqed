"""Run three IsoLETTA round trips using linked W tensors on the open 4 x 4 square."""

import numpy as np

from pyqed.isoletta import IsoLETTA


def main():
    solver = IsoLETTA((4, 4), D=4, j2=0.70, chi=4, reverse_cap=4, seed=7)
    initial = solver.measure()
    print("Initial energy", initial)
    solver.run(rounds=3)
    best = solver.history[solver.best_step - 1]
    print("Best update and energy", solver.best_step, solver.best_energy)
    print("Stored and free parameters at the minimum", best["stored"], best["free"])
    print("Last energy and reverse-order check", solver.energy, solver.measure(reverse=True))
    rows = [[0, initial, 0.0, 0.0, 0.0, 0.0]]
    for r in solver.history:
        rows.append(
            [
                r["step"],
                r["energy"],
                r["move_seconds"],
                r["preparation_seconds"],
                r["solve_seconds"],
                r["seconds"],
            ]
        )
    np.savetxt(
        "isoletta_4x4_linked_w.csv",
        rows,
        delimiter=",",
        header="update,energy,move_s,prepare_s,solve_s,total_s",
        comments="",
    )


if __name__ == "__main__":
    main()
