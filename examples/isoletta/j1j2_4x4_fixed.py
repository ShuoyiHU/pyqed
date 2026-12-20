"""Optimize all IsoLETTA tensors with a fixed center on the open 4 x 4 square."""

import numpy as np

from pyqed.isoletta.fixed import FixedIsoLETTA


def main():
    j2 = 0.70
    solver = FixedIsoLETTA(L=4, D=4, start="neel", seed=7)
    print("Initial energy", solver.measure(j2))
    solver.run(j2, iterations=1500)
    obs = solver.observables(j2)
    print("Iterations and stop reason", solver.history[-1]["iteration"], solver.message)
    print("Measured energy and dimer variance", obs["energy"], obs["dimer"])
    print("Stored and free parameters", solver.stored, solver.free)
    np.savetxt(
        "isoletta_4x4_fixed.csv",
        [[r["iteration"], r["energy"], r["grad_norm"], r["elapsed"]] for r in solver.history],
        delimiter=",",
        header="iteration,energy,grad_norm,elapsed_s",
        comments="",
    )


if __name__ == "__main__":
    main()
