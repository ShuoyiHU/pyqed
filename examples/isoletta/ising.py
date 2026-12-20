"""Exact environments on a small open cube. The state has finite bond dimensions."""

from pyqed.isoletta import IsoLETTA

run = IsoLETTA((2, 2, 2), D=2, chi=2, field=3.5)
print("All-up energy", run.measure())
run.run()
print("Best and final energies", run.best_energy, run.energy)
