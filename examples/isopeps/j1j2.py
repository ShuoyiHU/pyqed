"""QR within each column and a balanced Moses move between columns."""

from pyqed.isopeps import IsoPEPS

run = IsoPEPS((3, 3), D=4, eta=4, j2=0.7).run()
print("Best step, energy, final energy", run.best_step, run.best_energy, run.energy)
print("Final energy in reverse contraction order", run.measure(reverse=True))
print("Stored and constrained counts at the final step", run.stored, run.free)
