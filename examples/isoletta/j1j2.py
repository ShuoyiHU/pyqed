"""One linked-W round trip and a continuation at a nearby coupling."""

from pyqed.isoletta import IsoLETTA

run = IsoLETTA((3, 3), D=4, j2=0.75, chi=4, reverse_cap=4).run()
print("Best step, energy, final energy", run.best_step, run.best_energy, run.energy)
print(
    "Stored and constrained counts at the minimum",
    run.history[run.best_step - 1]["stored"],
    run.history[run.best_step - 1]["free"],
)

continued = IsoLETTA((3, 3), D=4, j2=0.725, state=run.best_state)
print("Transferred energy at 0.725", continued.measure())
continued.run()
print("Best energy at 0.725", continued.best_energy)
