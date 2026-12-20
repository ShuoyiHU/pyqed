"""Imaginary-time evolution and approximate readout using copies of the state."""

from pyqed.isoPEPS import Cube, estimate_energy

state = Cube(L=2, D=2, chi=4, h=3.5)
print("All-up energy", estimate_energy(state)["E_est_median"])
for step in range(1, 4):
    state.step(dt=0.1, order=2, debug=True)
    readout = estimate_energy(state)
    print(
        "Step, estimated energy, spread across scan orders",
        step,
        readout["E_est_median"],
        readout["spread"],
    )
