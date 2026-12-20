"""A short fixed-center optimization with Torch. This is a smoke test."""

from pyqed.isoletta.fixed import FixedIsoLETTA

run = FixedIsoLETTA(L=4, D=4, start="dimer")
print("Initial energy", run.measure(0.7))
run.run(j2=0.7, iterations=10)
print("Stored, free, stop reason", run.stored, run.free, run.message)
print(run.observables(0.7))
