import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("model,counts", [("iso", (40328, 29669)), ("peps", (71416, 60641))])
def test_fixed(model, counts):
    default = torch.get_default_dtype()
    from pyqed.isoletta.fixed import FixedIsoLETTA
    from pyqed.isopeps.fixed import FixedIsoPEPS

    cls = FixedIsoLETTA if model == "iso" else FixedIsoPEPS
    large = cls(6, 16)
    assert (large.stored, large.free) == counts
    for start, initial in [("neel", -2.85), ("dimer", -6.0)]:
        solver = cls(4, 4, start=start)
        assert solver.measure(0.7) == pytest.approx(initial)
        solver.run(0.7, iterations=5)
        assert solver.energy < initial
        assert np.all(np.diff([row["energy"] for row in solver.history]) < 0)
        obs = solver.observables(0.7)
        assert obs["norm"] == pytest.approx(1)
        assert obs["energy"] == pytest.approx(solver.energy)
        assert obs["dimer"] >= 0
    assert torch.get_default_dtype() == default
