import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import noise


def test_flips_happen_at_the_stated_rate_and_are_nested():
    rng = np.random.default_rng(0)
    a, u = rng.integers(0, 2, (4000, 24)), rng.random((4000, 24))
    changed = {f: noise.flip_answers(a, f, u) != a for f in noise.FLIP}
    assert not changed[0.0].any()
    assert abs(changed[.2].mean() - .2) < .01
    assert (changed[.05] <= changed[.10]).all() and (changed[.10] <= changed[.20]).all()
