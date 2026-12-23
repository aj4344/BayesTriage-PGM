import numpy as np
import pytest

from bayestriage import DiagnosticEngine, build_network
from bayestriage.policies import Patients


@pytest.fixture(scope="session")
def bn():
    return build_network()


@pytest.fixture(scope="session")
def engine(bn):
    return DiagnosticEngine(bn)


@pytest.fixture(scope="session")
def patients(bn):
    return Patients.sample(bn, 300, np.random.default_rng(1))


@pytest.fixture(scope="session")
def partial(patients):
    """Patients with a random half of the findings hidden."""
    a = patients.findings.copy()
    a[np.random.default_rng(2).random(a.shape) < .5] = -1
    return a
