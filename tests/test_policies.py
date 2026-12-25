import numpy as np
import pytest

from bayestriage import FINDINGS, variable_elimination
from bayestriage.clinical import CHECKLIST, RISKS
from bayestriage.engine import LEVEL_OF, entropy_bits
from bayestriage.policies import POLICIES, eig, interview, static_eig_order


def test_eig_equals_expected_entropy_reduction(bn, engine, patients, partial):
    """The batched mutual information equals H(D | obs) - E_s H(D | obs, s) computed by VE."""
    i = 0
    core, _ = engine.normalize(engine.log_joint(patients.risks[[i]], partial[[i]]))
    gain = engine.information_gain(core)[0]
    ev = dict(zip(RISKS, map(int, patients.risks[i])))
    ev |= {f: int(a) for f, a in zip(FINDINGS, partial[i]) if a >= 0}
    h0 = entropy_bits(variable_elimination(bn, "condition", ev)[0].table)
    for j in np.flatnonzero(partial[i] < 0):
        ps = variable_elimination(bn, FINDINGS[j], ev)[0].table
        h1 = sum(ps[s] * entropy_bits(variable_elimination(bn, "condition", ev | {FINDINGS[j]: s})[0].table)
                 for s in (0, 1))
        assert gain[j] == pytest.approx(h0 - h1, abs=1e-10)


def test_triage_information_bounded_by_diagnosis_information(engine, patients, partial):
    """Data-processing inequality: the triage level is a function of the condition."""
    core, _ = engine.normalize(engine.log_joint(patients.risks, partial))
    full, coarse = engine.information_gain(core), engine.information_gain(core, LEVEL_OF)
    assert np.all(coarse <= full + 1e-12) and np.all(full >= 0)


@pytest.mark.parametrize("name", POLICIES)
def test_policies_never_repeat_and_match_batch_posterior(engine, patients, name):
    p = patients[slice(0, 20)]
    iv = interview(engine, p, POLICIES[name], 7, np.random.default_rng(0))
    assert all(len(set(q)) == 7 for q in iv.questions.T)
    assert np.all((iv.answers[-1] == -1) | (iv.answers[-1] == p.findings))
    np.testing.assert_allclose(iv.posterior[-1], engine.posterior(p.risks, iv.answers[-1]), atol=1e-10)


def test_eig_beats_random_on_entropy(engine, patients):
    h = {k: entropy_bits(interview(engine, patients, POLICIES[k], 5, np.random.default_rng(0)).posterior[-1]).mean()
         for k in ("eig", "random")}
    assert h["eig"] < h["random"] - .2


def test_orders(engine, patients):
    assert sorted(CHECKLIST) == sorted(FINDINGS)
    order = static_eig_order(engine, patients.risks, patients.findings, 7)
    assert len(set(order)) == 7
    first = interview(engine, patients, eig, 1).questions[0]
    assert len(set(first)) > 1  # the adaptive policy already conditions on intake risk factors
