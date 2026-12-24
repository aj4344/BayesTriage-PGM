import json
from types import SimpleNamespace

import numpy as np
import pytest

from bayestriage import CONDITIONS, FINDINGS, variable_elimination
from bayestriage.clinical import CHECKLIST, RISKS
from bayestriage.engine import LEVEL_OF, entropy_bits
from bayestriage.llm import SCHEMA, answers_by_turn, collect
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


class FakeClient:
    """Stands in for the SDK to test the plumbing only. No benchmark number ever comes from it."""

    def __init__(self):
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        t = len(kw["messages"]) // 2
        out = {"best_condition": CONDITIONS[0], "triage_level": "emergent", "question": "?",
               "finding_id": "other" if t == 1 else FINDINGS[t]}
        assert set(out) == set(SCHEMA["required"])
        return SimpleNamespace(stop_reason="end_turn", model="fake",
                               content=[SimpleNamespace(type="text", text=json.dumps(out))])


def test_llm_transcripts_roundtrip(tmp_path, patients):
    p, path = patients[slice(0, 3)], tmp_path / "t.jsonl"
    assert collect(path, p, 3) is None  # no transcripts means "not run"
    client = FakeClient()
    recs = collect(path, p, 3, client=client, model="fake", workers=1)
    assert len(client.calls) == 3 * 4
    a = answers_by_turn(recs, 3)
    assert np.all(a[0] == -1)
    np.testing.assert_array_equal(a[3][:, [0, 2]], p.findings[:, [0, 2]])
    np.testing.assert_array_equal(a[1], a[2])  # the "other" question at turn 2 yields no evidence
    assert collect(path, p, 3, model="fake") == recs  # replay
    assert collect(path, patients[slice(3, 6)], 3, model="fake") is None  # different patients


def test_llm_request_uses_real_sdk_parameters():
    anthropic = pytest.importorskip("anthropic")
    import inspect
    from anthropic.resources.beta.messages import Messages
    accepted = set(inspect.signature(Messages.create).parameters)
    client = FakeClient()
    from bayestriage.llm import run_patient
    run_patient(client, np.zeros(6, int), np.zeros(24, int), 0)
    assert set(client.calls[0]) <= accepted, anthropic.__version__
