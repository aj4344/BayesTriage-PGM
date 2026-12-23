"""Exact and variational inference, checked against brute force and against each other."""

from itertools import product as cartesian

import numpy as np
import pytest

from bayestriage import BayesianNetwork, mean_field, variable_elimination
from bayestriage.clinical import FINDINGS, RISKS
from bayestriage.engine import kl_bits
from bayestriage.network import product


def random_network(rng, n=8, max_parents=3):
    bn = BayesianNetwork()
    for i in range(n):
        k = rng.integers(0, min(i, max_parents) + 1)
        pa = tuple(f"x{j}" for j in sorted(rng.choice(i, k, replace=False))) if k else ()
        shape = tuple(bn.card(p) for p in pa)
        bn.add(f"x{i}", pa, rng.dirichlet(np.ones(rng.integers(2, 4)), shape))
    return bn


def brute_force(bn, query, evidence):
    joint = product(bn.factor(v) for v in bn.variables).reduce(evidence)
    t = joint.marginalize(set(joint.vars) - set(query)).transpose(query).table
    return t / t.sum(), np.log(t.sum())


def evidence_of(patient_risks, answers):
    ev = dict(zip(RISKS, map(int, patient_risks)))
    return ev | {f: int(a) for f, a in zip(FINDINGS, answers) if a >= 0}


@pytest.mark.parametrize("seed", range(25))
def test_variable_elimination_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    bn = random_network(rng)
    ev = {v: int(rng.integers(bn.card(v))) for v in rng.choice(bn.variables, 3, replace=False)}
    query = tuple(v for v in bn.variables if v not in ev)[:2]
    post, logz = variable_elimination(bn, query, ev)
    want, want_z = brute_force(bn, query, ev)
    np.testing.assert_allclose(post.table, want, atol=1e-12)
    assert logz == pytest.approx(want_z, abs=1e-10)


def test_engine_matches_variable_elimination(bn, engine, patients, partial):
    core, logz = engine.normalize(engine.log_joint(patients.risks, partial))
    for i in range(15):
        post, lz = variable_elimination(bn, "condition", evidence_of(patients.risks[i], partial[i]))
        np.testing.assert_allclose(core[i].sum(-1), post.table, atol=1e-12)
        assert logz[i] == pytest.approx(lz, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_elbo_identity_and_monotone_ascent(seed):
    """L(q) = log p(x) - KL(q || p(z|x)), and coordinate ascent never decreases it."""
    rng = np.random.default_rng(seed)
    bn = random_network(rng, n=6)
    ev = {"x5": 0, "x3": 1}
    res = mean_field(bn, ev, rng=rng, prune=False)
    assert np.all(np.diff(res.trace) >= -1e-10)
    hidden = tuple(res.q)
    post, logz = brute_force(bn, hidden, ev)
    q = np.ones(())
    for v in hidden:
        q = np.multiply.outer(q, res.q[v])
    kl = (q * (np.log(q) - np.log(post))).sum()
    assert res.elbo <= logz + 1e-10
    assert res.elbo == pytest.approx(logz - kl, abs=1e-8)


def test_mean_field_is_exact_when_posterior_factorises():
    bn = BayesianNetwork()
    bn.add("a", (), [.3, .7])
    bn.add("b", (), [.6, .4])
    bn.add("xa", ("a",), [[.9, .1], [.2, .8]])
    res = mean_field(bn, {"xa": 1}, targets=("b",))
    assert res.elbo == pytest.approx(variable_elimination(bn, "a", {"xa": 1})[1], abs=1e-9)


def test_batched_mean_field_matches_generic(bn, engine, patients, partial):
    """Two implementations: per-factor messages on the DAG, and a dense batched table.

    Patient 10 has a mechanism with no answered child, which exercises exact pruning of barren nodes.
    """
    assert not engine.observed_mechanisms(partial[:12]).all()
    lj = engine.log_joint(patients.risks[:12], partial[:12])
    q, elbo = engine.mean_field(lj, engine.observed_mechanisms(partial[:12]), restarts=12, max_sweeps=500, tol=1e-12)
    for i in range(12):
        res = mean_field(bn, evidence_of(patients.risks[i], partial[i]), restarts=12, targets=("condition",))
        assert elbo[i] == pytest.approx(res.elbo, abs=1e-5)
        np.testing.assert_allclose(q[i], res.q["condition"], atol=2e-3)


def test_bound_ordering_and_pruning(bn, engine, patients, partial):
    """log p(x) >= structured ELBO >= mean-field ELBO; keeping barren leaves only loosens the bound."""
    lj = engine.log_joint(patients.risks, partial)
    _, logz = engine.normalize(lj)
    obs = engine.observed_mechanisms(partial)
    _, mf = engine.mean_field(lj, obs, restarts=6)
    _, st = engine.structured(lj, obs, restarts=2)
    assert np.all(st <= logz + 1e-8)
    assert np.all(mf <= st + 1e-6)
    ev = evidence_of(patients.risks[0], partial[0])
    assert mean_field(bn, ev, prune=False).elbo <= mean_field(bn, ev, targets=("condition",)).elbo + 1e-9


def test_kl_nonnegative(rng=np.random.default_rng(0)):
    p, q = rng.dirichlet(np.ones(5), 100), rng.dirichlet(np.ones(5), 100)
    assert np.all(kl_bits(p, q) > 0) and np.allclose(kl_bits(p, p), 0)


def test_invalid_networks_rejected():
    bn = BayesianNetwork()
    with pytest.raises(ValueError):
        bn.add("a", ("missing",), [[.5, .5]])
    with pytest.raises(ValueError):
        bn.add("a", (), [.5, .6])


def test_cpds_strictly_positive(bn):
    assert all(np.all(c > 0) for c in bn.cpds.values())


def test_sampler_matches_model(bn):
    s = bn.sample(200_000, np.random.default_rng(3))
    want = variable_elimination(bn, "condition")[0].table
    got = np.bincount(s["condition"], minlength=9) / 200_000
    np.testing.assert_allclose(got, want, atol=.005)


def test_all_evidence_patterns_small():
    bn = random_network(np.random.default_rng(99), n=4)
    for vals in cartesian(*(range(bn.card(v)) for v in ("x1", "x3"))):
        ev = dict(zip(("x1", "x3"), vals))
        np.testing.assert_allclose(variable_elimination(bn, "x0", ev)[0].table, brute_force(bn, ("x0",), ev)[0])
