"""Learned networks, fast inference, question selection and splits.

The small tables here are written by hand or drawn at random to test the code. They are not study data."""

import itertools

import numpy as np
import pytest

from bayestriage.exact import variable_elimination
from bayestriage.realdata import ask, learn, split

CARDS = [3, 2, 4, 2, 3]
NAMES = ["a", "b", "c", "d", "e"]


def random_table(seed, n=400, missing=.15):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    X = np.stack([(rng.integers(0, c, n) + (rng.random(n) < .5) * y) % c for c in CARDS], 1)
    X[:, 3] = np.where(rng.random(n) < .7, X[:, 1], X[:, 3])
    X[:, 1:][rng.random((n, 4)) < missing] = -1
    return X, y


@pytest.fixture(params=["naive_bayes", "tan"])
def net(request):
    X, y = random_table(0)
    return learn.fit(X, y, NAMES, CARDS, a=.5, tree=request.param == "tan"), X, y


# --- learning ---------------------------------------------------------------------------------------
def test_smoothed_probabilities_match_a_hand_computed_example():
    # label 0: x = 0, 0, 1 and one not recorded; label 1: x = 1; no visit has label 2. a = 1.
    X = np.array([[0], [0], [1], [-1], [1]])
    y = np.array([0, 0, 0, 0, 1])
    bn = learn.fit(X, y, ["x"], [2], a=1, tree=False)
    np.testing.assert_allclose(bn.cpds["level"], [5 / 8, 2 / 8, 1 / 8])          # (4+1, 1+1, 0+1) / (5+3)
    np.testing.assert_allclose(bn.cpds["x"], [[3 / 5, 2 / 5], [1 / 3, 2 / 3], [1 / 2, 1 / 2]])


def test_learned_tables_are_valid_distributions(net):
    bn = net[0]
    for v in bn.variables:
        assert (bn.cpds[v] > 0).all()
        np.testing.assert_allclose(bn.cpds[v].sum(-1), 1)


def test_conditional_mutual_information_by_hand():
    y = np.zeros(8, int)
    x = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert learn.conditional_mutual_information(x, x, y, 2, 2) == pytest.approx(np.log(2))
    independent = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    assert learn.conditional_mutual_information(x, independent, y, 2, 2) == pytest.approx(0, abs=1e-12)
    # x equals z only because both follow the label: nothing is left once the label is known.
    lab = np.array([0, 0, 1, 1])
    assert learn.conditional_mutual_information(lab, lab, lab, 2, 2) == pytest.approx(0, abs=1e-12)


def test_tree_is_the_best_of_all_spanning_trees():
    X, y = random_table(3)
    w = learn.pair_weights(X, y, CARDS)
    parents = learn.chow_liu(w)
    total = sum(w[i, p] for i, p in enumerate(parents) if p >= 0)
    pairs = list(itertools.combinations(range(5), 2))

    def spans(edges):
        seen = {0}
        for _ in edges:
            seen |= {v for e in edges if seen & set(e) for v in e}
        return len(seen) == 5
    best = max(sum(w[e] for e in edges) for edges in itertools.combinations(pairs, 4) if spans(edges))
    assert parents[0] == -1 and sum(p >= 0 for p in parents) == 4
    assert total == pytest.approx(best)


def test_tree_has_the_highest_training_likelihood_on_complete_data():
    X, y = random_table(4, missing=0)

    def loglik(parents):
        bn = learn.fit_tables(X, y, NAMES, CARDS, parents, a=1e-9)
        return np.log(ask.Inference(bn, NAMES).evidence_joint(X)[np.arange(len(y)), y]).sum()
    best = loglik(learn.chow_liu(learn.pair_weights(X, y, CARDS)))
    rng = np.random.default_rng(0)
    for _ in range(30):  # random trees rooted at 0
        assert loglik([-1] + [int(rng.integers(0, i)) for i in range(1, 5)]) <= best + 1e-6


# --- inference --------------------------------------------------------------------------------------
def test_fast_inference_agrees_with_variable_elimination(net):
    bn, X, _ = net
    X = X[:60].copy()
    X[np.random.default_rng(1).random(X.shape) < .4] = -1  # also hides the root
    inf = ask.Inference(bn, NAMES)
    post, tables = inf.posterior(X), inf.item_tables(X)
    for i, row in enumerate(X):
        ev = {v: int(x) for v, x in zip(NAMES, row) if x >= 0}
        np.testing.assert_allclose(post[i], variable_elimination(bn, "level", ev)[0].table, atol=1e-12)
        for j, v in enumerate(NAMES):
            if row[j] < 0:
                exact = variable_elimination(bn, ("level", v), ev)[0].table
                np.testing.assert_allclose(tables[j][i], exact, atol=1e-12)


def test_information_gain_is_the_expected_drop_in_entropy(net):
    bn, X, _ = net
    X = X[:20].copy()
    X[:, 2:] = -1
    inf = ask.Inference(bn, NAMES)
    gain = ask.information_gain(inf.item_tables(X))

    def entropy(p):
        return -(p * np.log2(p)).sum(-1)
    before = entropy(inf.posterior(X))
    for j in (2, 3, 4):
        after = 0
        for v in range(CARDS[j]):
            Z = X.copy()
            Z[:, j] = v
            after += inf.item_tables(X)[j][:, :, v].sum(1) * entropy(inf.posterior(Z))
        np.testing.assert_allclose(gain[:, j], before - after, atol=1e-10)


# --- interviews -------------------------------------------------------------------------------------
def test_an_unrecorded_item_uses_a_turn_and_changes_nothing(net):
    bn, X, _ = net
    X = X[:50].copy()
    X[:, 1] = -1
    inf = ask.Inference(bn, NAMES)
    run = ask.interview(inf, X, known=1, choose=ask.fixed([1, 2, 3, 4]), turns=4)
    np.testing.assert_array_equal(run.posterior[1], run.posterior[0])
    assert (run.asked[0] == 1).all()


def test_every_order_ends_in_the_same_place_and_never_repeats(net):
    bn, X, _ = net
    inf = ask.Inference(bn, NAMES)
    order = ask.uniform_orders(len(X), 1, 5, np.random.default_rng(0))
    for choose in (ask.choose_information, ask.choose_entropy, ask.fixed([4, 3, 2, 1]), ask.per_visit(order)):
        run = ask.interview(inf, X, known=1, choose=choose, turns=4)
        np.testing.assert_allclose(run.posterior[-1], inf.posterior(X), atol=1e-12)
        assert all(len(set(q)) == 4 and 0 not in q for q in run.asked.T)


def test_learned_order_takes_the_best_item_first(net):
    bn, X, y = net
    inf = ask.Inference(bn, NAMES)
    order = ask.learn_order(inf, X, y, known=1, turns=4)
    assert sorted(order) == [1, 2, 3, 4]
    loss = []
    for j in range(1, 5):
        Z = np.full_like(X, -1)
        Z[:, [0, j]] = X[:, [0, j]]
        loss.append(-np.log(inf.posterior(Z)[np.arange(len(y)), y]).mean())
    assert order[0] == 1 + int(np.argmin(loss))


# --- splits and metrics -----------------------------------------------------------------------------
def test_no_hospital_is_in_two_splits():
    hospital = np.random.default_rng(0).integers(1, 148, 5000)
    for seed in range(20):
        parts = split.by_hospital(hospital, seed)
        groups = [set(hospital[p]) for p in parts.values()]
        assert sum(map(len, groups)) == len(set.union(*groups)) == len(set(hospital))
        assert sorted(np.concatenate(list(parts.values()))) == list(range(5000))
        assert [len(g) for g in groups] == [74, 15, 29, 29]


def test_visit_splits_cover_every_visit_once():
    parts = split.by_visit(1000, 0)
    assert [len(p) for p in parts.values()] == [500, 100, 200, 200]
    assert sorted(np.concatenate(list(parts.values()))) == list(range(1000))


def test_metrics_by_hand():
    y = np.array([0, 1, 2, 2])
    p = np.array([[.8, .1, .1], [.2, .6, .2], [.1, .6, .3], [.1, .1, .8]])
    m = ask.metrics(p, y)
    assert m["log_loss"] == pytest.approx(-np.log([.8, .6, .3, .8]).mean())
    assert m["accuracy"] == .75 and m["emergent_rated_lower"] == .5
    assert m["macro_f1"] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
    # bins: 0.8 holds two right answers, 0.6 holds one right and one wrong
    assert m["calibration_error"] == pytest.approx(.5 * abs(1 - .8) + .5 * abs(.5 - .6))


def test_not_recorded_as_a_value():
    X = np.array([[0, -1], [1, 1]])
    Z, cards = learn.missing_as_value(X, [2, 2], can_be_missing=[False, True])
    assert Z.tolist() == [[0, 2], [1, 1]] and cards == [2, 3]
