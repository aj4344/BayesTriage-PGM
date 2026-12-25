import numpy as np
import pytest
from scipy import stats

from bayestriage import conformal as cp


def test_rank_is_exact_not_floating_point():
    for alpha, m in ((.1, 10), (.05, 20), (.2, 5), (.01, 100)):
        for j in range(1, 200):
            assert cp.conformal_rank(j * m - 1, alpha) == j * m - j


@pytest.mark.parametrize("alpha", [.3, .2, .1, .07, .05, .01])
def test_min_stratum_size_is_tight(alpha):
    n = cp.min_stratum_size(alpha)
    rng = np.random.default_rng(0)
    assert np.isfinite(cp.conformal_quantile(rng.random(n), alpha))
    assert np.isinf(cp.conformal_quantile(rng.random(n - 1), alpha))


def test_coverage_given_calibration_is_beta():
    """For uniform scores F(q_hat) = q_hat, so its law can be tested directly."""
    rng, n, alpha = np.random.default_rng(1), 50, .1
    cov = [cp.conformal_quantile(rng.random(n), alpha) for _ in range(5000)]
    k = cp.conformal_rank(n, alpha)
    assert stats.kstest(cov, stats.beta(k, n + 1 - k).cdf).pvalue > .01


def test_weighted_quantile_reduces_to_split_conformal():
    rng = np.random.default_rng(2)
    for n in (8, 9, 37, 100, 199):
        s = rng.random(n)
        got = cp.weighted_quantiles(s, np.ones(n), np.ones(1), .1)[0]
        assert got == cp.conformal_quantile(s, .1)


def test_weighted_quantile_infinite_when_test_weight_dominates():
    s, w = np.arange(5.), np.ones(5)
    assert np.isinf(cp.weighted_quantiles(s, w, np.array([100.]), .1)[0])
    assert np.isfinite(cp.weighted_quantiles(s, w, np.array([1e-9]), .1)[0])


def test_weighted_conformal_recovers_known_shift():
    """x ~ U(0,1) -> density 2x; the score spread grows with x, so unweighted sets under-cover."""
    rng, hit, naive = np.random.default_rng(3), [], []
    for _ in range(300):
        x, xt = rng.random(500), np.sqrt(rng.random(200))
        s, st = x * rng.exponential(size=500), xt * rng.exponential(size=200)
        hit.append((st <= cp.weighted_quantiles(s, 2 * x, 2 * xt, .1)).mean())
        naive.append((st <= cp.conformal_quantile(s, .1)).mean())
    assert np.mean(hit) == pytest.approx(.9, abs=.006)
    assert np.mean(naive) < .88


def test_logistic_weights_recover_density_ratio():
    rng = np.random.default_rng(4)
    a, b = (rng.random((40000, 1)) < .2).astype(float), (rng.random((40000, 1)) < .6).astype(float)
    w = cp.logistic_weights(a, b)(np.array([[0.], [1.]]))
    assert w[1] / w[0] == pytest.approx((.6 / .2) / (.4 / .8), rel=.05)


def test_kish():
    assert cp.kish_ess(np.ones(10)) == 10
    assert cp.kish_ess(np.r_[1, np.zeros(9)]) == 1


def test_aps_scores_are_uniform_for_an_oracle_model():
    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(9), 20000)
    y = (rng.random(len(p))[:, None] > p.cumsum(1)).sum(1).clip(max=8)
    s = cp.aps_scores(p, rng)[np.arange(len(p)), y]
    assert stats.kstest(s, "uniform").pvalue > .01


def test_under_triage_loss_monotone_and_bounded():
    rng = np.random.default_rng(6)
    p, y = rng.dirichlet(np.ones(9) * .3, 400), rng.integers(9, size=400)
    loss = np.stack([cp.under_triage_loss(cp.urgency_action(p, t), y) for t in cp.T_GRID])
    assert np.all(np.diff(loss, axis=0) <= 0)  # per patient, not only on average
    assert loss.min() >= 0 and loss.max() <= 1 and np.all(loss[-1] == 0)


def test_crc_controls_expected_risk():
    rng, risks = np.random.default_rng(7), []
    for _ in range(300):
        p = rng.dirichlet(np.ones(9) * .5, 700)
        y = (rng.random(700)[:, None] > p.cumsum(1)).sum(1).clip(max=8)
        t = cp.crc_threshold(p[:200], y[:200], .05)
        risks.append(cp.under_triage_loss(cp.urgency_action(p[200:], t), y[200:]).mean())
    assert np.mean(risks) <= .05 + 3 * np.std(risks) / np.sqrt(300)


def test_crc_rejects_impossible_level():
    with pytest.raises(ValueError):
        cp.crc_threshold(np.full((5, 9), 1 / 9), np.zeros(5, int), .01)


def test_mondrian_accepts_another_number_of_classes():
    scores, labels = np.arange(60) / 60, np.arange(60) % 3
    q = cp.mondrian_quantiles(scores, labels, .1, classes=3)
    assert q.shape == (3,)
    assert all(q[y] == cp.conformal_quantile(scores[labels == y], .1) for y in range(3))
