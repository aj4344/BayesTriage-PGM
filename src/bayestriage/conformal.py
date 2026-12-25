"""Split, Mondrian and weighted conformal prediction, and conformal risk control.

Scores are matrices ``s[i, y]`` (larger = label y conforms less). A label enters the prediction set
when its score is at most the calibrated quantile. PGM posteriors take finitely many values, so
scores can tie; ``lac_scores`` breaks ties with independent noise, which keeps validity and makes the
Beta law of docs/THEORY.md exact.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .clinical import CONDITIONS, URGENCY

K = len(CONDITIONS)


# ---- scores ------------------------------------------------------------------------------------
def lac_scores(p: np.ndarray, rng: np.random.Generator, jitter: float = 1e-6) -> np.ndarray:
    """1 - p(y | x) (Sadinle et al. 2019), with tie-breaking noise."""
    return 1 - p + jitter * rng.random(p.shape)


def aps_scores(p: np.ndarray, rng: np.random.Generator, lam: float = 0.0, k_reg: int = 0) -> np.ndarray:
    """Randomised APS (Romano et al. 2020); ``lam > 0`` adds the RAPS rank penalty (Angelopoulos et al. 2021)."""
    order = np.argsort(-p, axis=1, kind="stable")
    ranked = np.take_along_axis(p, order, 1)
    u = rng.random((len(p), 1))
    s = ranked.cumsum(1) - ranked + u * ranked + lam * np.maximum(np.arange(1, p.shape[1] + 1) - k_reg, 0)
    out = np.empty_like(p)
    np.put_along_axis(out, order, s, 1)
    return out


# ---- quantiles ---------------------------------------------------------------------------------
def conformal_rank(n: int, alpha: float) -> int:
    """k = ceil((n + 1)(1 - alpha)) in exact arithmetic, so 0.1 means 1/10 and not its float."""
    return math.ceil((n + 1) * (1 - Fraction(str(float(alpha)))))


def min_stratum_size(alpha: float) -> int:
    """Smallest n with a finite conformal quantile: ceil(1 / alpha) - 1."""
    return math.ceil(1 / Fraction(str(float(alpha)))) - 1


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """k-th smallest calibration score, or +inf when k > n."""
    n, k = len(scores), conformal_rank(len(scores), alpha)
    return float("inf") if k > n else float(np.partition(scores, k - 1)[k - 1])


def mondrian_quantiles(true_scores: np.ndarray, labels: np.ndarray, alpha, classes: int = K) -> np.ndarray:
    """One quantile per class. ``alpha`` is a scalar or one level per class."""
    alpha = np.broadcast_to(alpha, classes)
    return np.array([conformal_quantile(true_scores[labels == y], alpha[y]) for y in range(classes)])


def weighted_quantiles(scores: np.ndarray, w: np.ndarray, w_test: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted conformal quantile for each test weight (Tibshirani et al. 2019).

    The smallest score whose cumulative weight reaches (1 - alpha)(sum w + w_test); +inf if none
    does, because the remaining mass w_test sits at +inf.
    """
    order = np.argsort(scores)
    cum = np.append(w[order].cumsum(), np.inf)
    need = (1 - alpha) * (cum[-2] + np.asarray(w_test))
    ix = np.searchsorted(cum, need * (1 - 1e-12))
    return np.append(scores[order], np.inf)[ix]


def kish_ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


# ---- covariate-shift weights ---------------------------------------------------------------------
def logistic_weights(x_src: np.ndarray, x_tgt: np.ndarray, l2: float = 1e-2, iters: int = 30):
    """Density ratio (up to scale) from a source-vs-target logistic regression, fitted by Newton steps.

    Returns a function x -> odds(target | x), which is proportional to p_target(x) / p_source(x).
    """
    x = np.concatenate([x_src, x_tgt])
    x = np.column_stack([np.ones(len(x)), x])
    y = np.r_[np.zeros(len(x_src)), np.ones(len(x_tgt))]
    ridge = l2 * np.eye(x.shape[1])
    ridge[0, 0] = 1e-9
    b = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-x @ b))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge, x.T @ (y - p) - ridge @ b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return lambda z: np.exp(np.column_stack([np.ones(len(z)), z]) @ b)


# ---- conformal risk control ------------------------------------------------------------------------
MAX_URGENCY = int(URGENCY.max())


def urgency_action(p: np.ndarray, t: float) -> np.ndarray:
    """Triage at the most urgent condition that has probability at least t, or is the most probable one."""
    include = p >= t
    include[np.arange(len(p)), p.argmax(1)] = True
    return np.where(include, URGENCY, -1).max(1)


def under_triage_loss(action: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """How many levels too low the triage was, divided by the maximum of 2. Zero if not too low."""
    return np.maximum(URGENCY[labels] - action, 0) / MAX_URGENCY


def over_triage_loss(action: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.maximum(action - URGENCY[labels], 0) / MAX_URGENCY


# lambda = 1 - t runs from the bare argmax rule to the full label set. At t = 0 the loss is zero.
T_GRID = np.r_[1.0, np.logspace(0, -6, 400)[1:], 0.0]


def crc_threshold(p: np.ndarray, labels: np.ndarray, alpha: float, bound: float = 1.0) -> float:
    """The least cautious threshold t (smallest lambda = 1 - t) whose corrected calibration risk is at most alpha.

    Corrected risk = (n * average loss + bound) / (n + 1).

    The loss is non-increasing in lambda, so the feasible set is an up-set and bisection finds it.
    """
    n = len(p)

    def feasible(t):
        return (n * under_triage_loss(urgency_action(p, t), labels).mean() + bound) / (n + 1) <= alpha

    lo, hi = 0, len(T_GRID) - 1  # hi is feasible whenever any threshold is, i.e. alpha >= B/(n+1)
    if not feasible(T_GRID[hi]):
        raise ValueError(f"alpha={alpha} needs at least {math.ceil(bound / alpha) - 1} calibration points")
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if feasible(T_GRID[mid]) else (mid + 1, hi)
    return float(T_GRID[lo])
