"""Learn the triage network from visit records: naive Bayes, or naive Bayes plus a tree (TAN).

Records are integer codes with -1 for "not recorded". A table is counted only from the records in which
everything it mentions was recorded. Nothing is filled in. The derivations are in docs/THEORY.md, part D.
"""

from __future__ import annotations

import numpy as np

from ..network import BayesianNetwork

LABEL, N_LEVELS = "level", 3


def smoothed(counts: np.ndarray, a: float) -> np.ndarray:
    """(count + a) / (total + a * number of values), along the last axis."""
    c = counts + a
    return c / c.sum(-1, keepdims=True)


def count(columns, cards) -> np.ndarray:
    """Contingency table over the records in which every column was recorded."""
    columns = np.stack(columns)
    seen = (columns >= 0).all(0)
    flat = np.ravel_multi_index(tuple(columns[:, seen]), cards)
    return np.bincount(flat, minlength=int(np.prod(cards))).reshape(cards).astype(float)


def conditional_mutual_information(xi, xj, y, ci: int, cj: int) -> float:
    """How much two inputs still say about each other once the label is known, in nats. No smoothing."""
    p = count([y, xi, xj], (N_LEVELS, ci, cj))
    if p.sum() == 0:
        return 0.0
    p /= p.sum()
    expected = p.sum(2, keepdims=True) * p.sum(1, keepdims=True)
    label = p.sum((1, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.where(p > 0, p * np.log(p * label / expected), 0).sum())


def pair_weights(X, y, cards) -> np.ndarray:
    f = len(cards)
    w = np.zeros((f, f))
    for i in range(f):
        for j in range(i):
            w[i, j] = w[j, i] = conditional_mutual_information(X[:, i], X[:, j], y, cards[i], cards[j])
    return w


def chow_liu(w: np.ndarray) -> list[int]:
    """Maximum-weight spanning tree (Prim), rooted at column 0. Returns each column's parent, -1 for the root."""
    f = len(w)
    parent = [-1] * f
    inside = [0]
    while len(inside) < f:
        outside = [j for j in range(f) if j not in inside]
        sub = w[np.ix_(inside, outside)]
        i, j = np.unravel_index(sub.argmax(), sub.shape)
        parent[outside[j]] = inside[i]
        inside.append(outside[j])
    return parent


def fit_tables(X, y, names, cards, parents, a: float) -> BayesianNetwork:
    """The network in which every input depends on the label and on its tree parent, if it has one."""
    bn = BayesianNetwork()
    bn.add(LABEL, (), smoothed(np.bincount(y, minlength=N_LEVELS).astype(float), a))
    todo = list(range(len(names)))
    while todo:  # parents first
        ready = [j for j in todo if parents[j] < 0 or names[parents[j]] in bn.cpds]
        for j in ready:
            p = parents[j]
            if p < 0:
                bn.add(names[j], (LABEL,), smoothed(count([y, X[:, j]], (N_LEVELS, cards[j])), a))
            else:
                table = count([y, X[:, p], X[:, j]], (N_LEVELS, cards[p], cards[j]))
                bn.add(names[j], (LABEL, names[p]), smoothed(table, a))
        todo = [j for j in todo if j not in ready]
    return bn


def fit(X, y, names, cards, a: float, tree: bool) -> BayesianNetwork:
    parents = chow_liu(pair_weights(X, y, cards)) if tree else [-1] * len(names)
    return fit_tables(X, y, names, cards, parents, a)


def missing_as_value(X, cards, can_be_missing) -> tuple[np.ndarray, list[int]]:
    """Sensitivity analysis: "not recorded" becomes one more value of every input that can be unrecorded."""
    Z = np.where((X < 0) & np.asarray(can_be_missing), np.asarray(cards), X)
    return Z, [c + bool(m) for c, m in zip(cards, can_be_missing)]
