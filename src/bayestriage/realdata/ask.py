"""Fast exact inference in a learned network, and the ways of choosing the next item.

Given the label, the network is a tree, so two sweeps over it (leaves to root, then back) give every
posterior needed. The tests check the result against variable elimination.

Evidence is a matrix E with one row per visit and one column per input; -1 means "not known (yet)".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..network import BayesianNetwork
from .learn import LABEL, N_LEVELS

EMERGENT = 2


class Inference:
    def __init__(self, bn: BayesianNetwork, names: list[str]):
        self.prior = bn.cpds[LABEL]
        self.tables = [bn.cpds[v] for v in names]  # [level, x] or [level, parent, x]
        self.cards = [t.shape[-1] for t in self.tables]
        self.parent = [names.index(bn.parents[v][1]) if len(bn.parents[v]) == 2 else -1 for v in names]
        self.order = [names.index(v) for v in bn.variables if v != LABEL]  # parents first

    # Inside the two sweeps arrays are [level, n, x], so that each step is one matrix product per level.
    def _upward(self, E):
        """lam[j][level, n, x]: probability of the evidence at and below input j, for each value x of j.

        A part of the tree without evidence has probability 1, so its message is None and is skipped.
        """
        known = [bool((E[:, j] >= 0).any()) for j in range(len(self.cards))]
        lam = []
        for j, c in enumerate(self.cards):
            seen = (E[:, j, None] < 0) | (E[:, j, None] == np.arange(c))
            lam.append(np.repeat(seen[None].astype(float), N_LEVELS, 0))
        message, joint = [None] * len(lam), np.repeat(self.prior[:, None], len(E), 1)
        for j in reversed(self.order):
            if not known[j]:
                continue
            p = self.parent[j]
            if p < 0:
                message[j] = (lam[j] @ self.tables[j][:, :, None])[:, :, 0]
                joint = joint * message[j]
            else:
                message[j] = lam[j] @ self.tables[j].transpose(0, 2, 1)
                lam[p] = lam[p] * message[j]
                known[p] = True
        return lam, message, joint

    def evidence_joint(self, E) -> np.ndarray:
        """P(level, evidence), [n, level]."""
        return self._upward(E)[2].T

    def posterior(self, E) -> np.ndarray:
        """P(level | evidence), [n, level]."""
        joint = self.evidence_joint(E)
        return joint / joint.sum(1, keepdims=True)

    def item_tables(self, E) -> list[np.ndarray]:
        """P(level, x_j | evidence) for every input j, each [n, level, x]."""
        lam, message, joint = self._upward(E)
        total = joint.sum(0)[None, :, None]
        above, out = [None] * len(lam), [None] * len(lam)
        for j in self.order:
            p, m = self.parent[j], message[j]
            if p < 0:
                outside = joint if m is None else joint / m
                above[j] = outside[:, :, None] * self.tables[j][:, None]
            else:  # everything known outside the part of the tree below j
                outside = above[p] * lam[p]
                above[j] = (outside if m is None else outside / m) @ self.tables[j]
            out[j] = (above[j] * lam[j] / total).transpose(1, 0, 2)
        return out


def entropy_bits(p: np.ndarray) -> np.ndarray:
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(-1)


def information_gain(tables) -> np.ndarray:
    """Expected drop in the entropy of the level from learning input j, in bits, [n, input]."""
    out = []
    for t in tables:
        flat = t.reshape(len(t), -1)
        out.append(entropy_bits(t.sum(2)) + entropy_bits(t.sum(1)) - entropy_bits(flat))
    return np.stack(out, 1)


# --- ways of choosing ---------------------------------------------------------------------------------
# Each takes (item tables, asked so far [n, input], turn) and returns one input per visit.
def _best(score, asked):
    return np.where(asked, -np.inf, score).argmax(1)


def choose_information(tables, asked, turn):
    return _best(information_gain(tables), asked)


def choose_entropy(tables, asked, turn):
    return _best(np.stack([entropy_bits(t.sum(1)) for t in tables], 1), asked)


def fixed(order):
    choose = lambda tables, asked, turn: np.full(len(asked), order[turn])
    choose.needs_tables = False
    return choose


def per_visit(orders):
    choose = lambda tables, asked, turn: orders[:, turn]
    choose.needs_tables = False
    return choose


def uniform_orders(n: int, known: int, inputs: int, rng) -> np.ndarray:
    """A separate random order of the askable inputs for every visit."""
    return known + rng.random((n, inputs - known)).argsort(1)


@dataclass
class Interviews:
    posterior: np.ndarray  # [turn 0..T, n, level]
    asked: np.ndarray      # [T, n], input numbers


def interview(inf: Inference, X, known: int, choose, turns: int) -> Interviews:
    """Reveal one item per turn. The first ``known`` inputs are given. X holds what was recorded.

    An item that was not recorded stays -1 in the evidence: the turn is spent, the posterior does not move.
    """
    rows = np.arange(len(X))
    E = np.full_like(X, -1)
    E[:, :known] = X[:, :known]
    asked = np.zeros(X.shape, bool)
    asked[:, :known] = True
    post, log = [inf.posterior(E)], []
    for t in range(turns):
        tables = inf.item_tables(E) if getattr(choose, "needs_tables", True) else None
        j = choose(tables, asked, t)
        E[rows, j] = X[rows, j]
        asked[rows, j] = True
        log.append(j)
        post.append(inf.posterior(E))
    return Interviews(np.stack(post), np.stack(log))


def learn_order(inf: Inference, X, y, known: int, turns: int) -> list[int]:
    """One order for everybody: add the item that lowers training log loss the most, again and again."""
    rows = np.arange(len(X))
    E = np.full_like(X, -1)
    E[:, :known] = X[:, :known]
    order: list[int] = []
    for _ in range(turns):
        now, tables = inf.posterior(E)[rows, y], inf.item_tables(E)
        loss = np.full(X.shape[1], np.inf)
        for j in range(known, X.shape[1]):
            if j not in order:
                x = X[:, j]
                t = tables[j][rows, :, np.maximum(x, 0)]
                p = np.where(x >= 0, t[rows, y] / t.sum(1), now)
                loss[j] = -np.log(p).mean()
        j = int(loss.argmin())
        order.append(j)
        E[:, j] = X[:, j]
    return order


# --- metrics --------------------------------------------------------------------------------------------
def metrics(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict[str, float]:
    guess, top = p.argmax(1), p.max(1)
    right = guess == y
    f1 = []
    for k in range(N_LEVELS):
        denominator = (guess == k).sum() + (y == k).sum()
        f1.append(2 * (right & (y == k)).sum() / denominator if denominator else 0.0)
    b = np.minimum((top * bins).astype(int), bins - 1)
    gap = np.bincount(b, right - top, minlength=bins)
    return {
        "log_loss": float(-np.log(p[np.arange(len(y)), y]).mean()),
        "macro_f1": float(np.mean(f1)),
        "emergent_rated_lower": float((guess[y == EMERGENT] < EMERGENT).mean()),
        "calibration_error": float(np.abs(gap).sum() / len(y)),
        "entropy_bits": float(entropy_bits(p).mean()),
        "accuracy": float(right.mean()),
    }
