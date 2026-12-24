"""Discrete factors and Bayesian networks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import numpy as np


@dataclass(frozen=True)
class Factor:
    """A non-negative table whose axes are named by ``vars``."""

    vars: tuple[str, ...]
    table: np.ndarray

    def __post_init__(self):
        if self.table.ndim != len(self.vars) or len(set(self.vars)) != len(self.vars):
            raise ValueError(f"axes {self.vars} do not match table of rank {self.table.ndim}")

    def __mul__(self, other: "Factor") -> "Factor":
        out = self.vars + tuple(v for v in other.vars if v not in self.vars)
        ix = {v: i for i, v in enumerate(out)}
        table = np.einsum(self.table, [ix[v] for v in self.vars],
                          other.table, [ix[v] for v in other.vars], [ix[v] for v in out])
        return Factor(out, table)

    def marginalize(self, drop) -> "Factor":
        drop = {drop} if isinstance(drop, str) else set(drop)
        axes = tuple(i for i, v in enumerate(self.vars) if v in drop)
        return Factor(tuple(v for v in self.vars if v not in drop), self.table.sum(axis=axes))

    def reduce(self, evidence: dict[str, int]) -> "Factor":
        """Condition on evidence by slicing (the evidence axes disappear)."""
        index = tuple(evidence[v] if v in evidence else slice(None) for v in self.vars)
        return Factor(tuple(v for v in self.vars if v not in evidence), np.asarray(self.table[index]))

    def transpose(self, order) -> "Factor":
        return Factor(tuple(order), self.table.transpose([self.vars.index(v) for v in order]))


def product(factors) -> Factor:
    return reduce(lambda a, b: a * b, factors, Factor((), np.array(1.0)))


class BayesianNetwork:
    """A DAG of discrete variables. ``cpds[v]`` has axes ``(*parents[v], v)``."""

    def __init__(self):
        self.parents: dict[str, tuple[str, ...]] = {}
        self.cpds: dict[str, np.ndarray] = {}

    def add(self, var: str, parents, cpd) -> None:
        """Nodes must be added parents-first, which makes insertion order topological."""
        parents, cpd = tuple(parents), np.asarray(cpd, dtype=float)
        if var in self.cpds:
            raise ValueError(f"duplicate variable {var!r}")
        missing = [p for p in parents if p not in self.cpds]
        if missing:
            raise ValueError(f"parents of {var!r} not yet defined: {missing}")
        if cpd.shape[:-1] != tuple(self.card(p) for p in parents):
            raise ValueError(f"CPD of {var!r} has shape {cpd.shape}, inconsistent with its parents")
        if np.any(cpd < 0) or not np.allclose(cpd.sum(-1), 1.0):
            raise ValueError(f"CPD of {var!r} is not a conditional distribution")
        self.parents[var], self.cpds[var] = parents, cpd

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(self.cpds)

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [(p, v) for v, ps in self.parents.items() for p in ps]

    def card(self, var: str) -> int:
        return self.cpds[var].shape[-1]

    def factor(self, var: str) -> Factor:
        return Factor(self.parents[var] + (var,), self.cpds[var])

    def relevant(self, keep) -> list[str]:
        """Ancestral closure of ``keep``. Everything outside it is barren and sums to one."""
        out, stack = set(), list(keep)
        while stack:
            v = stack.pop()
            if v not in out:
                out.add(v)
                stack.extend(self.parents[v])
        return [v for v in self.variables if v in out]

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Vectorised ancestral sampling."""
        out: dict[str, np.ndarray] = {}
        for v in self.variables:
            probs = np.broadcast_to(self.cpds[v][tuple(out[p] for p in self.parents[v])], (n, self.card(v)))
            out[v] = np.minimum((rng.random(n)[:, None] > probs.cumsum(1)).sum(1), self.card(v) - 1)
        return out

    def perturbed(self, sigma: float, rng: np.random.Generator) -> "BayesianNetwork":
        """Multiply every non-root CPD entry by exp(N(0, sigma^2)) and renormalise.

        Roots are untouched, so P(risk roots) is shared while the conditionals differ: the
        inference model becomes misspecified with respect to the returned "world".
        """
        out = BayesianNetwork()
        for v in self.variables:
            cpd = self.cpds[v]
            if self.parents[v]:
                cpd = cpd * np.exp(sigma * rng.standard_normal(cpd.shape))
                cpd = cpd / cpd.sum(-1, keepdims=True)
            out.add(v, self.parents[v], cpd)
        return out

    def with_root_marginals(self, marginals: dict[str, np.ndarray]) -> "BayesianNetwork":
        """Replace root marginals only: a pure covariate shift, P(Y | X) is unchanged."""
        out = BayesianNetwork()
        for v in self.variables:
            if v in marginals and self.parents[v]:
                raise ValueError(f"{v!r} is not a root")
            out.add(v, self.parents[v], marginals.get(v, self.cpds[v]))
        return out
