"""Mean-field variational inference on an arbitrary discrete Bayesian network.

The unknown nodes are treated as independent: q(z) = q_1(z_1) * q_2(z_2) * ...

We raise the evidence lower bound (ELBO), which is  average log p(x, z)  minus  average log q(z),
with both averages taken under q. One factor is updated at a time: the new q_i(z_i) is proportional to
exp(average of log p(x, z) over all the other factors). See docs/THEORY.md, sections A2 and A3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp, xlogy

from .network import BayesianNetwork, Factor


@dataclass
class MeanFieldResult:
    q: dict[str, np.ndarray]
    elbo: float
    trace: list[float] = field(default_factory=list)  # ELBO after each full sweep
    converged: bool = False


def _expected_log(f: Factor, q: dict[str, np.ndarray], keep: str | None = None) -> np.ndarray:
    """Average of log f under q, over every variable of ``f`` except ``keep``."""
    args = [f.table, list(range(len(f.vars)))]
    for i, v in enumerate(f.vars):
        if v != keep:
            args += [q[v], [i]]
    return np.einsum(*args, [f.vars.index(keep)] if keep else [])


def mean_field(bn: BayesianNetwork, evidence: dict[str, int], restarts: int = 4, max_sweeps: int = 500,
               tol: float = 1e-10, prune: bool = True, targets=(), rng=None) -> MeanFieldResult:
    """Best of a uniform start and ``restarts`` random starts, by ELBO.

    ``prune`` removes barren nodes (unobserved, no observed or target descendant) first. That is
    exact, and it tightens the bound: a barren leaf kept in q still costs KL, because its factor
    q(s) cannot depend on its parents.
    """
    rng = rng or np.random.default_rng(0)
    nodes = bn.relevant(set(evidence) | set(targets)) if prune else list(bn.variables)
    if any(np.any(bn.cpds[v] <= 0) for v in nodes):
        raise ValueError("mean field needs strictly positive CPDs")
    logf = [Factor(g.vars, np.log(g.table)) for g in (bn.factor(v).reduce(evidence) for v in nodes)]
    hidden = [v for v in nodes if v not in evidence]
    touching = {v: [f for f in logf if v in f.vars] for v in hidden}

    def elbo(q):
        return float(sum(_expected_log(f, q) for f in logf) - sum(xlogy(q[v], q[v]).sum() for v in hidden))

    best = None
    for r in range(restarts + 1):
        q = {v: np.full(bn.card(v), 1 / bn.card(v)) if r == 0 else rng.dirichlet(np.ones(bn.card(v)))
             for v in hidden}
        trace, converged = [elbo(q)], False
        for _ in range(max_sweeps):
            for v in hidden:
                score = sum(_expected_log(f, q, v) for f in touching[v])
                q[v] = np.exp(score - logsumexp(score))
            trace.append(elbo(q))
            if trace[-1] - trace[-2] < tol:
                converged = True
                break
        if best is None or trace[-1] > best.elbo:
            best = MeanFieldResult(q, trace[-1], trace, converged)
    return best
