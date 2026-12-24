"""Exact inference by variable elimination with a min-fill ordering."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .network import BayesianNetwork, Factor, product


def min_fill_order(scopes, eliminate) -> list[str]:
    """Greedy elimination order adding the fewest fill-in edges at each step."""
    nbrs: dict[str, set[str]] = {}
    for scope in scopes:
        for v in scope:
            nbrs.setdefault(v, set()).update(set(scope) - {v})
    todo, order = set(eliminate), []
    while todo:
        def cost(v):
            fill = sum(b not in nbrs[a] for a, b in combinations(sorted(nbrs.get(v, ())), 2))
            return fill, len(nbrs.get(v, ())), v
        v = min(todo, key=cost)
        ns = nbrs.pop(v, set())
        for a in ns:
            nbrs[a] |= ns - {a}
            nbrs[a].discard(v)
        todo.remove(v)
        order.append(v)
    return order


def variable_elimination(bn: BayesianNetwork, query, evidence: dict[str, int] | None = None):
    """Return ``(P(query | evidence) as a Factor, log P(evidence))``."""
    query = (query,) if isinstance(query, str) else tuple(query)
    evidence = dict(evidence or {})
    if set(query) & set(evidence):
        raise ValueError("query variables cannot also be evidence")
    nodes = bn.relevant(set(query) | set(evidence))
    factors = [bn.factor(v).reduce(evidence) for v in nodes]
    hidden = [v for v in nodes if v not in evidence and v not in query]
    for v in min_fill_order([f.vars for f in factors], hidden):
        touching = [f for f in factors if v in f.vars]
        factors = [f for f in factors if v not in f.vars]
        factors.append(product(touching).marginalize(v))
    joint = product(factors).transpose(query)
    z = joint.table.sum()
    if z <= 0:
        raise ZeroDivisionError("evidence has probability zero under the model")
    return Factor(query, joint.table / z), float(np.log(z))
