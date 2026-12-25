"""Batched inference for many patients at once.

Given the risk factors, all findings are conditionally independent given the core clique
(condition, mechanisms). The exact posterior over that clique is therefore a table of
9 * 2^5 = 288 cells that each answer multiplies by one likelihood column. This is the junction-tree
form of what ``exact.variable_elimination`` computes; the tests check that they agree.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, xlogy

from .clinical import CONDITIONS, FINDINGS, MECHANISMS, RISKS, TRIAGE_LEVELS, URGENCY
from .network import BayesianNetwork, product

LEVEL_OF = np.eye(len(TRIAGE_LEVELS))[URGENCY]  # [condition, level] indicator


def entropy_bits(p: np.ndarray) -> np.ndarray:
    return -xlogy(p, p).sum(-1) / np.log(2)


def kl_bits(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) in bits along the last axis."""
    return (xlogy(p, p) - xlogy(p, q)).sum(-1) / np.log(2)


class DiagnosticEngine:
    """Compiled view of a network with the structure produced by ``clinical.build_network``."""

    def __init__(self, bn: BayesianNetwork):
        self.bn = bn
        core = ("condition", *MECHANISMS)
        self.shape = tuple(bn.card(v) for v in core)
        self.nd, self.nz = self.shape[0], int(np.prod(self.shape[1:]))
        self.log_risk = np.log(product(bn.factor(r) for r in RISKS).transpose(RISKS).table)
        cond = product(bn.factor(v) for v in core).transpose(RISKS + core).table
        self.log_core = np.log(cond.reshape(*cond.shape[:len(RISKS)], self.nd, self.nz))
        lik = []
        for f in FINDINGS:
            pa = bn.parents[f]
            if not set(pa) <= set(core):
                raise ValueError(f"{f!r} has parents outside the core clique")
            shape = tuple(bn.card(v) if v in pa else 1 for v in core)
            lik.append(np.broadcast_to(bn.cpds[f][..., 1].reshape(shape), self.shape).reshape(self.nd, self.nz))
        self.lik1 = np.stack(lik)  # [finding, condition, mechanism state] = P(finding = 1 | core)
        self._log1, self._log0 = np.log(self.lik1), np.log1p(-self.lik1)
        self.has_parent = np.array([[m in bn.parents[f] for m in MECHANISMS] for f in FINDINGS])

    # ---- exact ---------------------------------------------------------------------------------
    def log_joint(self, risks: np.ndarray, answers: np.ndarray) -> np.ndarray:
        """log p(core, risks, answers), shape [n, condition, mechanism state]. -1 = not asked."""
        r = tuple(np.asarray(risks).T)
        flat = (self._log1.reshape(len(FINDINGS), -1), self._log0.reshape(len(FINDINGS), -1))
        ll = (answers == 1).astype(float) @ flat[0] + (answers == 0).astype(float) @ flat[1]
        return self.log_core[r] + self.log_risk[r][:, None, None] + ll.reshape(-1, self.nd, self.nz)

    @staticmethod
    def normalize(log_joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_z = logsumexp(log_joint, axis=(1, 2))
        return np.exp(log_joint - log_z[:, None, None]), log_z

    def posterior(self, risks, answers) -> np.ndarray:
        """Exact P(condition | risks, answers)."""
        return self.normalize(self.log_joint(risks, answers))[0].sum(-1)

    def information_gain(self, core: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
        """I(T; S_j | observed) in bits for each finding j, from a normalised core posterior.

        ``target`` is a [condition, k] indicator that coarsens the condition; the default is the
        condition itself. With LEVEL_OF the information is about the triage level.
        """
        p_t = core.sum(-1)
        joint1 = np.einsum("ndz,jdz->njd", core, self.lik1, optimize=True)  # P(D, S_j = 1 | obs)
        if target is not None:
            p_t, joint1 = p_t @ target, joint1 @ target
        joint0 = np.maximum(p_t[:, None] - joint1, 0)
        p1, p0 = joint1.sum(-1), joint0.sum(-1)
        # information gain: add up p(t,s) * log( p(t,s) / (p(t) p(s)) ) over every level t and answer s
        nats = (xlogy(joint1, joint1) + xlogy(joint0, joint0)).sum(-1) \
            - xlogy(p1, p1) - xlogy(p0, p0) - xlogy(p_t, p_t).sum(-1)[:, None]
        return np.maximum(nats, 0) / np.log(2)

    def predictive(self, core: np.ndarray) -> np.ndarray:
        """P(S_j = 1 | observed)."""
        return np.einsum("ndz,jdz->nj", core, self.lik1, optimize=True)

    # ---- variational ---------------------------------------------------------------------------
    def observed_mechanisms(self, answers: np.ndarray) -> np.ndarray:
        """[n, mechanism]: does the mechanism have an answered child? If not, it is barren."""
        return (answers >= 0) @ self.has_parent

    def _prune(self, log_joint: np.ndarray, observed: np.ndarray) -> np.ndarray:
        """Sum out barren mechanisms exactly, keeping the table shape.

        The marginal is spread evenly over the summed axis (minus log 2). CAVI then sets that q_k to
        uniform, and its entropy log 2 restores the marginal, so the ELBO is the pruned network's.
        """
        x = log_joint.reshape(-1, *self.shape).copy()
        for k in range(observed.shape[1]):
            barren = ~observed[:, k]
            if barren.any():
                x[barren] = logsumexp(x[barren], axis=k + 2, keepdims=True) - np.log(2)
        return x

    def mean_field(self, log_joint: np.ndarray, observed: np.ndarray, restarts: int = 2, max_sweeps: int = 200,
                   tol: float = 1e-8, rng=None) -> tuple[np.ndarray, np.ndarray]:
        """Batched CAVI for q(D) prod_k q(Z_k) on the pruned network. Returns (q(D), ELBO in nats).

        ``observed`` comes from ``observed_mechanisms``.
        """
        return self._cavi(self._prune(log_joint, observed), restarts, max_sweeps, tol, rng)

    def structured(self, log_joint: np.ndarray, observed: np.ndarray, restarts: int = 1, max_sweeps: int = 200,
                   tol: float = 1e-8, rng=None) -> tuple[np.ndarray, np.ndarray]:
        """Structured family q(D) prod_k q(Z_k | D).

        For fixed d the inner problem is mean field over Z with optimum L_d, and the outer one is
        Each condition d gets its own best bound L_d; then q(d) is proportional to exp(L_d). See docs/THEORY.md, A4.
        """
        n = len(log_joint)
        per_d = self._prune(log_joint, observed).reshape(n * self.nd, *self.shape[1:])
        elbo_d = self._cavi(per_d, restarts, max_sweeps, tol, rng)[1].reshape(n, self.nd)
        elbo = logsumexp(elbo_d, axis=1)
        return np.exp(elbo_d - elbo[:, None]), elbo

    @staticmethod
    def _cavi(log_p: np.ndarray, restarts, max_sweeps, tol, rng):
        rng = rng or np.random.default_rng(0)
        n, dims = len(log_p), log_p.shape[1:]
        k = len(dims)

        def expected(q, x, keep=None):
            """Contract x[n, dims...] with every q_i except q_keep."""
            for i in reversed(range(k)):  # trailing axes first, so earlier axis numbers stay valid
                if i != keep:
                    shape = [len(x)] + [1] * (x.ndim - 1)
                    shape[i + 1] = -1
                    x = (x * q[i].reshape(shape)).sum(i + 1)
            return x

        best_q, best = np.zeros((n, dims[0])), np.full(n, -np.inf)
        for r in range(restarts + 1):
            q = [np.full((n, d), 1 / d) if r == 0 else rng.dirichlet(np.ones(d), n) for d in dims]
            elbo = np.full(n, -np.inf)
            live = np.arange(n)
            for _ in range(max_sweeps):
                ql, x = [qi[live] for qi in q], log_p[live]
                for i in range(k):
                    s = expected(ql, x, i)
                    norm = logsumexp(s, axis=1)
                    ql[i] = np.exp(s - norm[:, None])
                # After updating the last block, E[log p] + H(q_last) = log-normaliser of that update.
                new = norm - sum(xlogy(qi, qi).sum(1) for qi in ql[:-1])
                for i in range(k):
                    q[i][live] = ql[i]
                moving = new - elbo[live] > tol
                elbo[live] = new
                live = live[moving]
                if not len(live):
                    break
            better = elbo > best
            best[better], best_q[better] = elbo[better], q[0][better]
        return best_q, best
