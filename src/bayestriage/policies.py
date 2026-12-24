"""Question-selection policies and the interview loop.

A policy maps a batch of interview states to one unasked finding per patient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clinical import CHECKLIST, FINDINGS, RISKS, URGENCY
from .engine import LEVEL_OF, DiagnosticEngine, entropy_bits

J = len(FINDINGS)


@dataclass
class State:
    engine: DiagnosticEngine
    risks: np.ndarray    # [n, risk]
    answers: np.ndarray  # [n, finding], -1 = not asked
    core: np.ndarray     # exact normalised posterior over (condition, mechanisms)
    log_joint: np.ndarray
    turn: int
    rng: np.random.Generator


def _argmax_unasked(score: np.ndarray, answers: np.ndarray) -> np.ndarray:
    return np.where(answers < 0, score, -np.inf).argmax(1)


def eig(s: State):
    """Ask the question expected to tell us the most about the condition."""
    return _argmax_unasked(s.engine.information_gain(s.core), s.answers)


def eig_triage(s: State):
    """Ask the question expected to tell us the most about the triage level, not the diagnosis."""
    return _argmax_unasked(s.engine.information_gain(s.core, LEVEL_OF), s.answers)


def max_entropy(s: State):
    """Ask the question whose answer is least predictable. This ignores what the answer says about the condition."""
    p = s.engine.predictive(s.core)
    return _argmax_unasked(entropy_bits(np.stack([p, 1 - p], -1)), s.answers)


def random(s: State):
    return _argmax_unasked(s.rng.random(s.answers.shape), s.answers)


def fixed(order):
    ids = np.array([FINDINGS.index(f) for f in order])
    return lambda s: np.full(len(s.answers), ids[s.turn])


checklist = fixed(CHECKLIST)


def eig_mean_field(s: State):
    """EIG in which every posterior is mean-field.

    Read directly off a factorised q(D) q(Z), I(D; S_j) vanishes for every finding whose parents are
    mechanisms only. So the variational posterior is refitted for each hypothetical answer instead.
    The answer probability is approximated by the ELBO difference, renormalised over the two answers.
    """
    n = len(s.answers)
    e = s.engine
    hyp = np.stack([s.log_joint[:, None] + e._log0[None], s.log_joint[:, None] + e._log1[None]], 1)
    observed = e.observed_mechanisms(s.answers)[:, None, None] | e.has_parent[None, None]
    observed = np.broadcast_to(observed, (n, 2, *e.has_parent.shape)).reshape(-1, e.has_parent.shape[1])
    q, elbo = e.mean_field(hyp.reshape(-1, e.nd, e.nz), observed, restarts=0, max_sweeps=30, tol=1e-4)
    h, elbo = entropy_bits(q).reshape(n, 2, J), elbo.reshape(n, 2, J)
    w = np.exp(elbo - np.logaddexp(elbo[:, 0], elbo[:, 1])[:, None])
    return _argmax_unasked(-(w * h).sum(1), s.answers)


POLICIES = {"eig": eig, "eig_triage": eig_triage, "eig_mean_field": eig_mean_field,
            "max_entropy": max_entropy, "checklist": checklist, "random": random}


def static_eig_order(engine: DiagnosticEngine, risks, findings, turns: int) -> list[str]:
    """Best non-adaptive script, greedily: the question with the largest *average* EIG each turn."""
    answers, order = np.full(findings.shape, -1), []
    for _ in range(turns):
        core, _ = engine.normalize(engine.log_joint(risks, answers))
        gain = engine.information_gain(core).mean(0)
        gain[[FINDINGS.index(f) for f in order]] = -np.inf
        j = int(gain.argmax())
        order.append(FINDINGS[j])
        answers[:, j] = findings[:, j]
    return order


@dataclass
class Patients:
    risks: np.ndarray
    findings: np.ndarray
    condition: np.ndarray

    @classmethod
    def sample(cls, world, n: int, rng) -> "Patients":
        s = world.sample(n, rng)
        return cls(np.stack([s[r] for r in RISKS], 1), np.stack([s[f] for f in FINDINGS], 1), s["condition"])

    @property
    def urgency(self):
        return URGENCY[self.condition]

    def __len__(self):
        return len(self.condition)

    def __getitem__(self, i):
        return Patients(self.risks[i], self.findings[i], self.condition[i])


@dataclass
class Interviews:
    posterior: np.ndarray  # [turn 0..T, n, condition], exact
    questions: np.ndarray  # [T, n]
    answers: np.ndarray    # [turn 0..T, n, finding]


def interview(engine: DiagnosticEngine, patients: Patients, policy, turns: int, rng=None,
              chunk: int = 4000) -> Interviews:
    """Run the policy for ``turns`` questions. Evidence is always scored by the exact posterior."""
    rng = rng or np.random.default_rng(0)
    parts = []
    for start in range(0, len(patients), chunk):
        p = patients[slice(start, start + chunk)]
        answers = np.full(p.findings.shape, -1)
        lj = engine.log_joint(p.risks, answers)
        post, asked, hist = [], [], [answers.copy()]
        rows = np.arange(len(p))
        for t in range(turns):
            core, _ = engine.normalize(lj)
            post.append(core.sum(-1))
            j = policy(State(engine, p.risks, answers, core, lj, t, rng))
            a = p.findings[rows, j]
            answers[rows, j] = a
            lj = lj + np.where(a[:, None, None] == 1, engine._log1[j], engine._log0[j])
            asked.append(j)
            hist.append(answers.copy())
        post.append(engine.normalize(lj)[0].sum(-1))
        parts.append((np.stack(post), np.stack(asked), np.stack(hist)))
    return Interviews(*(np.concatenate(x, 1) for x in zip(*parts)))


def triage_decision(posterior: np.ndarray) -> np.ndarray:
    """Most probable triage level."""
    return (posterior @ LEVEL_OF).argmax(-1)
