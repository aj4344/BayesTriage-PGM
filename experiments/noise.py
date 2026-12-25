"""Robustness of the simulated study to wrong answers.

Each yes/no answer is flipped with a fixed probability. The network does not know this and takes every answer
at face value. Patients are those of the matched setting, so probability 0 repeats the main benchmark.
"""

from __future__ import annotations

import numpy as np

from bayestriage import DiagnosticEngine, build_network
from bayestriage.policies import POLICIES, Patients, interview, triage_decision

from benchmark import N_PATIENTS, TURNS, rng_for

FLIP = (0.0, .05, .10, .20)
WAYS = ("eig", "eig_triage", "checklist")


def flip_answers(findings: np.ndarray, probability: float, u: np.ndarray) -> np.ndarray:
    """Flip where u < probability. Using the same u keeps the flips at 0.05 among those at 0.10."""
    return np.where(u < probability, 1 - findings, findings)


def noise_seed(seed: int) -> dict:
    model = build_network()
    engine = DiagnosticEngine(model)
    patients = Patients.sample(model, N_PATIENTS, rng_for(3, seed, 0))  # the matched cohort of benchmark.py
    u = rng_for(13, seed).random(patients.findings.shape)
    emergent = patients.urgency == 2
    out = {}
    for f in FLIP:
        heard = Patients(patients.risks, flip_answers(patients.findings, f, u), patients.condition)
        out[str(f)] = {}
        for k in WAYS:
            level = triage_decision(interview(engine, heard, POLICIES[k], TURNS).posterior)
            out[str(f)][k] = {"triage_accuracy": (level == patients.urgency).mean(1),
                              "missed_emergent": (level[:, emergent] < 2).mean(1)}
    return out
