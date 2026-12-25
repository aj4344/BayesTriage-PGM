"""Random splits. The study splits by hospital; splits by visit exist only to show what that would hide."""

from __future__ import annotations

import numpy as np

SHARES = {"train": .5, "validation": .1, "calibration": .2, "test": .2}


def _cut(units: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    order = np.random.default_rng(seed).permutation(units)
    sizes = [round(SHARES[k] * len(units)) for k in ("train", "validation", "calibration")]
    return dict(zip(SHARES, np.split(order, np.cumsum(sizes))))


def by_hospital(hospital: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Row numbers of each part. Every visit of a hospital lands in the same part."""
    return {k: np.flatnonzero(np.isin(hospital, codes)) for k, codes in _cut(np.unique(hospital), seed).items()}


def by_visit(n: int, seed: int) -> dict[str, np.ndarray]:
    return {k: np.sort(rows) for k, rows in _cut(np.arange(n), seed).items()}
