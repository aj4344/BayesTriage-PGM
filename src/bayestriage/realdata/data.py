"""Load NHAMCS 2022 emergency visits and turn them into category codes.

Every rule here is fixed in docs/PROTOCOL.md. A value that was not recorded is coded -1. Nothing is filled in.
The raw file is not in the repository; experiments/download_nhamcs.py fetches it.

Labels are the triage level a nurse assigned, which is not the same as how urgent the visit really was.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[3] / "data" / "nhamcs" / "ed2022-stata.dta"
MISSING = -1
LEVEL_NAMES = ["routine", "urgent", "emergent"]        # same order as the simulated study

# --- which raw columns may be used, and for what -----------------------------------------------------
HISTORY = {  # item name -> codebook checkboxes (chart history, items 61-82)
    "alcohol": ["ETOHAB"], "dementia": ["ALZHD"], "asthma": ["ASTHMA"], "cancer": ["CANCER"],
    "stroke_tia": ["CEBVD"], "kidney_disease": ["CKD"], "copd": ["COPD"], "chf": ["CHF"],
    "coronary_disease": ["CAD"], "depression": ["DEPRN"], "diabetes": ["DIABTYP1", "DIABTYP2", "DIABTYP0"],
    "esrd": ["ESRD"], "clot_history": ["HPE"], "hiv": ["EDHIV"], "high_lipids": ["HYPLIPID"],
    "hypertension": ["HTN"], "obesity": ["OBESITY"], "sleep_apnoea": ["OSA"], "osteoporosis": ["OSTPRSIS"],
    "substance_use": ["SUBSTAB"],
}
HISTORY_COLUMNS = [c for cols in HISTORY.values() for c in cols]
ALLOWED_COLUMNS = ["AGE", "ARREMS", "RFV1", "RFV2", "RESPR", "POPCT", "BPSYS", "PULSE", "TEMPF",
                   "PAINSCALE", "SEEN72", "NOCHRON", *HISTORY_COLUMNS]
COHORT_COLUMNS = ["IMMEDR", "AGE", "AGEFL", "HOSPCODE"]  # for the label, the flow and the splits only

# --- categories -------------------------------------------------------------------------------------
KNOWN = ["age", "ambulance", "reason"]
CORE_ITEMS = ["resp_rate", "spo2", "sbp", "pulse", "temp", "pain", "seen72", "second_reason"]
HISTORY_ITEMS = list(HISTORY)

# Reason-for-visit modules from the codebook (Appendix II, summary of codes), on the 4-digit code.
REASON_RANGES = [
    ("General symptoms", [(1001, 1099)]), ("Psychological and mental symptoms", [(1100, 1199)]),
    ("Nervous system symptoms", [(1200, 1259)]), ("Cardiovascular and lymphatic symptoms", [(1260, 1299)]),
    ("Eye and ear symptoms", [(1300, 1399)]), ("Respiratory symptoms", [(1400, 1499)]),
    ("Digestive symptoms", [(1500, 1639)]), ("Genitourinary symptoms", [(1640, 1829)]),
    ("Skin, nail and hair symptoms", [(1830, 1899)]), ("Musculoskeletal symptoms", [(1900, 1999)]),
    ("Disease module", [(2001, 2999)]), ("Injuries and adverse effects", [(5001, 5999)]),
    ("Other", []),  # screening, treatment, test results, administrative, uncodable, blank
]

# Upper edge of every band but the last. Vital signs use the NEWS2 cut-points; pain is not part of NEWS2.
BANDS = {
    "resp_rate": ("RESPR", [8, 11, 20, 24], ["<=8", "9-11", "12-20", "21-24", ">=25"]),
    "spo2": ("POPCT", [91, 93, 95], ["<=91", "92-93", "94-95", ">=96"]),
    "sbp": ("BPSYS", [90, 100, 110, 219], ["<=90", "91-100", "101-110", "111-219", ">=220"]),
    "pulse": ("PULSE", [40, 50, 90, 110, 130], ["<=40", "41-50", "51-90", "91-110", "111-130", ">=131"]),
    "temp": ("TEMPF", [35.0, 36.0, 38.0, 39.0], ["<=35.0", "35.1-36.0", "36.1-38.0", "38.1-39.0", ">=39.1"]),
    "pain": ("PAINSCALE", [0, 3, 6], ["0", "1-3", "4-6", "7-10"]),
}
DOPPLER = 998  # PULSE only: the pulse was found by Doppler, so no heart rate was recorded

LEVELS: dict[str, list[str]] = {
    "age": ["18-24", "25-44", "45-64", "65-74", "75+"],
    "ambulance": ["yes", "no"],
    "reason": [name for name, _ in REASON_RANGES],
    **{name: labels for name, (_, _, labels) in BANDS.items()},
    "seen72": ["yes", "no"],
    "second_reason": ["yes", "no"],
    **{name: ["yes", "no"] for name in HISTORY_ITEMS},
}


# --- encoding ---------------------------------------------------------------------------------------
def fahrenheit_tenths_to_celsius(tempf: np.ndarray) -> np.ndarray:
    """986 means 98.6 F. Returns Celsius rounded to one decimal, halves upward, as the bands are written."""
    celsius = (np.asarray(tempf, float) / 10 - 32) * 5 / 9
    return np.floor(celsius * 10 + .5) / 10


def _banded(values: np.ndarray, edges: list, recorded: np.ndarray) -> np.ndarray:
    return np.where(recorded, np.searchsorted(edges, values, side="left"), MISSING)


def _yes_no(values: np.ndarray) -> np.ndarray:
    """File coding 1 = yes, 2 = no; anything else is blank or unknown."""
    return np.select([values == 1, values == 2], [0, 1], MISSING)


def _reason_group(rfv: np.ndarray) -> np.ndarray:
    code = np.where(rfv > 0, rfv // 10, -1)
    out = np.full(len(code), len(REASON_RANGES) - 1)
    for i, (_, ranges) in enumerate(REASON_RANGES):
        for lo, hi in ranges:
            out[(code >= lo) & (code <= hi)] = i
    return out


def encode(raw: pd.DataFrame) -> pd.DataFrame:
    """Category codes for the allowed inputs only. Columns: KNOWN, then CORE_ITEMS, then HISTORY_ITEMS."""
    r = raw[ALLOWED_COLUMNS]
    out = {
        "age": np.searchsorted([24, 44, 64, 74], r.AGE.to_numpy(int), side="left"),
        "ambulance": _yes_no(r.ARREMS.to_numpy()),
        "reason": _reason_group(r.RFV1.to_numpy(np.int64)),
    }
    for name, (column, edges, _) in BANDS.items():
        v = r[column].to_numpy(float)
        recorded = v >= 0
        if column == "PULSE":
            recorded &= v != DOPPLER
        if column == "TEMPF":
            v = fahrenheit_tenths_to_celsius(v)
        out[name] = _banded(v, edges, recorded)
    out["seen72"] = _yes_no(r.SEEN72.to_numpy())
    out["second_reason"] = np.where(r.RFV2.to_numpy() > 0, 0, 1)  # "a second reason was written down"
    blank = r.NOCHRON.to_numpy() == 2  # the whole history item was left empty
    for name, columns in HISTORY.items():
        ticked = (r[columns].to_numpy() == 1).any(1)
        out[name] = np.where(blank, MISSING, np.where(ticked, 0, 1))
    return pd.DataFrame(out, index=raw.index).astype(np.int8)


# --- cohort -----------------------------------------------------------------------------------------
def labels(raw: pd.DataFrame) -> np.ndarray:
    """0 routine (levels 4, 5), 1 urgent (3), 2 emergent (1, 2), as assigned by the triage nurse."""
    levels = raw.IMMEDR.to_numpy()
    if not np.isin(levels, [1, 2, 3, 4, 5]).all():
        raise ValueError("labels() needs rows with a triage level of 1 to 5; use cohort() first")
    return np.array([2, 2, 1, 0, 0])[levels - 1]


def cohort(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int, int]]]:
    """The analysis sample and the flow table: (step, visits left, visits removed at this step)."""
    flow = [("All visits", len(raw), 0)]
    kept = raw
    for step, drop in [
        ("Triage level blank", lambda d: d.IMMEDR == -9),
        ("Triage level unknown", lambda d: d.IMMEDR == -8),
        ("No triage reported", lambda d: d.IMMEDR == 0),
        ("Department does not do nursing triage", lambda d: d.IMMEDR == 7),
        ("Age imputed", lambda d: d.AGEFL == -9),
        ("Under 18", lambda d: d.AGE < 18),
    ]:
        out = drop(kept)
        kept = kept[~out]
        flow.append((step, len(kept), int(out.sum())))
    return kept, flow


def load(path: Path = DATA_FILE) -> pd.DataFrame:
    """The raw file, with its own integer codes."""
    columns = sorted(set(ALLOWED_COLUMNS + COHORT_COLUMNS + ["TOTCHRON"]))
    return pd.read_stata(path, columns=columns, convert_categoricals=False)
