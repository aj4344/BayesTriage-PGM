"""Preparation of the NHAMCS records. The rows below are written by hand to exercise the parsing rules;
they are test fixtures, never study data."""

import numpy as np
import pandas as pd
import pytest

from bayestriage.realdata import data as D


def visit(**changes) -> pd.DataFrame:
    """One raw row in the file's own coding, with unremarkable values."""
    row = dict(IMMEDR=3, AGE=40, AGEFL=0, HOSPCODE=7, ARREMS=2, RFV1=10501, RFV2=-9, RESPR=16,
               POPCT=98, BPSYS=120, PULSE=80, TEMPF=986, PAINSCALE=4, SEEN72=2, NOCHRON=1)
    row.update({box: 0 for box in D.HISTORY_COLUMNS})
    row.update(changes)
    return pd.DataFrame([row])


def code(name: str, **changes) -> int:
    X = D.encode(visit(**changes))
    return int(X[name].iloc[0])


def level(name: str, **changes) -> str:
    c = code(name, **changes)
    return "not recorded" if c == -1 else D.LEVELS[name][c]


@pytest.mark.parametrize("name,column", [("resp_rate", "RESPR"), ("spo2", "POPCT"), ("sbp", "BPSYS"),
                                         ("pulse", "PULSE"), ("temp", "TEMPF"), ("pain", "PAINSCALE")])
def test_blank_and_unknown_are_not_recorded(name, column):
    for special in (-9, -8):
        assert level(name, **{column: special}) == "not recorded"


def test_doppler_pulse_is_not_a_heart_rate():
    assert level("pulse", PULSE=998) == "not recorded"


def test_temperature_has_an_implied_decimal_and_998_is_a_real_reading():
    assert D.fahrenheit_tenths_to_celsius(np.array([986]))[0] == 37.0
    assert level("temp", TEMPF=998) == "36.1-38.0"      # 99.8 F = 37.7 C
    assert level("temp", TEMPF=1004) == "36.1-38.0"     # 38.0 C exactly
    assert level("temp", TEMPF=1006) == "38.1-39.0"     # 38.1 C
    assert level("temp", TEMPF=968) == "35.1-36.0"      # 36.0 C
    assert level("temp", TEMPF=1023) == ">=39.1"


@pytest.mark.parametrize("name,column,cases", [
    ("resp_rate", "RESPR", {8: "<=8", 9: "9-11", 11: "9-11", 12: "12-20", 20: "12-20", 21: "21-24", 25: ">=25"}),
    ("spo2", "POPCT", {0: "<=91", 91: "<=91", 92: "92-93", 94: "94-95", 96: ">=96"}),
    ("sbp", "BPSYS", {90: "<=90", 91: "91-100", 101: "101-110", 111: "111-219", 219: "111-219", 220: ">=220"}),
    ("pulse", "PULSE", {40: "<=40", 41: "41-50", 51: "51-90", 91: "91-110", 111: "111-130", 131: ">=131"}),
    ("pain", "PAINSCALE", {0: "0", 1: "1-3", 3: "1-3", 4: "4-6", 7: "7-10", 10: "7-10"}),
])
def test_band_edges(name, column, cases):
    for value, band in cases.items():
        assert level(name, **{column: value}) == band, (column, value)


def test_known_at_start_and_yes_no_items():
    assert [level("age", AGE=a) for a in (18, 24, 25, 45, 65, 75, 94)] == \
        ["18-24", "18-24", "25-44", "45-64", "65-74", "75+", "75+"]
    assert [level("ambulance", ARREMS=v) for v in (1, 2, -9, -8)] == ["yes", "no", "not recorded", "not recorded"]
    assert [level("seen72", SEEN72=v) for v in (1, 2, -9, -8)] == ["yes", "no", "not recorded", "not recorded"]
    assert level("second_reason", RFV2=-9) == "no" and level("second_reason", RFV2=15450) == "yes"


def test_reason_for_visit_groups_follow_codebook_modules():
    cases = {10501: "General symptoms", 14150: "Respiratory symptoms", 15450: "Digestive symptoms",
             19000: "Musculoskeletal symptoms", 26000: "Disease module", 50010: "Injuries and adverse effects",
             59300: "Injuries and adverse effects", 71000: "Other", 89900: "Other", -9: "Other"}
    for rfv, group in cases.items():
        assert level("reason", RFV1=rfv) == group, rfv


def test_history_is_not_recorded_when_the_whole_item_is_blank():
    assert level("chf", CHF=1, NOCHRON=0) == "yes"
    assert level("chf", NOCHRON=1) == "no"
    assert level("chf", NOCHRON=2) == "not recorded"
    assert level("diabetes", DIABTYP2=1, NOCHRON=0) == "yes"


def test_labels_are_the_nurse_levels_grouped():
    assert [int(D.labels(visit(IMMEDR=v))[0]) for v in (1, 2, 3, 4, 5)] == [2, 2, 1, 0, 0]
    for excluded in (-9, -8, 0, 7):
        with pytest.raises(ValueError):
            D.labels(visit(IMMEDR=excluded))


def test_cohort_flow_counts_each_exclusion():
    raw = pd.concat([visit(), visit(IMMEDR=-8), visit(IMMEDR=7), visit(AGEFL=-9), visit(AGE=12), visit(IMMEDR=1)])
    kept, flow = D.cohort(raw)
    assert len(kept) == 2
    assert [(step, n) for step, n, _ in flow] == [
        ("All visits", 6), ("Triage level blank", 6), ("Triage level unknown", 5), ("No triage reported", 5),
        ("Department does not do nursing triage", 4), ("Age imputed", 3), ("Under 18", 2)]
    assert [removed for _, _, removed in flow] == [0, 0, 1, 0, 1, 1, 1]


def test_only_allowed_columns_can_change_what_the_model_sees():
    """Scramble every column that is not on the allow list, including the label and the hospital."""
    forbidden = ["IMMEDR", "HOSPCODE", "INJURY", "DIAG1", "WAITTIME", "LOV", "ADMITHOS", "NUMMED", "CBC",
                 "PATWT", "BPDIAS", "SEX"]
    a = visit(**{c: 1 for c in forbidden if c != "IMMEDR"}, IMMEDR=3)
    b = visit(**{c: 2 for c in forbidden if c != "IMMEDR"}, IMMEDR=1, AGEFL=1)
    pd.testing.assert_frame_equal(D.encode(a), D.encode(b))
    assert not set(forbidden) & set(D.ALLOWED_COLUMNS)


def test_encoding_covers_every_item_and_stays_in_range():
    X = D.encode(visit())
    assert list(X.columns) == D.KNOWN + D.CORE_ITEMS + D.HISTORY_ITEMS
    assert len(D.KNOWN) == 3 and len(D.CORE_ITEMS) == 8 and len(D.HISTORY_ITEMS) == 20
    assert 10 <= len(D.LEVELS["reason"]) <= 15
    assert all(-1 <= int(X[c].iloc[0]) < len(D.LEVELS[c]) for c in X)
