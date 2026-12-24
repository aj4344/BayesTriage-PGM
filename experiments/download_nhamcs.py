"""Fetch the NHAMCS 2022 emergency department file and check it against the expected counts.

    python experiments/download_nhamcs.py

Writes the raw file to data/nhamcs/ (git-ignored) and aggregate counts to results/real/data_checks.json.
To use a copy you already have, put ed2022-stata.dta or ed2022-stata.zip in data/nhamcs/ first.

Terms (https://www.cdc.gov/nchs/policy/data-user-agreement.html): statistical analysis and reporting only;
no attempt to identify any person or hospital; no linking with identifiable data.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from bayestriage.realdata import data as D

ROOT = Path(__file__).resolve().parents[1]
URL = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/dataset_documentation/nhamcs/stata/ed2022-stata.zip"
ZIP_SHA256 = "aa32e635ef9564b1c8e03cea16c87ec2ed02e9a928d22a257df18100a38ad683"
OUT = ROOT / "results" / "real" / "data_checks.json"


def fetch() -> None:
    folder = D.DATA_FILE.parent
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "ed2022-stata.zip"
    if D.DATA_FILE.exists():
        return
    if not archive.exists():
        print(f"downloading {URL}")
        try:
            urllib.request.urlretrieve(URL, archive)
        except OSError as e:
            sys.exit(f"Download failed ({e}). Download the file by hand from\n  {URL}\nand put it in {folder}.")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        sys.exit(f"{archive} is not the file this study was run on (sha256 {digest}).")
    with zipfile.ZipFile(archive) as z:
        z.extract(D.DATA_FILE.name, folder)


def checks(raw: pd.DataFrame) -> dict:
    valid = raw[raw.IMMEDR.between(1, 5)]
    kept, flow = D.cohort(raw)
    share = lambda x: round(100 * float(x.mean()), 1)
    facts = {
        "visits": len(raw),
        "visits_with_triage_level": len(valid),
        "hospitals_with_triage_level": int(valid.HOSPCODE.nunique()),
        "visits_by_level_1_to_5": [int((valid.IMMEDR == k).sum()) for k in range(1, 6)],
        "excluded_triage_codes": {str(k): int((raw.IMMEDR == k).sum()) for k in (-9, -8, 0, 7)},
        "pain_not_recorded_percent_all_visits": share(raw.PAINSCALE < 0),
        "temperature_recorded_range": [int(raw.TEMPF[raw.TEMPF >= 0].min()), int(raw.TEMPF.max())],
        "pulse_998_all_visits": int((raw.PULSE == 998).sum()),
        "age_imputed_all_visits": int((raw.AGEFL == -9).sum()),
    }
    final = {
        "visits": len(kept),
        "hospitals": int(kept.HOSPCODE.nunique()),
        "visits_by_label": dict(zip(D.LEVEL_NAMES, [int((D.labels(kept) == k).sum()) for k in range(3)])),
    }
    X = D.encode(kept)
    missing = {c: share(X[c] == D.MISSING) for c in X}
    reasons = {name: int((X.reason == i).sum()) for i, name in enumerate(D.LEVELS["reason"])}
    return {"source": URL, "zip_sha256": ZIP_SHA256, "facts": facts, "flow": flow, "analysis_sample": final,
            "not_recorded_percent": missing, "reason_groups": reasons}


EXPECTED = {
    "visits": 16025, "visits_with_triage_level": 10207, "hospitals_with_triage_level": 147,
    "visits_by_level_1_to_5": [139, 1595, 5340, 2826, 307],
}


def main() -> None:
    fetch()
    raw = D.load()
    report = checks(raw)
    wrong = {k: (report["facts"][k], v) for k, v in EXPECTED.items() if report["facts"][k] != v}
    if wrong:
        sys.exit(f"Counts differ from the codebook (found, expected): {wrong}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["facts"]))
    for step, left, removed in report["flow"]:
        print(f"{step:42s} {left:6d}  (-{removed})")
    print(f"analysis sample: {report['analysis_sample']}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
