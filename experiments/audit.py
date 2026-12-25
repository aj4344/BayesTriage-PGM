"""Check that every number in README.md and report/report.tex comes from results/.

    python experiments/audit.py

README.md is written by hand. CLAIMS repeats each of its result statements with the number replaced by a result
key. The key is looked up in the same table that feeds the report, which experiments/render.py builds from
results/summary.json, results/noise.json, results/real/summary.json and results/real/data_checks.json. The filled-in
statement must appear in the README word for word. Any number left over must be part of a phrase in DESIGN, the
list of settings and names that are not results.

report.tex reads its results with \\res{key}. The audit checks that every key exists, that the committed files in
report/generated/ match results/, and that every number typed directly in the text is in REPORT_DESIGN.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import render

ROOT = Path(__file__).resolve().parents[1]
CP = "real/cp/hospital/information_gain@3"


def _row(label, a, b):
    return f"| {label} | {{{a}/pm}} | {{{b}/pm}} |"


def _real(label, key):
    return _row(label, f"real/{key[0]}/log_loss{key[1]}", f"real/{key[0]}/emergent_rated_lower{key[1]}")


def _simulated(label, key):
    return _row(label, f"matched/{key}/acc/5", f"matched/{key}/H/5")


CLAIMS = [
    "{real/n} adult visits to {real/hospitals} US hospitals",
    "EIG minus that of a learned fixed order is {real/primary} (lower is better)",
    "The middle 95% of {real/splits} hospital splits runs from {real/primary/range}.",
    "falls from {real/tan/information_gain/entropy_bits/0} to {real/tan/all_items/entropy_bits} bits while its log loss "
    "rises from {real/tan/information_gain/log_loss/0} to {real/tan/all_items/log_loss}.",
    "Logistic regression ({real/logistic/log_loss}) and naive Bayes ({real/naive_bayes/all_items/log_loss}) both predict better",
    "too low for {real/missed_pct}% of emergent patients",
    "give {matched/eig_triage/acc/5} triage accuracy, against {matched/random/acc/5} for random questions",
    "EIG rates {noise/0.2/eig_triage/missed_pct}% of emergent patients too low ({noise/0.2/eig/missed_pct}% when it targets "
    "the condition), and a fixed red-flag checklist only {noise/0.2/checklist/missed_pct}%",
    "from the exact posterior is {mean_field/klqp/5} bits",
    "reduces this to {structured/klqp/5} bits",
    "over {real/splits} hospital splits (real), {cfg/seeds} seeds of {cfg/patients} patients (simulated), or {cfg/draws} "
    "calibration sets",
    _row("Majority class", "real/majority/log_loss", "real/majority/emergent_rated_lower"),
    _real("TAN, EIG", ("tan/information_gain", "/3")),
    _real("TAN, learned fixed order", ("tan/learned_order", "/3")),
    _real("TAN, random order", ("tan/random_order", "/3")),
    _real("Naive Bayes, EIG", ("naive_bayes/information_gain", "/3")),
    _real("TAN", ("tan/all_items", "")),
    _real("Naive Bayes", ("naive_bayes/all_items", "")),
    _real("Logistic regression", ("logistic", "")),
    _simulated("EIG on the triage level", "eig_triage"),
    _simulated("EIG on the condition", "eig"),
    _simulated("Red-flag checklist", "checklist"),
    _simulated("Random questions", "random"),
    _row("Mean field", "mean_field/klqp/5", "mean_field/H/5"),
    _row("Structured variational", "structured/klqp/5", "structured/H/5"),
    _row("Real, one threshold", f"{CP}/marginal/coverage", f"{CP}/marginal/coverage_emergent"),
    _row("Real, one threshold per level", f"{CP}/mondrian/coverage", f"{CP}/mondrian/coverage_emergent"),
    _row("Simulated, one threshold", "cp/lac/cov", "cp/lac/ad"),
    _row("Simulated, one threshold per condition", "cp/mondrian/cov", "cp/mondrian/ad"),
    f"hold {{{CP}/mondrian/size}} of the 3 levels",
    "at α = 0.02 holds the average under-triage loss at {crc/0.02/under/pm}, yet {crc/0.02/missed_emergent/pm} of emergent patients",
    "The pain score is missing for {real/pain_missing}% of the sample",
    "cover aortic dissection {adcov/eig@3} of the time under EIG on the condition, against {adcov/checklist@3} under the checklist",
    "At drift strengths 0.5, 1 and 2 it falls to {drift/0.5}, {drift/1.0} and {drift/2.0}.",
    "valid sets hold {support/size_infinite} of 9 conditions",
]

# Numbers that are settings, names or dates, not results.
DESIGN = [
    "NHAMCS 2022", "36-variable", "(4 pages)", "3 questions", "3 EIG questions", "8 questions", "5 questions", "all 8 items",
    "If 20% of answers", "target 0.90", "middle 95%", "emergent (1 and 2), urgent (3) or routine (4 and 5)", "last 72 hours",
    "NEWS2 Scale 1", "training (50%), validation (10%), calibration (20%) and test (20%)", "24 yes/no findings",
]
REPORT_DESIGN = [
    r"middle 95\%", "24 yes/no findings", "NHAMCS 2022", "(levels 4 and 5)", "urgent (3)", "emergent (1 and 2)", "last 72 hours",
    "NEWS2", r"training (50\%), validation (10\%), calibration (20\%) and test (20\%)", "20 medical-history items",
    r"When 20\% of answers", "of the 3 levels", r"$\alpha=0.02$", "log-scales 0.5, 1 and 2", "of 9 labels",
    r"Coverage of 90\% prediction sets", r"$\pm1$ std", r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
    r"\multicolumn{3}{c}", "Macro-F1", "& 5 questions & 3 questions & 5 questions & 7 questions & 5 questions", r"X_1,X_2,\dots", "(n+1)",
    r"1-\alpha", r"n{+}1{-}k",
]


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def plain(value: str) -> str:
    """A LaTeX macro value as it is written in Markdown."""
    value = re.sub(r"\\ensuremath\{([^}]*)\}", r"\1", value).replace("\\pm", "±")
    return re.sub(r"-(?=\d)", "−", value)


def leftovers(text: str, phrases) -> list[str]:
    """Numbers that remain, with their surroundings, once all accepted phrases are blanked out."""
    for p in sorted(phrases, key=len, reverse=True):
        text = re.sub(r"(?<![\d.])" + re.escape(p) + r"(?!\d|\.\d)", lambda m: "~" * len(m[0]), text)
    return [text[max(0, m.start() - 35):m.end() + 25] for m in re.finditer(r"\d[\d.,]*", text)]


def audit_readme(text: str, numbers: dict) -> list[str]:
    problems = []
    text = squeeze(text[:text.index("## References")])
    text = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)", " ", text)  # code, file names and link targets
    claims = [re.sub(r"\{([^{}]+)\}", lambda m: plain(numbers[m[1]]), c) for c in CLAIMS]
    problems += [f"README: not found as written in results/: {c}" for c in claims if c not in text]
    return problems + [f"README: number without a source: ...{x}..." for x in leftovers(text, claims + DESIGN)]


def audit_report(tex: str, numbers: dict) -> list[str]:
    body = tex[tex.index(r"\begin{abstract}"):tex.index(r"\begin{thebibliography}")]
    problems = [f"report: unknown result key {k}" for k in re.findall(r"\\res\{([^}]*)\}", body) if k not in numbers]
    body = re.sub(r"(?<!\\)%.*", " ", body)
    body = re.sub(r"\\(res|ref|label|input|citep?|citealp|includegraphics|setlength)(\[[^\]]*\])*(\{[^}]*\})+", " ", body)
    return problems + [f"report: number without a source: ...{x}..." for x in leftovers(squeeze(body), REPORT_DESIGN)]


def audit_generated(sources) -> list[str]:
    """report/generated/ must be what render.py writes from the current results."""
    with tempfile.TemporaryDirectory() as tmp:
        render.make_all(*sources, Path(tmp))
        fresh = {p.name: p.read_text() for p in (Path(tmp) / "report" / "generated").iterdir()}
    saved = {p.name: p.read_text() for p in (ROOT / "report" / "generated").iterdir()}
    return [f"report/generated/{n} does not match results/" for n in sorted(fresh | saved) if fresh.get(n) != saved.get(n)]


def audit_statements(summary, noisy, real, checked) -> list[str]:
    """Statements in words that depend on the numbers."""
    t = real["config"]["primary_turn"]
    gaps = [real["paired"][k]["learned_order"]["log_loss"] for k in render.SETTINGS]
    held = {
        "no clear difference in the primary comparison": real["primary"]["verdict"] == "no clear difference",
        "the range includes zero in every setting": all(g["low"][t] < 0 < g["high"][t] for g in gaps),
        "drift, wrong-answer and risk levels exist": {"0.5", "1.0", "2.0"} <= set(summary["conformal"]["drift"])
        and "0.2" in noisy["results"] and "0.02" in summary["conformal"]["crc"],
        "the flow ends at the analysis sample": checked["flow"][-1][1] == checked["analysis_sample"]["visits"],
    }
    return [f"no longer true: {k}" for k, ok in held.items() if not ok]


def main() -> int:
    results = ROOT / "results"
    sources = [json.loads((results / f).read_text())
               for f in ("summary.json", "noise.json", "real/summary.json", "real/data_checks.json")]
    summary, noisy, real, checked = sources
    numbers = render.macros(summary) | render.real_macros(real, checked, noisy)
    tex = (ROOT / "report" / "report.tex").read_text()
    problems = (audit_readme((ROOT / "README.md").read_text(), numbers) + audit_report(tex, numbers)
                + audit_generated(sources) + audit_statements(*sources))
    for p in problems:
        print(p)
    print(f"{len(problems)} problems. Checked {len(CLAIMS)} README statements and {tex.count(chr(92) + 'res{')} "
          "report values against results/.")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
