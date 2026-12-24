"""Unconstrained LLM interviewer (Claude), the non-Bayesian comparator.

"Unconstrained" means the model sees the intake facts and the dialogue and nothing else: no posterior,
no information gain, no network parameters. It may ask anything. The simulator can answer only
questions about findings that exist in the network, so the model also maps each question to a finding
id, or to "other", in which case the patient replies "I'm not sure" and the turn is spent.

Live calls need the optional dependency (``pip install -e .[llm]``) and Anthropic credentials.
Transcripts are appended to a JSONL file, and later runs replay them without any call. When there is
no transcript file the baseline is reported as "not run"; nothing is imputed.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .clinical import CONDITIONS, FINDINGS, QUESTIONS, RISKS, TRIAGE_LEVELS

MODEL = "claude-opus-5-6"
PROTOCOL = "v1"  # bump when the prompt or schema changes: old transcripts are then ignored

SYSTEM = f"""You are interviewing a simulated patient with acute chest or breathing symptoms, as part of a \
benchmark on synthetic data. Ask one yes/no question per turn, choosing whatever you judge most useful for \
working out the condition and how urgently they need care.

Exactly one of these conditions is present: {", ".join(CONDITIONS)}.
Triage levels: {", ".join(TRIAGE_LEVELS)}.

Each turn, give your next question, the id of the finding it asks about, and your current best condition and \
triage level given everything so far. Use the id "other" if no listed finding matches your question; the \
patient cannot answer those. Finding ids:
{chr(10).join(f"- {k}: {v}" for k, v in QUESTIONS.items())}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "best_condition": {"type": "string", "enum": list(CONDITIONS)},
        "triage_level": {"type": "string", "enum": list(TRIAGE_LEVELS)},
        "question": {"type": "string"},
        "finding_id": {"type": "string", "enum": [*FINDINGS, "other"]},
    },
    "required": ["best_condition", "triage_level", "question", "finding_id"],
    "additionalProperties": False,
}


def intake_text(risks: np.ndarray) -> str:
    age = ("under 40", "40 to 64", "65 or over")[risks[0]]
    flags = ", ".join(f"{r}: {'yes' if v else 'no'}" for r, v in zip(RISKS[1:], risks[1:]))
    return f"Intake form. Age: {age}. {flags}. The patient reports acute chest or breathing symptoms. Begin."


def run_patient(client, risks: np.ndarray, findings: np.ndarray, turns: int, model: str = MODEL) -> dict:
    """One interview. ``steps[t]`` holds the model's belief after t answers and its question t + 1."""
    messages = [{"role": "user", "content": intake_text(risks)}]
    steps, served = [], set()
    for t in range(turns + 1):
        # `fallbacks` re-serves a classifier refusal from another model; `served` records if it happened.
        r = client.beta.messages.create(
            model=model, max_tokens=16000, system=SYSTEM, messages=messages,
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"no usable output: {r.stop_reason}")
        out = json.loads(next(b.text for b in reversed(r.content) if b.type == "text"))
        served.add(r.model)
        fid = out["finding_id"]
        out["answer"] = int(findings[FINDINGS.index(fid)]) if fid != "other" else -1
        if t == turns:  # beliefs after the last answer; the extra question is never put to the patient
            out.update(question=None, finding_id=None, answer=None)
        steps.append(out)
        # History is append-only and assistant content is echoed unchanged.
        messages += [{"role": "assistant", "content": r.content},
                     {"role": "user", "content": {1: "Yes.", 0: "No."}.get(out["answer"], "I'm not sure.")}]
    return {"steps": steps, "served_by": sorted(served)}


def collect(path: Path, patients, turns: int, client=None, model: str = MODEL, workers: int = 4) -> list[dict] | None:
    """Replay transcripts from ``path``; if ``client`` is given, run and append the missing ones.

    Returns one record per patient, or None unless every patient has a transcript.
    """
    path, done = Path(path), {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if (rec["protocol"], rec["model"], rec["turns"]) == (PROTOCOL, model, turns):
                done[rec["patient"]] = rec

    def matches(i):
        rec = done.get(i)
        return rec is not None and rec["risks"] == patients.risks[i].tolist() \
            and rec["findings"] == patients.findings[i].tolist()

    todo = [i for i in range(len(patients)) if not matches(i)]
    if client is not None and todo:
        def one(i):
            return i, run_patient(client, patients.risks[i], patients.findings[i], turns, model)
        with ThreadPoolExecutor(workers) as pool, path.open("a") as fh:
            for i, rec in pool.map(one, todo):
                rec = {"protocol": PROTOCOL, "model": model, "turns": turns, "patient": i,
                       "risks": patients.risks[i].tolist(), "findings": patients.findings[i].tolist(), **rec}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[i] = rec
    return [done[i] for i in range(len(patients))] if all(map(matches, range(len(patients)))) else None


def answers_by_turn(records: list[dict], turns: int) -> np.ndarray:
    """[turn 0..T, patient, finding] evidence matrix, comparable with ``policies.Interviews.answers``."""
    out = np.full((turns + 1, len(records), len(FINDINGS)), -1)
    for i, rec in enumerate(records):
        for t, step in enumerate(rec["steps"][:turns]):
            if step["finding_id"] != "other":
                out[t + 1:, i, FINDINGS.index(step["finding_id"])] = step["answer"]
    return out
