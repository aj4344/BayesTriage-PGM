"""Interview benchmark (policies, budgets) and the exact-versus-variational comparison."""

from __future__ import annotations

import numpy as np

from bayestriage import CONDITIONS, FINDINGS, RISKS, DiagnosticEngine, build_network, mean_field, variable_elimination
from bayestriage import llm
from bayestriage.engine import entropy_bits, kl_bits
from bayestriage.policies import (POLICIES, Patients, fixed, interview, static_eig_order, triage_decision)

TURNS, BUDGETS = 7, (3, 5, 7)
SIGMA = 0.5              # misspecification of the simulated world relative to the inference model
N_PATIENTS = 1000
N_MEAN_FIELD_POLICY = 300  # the mean-field EIG policy refits 48 posteriors per question
N_LLM = 60


def rng_for(*key) -> np.random.Generator:
    return np.random.default_rng([20240, *key])


def _policies(engine):
    q = Patients.sample(engine.bn, 4000, rng_for(1))
    return {"eig": POLICIES["eig"], "eig_triage": POLICIES["eig_triage"],
            "static_eig": fixed(static_eig_order(engine, q.risks, q.findings, TURNS)),
            "max_entropy": POLICIES["max_entropy"], "checklist": POLICIES["checklist"], "random": POLICIES["random"]}


def _score(posterior, patients) -> dict:
    """Curves over turns 0..T for one batch."""
    top = posterior.max(-1)
    dx = posterior.argmax(-1) == patients.condition
    return {"entropy_bits": entropy_bits(posterior).mean(1),
            "triage_accuracy": (triage_decision(posterior) == patients.urgency).mean(1),
            "diagnosis_accuracy": dx.mean(1), "overconfidence": (top - dx).mean(1)}


def interview_seed(seed: int) -> dict:
    model = build_network()
    engine = DiagnosticEngine(model)
    out = {}
    for w, (name, sigma) in enumerate((("matched", 0.0), ("misspecified", SIGMA))):
        world = model.perturbed(sigma, rng_for(2, seed)) if sigma else model
        patients = Patients.sample(world, N_PATIENTS, rng_for(3, seed, w))
        res = {}
        for i, (k, f) in enumerate(_policies(engine).items()):
            res[k] = _score(interview(engine, patients, f, TURNS, rng_for(4, seed, w, i)).posterior, patients)
        res["all_findings"] = _score(engine.posterior(patients.risks, patients.findings)[None], patients)
        out[name] = res
        if name == "matched":
            sub = patients[slice(0, N_MEAN_FIELD_POLICY)]
            out["mean_field_policy"] = {
                k: _score(interview(engine, sub, POLICIES[k], TURNS).posterior, sub) for k in ("eig", "eig_mean_field")}
            out["variational"] = _variational(engine, patients)
    return out


def _variational(engine, patients) -> dict:
    """Same evidence (EIG transcripts), three posteriors: exact, mean-field, structured."""
    answers = interview(engine, patients, POLICIES["eig"], TURNS).answers
    rows = {f: {m: [] for m in ("kl_q_p", "kl_p_q", "joint_gap", "entropy_bits", "overconfidence", "triage_accuracy")}
            for f in ("mean_field", "structured")}
    for t in range(TURNS + 1):
        lj = engine.log_joint(patients.risks, answers[t])
        core, logz = engine.normalize(lj)
        p, obs = core.sum(-1), engine.observed_mechanisms(answers[t])
        for fam, fit in (("mean_field", engine.mean_field), ("structured", engine.structured)):
            q, elbo = fit(lj, obs)
            s = _score(q[None], patients)
            r = rows[fam]
            r["kl_q_p"].append(kl_bits(q, p).mean())
            r["kl_p_q"].append(kl_bits(p, np.maximum(q, 1e-300)).mean())
            r["joint_gap"].append((logz - elbo).mean() / np.log(2))  # = KL(q(z) || p(z | x)) in bits
            for m in ("entropy_bits", "overconfidence", "triage_accuracy"):
                r[m].append(s[m][0])
    return {f: {m: np.array(v) for m, v in r.items()} for f, r in rows.items()}


def checks() -> dict:
    """One-off numerical checks quoted in the report."""
    model = build_network()
    engine = DiagnosticEngine(model)
    p = Patients.sample(model, 100, rng_for(5))
    iv = interview(engine, p, POLICIES["eig"], 5)
    err, gap, gap_unpruned, trace = [], [], [], None
    for i in range(len(p)):
        ev = dict(zip(RISKS, map(int, p.risks[i])))
        ev |= {f: int(a) for f, a in zip(FINDINGS, iv.answers[5, i]) if a >= 0}
        post, logz = variable_elimination(model, "condition", ev)
        err.append(np.abs(post.table - iv.posterior[5, i]).max())
        res = mean_field(model, ev, targets=("condition",), restarts=2)
        gap.append((logz - res.elbo) / np.log(2))
        if i < 40:
            gap_unpruned.append((logz - mean_field(model, ev, prune=False, restarts=0, tol=1e-7).elbo) / np.log(2))
        if i == 0:
            trace = {"elbo": [float(x) for x in res.trace], "log_evidence": logz}
    return {"ve_vs_engine_max_abs_error": float(max(err)), "joint_gap_pruned_bits": float(np.mean(gap[:40])),
            "joint_gap_unpruned_bits": float(np.mean(gap_unpruned)), "elbo_trace": trace}


def llm_comparison(path, client=None) -> dict | None:
    """All policies on one common cohort of N_LLM patients. None when no transcripts exist."""
    model = build_network()
    engine = DiagnosticEngine(model)
    patients = Patients.sample(model, N_LLM, rng_for(6))
    records = llm.collect(path, patients, TURNS, client)
    if records is None:
        return None
    ans = llm.answers_by_turn(records, TURNS)
    post = np.stack([engine.posterior(patients.risks, a) for a in ans])
    out = {"llm": _score(post, patients)}
    # The model's own stated conclusions, with no Bayesian posterior involved.
    own = [[s["triage_level"] for s in r["steps"]] for r in records]
    levels = np.array([[("routine", "urgent", "emergent").index(x) for x in r] for r in own]).T
    dx = np.array([[CONDITIONS.index(s["best_condition"]) for s in r["steps"]] for r in records]).T
    out["llm"]["own_triage_accuracy"] = (levels == patients.urgency).mean(1)
    out["llm"]["own_diagnosis_accuracy"] = (dx == patients.condition).mean(1)
    for i, (k, f) in enumerate(_policies(engine).items()):
        out[k] = _score(interview(engine, patients, f, TURNS, rng_for(7, i)).posterior, patients)
    return {k: {m: np.asarray(v).tolist() for m, v in r.items()} for k, r in out.items()}
