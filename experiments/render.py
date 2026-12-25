"""Turn the files in results/ into LaTeX macros, LaTeX table bodies, and the numbers and tables in the Markdown files.

No result in the README, the summary or the report is typed by hand. The report reads numbers with ``\\res{key}``,
which raises a LaTeX error for an unknown key. README.md and SUMMARY.md hold blocks (``<!-- BEGIN name -->``) and
single numbers (``<!--key-->0.123<!---->``), both refilled on every run.
"""

from __future__ import annotations

import re

LABELS = {"eig": "EIG, diagnosis", "eig_triage": "EIG, triage level", "static_eig": "Static EIG script",
          "max_entropy": "Max. answer entropy", "checklist": "Red-flag checklist", "random": "Random",
          "all_findings": "All 24 findings (ceiling)"}
METHODS = {"credible": "Posterior credible set", "lac": "Split, LAC score", "aps": "Split, APS score",
           "raps": "Split, RAPS score", "mondrian": "Mondrian, LAC score", "mondrian_tiered": "Mondrian, tiered levels"}
DISSECTION = 2  # index in CONDITIONS


def at(r, i=None):
    return (r["mean"], r["std"]) if i is None else (r["mean"][i], r["std"][i])


def pm(r, i=None, d=3, tex=False):
    m, s = at(r, i)
    return f"${m:.{d}f} \\pm {s:.{d}f}$" if tex else f"{m:.{d}f} ± {s:.{d}f}"


def policy_rows(s, tex):
    m, w = s["interview"]["matched"], s["interview"]["misspecified"]
    rows = []
    for k, lab in LABELS.items():
        full = k == "all_findings"
        h = [pm(m[k]["entropy_bits"], 0 if full else 5, 2, tex)]
        acc = [pm(m[k]["triage_accuracy"], 0 if full else b, 3, tex) for b in ((5,) if full else s["config"]["budgets"])]
        mis = [pm(w[k]["triage_accuracy"], 0 if full else 5, 3, tex)]
        blank = "--" if tex else "–"
        rows.append([lab, *h, *([blank, acc[0], blank] if full else acc), *mis])
    return rows


def method_rows(s, tex):
    rows = []
    for k, lab in METHODS.items():
        r = s["conformal"]["methods"][k]
        rows.append([lab, pm(r["coverage"], None, 3, tex), pm(r["class_coverage"], DISSECTION, 2, tex), pm(r["size"], None, 2, tex)])
    return rows


def md(header, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] + [":-:"] * (len(header) - 1), *rows])


def tex(rows, rule_before_last=False):
    lines = [" & ".join(r) + r" \\" for r in rows]
    if rule_before_last:
        lines.insert(-1, r"\midrule")
    # The closing rule lives here because booktabs rules cannot follow \\input in a tabular.
    return "\n".join([*lines, r"\bottomrule"]) + "\n"


def macros(s) -> dict[str, str]:
    c, v, ch, cf = s["conformal"], s["variational"], s["checks"], s["config"]
    out = {}

    def put(key, r, i=None, d=3, scale=1.0):
        m, sd = at(r, i) if isinstance(r, dict) else (r, None)
        out[key] = f"{m * scale:.{d}f}"
        if sd is not None:
            out[key + "/pm"] = f"\\ensuremath{{{m * scale:.{d}f} \\pm {sd * scale:.{d}f}}}"

    for w in ("matched", "misspecified"):
        for k, r in s["interview"][w].items():
            for t in ([0] if k == "all_findings" else range(cf["turns"] + 1)):
                put(f"{w}/{k}/H/{t}", r["entropy_bits"], t, 2)
                put(f"{w}/{k}/acc/{t}", r["triage_accuracy"], t)
                put(f"{w}/{k}/over/{t}", r["overconfidence"], t)
    for t in cf["budgets"]:
        for k, r in s["paired_eig_minus_other"]["matched"][f"triage_accuracy@{t}"].items():
            put(f"diff/{k}/{t}", r)
    for k, r in s["mean_field_policy"].items():
        put(f"mfpolicy/{k}/acc/5", r["triage_accuracy"], 5)
        put(f"mfpolicy/{k}/H/5", r["entropy_bits"], 5, 2)
    for f in v:
        for t in range(cf["turns"] + 1):
            put(f"{f}/klqp/{t}", v[f]["kl_q_p"], t, 3 if f == "mean_field" else 5)
            put(f"{f}/gap/{t}", v[f]["joint_gap"], t, 3)
            put(f"{f}/H/{t}", v[f]["entropy_bits"], t, 2)
            put(f"{f}/over/{t}", v[f]["overconfidence"], t)
            put(f"{f}/acc/{t}", v[f]["triage_accuracy"], t)
    put("gap/pruned", ch["joint_gap_pruned_bits"], d=2)
    put("gap/unpruned", ch["joint_gap_unpruned_bits"], d=2)
    for k, r in c["methods"].items():
        put(f"cp/{k}/cov", r["coverage"])
        put(f"cp/{k}/size", r["size"], d=2)
        for i, name in enumerate(("acs", "pe", "ad", "hf")):
            put(f"cp/{k}/{name}", r["class_coverage"], i, 2)
    for k, r in c["policy_size"].items():
        put(f"size/{k}", r["size"], d=2)
        put(f"adcov/{k}", r["class_coverage"], DISSECTION, 2)
    for k, r in c["crc"].items():
        for m in r:
            put(f"crc/{k}/{m}", r[m])
        put(f"crc/{k}/missed_pct", r["missed_emergent"], d=0, scale=100)
    for g, r in c["shift"].items():
        for m in ("unweighted", "oracle", "estimated"):
            put(f"shift/{g}/{m}", r[m])
        put(f"shift/{g}/neff", r["n_eff"], d=0)
        put(f"shift/{g}/sd", r["oracle"]["std"], d=4)
        put(f"shift/{g}/kish", r["var_kish"]["mean"] ** .5, d=4)
        put(f"shift/{g}/size", r["size_oracle"], d=2)
    for d, r in c["drift"].items():
        put(f"drift/{d}", r["coverage"])
    for k, r in c["support"].items():
        put(f"support/{k}", r, d=2 if k.startswith("size") else 3)
    for n, r in c["small_n"].items():
        put(f"small/{n}/size", r["size"], d=2)
        put(f"small/{n}/cov", r["rare_coverage"], d=2)
        put(f"small/{n}/inf_pct", r["rare_infinite"]["mean"], d=0, scale=100)
        put(f"small/{n}/ny", r["n_rare"], d=1)
    b = s["beta_law"]
    put("beta/mean", b["empirical"]["mean"], d=4)
    put("beta/sd", b["empirical"]["std"], d=4)
    put("beta/tmean", b["theory_mean"], d=4)
    put("beta/tsd", b["theory_std"], d=4)
    put("beta/ks", b["ks_statistic"], d=3)
    put("beta/p", b["ks_pvalue"], d=2)
    out |= {"beta/k": str(b["k"]), "beta/b": str(b["n"] + 1 - b["k"]), "cfg/seeds": str(cf["seeds"]),
            "cfg/patients": f"{cf['patients_per_seed']:,}", "cfg/draws": str(cf["calibration_draws"]),
            "cfg/ncal": f"{cf['n_cal']:,}", "cfg/nbeta": str(cf["n_beta"]), "cfg/betasets": f"{b['empirical']['n']:,}"}
    if s["llm"]["status"] == "run":
        out["llm/sentence"] = ("The LLM interviewer was run on a shared cohort of "
                               f"{s['llm']['patients']} patients; see \\texttt{{results/summary.json}}.")
    else:
        out["llm/sentence"] = ("An LLM interviewer is included in the code but was never evaluated.")
    return out


# --- the study on real visits -------------------------------------------------------------------------------
REAL_WAYS = {"information_gain": "Information gain", "learned_order": "Learned fixed order", "clinical_order": "Clinical fixed order",
             "answer_entropy": "Answer entropy", "random_order": "Random order"}
SETTINGS = {"core/missing_at_random/tan": "Tree network (**primary**)", "core/missing_at_random/naive_bayes": "Naive Bayes",
            "core/missing_is_an_answer/tan": "Tree, \"not recorded\" as an answer",
            "core/missing_is_an_answer/naive_bayes": "Naive Bayes, \"not recorded\" as an answer",
            "extended/missing_at_random/tan": "Tree, with medical history",
            "extended/missing_at_random/naive_bayes": "Naive Bayes, with medical history",
            "extended/missing_is_an_answer/tan": "Tree, with history, \"not recorded\" as an answer",
            "extended/missing_is_an_answer/naive_bayes": "Naive Bayes, with history, \"not recorded\" as an answer"}
COLUMNS = (("log_loss", 3), ("macro_f1", 3), ("accuracy", 3), ("emergent_rated_lower", 3), ("calibration_error", 3), ("entropy_bits", 2))
ITEM = {"resp_rate": "breathing rate", "spo2": "oxygen saturation", "sbp": "systolic blood pressure", "pulse": "pulse",
        "temp": "temperature", "pain": "pain score", "seen72": "seen in the last 72 hours", "second_reason": "second complaint"}


def real_rows(real, tex):
    t = real["config"]["primary_turn"]
    b = real["blocks"]["core/missing_at_random"]
    r = b["tan"]["results"]
    row = lambda lab, v, i: [lab, *[pm(v[m], i, d, tex) for m, d in COLUMNS]]
    return [row("Majority class", real["majority"], None), row("No question", r["information_gain"], 0),
            *[row(lab, r[k], t) for k, lab in REAL_WAYS.items()],
            row("All 8 items", r["all_items"], None), row("Logistic regression, all items", b["logistic"], None)]


def gap(d, t):
    return f"{d['mean'][t]:+.4f} [{d['low'][t]:+.4f}, {d['high'][t]:+.4f}]".replace("-", "−")


def safety_rows(real, tex):
    rows = []
    for by, lab in (("hospital", "New hospitals"), ("visit", "Same hospitals")):
        for when, when_lab in (("information_gain@3", "3 questions"), ("all_items", "all items")):
            for kind, kind_lab in (("marginal", "one threshold"), ("mondrian", "one per level")):
                r = real["safety"][by][f"{when}/{kind}"]
                rows.append([f"{lab}, {when_lab}, {kind_lab}",
                             *[pm(r[k], None, 3, tex) for k in ("coverage", "coverage_routine", "coverage_urgent", "coverage_emergent")],
                             pm(r["size"], None, 2, tex)])
    return rows


def noise_rows(noisy, tex):
    rows = []
    for f in noisy["config"]["flip"]:
        r = noisy["results"][str(f)]
        rows.append([f"{100 * f:.0f}" + ("\\%" if tex else "%"),
                     *[pm(r[k][m], 5, 3, tex) for m in ("triage_accuracy", "missed_emergent") for k in ("eig", "eig_triage", "checklist")]])
    return rows


def real_macros(real, checked, noisy) -> dict[str, str]:
    t = real["config"]["primary_turn"]
    out = {}

    def put(key, r, i=None, d=3, scale=1.0):
        m, sd = at(r, i)
        out[key] = f"{m * scale:.{d}f}"
        out[key + "/pm"] = f"\\ensuremath{{{m * scale:.{d}f} \\pm {sd * scale:.{d}f}}}"

    def put_gap(key, d, i=None):
        g = lambda k: d[k] if i is None else d[k][i]
        out[key] = f"\\ensuremath{{{g('mean'):+.4f}}}"
        out[key + "/range"] = f"\\ensuremath{{{g('low'):+.4f}}} to \\ensuremath{{{g('high'):+.4f}}}"
        out[key + "/pct"] = f"{100 * g('share_below_zero'):.0f}"

    for m, d in COLUMNS:
        put(f"real/majority/{m}", real["majority"][m], None, d)
        put(f"real/logistic/{m}", real["blocks"]["core/missing_at_random"]["logistic"][m], None, d)
        put(f"real/logistic_ext/{m}", real["blocks"]["extended/missing_at_random"]["logistic"][m], None, d)
        for model in ("tan", "naive_bayes"):
            r = real["blocks"]["core/missing_at_random"][model]["results"]
            for k in REAL_WAYS:
                for q in range(real["config"]["turns"] + 1):
                    put(f"real/{model}/{k}/{m}/{q}", r[k][m], q, d)
    first = real["blocks"]["core/missing_at_random"]["tan"]["results"]["information_gain"]
    put("real/missed_pct", first["emergent_rated_lower"], t, 0, 100)
    put("real/logistic/missed_pct", real["blocks"]["core/missing_at_random"]["logistic"]["emergent_rated_lower"], None, 0, 100)
    put_gap("real/primary", real["primary"])
    out["real/verdict"] = real["primary"]["verdict"]
    for key in SETTINGS:
        for k in REAL_WAYS:
            if k != "information_gain":
                put_gap(f"real/gap/{key}/{k}", real["paired"][key][k]["log_loss"], t)
    for by in ("hospital", "visit"):
        for k, r in real["safety"][by].items():
            for m in r:
                put(f"real/cp/{by}/{k}/{m}", r[m], None, 2 if m == "size" else 3)
            put(f"real/cp/{by}/{k}/emergent_pct", r["coverage_emergent"], None, 0, 100)
            out[f"real/cp/{by}/{k}/sd"] = f"{r['coverage']['std']:.3f}"
            out[f"real/cp/{by}/{k}/sd_emergent"] = f"{r['coverage_emergent']['std']:.3f}"
    a, v = checked["analysis_sample"], checked["analysis_sample"]["visits_by_label"]
    out |= {"real/n": f"{a['visits']:,}", "real/hospitals": str(a["hospitals"]), "real/all": f"{checked['facts']['visits']:,}",
            "real/pain_missing": f"{checked['not_recorded_percent']['pain']:.0f}", "real/splits": str(real["config"]["splits"]),
            **{f"real/n/{k}": f"{x:,}" for k, x in v.items()}}
    for f in noisy["config"]["flip"]:
        for k, r in noisy["results"][str(f)].items():
            put(f"noise/{f}/{k}/acc", r["triage_accuracy"], 5)
            put(f"noise/{f}/{k}/missed", r["missed_emergent"], 5)
            put(f"noise/{f}/{k}/missed_pct", r["missed_emergent"], 5, 0, 100)
    return out


def real_blocks(real, checked, noisy) -> dict[str, str]:
    t = real["config"]["primary_turn"]
    flow = md(["Step", "Removed", "Left"], [[name, f"{gone:,}" if gone else "", f"{left:,}"] for name, left, gone in checked["flow"]])
    questions = md([f"After {t} questions, tree network", "Log loss", "Macro-F1", "Accuracy", "Emergent rated too low", "Calibration error",
                    "Entropy (bits)"], real_rows(real, False))
    gaps = md(["Network and inputs", "Minus learned fixed order", "Splits where lower", "Minus random order", "Splits where lower"],
              [[lab, *[c for k in ("learned_order", "random_order") for d in [real["paired"][key][k]["log_loss"]]
                       for c in (gap(d, t), f"{100 * d['share_below_zero'][t]:.0f}%")]] for key, lab in SETTINGS.items()])
    safety = md(["Setting", "All", "Routine", "Urgent", "Emergent", "Set size (of 3)"], safety_rows(real, False))
    noise = md(["Wrong answers", "Accuracy: EIG, diagnosis", "EIG, triage level", "Checklist", "Missed emergencies: EIG, diagnosis",
                "EIG, triage level", "Checklist"], noise_rows(noisy, False))
    e = real["example"]
    gains = sorted(e["gain_bits"].items(), key=lambda kv: -kv[1])
    three = lambda p: " / ".join(f"{100 * x:.0f}%" for x in p)
    example = "\n\n".join([
        f"Before any question, the network says {three(e['before'])} for routine / urgent / emergent. "
        "These are the expected drops in uncertainty:",
        md(["Possible next item", "Expected gain (bits)"], [[ITEM[k].capitalize(), f"{g:.3f}"] for k, g in gains]),
        f"The system asks for **{ITEM[e['ask']]}**. What it would believe next depends on the answer:",
        md(["Answer (breaths per minute)" if e["ask"] == "resp_rate" else "Answer", "How likely", "Routine / urgent / emergent afterwards"],
           [[a.replace("<=", "").replace(">=", "") + (" or less" if "<=" in a else " or more" if ">=" in a else ""),
             f"{100 * r['probability']:.0f}%", three(r["after"])] for a, r in e["answers"].items()])])
    return {"flow": flow, "real_questions": questions, "real_gaps": gaps, "real_safety": safety, "noise": noise, "example": example}


def readme_blocks(s) -> dict[str, str]:
    c, cf = s["conformal"], s["config"]
    budgets = cf["budgets"]
    head = ["Question policy", "Entropy after 5 q. (bits)", *[f"Triage acc., {b} q." for b in budgets], "Acc., 5 q., misspecified"]
    sh, cr = c["shift"]["1.0"], c["crc"]
    policies = "\n\n".join([
        f"Interview policies ({cf['seeds']} seeds × {cf['patients_per_seed']:,} simulated patients, mean ± std over seeds):",
        md(head, policy_rows(s, False)),
        "Approximate inference, 5 questions:",
        md(["Quantity", "Value"], [
            ["Error of mean field: KL divergence from the exact posterior (bits)", pm(s["variational"]["mean_field"]["kl_q_p"], 5)],
            ["Error of the structured version, same measure (bits)", pm(s["variational"]["structured"]["kl_q_p"], 5, 5)],
        ])])
    safety = "\n\n".join([
        f"Prediction sets after {cf['conformal_budget']} EIG questions, target coverage {1 - cf['alpha']:.2f} "
        f"({cf['calibration_draws']} calibration draws of n = {cf['n_cal']:,}, mean ± std over draws, misspecified model):",
        md(["Method", "Marginal coverage", "Aortic dissection coverage", "Mean set size (of 9)"], method_rows(s, False)),
        "Risk control and shift:",
        md(["Quantity", "Value"], [
            ["Under-triage loss, most probable condition", pm(cr["argmax"]["under"])],
            ["Under-triage loss, risk control at α = 0.02", pm(cr["0.02"]["under"])],
            ["Emergent patients under-triaged, most probable condition", pm(cr["argmax"]["missed_emergent"])],
            ["Emergent patients under-triaged, risk control at α = 0.02", pm(cr["0.02"]["missed_emergent"])],
            ["Over-triage loss, risk control at α = 0.02", pm(cr["0.02"]["over"])],
            ["Coverage under full covariate shift, unweighted", pm(sh["unweighted"])],
            ["Coverage under full covariate shift, weighted (estimated ratio)", pm(sh["estimated"])],
        ])])
    if s["llm"]["status"] == "run":
        p = s["llm"]["policies"]
        policies += f"\n\nLLM interviewer against the same {s['llm']['patients']} patients (one cohort, no std):\n\n" + md(
            ["Policy", "Entropy after 5 q. (bits)", *[f"Triage acc., {b} q." for b in budgets]],
            [[LABELS.get(k, "LLM interviewer, scored by exact posterior"), f"{r['entropy_bits'][5]:.2f}",
              *[f"{r['triage_accuracy'][b]:.3f}" for b in budgets]] for k, r in p.items()]
            + [["LLM interviewer, its own stated triage", "–", *[f"{p['llm']['own_triage_accuracy'][b]:.3f}" for b in budgets]]])
    sup, small = c["support"], c["small_n"]
    limits = md(["Failure mode", "Measured effect (target 0.90)"], [
        ["Concept drift: the link between interview and condition changes after calibration (drift strength 0.5 / 1.0 / 2.0)",
         "coverage " + " / ".join(pm(c["drift"][k]["coverage"]) for k in ("0.5", "1.0", "2.0"))],
        [f"No support: nobody aged 65+ in calibration, {100 * sup['unsupported_fraction']['mean']:.0f}% of the target is",
         f"honest infinite weights give coverage {pm(sup['infinite'])} with {pm(sup['size_infinite'], None, 2)} of 9 labels"],
        [f"Small strata: n = 200, on average {small['200']['n_rare']['mean']:.1f} dissections",
         f"dissection is in every set; mean size {pm(small['200']['size'], None, 2)}, against {pm(small['2000']['size'], None, 2)} at n = 2000"],
        ["Pooled quantile hides rare classes",
         f"dissection coverage {pm(c['methods']['lac']['class_coverage'], DISSECTION, 2)} after 5 EIG questions, "
         f"{pm(c['policy_size']['eig@3']['class_coverage'], DISSECTION, 2)} after 3"],
    ])
    return {"policies": policies, "safety": safety, "limits": limits}


def plain(v: str) -> str:
    """A LaTeX macro value as Markdown text."""
    v = re.sub(r"\\ensuremath\{([^}]*)\}", r"\1", v)
    return v.replace("\\pm", "±").replace("-", "−") if re.search(r"\d", v) else v


def fill(path, blocks, numbers, required):
    text = path.read_text()
    found = re.findall(r"<!-- BEGIN (\w+) -->", text)
    if sorted(found) != sorted(required):
        raise RuntimeError(f"{path.name} must contain exactly these blocks: {required}")
    for name in found:
        text = re.sub(rf"(<!-- BEGIN {name} -->).*?(<!-- END {name} -->)", lambda m: f"{m[1]}\n{blocks[name]}\n{m[2]}", text, flags=re.S)
    text = re.sub(r"<!--([\w/@.]+)-->.*?<!---->", lambda m: f"<!--{m[1]}-->{plain(numbers[m[1]])}<!---->", text)
    path.write_text(text)


def make_all(s, noisy, real, checked, root):
    gen = root / "report" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    head = "% Generated by experiments/render.py from the files in results/. Do not edit.\n"
    numbers = macros(s) | real_macros(real, checked, noisy)
    lines = [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}" for k, v in numbers.items()]
    (gen / "macros.tex").write_text(head + "\n".join(lines) + "\n")
    (gen / "policies.tex").write_text(head + tex(policy_rows(s, True), rule_before_last=True))
    (gen / "methods.tex").write_text(head + tex(method_rows(s, True)))
    (gen / "real_questions.tex").write_text(head + tex(real_rows(real, True)))
    blocks = readme_blocks(s) | real_blocks(real, checked, noisy)
    fill(root / "README.md", blocks, numbers, ["flow", "real_questions", "real_gaps", "policies", "noise", "real_safety", "safety", "limits"])
    fill(root / "SUMMARY.md", blocks, numbers, ["example"])
