"""Turn the files in results/ into the LaTeX macros and table bodies under report/generated/.

No result in the report is typed by hand. The report reads numbers with ``\\res{key}``, which raises a LaTeX
error for an unknown key. The README is written by hand; experiments/audit.py checks its numbers against the
same keys.
"""

from __future__ import annotations

LABELS = {"eig": "EIG, diagnosis", "eig_triage": "EIG, triage level", "static_eig": "Static EIG script",
          "max_entropy": "Max. answer entropy", "checklist": "Red-flag checklist", "random": "Random",
          "all_findings": "All 24 findings (ceiling)"}
METHODS = {"credible": "Posterior credible set", "lac": "Split, LAC score", "aps": "Split, APS score",
           "raps": "Split, RAPS score", "mondrian": "Mondrian, LAC score", "mondrian_tiered": "Mondrian, tiered levels"}
DISSECTION = 2  # index in CONDITIONS


def at(r, i=None):
    return (r["mean"], r["std"]) if i is None else (r["mean"][i], r["std"][i])


def pm(r, i=None, d=3):
    m, s = at(r, i)
    return f"${m:.{d}f} \\pm {s:.{d}f}$"


def policy_rows(s):
    m, w = s["interview"]["matched"], s["interview"]["misspecified"]
    rows = []
    for k, lab in LABELS.items():
        full = k == "all_findings"
        h = [pm(m[k]["entropy_bits"], 0 if full else 5, 2)]
        acc = [pm(m[k]["triage_accuracy"], 0 if full else b, 3) for b in ((5,) if full else s["config"]["budgets"])]
        mis = [pm(w[k]["triage_accuracy"], 0 if full else 5, 3)]
        rows.append([lab, *h, *(["--", acc[0], "--"] if full else acc), *mis])
    return rows


def method_rows(s):
    rows = []
    for k, lab in METHODS.items():
        r = s["conformal"]["methods"][k]
        rows.append([lab, pm(r["coverage"], None, 3), pm(r["class_coverage"], DISSECTION, 2), pm(r["size"], None, 2)])
    return rows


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
    return out


# --- the study on real visits -------------------------------------------------------------------------------
REAL_WAYS = {"information_gain": "Information gain", "learned_order": "Learned fixed order", "clinical_order": "Clinical fixed order",
             "answer_entropy": "Answer entropy", "random_order": "Random order"}
SETTINGS = [f"{items}/{missing}/{model}" for items in ("core", "extended")
            for missing in ("missing_at_random", "missing_is_an_answer") for model in ("tan", "naive_bayes")]
COLUMNS = (("log_loss", 3), ("macro_f1", 3), ("accuracy", 3), ("emergent_rated_lower", 3), ("calibration_error", 3), ("entropy_bits", 2))


def real_rows(real):
    t = real["config"]["primary_turn"]
    b = real["blocks"]["core/missing_at_random"]
    r = b["tan"]["results"]
    row = lambda lab, v, i: [lab, *[pm(v[m], i, d) for m, d in COLUMNS]]
    return [row("Majority class", real["majority"], None), row("No question", r["information_gain"], 0),
            *[row(lab, r[k], t) for k, lab in REAL_WAYS.items()],
            row("All 8 items", r["all_items"], None), row("Logistic regression, all items", b["logistic"], None)]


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
    for m, d in (("log_loss", 3), ("emergent_rated_lower", 3), ("entropy_bits", 2)):
        for model in ("tan", "naive_bayes"):
            put(f"real/{model}/all_items/{m}", real["blocks"]["core/missing_at_random"][model]["results"]["all_items"][m], None, d)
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


def make_all(s, noisy, real, checked, root):
    gen = root / "report" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    head = "% Generated by experiments/render.py from the files in results/. Do not edit.\n"
    numbers = macros(s) | real_macros(real, checked, noisy)
    lines = [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}" for k, v in numbers.items()]
    (gen / "macros.tex").write_text(head + "\n".join(lines) + "\n")
    (gen / "policies.tex").write_text(head + tex(policy_rows(s), rule_before_last=True))
    (gen / "methods.tex").write_text(head + tex(method_rows(s)))
    (gen / "real_questions.tex").write_text(head + tex(real_rows(real)))
