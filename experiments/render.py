"""Turn results/summary.json into LaTeX macros, LaTeX table bodies and the generated README blocks.

No result in the README or the report is typed by hand. The report reads numbers with ``\\res{key}``,
which raises a LaTeX error for an unknown key.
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
    if s["llm"]["status"] == "not_run":
        rows.insert(-1, ["LLM interviewer", *["not run"] * 5])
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
        out["llm/sentence"] = ("The LLM interviewer is implemented but was \\emph{not run}, because no API credentials "
                               "were available, so this report makes no claim about it.")
    return out


def readme_blocks(s) -> dict[str, str]:
    c, cf = s["conformal"], s["config"]
    budgets = cf["budgets"]
    head = ["Question policy", "Entropy after 5 q. (bits)", *[f"Triage acc., {b} q." for b in budgets], "Acc., 5 q., misspecified"]
    sh, cr = c["shift"]["1.0"], c["crc"]
    results = "\n\n".join([
        f"Interview policies ({cf['seeds']} seeds × {cf['patients_per_seed']:,} simulated patients, mean ± std over seeds):",
        md(head, policy_rows(s, False)),
        f"Prediction sets after {cf['conformal_budget']} EIG questions, target coverage {1 - cf['alpha']:.2f} "
        f"({cf['calibration_draws']} calibration draws of n = {cf['n_cal']:,}, mean ± std over draws, misspecified model):",
        md(["Method", "Marginal coverage", "Aortic dissection coverage", "Mean set size (of 9)"], method_rows(s, False)),
        "Inference, risk control and shift:",
        md(["Quantity", "Value"], [
            ["Error of mean field: KL divergence from the exact posterior, 5 questions (bits)", pm(s["variational"]["mean_field"]["kl_q_p"], 5)],
            ["Error of the structured version, same measure (bits)", pm(s["variational"]["structured"]["kl_q_p"], 5, 5)],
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
        results += f"\n\nLLM interviewer against the same {s['llm']['patients']} patients (one cohort, no std):\n\n" + md(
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
    return {"results": results, "limits": limits}


def make_all(s, root):
    gen = root / "report" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    head = "% Generated by experiments/render.py from results/summary.json. Do not edit.\n"
    lines = [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}" for k, v in macros(s).items()]
    (gen / "macros.tex").write_text(head + "\n".join(lines) + "\n")
    (gen / "policies.tex").write_text(head + tex(policy_rows(s, True), rule_before_last=True))
    (gen / "methods.tex").write_text(head + tex(method_rows(s, True)))
    readme = root / "README.md"
    text = readme.read_text()
    for name, block in readme_blocks(s).items():
        text, n = re.subn(rf"(<!-- BEGIN {name} -->).*?(<!-- END {name} -->)", lambda m: f"{m[1]}\n{block}\n{m[2]}", text, flags=re.S)
        if n != 1:
            raise RuntimeError(f"README.md must contain exactly one '{name}' block")
    readme.write_text(text)
