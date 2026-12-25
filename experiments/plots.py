"""All figures, as PDF (report) and PNG (README). Static, light surface, one fixed colour per entity."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sps

from bayestriage import CONDITIONS, FINDINGS, RISKS, build_network
from bayestriage.clinical import MECHANISMS

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
POLICY = {"eig": ("EIG, diagnosis", BLUE), "eig_triage": ("EIG, triage level", ORANGE),
          "checklist": ("Red-flag checklist", AQUA), "random": ("Random", YELLOW), "llm": ("LLM interviewer", MAGENTA)}
MARK = {"eig": "o", "eig_triage": "s", "checklist": "^", "random": "D", "llm": "P"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.linewidth": .8, "axes.labelcolor": MUTED, "text.color": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.6,
    "legend.labelcolor": MUTED, "pdf.fonttype": 42, "savefig.dpi": 220, "figure.constrained_layout.use": True,
})


def pretty(name):
    return {"acs": "ACS", "gerd": "GERD"}.get(name, name.replace("_", " ").capitalize())


def line(ax, x, s, label, color, marker="o", band=True, **kw):
    m, sd = np.array(s["mean"]), np.array(s["std"])
    if band:
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=.12, lw=0)
    ax.plot(x, m, color=color, label=label, marker=marker, ms=5, mec="white", mew=.8, solid_capstyle="round", **kw)


def target(ax, y, text, x=None, va="bottom"):
    ax.axhline(y, color=MUTED, lw=1.1, ls=(0, (5, 3)), zorder=1.5)
    if x is not None:
        ax.annotate(text, (x, y), xytext=(0, 2 if va == "bottom" else -2), textcoords="offset points", va=va,
                    ha="left", fontsize=7, color=MUTED)


def fig0_network():
    bn = build_network()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.axis("off")
    pos = {r: (0, y) for r, y in zip(RISKS, np.linspace(.88, .12, len(RISKS)))} | {"condition": (1, .5)}
    pos |= {m: (2, y) for m, y in zip(MECHANISMS, np.linspace(.9, .1, len(MECHANISMS)))}
    pos |= {f: (3, y) for f, y in zip(FINDINGS, np.linspace(1, 0, len(FINDINGS)))}
    for a, b in bn.edges:
        (x0, y0), (x1, y1), v1 = pos[a], pos[b], b
        direct = a == "condition" and b in FINDINGS
        same = x0 == x1
        ax.annotate("", (x1 - ((.03 if v1 != "condition" else .055) if not same else .2), y1), (x0 + (.03 if not same else -.2), y0), zorder=1,
                    arrowprops=dict(arrowstyle="-|>,head_width=.12,head_length=.22", lw=.5, shrinkA=0, shrinkB=0,
                                    color="#c9c9c9" if direct else "#8f8f8f",
                                    connectionstyle="arc3,rad=.35" if same else "arc3"))
    style = {0: ("right", BLUE), 1: ("center", ORANGE), 2: ("center", AQUA), 3: ("left", BLUE)}
    for v, (x, y) in pos.items():
        ha, c = style[x]
        filled = x in (0, 3)  # observed variables are filled, latent ones are hollow
        ax.plot(x, y, "o", ms=11 if x == 1 else 6, mfc=c if filled else "white", mec="white" if filled else c, mew=1.2, zorder=3)
        dx, dy = {0: (-.06, 0), 1: (0, .065), 2: (0, .035), 3: (.05, 0)}[x]
        ax.text(x + dx, y + dy, pretty(v), ha=ha, va="center", fontsize=7, zorder=4,
                bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
    for x, t in ((0, "Risk factors (intake)"), (1, "Condition (9 values)"),
                 (2, "Mechanisms (latent)"), (3, "Findings (asked)")):
        ax.text(x, 1.07, t, ha={0: "center", 3: "center"}.get(x, "center"), fontsize=8, color=INK, weight="bold")
    ax.set(xlim=(-.65, 3.75), ylim=(-.03, 1.1))
    return fig


def fig1_entropy_decay(s):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.05), sharey=True)
    x = np.arange(s["config"]["turns"] + 1)
    for ax, w, t in zip(axes, ("matched", "misspecified"), ("Model matches the simulator", "Misspecified model")):
        for k in ("eig", "eig_triage", "checklist", "random"):
            line(ax, x, s["interview"][w][k]["entropy_bits"], *POLICY[k], MARK[k])
        floor = s["interview"][w]["all_findings"]["entropy_bits"]["mean"][0]
        target(ax, floor, f"All 24 findings: {floor:.2f}", 0)
        ax.set(title=t, xlabel="Questions asked", ylim=(0, 3), xticks=x)
    axes[0].set_ylabel("Uncertainty (bits)")
    axes[1].legend(loc="lower center", ncol=2, columnspacing=1.2)
    return fig


def fig2_class_conditional_coverage(s):
    fig, ax = plt.subplots(figsize=(4.3, 2.9))
    m, a = s["conformal"]["methods"], s["config"]["alpha"]
    base, mon = m["lac"]["class_coverage"], m["mondrian"]["class_coverage"]
    order = np.argsort(base["mean"])[::-1]
    y = np.arange(len(order))
    ax.axvline(1 - a, color=MUTED, lw=1.1, ls=(0, (5, 3)), zorder=1)
    ax.text(1 - a - .012, len(y) - .42, f"Target {1 - a:.2f}", ha="right", va="center", fontsize=7, color=MUTED)
    for r, off, c, mk, lab in ((base, .13, BLUE, "o", "Split (pooled quantile)"),
                               (mon, -.13, ORANGE, "s", "Mondrian (per-class quantile)")):
        mean, sd = np.array(r["mean"])[order], np.array(r["std"])[order]
        lo = np.minimum(sd, mean)
        ax.errorbar(mean, y + off, xerr=[lo, np.minimum(sd, 1 - mean)], fmt=mk, color=c, ms=5.5, mec="white", mew=.8,
                    elinewidth=1.4, label=lab)
    i = int(np.argmin(np.array(base["mean"])[order]))
    v = base["mean"][order[i]]
    ax.annotate(f"{v:.2f}", (v, i + .13), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set(yticks=y, yticklabels=[pretty(CONDITIONS[i]) for i in order], xlim=(0, 1.02), ylim=(-.6, len(y) - .1),
           xlabel="Coverage of the true condition, by class")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(0, .3))
    return fig


def fig3_kl_exact_vs_variational(s):
    fig, axes = plt.subplots(1, 3, figsize=(7, 1.9))
    v, x = s["variational"], np.arange(s["config"]["turns"] + 1)
    ax = axes[0]
    line(ax, x, v["mean_field"]["kl_q_p"], "Mean field", ORANGE, "s")
    line(ax, x, v["structured"]["kl_q_p"], "Structured", AQUA, "^")
    ax.set(title="Distance from the exact answer (KL)", xlabel="Questions asked", ylabel="bits", xticks=x)
    ax.set_ylim(-.006, .25)
    ax.legend(loc="upper left")
    ax = axes[1]
    line(ax, x, s["interview"]["matched"]["eig"]["entropy_bits"], "Exact", BLUE)
    line(ax, x, v["mean_field"]["entropy_bits"], "Mean field", ORANGE, "s")
    ax.set(title="Uncertainty, same answers", xlabel="Questions asked", ylabel="bits", ylim=(0, 3), xticks=x)
    ax.legend(loc="lower left")
    ax = axes[2]
    tr = s["checks"]["elbo_trace"]
    e = np.array(tr["elbo"])
    target(ax, tr["log_evidence"], "log p(x)", .1)
    ax.plot(np.arange(len(e)), e, color=ORANGE, marker="s", ms=5, mec="white", mew=.8)
    ax.set(title="ELBO ascent, one patient", xlabel="Coordinate-ascent sweep", ylabel="nats", xticks=np.arange(len(e)))
    ax.set_ylim(top=tr["log_evidence"] + 1.6)
    return fig


def fig4_covariate_shift_recovery(s):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    sh, a = s["conformal"]["shift"], s["config"]["alpha"]
    g = [float(k) for k in sh]

    def col(k):
        return {"mean": [r[k]["mean"] for r in sh.values()], "std": [r[k]["std"] for r in sh.values()]}

    ax = axes[0]
    ax.axhline(1 - a, color=MUTED, lw=1.1, ls=(0, (5, 3)), zorder=1.5, label=f"Target {1 - a:.2f}")
    line(ax, g, col("unweighted"), "Unweighted", BLUE, "o")
    line(ax, g, col("oracle"), "Weighted, true ratio", ORANGE, "s", band=False)
    line(ax, g, col("estimated"), "Weighted, estimated ratio", AQUA, "^", band=False, ls=(0, (3, 2)))
    ax.set(title="Marginal coverage in the target population", xlabel="Shift strength γ", ylabel="Coverage",
           xticks=g, ylim=(.85, .92))
    ax.legend(loc="lower left", ncol=2, columnspacing=1)
    ax = axes[1]
    neff = np.array(col("n_eff")["mean"])
    kish = np.sqrt(col("var_kish")["mean"])
    sand = np.sqrt(col("var_sandwich")["mean"])
    ax.plot(g, col("oracle")["std"], color=ORANGE, marker="s", ms=5, mec="white", mew=.8, label="Observed over calibration draws")
    ax.plot(g, kish, color=MUTED, ls=(0, (5, 3)), lw=1.2, label=r"Kish: $\sqrt{\alpha(1-\alpha)/n_{\rm eff}}$")
    ax.plot(g, sand, color=INK, lw=1, ls=":", label="Sandwich")
    ax.set(title="Spread of coverage, weighted (true ratio)", ylabel="Std of coverage", xticks=g,
           xlabel=r"Shift strength γ  ($n_{\rm eff}$ below)")
    ax.set_xticklabels([f"{x:g}\n{n:.0f}" for x, n in zip(g, neff)])
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right")
    return fig


def fig5_triage_accuracy(s):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.05), sharey=True)
    b = s["config"]["budgets"]
    keys = ("eig", "eig_triage", "checklist", "random")
    for ax, w, t in zip(axes, ("matched", "misspecified"), ("Model matches the simulator", "Misspecified model")):
        for i, k in enumerate(keys):
            r = s["interview"][w][k]["triage_accuracy"]
            m, sd = np.array(r["mean"])[b], np.array(r["std"])[b]
            ax.errorbar(np.arange(len(b)) + (i - 1.5) * .15, m, yerr=sd, fmt=MARK[k], color=POLICY[k][1], ms=6, mec="white",
                        mew=.8, elinewidth=1.4, label=POLICY[k][0])
        ceil = s["interview"][w]["all_findings"]["triage_accuracy"]["mean"][0]
        target(ax, ceil, f"All 24 findings: {ceil:.2f}", -.4)
        ax.set(title=t, xticks=range(len(b)), xticklabels=[f"{x} questions" for x in b], xlim=(-.45, len(b) - .55), ylim=(.5, .97))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Triage accuracy")
    axes[1].legend(loc="lower right", ncol=2, columnspacing=1, handletextpad=.3)
    return fig


def fig6_beta_coverage_law(s, cov):
    b = s["beta_law"]
    law = sps.beta(b["k"], b["n"] + 1 - b["k"])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.hist(cov, bins=32, density=True, color=BLUE, alpha=.35, edgecolor="white", lw=.8, label=f"{len(cov):,} calibration sets")
    x = np.linspace(*law.ppf([1e-4, 1 - 1e-4]), 300)
    ax.plot(x, law.pdf(x), color=INK, lw=1.4, label=f"Beta({b['k']}, {b['n'] + 1 - b['k']})")
    ax.set(xlabel=f"Coverage given the calibration set (n = {b['n']})", ylabel="Density")
    ax.set_ylim(0, law.pdf(x).max() * 1.4)
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    return fig


def fig7_risk_control(s):
    crc = s["conformal"]["crc"]
    levels = [k for k in crc if k != "argmax"]
    a = np.array([float(k) for k in levels])
    fig, axes = plt.subplots(1, 2, figsize=(7, 1.95))
    ax = axes[0]
    ax.plot([0, .11], [0, .11], color=MUTED, lw=1.1, ls=(0, (5, 3)))
    ax.text(.066, .073, "Risk = α", fontsize=7, color=MUTED, ha="right")
    ax.errorbar(a, [crc[k]["under"]["mean"] for k in levels], yerr=[crc[k]["under"]["std"] for k in levels], fmt="o-",
                color=BLUE, ms=5.5, mec="white", mew=.8, elinewidth=1.4)
    ax.set(title="Under-triage risk is held below α", xlabel="Target risk α", ylabel="Mean under-triage loss", xlim=(0, .11), ylim=(0, .11))
    ax = axes[1]
    for key, lab, c, mk in (("missed_emergent", "Emergent patients under-triaged", BLUE, "o"), ("over", "Over-triage loss", ORANGE, "s")):
        ax.plot(a, [crc[k][key]["mean"] for k in levels], color=c, marker=mk, ms=5.5, mec="white", mew=.8, label=lab)
        v = crc["argmax"][key]["mean"]
        ax.plot([.118], [v], marker=mk, ms=6.5, mfc="white", mec=c, mew=1.5, ls="none", clip_on=False)
    ax.axvline(.109, color=GRID, lw=.8)
    ax.set(title="What each α costs", xlabel="Target risk α", ylabel="Rate", xlim=(0, .124), ylim=(0, .65),
           xticks=[0, .02, .05, .1, .118])
    ax.set_xticklabels(["0", "0.02", "0.05", "0.1", "argmax"], fontsize=7)
    ax.legend(loc="upper left")
    return fig


def fig8_small_strata(s):
    r, a = s["conformal"]["small_n"], s["config"]["alpha"]
    x = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
    for ax, cols, title in ((axes[0], ("split_rare_coverage", "rare_coverage"), "Aortic dissection: coverage"),
                            (axes[1], ("split_size", "size"), "Mean set size (of 9)")):
        for k, c, lab, mk in zip(cols, (BLUE, ORANGE), ("Split", "Mondrian"), "os"):
            line(ax, x, {q: [v[k][q] for v in r.values()] for q in ("mean", "std")}, lab, c, mk)
        ax.set(title=title, xticks=x, xlabel="Calibration size n  (mean number of dissections below)")
        ax.set_xticklabels([f"{n}\n{v['n_rare']['mean']:.1f}" for n, v in r.items()])
    target(axes[0], 1 - a, f"Target {1 - a:.2f}", 0, "top")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 9)
    axes[0].legend(loc="center right")
    return fig


def fig9_llm_comparison(s):
    """Drawn only when real transcripts exist."""
    p, b = s["llm"]["policies"], s["config"]["budgets"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
    keys = [k for k in POLICY if k in p]
    for k in keys:
        axes[0].plot(p[k]["entropy_bits"], color=POLICY[k][1], marker=MARK[k], ms=5, mec="white", mew=.8, label=POLICY[k][0])
        axes[1].plot(range(len(b)), np.array(p[k]["triage_accuracy"])[b], color=POLICY[k][1], marker=MARK[k], ms=5.5, mec="white", mew=.8)
    axes[0].set(title=f"Posterior entropy, {s['llm']['patients']} shared patients", xlabel="Questions asked", ylabel="bits", ylim=(0, 3))
    axes[1].set(title="Triage accuracy, same patients", xticks=range(len(b)), xticklabels=[f"{x} questions" for x in b], ylim=(.4, 1))
    axes[0].legend(loc="lower left")
    return fig


REAL = {"information_gain": ("Information gain", ORANGE, "s"), "learned_order": ("Learned fixed order", BLUE, "o"),
        "clinical_order": ("Clinical fixed order", AQUA, "^"), "answer_entropy": ("Answer entropy", MAGENTA, "P"),
        "random_order": ("Random order", YELLOW, "D")}


def fig10_real_questions(real):
    """Real visits, primary network. Bands are left out: splits differ far more than methods do (see the last panel)."""
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.7), width_ratios=(1, 1, 1.15))
    block = real["blocks"]["core/missing_at_random"]
    x = range(real["config"]["turns"] + 1)
    for ax, metric, title in zip(axes, ("log_loss", "entropy_bits"), ("Log loss (lower is better)", "Model's own uncertainty (bits)")):
        for k, (lab, color, mark) in REAL.items():
            line(ax, x, block["tan"]["results"][k][metric], lab, color, mark, band=False)
        ax.set(title=title, xlabel="Questions asked", xticks=list(x))
    low = block["logistic"]["log_loss"]["mean"]
    target(axes[0], low, "Logistic regression, all items", 0)
    axes[0].set_ylim(low - .004)
    ax, t = axes[2], real["config"]["primary_turn"]
    others = [k for k in REAL if k != "information_gain"]
    for dy, model, color, lab in ((-.13, "tan", INK, "Tree network"), (.13, "naive_bayes", "#9a9a9a", "Naive Bayes")):
        for i, k in enumerate(others):
            d = real["paired"][f"core/missing_at_random/{model}"][k]["log_loss"]
            ax.plot([d["low"][t], d["high"][t]], [i + dy] * 2, color=color, lw=1.6, solid_capstyle="round")
            ax.plot(d["mean"][t], i + dy, "o", color=color, ms=5, mec="white", mew=.8, label=lab if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=1.1, ls=(0, (5, 3)), zorder=1.5)
    ax.set(title=f"Log loss gap, {t} questions", yticks=range(len(others)), ylim=(len(others) - .5, -.5),
           yticklabels=[REAL[k][0].replace(" fixed", "\nfixed").replace("Answer ", "Answer\n").replace("Random ", "Random\n") for k in others],
           xlabel="Information gain minus other")
    ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    more = ax.get_legend_handles_labels()
    fig.legend(handles + more[0], labels + more[1], loc="outside lower center", ncol=4, columnspacing=1.2, handletextpad=.3, fontsize=7)
    return fig


def fig11_real_safety(real):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.1), sharey=True)
    levels = ("routine", "urgent", "emergent")
    for ax, by, title in zip(axes, ("hospital", "visit"), ("New hospitals (split by hospital)", "Same hospitals (split by visit)")):
        for dx, kind, color, mark, lab in ((-.1, "marginal", BLUE, "o", "One threshold"), (.1, "mondrian", ORANGE, "s", "One per level (Mondrian)")):
            r = [real["safety"][by][f"information_gain@3/{kind}"][f"coverage_{v}"] for v in levels]
            ax.errorbar(np.arange(3) + dx, [v["mean"] for v in r], yerr=[v["std"] for v in r], fmt=mark, color=color, ms=6,
                        mec="white", mew=.8, elinewidth=1.4, label=lab)
        target(ax, 1 - real["config"]["alpha"], "Target", 1.3)
        ax.set(title=title, xticks=range(3), xticklabels=[v.capitalize() for v in levels], xlim=(-.4, 2.5), ylim=(.6, 1.03))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Coverage")
    axes[0].legend(loc="lower left")
    return fig


def fig12_wrong_answers(noisy):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.1))
    x = [100 * f for f in noisy["config"]["flip"]]
    for ax, metric, title in zip(axes, ("triage_accuracy", "missed_emergent"),
                                 ("Triage accuracy, 5 questions", "Emergent patients rated too low, 5 questions")):
        for k in ("eig", "eig_triage", "checklist"):
            r = [noisy["results"][str(f)][k][metric] for f in noisy["config"]["flip"]]
            line(ax, x, {"mean": [v["mean"][5] for v in r], "std": [v["std"][5] for v in r]}, POLICY[k][0], POLICY[k][1], MARK[k])
        ax.set(title=title, xlabel="Wrong answers (%)", xticks=x)
    axes[0].legend(loc="lower left")
    return fig


def make_all(s, beta, out, real, noisy):
    out.mkdir(exist_ok=True)
    figs = {"fig0_network": fig0_network, "fig6_beta_coverage_law": lambda: fig6_beta_coverage_law(s, beta)}
    for f in (fig1_entropy_decay, fig2_class_conditional_coverage, fig3_kl_exact_vs_variational, fig4_covariate_shift_recovery,
              fig5_triage_accuracy, fig7_risk_control, fig8_small_strata):
        figs[f.__name__] = lambda f=f: f(s)
    figs |= {"fig10_real_questions": lambda: fig10_real_questions(real), "fig11_real_safety": lambda: fig11_real_safety(real),
             "fig12_wrong_answers": lambda: fig12_wrong_answers(noisy)}
    if s["llm"]["status"] == "run":
        figs["fig9_llm_comparison"] = lambda: fig9_llm_comparison(s)
    for name, f in figs.items():
        fig = f()
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(out / f"{name}.png", metadata={"Software": None})
        plt.close(fig)
