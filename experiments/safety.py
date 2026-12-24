"""Conformal prediction and risk control on top of the interview posterior.

Every run uses a perturbed world, so the posterior is misspecified and nothing here is calibrated by
construction. Calibration sets are disjoint chunks of a world's pool.
"""

from __future__ import annotations

import numpy as np

from bayestriage import CONDITIONS, URGENCY, DiagnosticEngine, build_network
from bayestriage import conformal as cp
from bayestriage.clinical import RISKS, ROOT_MARGINALS
from bayestriage.policies import POLICIES, Patients, interview

from benchmark import BUDGETS, SIGMA, rng_for

ALPHA, N_CAL, BUDGET = 0.1, 1000, 5
POOL, N_TEST = 20_000, 20_000
ALPHA_TIERED = np.array([.2, .1, .05])[URGENCY]  # routine, urgent, emergent
SIZES = (100, 200, 500, 1000, 2000)
RISK_LEVELS = (.01, .02, .05, .1)
SHIFTS = (0.0, .25, .5, .75, 1.0)
DRIFTS = (0.0, .5, 1.0, 1.5, 2.0)
N_BETA = 200
# Fully shifted population: an older ward with many recently immobilised patients.
TARGET = {"age_band": np.array([.05, .20, .75]), "immobilised": np.array([.60, .40])}


def _draw(engine, world, n, rng, policy="eig", turns=BUDGET):
    p = Patients.sample(world, n, rng)
    return p, interview(engine, p, POLICIES[policy], turns, rng).posterior


def _true(s, y):
    return s[np.arange(len(y)), y]


def _summary(sets, y) -> dict:
    hit = _true(sets, y)
    return {"coverage": hit.mean(), "size": sets.sum(1).mean(),
            "class_coverage": np.array([hit[y == c].mean() for c in range(cp.K)])}


def shift_marginals(g: float) -> dict:
    out = {}
    for v, target in TARGET.items():
        p = ROOT_MARGINALS[v] ** (1 - g) * target ** g
        out[v] = p / p.sum()
    return out


def density_ratio(risks, marg) -> np.ndarray:
    """dP'/dP depends only on the shifted roots, because every other conditional is unchanged."""
    return np.prod([(marg[v] / ROOT_MARGINALS[v])[risks[:, RISKS.index(v)]] for v in marg], axis=0)


def _features(risks):
    return np.column_stack([risks[:, 0] == 1, risks[:, 0] == 2, risks[:, 1:]]).astype(float)


def world_run(seed: int) -> dict:
    model = build_network()
    engine = DiagnosticEngine(model)
    world = model.perturbed(SIGMA, rng_for(2, seed))
    rng = rng_for(10, seed)
    pc, post_c = _draw(engine, world, POOL, rng)
    pt, post_t = _draw(engine, world, N_TEST, rng)
    p_cal, p_test, yc, yt = post_c[-1], post_t[-1], pc.condition, pt.condition
    chunks = [slice(i, i + N_CAL) for i in range(0, POOL, N_CAL)]
    out = {}

    # --- 1. Methods at a common alpha -------------------------------------------------------------
    scores = {"lac": lambda p: cp.lac_scores(p, rng), "aps": lambda p: cp.aps_scores(p, rng),
              "raps": lambda p: cp.aps_scores(p, rng, lam=.02, k_reg=3)}
    methods = {}
    for name, f in scores.items():
        sc, st = f(p_cal), f(p_test)
        methods[name] = [_summary(st <= cp.conformal_quantile(_true(sc[c], yc[c]), ALPHA), yt) for c in chunks]
        if name == "lac":
            lac_c, lac_t = sc, st
    for name, a in (("mondrian", ALPHA), ("mondrian_tiered", ALPHA_TIERED)):
        methods[name] = [_summary(lac_t <= cp.mondrian_quantiles(_true(lac_c[c], yc[c]), yc[c], a), yt) for c in chunks]
    order = np.argsort(-p_test, 1)
    ranked = np.take_along_axis(p_test, order, 1)
    credible = np.empty_like(p_test, bool)  # smallest set with posterior mass >= 1 - alpha
    np.put_along_axis(credible, order, ranked.cumsum(1) - ranked < 1 - ALPHA, 1)
    methods["credible"] = [_summary(credible, yt)]
    out["methods"] = methods

    # --- 2. Coverage conditional on the calibration set: the Beta law -----------------------------
    s_true, t_sorted = _true(lac_c, yc), np.sort(_true(lac_t, yt))
    q = [cp.conformal_quantile(s_true[i:i + N_BETA], ALPHA) for i in range(0, POOL, N_BETA)]
    out["beta"] = np.searchsorted(t_sorted, q, side="right") / len(t_sorted)

    # --- 3. Mondrian with small strata --------------------------------------------------------------
    rare = CONDITIONS.index("aortic_dissection")
    out["small_n"] = {n: [] for n in SIZES}
    for n in SIZES:
        for i in range(0, min(POOL, 20 * n), n):
            c = slice(i, i + n)
            qs = cp.mondrian_quantiles(s_true[c], yc[c], ALPHA)
            r = _summary(lac_t <= qs, yt)
            split = _summary(lac_t <= cp.conformal_quantile(s_true[c], ALPHA), yt)
            out["small_n"][n].append({"rare_coverage": r["class_coverage"][rare], "size": r["size"],
                                      "rare_infinite": float(np.isinf(qs[rare])), "n_rare": int((yc[c] == rare).sum()),
                                      "split_rare_coverage": split["class_coverage"][rare], "split_size": split["size"]})

    # --- 4. Risk control ------------------------------------------------------------------------------
    argmax = URGENCY[p_test.argmax(1)]
    severe = URGENCY[yt] == 2

    def risk(a):
        return {"under": cp.under_triage_loss(a, yt).mean(), "over": cp.over_triage_loss(a, yt).mean(),
                "missed_emergent": (a[severe] < 2).mean()}

    out["crc"] = {"argmax": [risk(argmax)]}
    for a in RISK_LEVELS:
        out["crc"][a] = [risk(cp.urgency_action(p_test, cp.crc_threshold(p_cal[c], yc[c], a))) for c in chunks]

    # --- 5. Covariate shift --------------------------------------------------------------------------
    out["shift"] = {}
    for g in SHIFTS:
        marg = shift_marginals(g)
        tgt, post = _draw(engine, world.with_root_marginals(marg), 12_000, rng)
        st = cp.lac_scores(post[-1], rng)
        w_all, wt = density_ratio(pc.risks, marg), density_ratio(tgt.risks, marg)
        ev = slice(0, 10_000)
        rows = []
        for c in chunks:
            s, w = s_true[c], w_all[c]
            est = cp.logistic_weights(_features(pc.risks[c]), _features(tgt.risks[10_000:]))
            qw = cp.weighted_quantiles(s, w, wt[ev], ALPHA)
            qe = cp.weighted_quantiles(s, est(_features(pc.risks[c])), est(_features(tgt.risks[ev])), ALPHA)
            true = _true(st, tgt.condition)[ev]
            at = np.median(qw)
            rows.append({"unweighted": (true <= cp.conformal_quantile(s, ALPHA)).mean(), "oracle": (true <= qw).mean(),
                         "estimated": (true <= qe).mean(), "size_unweighted": (st[ev] <= cp.conformal_quantile(s, ALPHA)).sum(1).mean(),
                         "size_oracle": (st[ev] <= qw[:, None]).sum(1).mean(), "n_eff": cp.kish_ess(w),
                         "var_kish": ALPHA * (1 - ALPHA) / cp.kish_ess(w),
                         "var_sandwich": (w ** 2 * ((s <= at) - (1 - ALPHA)) ** 2).sum() / w.sum() ** 2})
        out["shift"][g] = rows

    # --- 6. Failure modes ---------------------------------------------------------------------------
    out["drift"] = {}
    for d in DRIFTS:
        moved = world.perturbed(d, rng_for(11, seed)) if d else world
        p, post = _draw(engine, moved, 10_000, rng)
        s = _true(cp.lac_scores(post[-1], rng), p.condition)
        out["drift"][d] = [{"coverage": (s <= cp.conformal_quantile(s_true[c], ALPHA)).mean()} for c in chunks]

    # Calibration site that never sees anyone aged 65 or over.
    marg = shift_marginals(1.0)
    tgt, post = _draw(engine, world.with_root_marginals(marg), 12_000, rng)
    st, ev, old = cp.lac_scores(post[-1], rng), slice(0, 10_000), tgt.risks[:10_000, 0] == 2
    young = np.flatnonzero(pc.risks[:, 0] < 2)
    rows = []
    for i in range(0, len(young) // N_CAL):
        c = young[i * N_CAL:(i + 1) * N_CAL]
        w, wt = density_ratio(pc.risks[c], marg), density_ratio(tgt.risks[ev], marg)
        clipped = cp.weighted_quantiles(s_true[c], w, np.minimum(wt, w.max()), ALPHA)
        unbounded = np.where(old, np.inf, clipped)  # the true ratio is infinite off the source support
        true = _true(st, tgt.condition)[ev]
        rows.append({"clipped": (true <= clipped).mean(), "clipped_unsupported": (true <= clipped)[old].mean(),
                     "infinite": (true <= unbounded).mean(), "size_infinite": (st[ev] <= unbounded[:, None]).sum(1).mean(),
                     "unsupported_fraction": old.mean()})
    out["support"] = rows

    # --- 7. Set size by question policy and budget ----------------------------------------------------
    out["policy_size"] = {}
    for k in ("eig", "eig_triage", "checklist", "random"):
        p, post = _draw(engine, world, 10_000, rng_for(12, seed), k, max(BUDGETS))
        for t in BUDGETS:
            s = cp.lac_scores(post[t], rng)
            sets = s[5000:] <= cp.conformal_quantile(_true(s, p.condition)[:5000], ALPHA)
            out["policy_size"][f"{k}@{t}"] = [_summary(sets, p.condition[5000:])]
    return out
