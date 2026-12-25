"""The study on real emergency visits. Everything here follows docs/PROTOCOL.md.

Labels are the triage level a nurse assigned. Nothing below reads a test hospital before the network, its
smoothing and the fixed order have been settled on the training and validation hospitals.
"""

from __future__ import annotations

import csv
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bayestriage import conformal as cp
from bayestriage.realdata import ask, data as D, learn, split

SPLITS, TURNS, PRIMARY_TURN, ALPHA = 100, 8, 3, 0.1
SMOOTHING = (.1, .25, .5, 1, 2, 4, 8, 16)
PENALTY = (.01, .03, .1, .3, 1, 3)
ITEM_SETS = {"core": D.CORE_ITEMS, "extended": D.CORE_ITEMS + D.HISTORY_ITEMS}
NEVER_MISSING = {"age", "reason", "second_reason"}
KNOWN = len(D.KNOWN)
METHODS = ("information_gain", "learned_order", "clinical_order", "answer_entropy", "random_order")


def table(X, item_set: str, encoding: str):
    """(codes, input names, number of values per input) for one item set and one treatment of missing values."""
    names = D.KNOWN + ITEM_SETS[item_set]
    Z, cards = X[names].to_numpy(np.int64), [len(D.LEVELS[v]) for v in names]
    if encoding == "missing_is_an_answer":
        Z, cards = learn.missing_as_value(Z, cards, [v not in NEVER_MISSING for v in names])
    return Z, names, cards


def fit_best(Z, y, names, cards, parts, tree: bool):
    """Tree and tables from training rows; smoothing by log loss on validation rows, all items shown."""
    tr, va = parts["train"], parts["validation"]
    parents = learn.chow_liu(learn.pair_weights(Z[tr], y[tr], cards)) if tree else [-1] * len(names)
    best = None
    for a in SMOOTHING:
        inf = ask.Inference(learn.fit_tables(Z[tr], y[tr], names, cards, parents, a), names)
        loss = ask.metrics(inf.posterior(Z[va]), y[va])["log_loss"]
        if best is None or loss < best[0]:
            best = (loss, a, inf)
    return best[2], best[1], parents


def one_hot(Z, cards):
    """An input that was not recorded has zeros in all its columns."""
    return np.concatenate([(Z[:, j, None] == np.arange(c)) for j, c in enumerate(cards)], 1).astype(float)


def logistic(Z, y, cards, parts):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    x = one_hot(Z, cards)
    tr, va, te = parts["train"], parts["validation"], parts["test"]
    best = None
    for c in PENALTY:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # C is renamed in scikit-learn 1.14
            warnings.simplefilter("error", ConvergenceWarning)  # a fit that did not converge must not pass silently
            model = LogisticRegression(C=c, max_iter=5000).fit(x[tr], y[tr])
        loss = ask.metrics(model.predict_proba(x[va]), y[va])["log_loss"]
        if best is None or loss < best[0]:
            best = (loss, model)
    return ask.metrics(best[1].predict_proba(x[te]), y[te])


def choosers(inf, Z, y, parts, n_test: int, seed: int) -> tuple[dict, list[int]]:
    tr = parts["train"]
    learned = ask.learn_order(inf, Z[tr], y[tr], KNOWN, TURNS)
    clinical = list(range(KNOWN, KNOWN + TURNS))  # CORE_ITEMS are listed in the clinical order
    random = ask.uniform_orders(n_test, KNOWN, Z.shape[1], np.random.default_rng([seed, 1]))
    return dict(zip(METHODS, (ask.choose_information, ask.fixed(learned), ask.fixed(clinical), ask.choose_entropy,
                              ask.per_visit(random)))), learned


def curves(posterior, y) -> dict[str, list[float]]:
    rows = [ask.metrics(p, y) for p in posterior]
    return {m: [r[m] for r in rows] for m in rows[0]}


def question_study(X, y, parts, seed: int) -> dict:
    te = parts["test"]
    out = {"majority": ask.metrics(np.tile(np.bincount(y[parts["train"]], minlength=3) / len(parts["train"]),
                                           (len(te), 1)), y[te])}
    for item_set in ITEM_SETS:
        for encoding in ("missing_at_random", "missing_is_an_answer"):
            Z, names, cards = table(X, item_set, encoding)
            block = {"logistic": logistic(Z, y, cards, parts)}
            for model in ("tan", "naive_bayes"):
                inf, a, parents = fit_best(Z, y, names, cards, parts, model == "tan")
                ways, learned = choosers(inf, Z, y, parts, len(te), seed)
                res = {"all_items": ask.metrics(inf.posterior(Z[te]), y[te])}
                asked = {}
                for k, choose in ways.items():
                    run = ask.interview(inf, Z[te], KNOWN, choose, TURNS)
                    res[k] = curves(run.posterior, y[te])
                    first = run.asked[:PRIMARY_TURN]
                    asked[k] = {
                        "share_unrecorded": float((X[names].to_numpy()[te][np.arange(len(te)), first] < 0).mean()),
                        "item_share": {names[j]: float((first == j).any(0).mean()) for j in range(KNOWN, len(names))}}
                block[model] = {"results": res, "first_questions": asked, "smoothing": a,
                                "learned_order": [names[j] for j in learned],
                                "tree": {names[j]: names[p] for j, p in enumerate(parents) if p >= 0}}
            out[f"{item_set}/{encoding}"] = block
    return out


def safety_study(X, y, parts, seed: int) -> dict:
    """Conformal sets on top of the primary network, core items."""
    Z, names, cards = table(X, "core", "missing_at_random")
    inf, _, _ = fit_best(Z, y, names, cards, parts, True)
    ca, te = parts["calibration"], parts["test"]
    rng, out = np.random.default_rng([seed, 2]), {}
    ways, _ = choosers(inf, Z, y, parts, 0, seed)
    for name, method, turn in (("information_gain@3", "information_gain", PRIMARY_TURN),
                               ("learned_order@3", "learned_order", PRIMARY_TURN), ("all_items", "learned_order", TURNS)):
        p_ca, p_te = (ask.interview(inf, Z[r], KNOWN, ways[method], turn).posterior[-1] for r in (ca, te))
        s_ca, s_te = cp.lac_scores(p_ca, rng), cp.lac_scores(p_te, rng)
        true = s_ca[np.arange(len(ca)), y[ca]]
        for kind, q in (("marginal", cp.conformal_quantile(true, ALPHA)),
                        ("mondrian", cp.mondrian_quantiles(true, y[ca], ALPHA, classes=3))):
            sets = s_te <= q
            hit = sets[np.arange(len(te)), y[te]]
            out[f"{name}/{kind}"] = {"coverage": float(hit.mean()), "size": float(sets.sum(1).mean()),
                                     **{f"coverage_{lab}": float(hit[y[te] == k].mean())
                                        for k, lab in enumerate(D.LEVEL_NAMES)}}
    return out


_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        kept, _ = D.cohort(D.load())
        _DATA = D.encode(kept), D.labels(kept), kept.HOSPCODE.to_numpy()
    return _DATA


def run_split(seed: int) -> dict:
    X, y, hospital = _data()
    parts = split.by_hospital(hospital, seed)
    return {"questions": question_study(X, y, parts, seed),
            "safety": {"hospital": safety_study(X, y, parts, seed),
                       "visit": safety_study(X, y, split.by_visit(len(y), seed), seed)}}


def example() -> dict:
    """The invented profile fixed in docs/PROTOCOL.md, put to the network of split 0."""
    X, y, hospital = _data()
    Z, names, cards = table(X, "core", "missing_at_random")
    inf, _, _ = fit_best(Z, y, names, cards, split.by_hospital(hospital, 0), True)
    profile = {"age": "65-74", "ambulance": "yes", "reason": "Respiratory symptoms"}
    E = np.full((1, len(names)), -1)
    for v, value in profile.items():
        E[0, names.index(v)] = D.LEVELS[v].index(value)
    tables = inf.item_tables(E)
    gain = ask.information_gain(tables)[0]
    j = int(gain[KNOWN:].argmax()) + KNOWN
    t = tables[j][0]
    return {"profile": profile, "before": inf.posterior(E)[0].tolist(),
            "gain_bits": {names[i]: float(gain[i]) for i in range(KNOWN, len(names))}, "ask": names[j],
            "answers": {v: {"probability": float(t[:, i].sum()), "after": (t[:, i] / t[:, i].sum()).tolist()}
                        for i, v in enumerate(D.LEVELS[names[j]])}}


# --- summary --------------------------------------------------------------------------------------------
def spread(values) -> dict:
    a = np.array(values, float)
    r = lambda x: np.round(x, 6).tolist()
    return {"mean": r(a.mean(0)), "std": r(a.std(0, ddof=1)), "low": r(np.percentile(a, 2.5, 0)),
            "high": r(np.percentile(a, 97.5, 0)), "n": len(a)}


def merge(runs):
    if isinstance(runs[0], dict):
        return {k: merge([r[k] for r in runs]) for k in runs[0]}
    return spread(runs)


def difference(a, b) -> dict:
    d = np.array(a) - np.array(b)
    return spread(d) | {"share_below_zero": np.round((d < 0).mean(0), 6).tolist()}


def verdict(d: dict) -> str:
    """The decision rule of docs/PROTOCOL.md."""
    if d["high"] < 0:
        return "information gain is better"
    return "the fixed order is better" if d["low"] > 0 else "no clear difference"


def summarise(runs) -> dict:
    q = [r["questions"] for r in runs]
    out = {"config": {"splits": len(runs), "turns": TURNS, "primary_turn": PRIMARY_TURN, "alpha": ALPHA},
           "majority": merge([r["majority"] for r in q]), "blocks": {}, "paired": {}}
    for key in q[0]:
        if key == "majority":
            continue
        block = {"logistic": merge([r[key]["logistic"] for r in q])}
        for model in ("tan", "naive_bayes"):
            m = [r[key][model] for r in q]
            order_counts = np.zeros((TURNS, len(ITEM_SETS[key.split("/")[0]])))
            items = ITEM_SETS[key.split("/")[0]]
            for r in m:
                for t, v in enumerate(r["learned_order"]):
                    order_counts[t, items.index(v)] += 1
            edges = {}
            for r in m:
                for child, parent in r["tree"].items():
                    e = " - ".join(sorted((child, parent)))
                    edges[e] = edges.get(e, 0) + 1
            block[model] = {
                "results": merge([r["results"] for r in m]), "first_questions": merge([r["first_questions"] for r in m]),
                "smoothing_chosen": {str(a): sum(r["smoothing"] == a for r in m) for a in SMOOTHING},
                "learned_order_most_common": [items[i] for i in order_counts.argmax(1)],
                "learned_first_three_share": {v: float(order_counts[:PRIMARY_TURN, i].sum() / len(m)) for i, v in enumerate(items)},
                "tree_edges": dict(sorted(edges.items(), key=lambda kv: -kv[1]))}
            res = [r["results"] for r in m]
            out["paired"][f"{key}/{model}"] = {
                other: {metric: difference([r["information_gain"][metric] for r in res], [r[other][metric] for r in res])
                        for metric in ("log_loss", "macro_f1", "emergent_rated_lower", "accuracy")} for other in METHODS[1:]}
        out["blocks"][key] = block
    p = out["paired"]["core/missing_at_random/tan"]["learned_order"]["log_loss"]
    primary = {k: (v[PRIMARY_TURN] if isinstance(v, list) else v) for k, v in p.items()}
    out["primary"] = primary | {"verdict": verdict(primary)}
    out["safety"] = merge([r["safety"] for r in runs])
    return out


def compute(results_dir, splits: int, workers: int) -> None:
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(run_split, range(splits)))
    summary = summarise(runs) | {"example": example()}
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with open(results_dir / "primary_by_split.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", *(f"log_loss_after_3_{m}" for m in METHODS)])
        for i, r in enumerate(runs):
            res = r["questions"]["core/missing_at_random"]["tan"]["results"]
            w.writerow([i, *(f"{res[m]['log_loss'][PRIMARY_TURN]:.6f}" for m in METHODS)])
