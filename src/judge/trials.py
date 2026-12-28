"""First stage of the judge: gradient boosting models choose alternatives that may be better than the answer, and trial answers are written with them.

    python -m judge.trials fit    models/trials.pkl, and judge/f1..f4/trials.pkl from models that do not see the well
    python -m judge.trials SET    judge/SET/trials.pkl

Both also write the trial answers answers/SET/{swap,second,add}.csv.zip and the sources of their new pieces, judge/SET/{swap,second,add}.pkl.
swap: in every window the best alternative takes the place of its partner; second: the second best, if it is another curve; add: the best new curve"""
import argparse
from functools import partial

import numpy as np
import pandas as pd
import xgboost as xgb

from chain.lines import MAIN
from common import FOLDS, WORK, curves_to_json, fifth, load_families, load_model, load_pickle, parse_curves, read_answers, run_pool, save_pickle, write_answers
from judge.versions import SHAPE, source_curves
from matching import WINDOW, window_of
from pieces.extract import simplified

SETTINGS = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.03, max_depth=8, min_child_weight=1.0, subsample=0.8,
                colsample_bytree=0.4, reg_lambda=10.0, max_bin=256, nthread=16)
TRIALS = dict(swap="swap", second="swap", add="add")
TYPES = ["rgb_render_color", "bw_scan", "pal24_scan", "rgb_render_mono", "rgb_noisy"]
NOT_INPUTS = ["id", "ya", "ci", "src", "oi", "g_add", "g_swap", "nw", "x", "x_j"]


def table(name):
    """the alternatives with the removal model's opinion of their partners, and the differences between the two"""
    d, p = load_pickle(f"judge/{name}/versions.pkl"), load_pickle(f"judge/{name}/removal.pkl")
    d = d.merge(p.rename(columns=dict(curve="oi", p="p0"))[["id", "ya", "oi", "solo", "p0"]], on=["id", "ya", "oi"], how="left")
    d = d.merge(p.groupby(["id", "ya"]).p.agg(pw_sum="sum", pw_max="max").reset_index(), on=["id", "ya"], how="left")
    d["solo"] = d.solo.astype(float)
    d["fc_"] = d.id.map(load_families()).map({t: i for i, t in enumerate(TYPES)}).fillna(5)
    d["len_r"], d["rows_d"] = d.n / d.n_j.clip(lower=1), d.rows - d.rows_j
    for s in "DTB":
        d[f"d{s}"], d[f"is{s}"] = d[f"s{s}_f1"] - d[f"j{s}_f1"], (d.src == s).astype(float)
    d["own"] = np.where(d.src == "D", d.jD_f1, np.where(d.src == "T", d.jT_f1, d.jB_f1))
    d["up_d"], d["dn_d"] = d.c_up - d.j_up, d.c_dn - d.j_dn
    for s in SHAPE:
        d[f"d_{s}"] = d[f"c_{s}"] - d[f"j_{s}"]
    return d.assign(nver=d.groupby(["id", "ya", "oi"]).ci.transform("size"))


def fit_kind(X, gain, windows, part):
    """probability that a change raises the score, weighted with the size of the change: ([three models], predictions of models without the well)"""
    use, models, p = gain.notna().to_numpy() & (gain != 0).to_numpy(), [], np.zeros(len(X))
    weight = np.where(use, gain.abs() / windows, 0)
    use &= weight > 0
    y, weight = (gain > 1e-9).to_numpy().astype(float), weight / weight[use].mean()
    for seed in range(3):
        for k in range(6):  # the last model sees all wells
            at = use & (part != k)
            m = xgb.train(dict(SETTINGS, seed=seed), xgb.QuantileDMatrix(X[at], y[at], weight=weight[at]), 900)
            if k < 5:
                p[part == k] += m.inplace_predict(X[part == k]) / 3
        models.append(m)
    return models, p


def fit():
    d = pd.concat([table(f).assign(set=f) for f in FOLDS], ignore_index=True)
    model = dict(inputs=[c for c in d.columns if c not in [*NOT_INPUTS, "set"]])
    X, part = d[model["inputs"]].to_numpy(np.float32), d.id.map(fifth).to_numpy()
    for kind in ("swap", "add"):
        model[kind], d[f"p_{kind}"] = fit_kind(X, d[f"g_{kind}"], d.nw, part)
    save_pickle("models/trials.pkl", model)
    for name, g in d.groupby("set"):
        write_trials(name, g.drop(columns="set"))


# ------------------------------------------------------------------------------------------------------- trial answers
def best(d, p, least):
    """the most certain alternative of every window"""
    return d[d[p] >= least].sort_values(p, ascending=False, kind="stable").drop_duplicates(["id", "ya"])


def same_curve(a, b):
    """two alternatives of a window that are the same curve"""
    return (a.ci == b.ci) | ((a.x - b.x).abs() < 12) & ((a.n - b.n).abs() < 0.35 * np.maximum(a.n, b.n))


def choose(d):
    """{trial: alternatives}"""
    swaps = d[d.oi >= 0]
    first = best(swaps, "p_swap", 0.2)
    others = swaps[swaps.id.map(load_families()).isin(MAIN)].reset_index(drop=True)
    chosen = others[["id", "ya"]].merge(first[["id", "ya", "ci", "x", "n"]], on=["id", "ya"], how="left")
    return dict(swap=first, second=best(others[chosen.ci.notna() & ~same_curve(others, chosen)], "p_swap", 0.25), add=best(d, "p_add", 0.3).assign(oi=-1))


def edited(curves, edits, found):
    """
    The curves with alternatives in the place of pieces (or as new curves, -1), and {(curve, window): source} of the new pieces.
    edits: (window, curve, number of the alternative)
    """
    curves, sources = list(curves), {}
    for w, k, i in edits:
        inside = [a[(a[:, 1] >= w * WINDOW) & (a[:, 1] <= (w + 1) * WINDOW)] for a in map(np.asarray, found[w][i].parts)]
        new = simplified([a for a in inside if len(a) > 1])
        if k < 0:
            k = len(curves)
            curves.append(new)
        else:
            first = next(j for j, a in enumerate(curves[k]) if window_of(a) == w)
            curves[k] = curves[k][:first] + new + [a for a in curves[k][first:] if window_of(a) != w]
        sources[k, w] = found[w][i].source
    return curves, sources


def edited_well(task, name):
    wid, cell, edits = task
    curves, sources = edited(parse_curves(cell), edits, source_curves(wid, name))
    return curves_to_json(curves), sources


def write_edited(name, step, d, everything=False):
    """answers/SET/STEP.csv.zip of the wells with edits d, or of all wells, and judge/SET/STEP.pkl"""
    cells, edits = read_answers(f"{WORK}/answers/{name}/filled.csv.zip"), {w: list(zip(g.ya // WINDOW, g.oi, g.ci)) for w, g in d.groupby("id")}
    out = dict(zip(edits, run_pool(partial(edited_well, name=name), [(w, cells[w], e) for w, e in edits.items()])))
    write_answers(f"{WORK}/answers/{name}/{step}.csv.zip", {w: out[w][0] if w in out else c for w, c in cells.items() if everything or w in out})
    save_pickle(f"judge/{name}/{step}.pkl", {w: s for w, (_, s) in out.items()})


def write_trials(name, d):
    d, rows = d[d.id.isin(list(read_answers(f"{WORK}/answers/{name}/filled.csv.zip")))], []
    for trial, g in choose(d).items():
        write_edited(name, trial, g)
        rows.append(g.assign(trial=trial, pA=g[f"p_{TRIALS[trial]}"]))
    save_pickle(f"judge/{name}/trials.pkl", pd.concat(rows, ignore_index=True).drop(columns=["p_swap", "p_add"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "test", "b12"])
    name = ap.parse_args().what
    if name == "fit":
        return fit()
    d, model = table(name), load_model("trials")
    X = d[model["inputs"]].to_numpy(np.float32)
    write_trials(name, d.assign(**{f"p_{kind}": sum(m.inplace_predict(X) / 3 for m in model[kind]) for kind in ("swap", "add")}))


if __name__ == "__main__":
    main()
