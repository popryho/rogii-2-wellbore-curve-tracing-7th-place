"""The removal model of the judge: which pieces of the answer did nobody annotate? Its inputs are those of the second copies (chain/copies.py) and the
agreement of the piece with the curves of every source. The pieces that it is sure about are taken out at the very end.

    python -m judge.removal fit         models/removal.pkl, and judge/f1..f4/removal.pkl from models that do not see the well
    python -m judge.removal test|b12    judge/SET/removal.pkl      probability for every piece of answers/SET/copies.csv.zip"""
import argparse
import zlib
from functools import partial

import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier

from chain.copies import well_features
from chain.lines import DRAWN, by_window
from common import FOLDS, WORK, fifth, load_annotation, load_families, load_model, load_pickle, read_answers, run_pool, save_pickle, well_ids
from judge.versions import NEAR, base_curves, f_score, samples, source_curves
from matching import WINDOW, Sampled, assign, clip_all, f_rows, near_curves, shares, windows
from router.route import load_route

LIGHTGBM = dict(n_estimators=2500, learning_rate=0.02, num_leaves=127, subsample=0.8, subsample_freq=1, colsample_bytree=0.25, reg_lambda=10.0,
                max_bin=127, deterministic=True, force_col_wise=True, verbose=-1, n_jobs=32)
XGBOOST = dict(objective="binary:logistic", tree_method="hist", device="cuda", eta=0.02, max_depth=9, min_child_weight=40, subsample=0.8,
               colsample_bytree=0.25, reg_lambda=10.0, max_bin=256, seed=0, nthread=32)
MEMBERS = [(200, 0, 1), (200, 1, 1), (100, 0, 4), None]  # LightGBM: least rows in a leaf, seed, use one of n annotated pieces; None: XGBoost
KEYS = ["id", "ya", "curve", "solo", "y"]


# ------------------------------------------------------------------------------------------------------------- features
def support(pieces, found):
    """agreement of the pieces {curve: points} with the source curves of the window; B: kept groups of ink pieces, G: all groups"""
    P, V = list(pieces.values()), [v.points for v in found]
    near, back = near_curves(P, V, NEAR)
    a, b = shares(near, P), shares(back, V).T
    f, of, x = f_score(a, np.where(a > 0.02, b, 0)), np.repeat(np.arange(len(P)), [len(p) for p in P]), np.array([np.median(v[:, 0]) for v in V])
    use, out = {s: np.array([v.source == s[0] and (v.kept > 0 or s == "B all") for v in found], bool) for s in ("B", "D", "T", "B all")}, []
    for i, (k, p) in enumerate(pieces.items()):
        r = dict(curve=k, sp_n=len(p))
        for s, on in use.items():
            best = np.r_[np.sort(f[i, on])[::-1], 0, 0]
            s = "G" if s == "B all" else s
            r.update({f"{s}_f1": best[0], f"{s}_f2": best[1], f"{s}_cov": near[of == i][:, on].any(1).mean(), f"{s}_amax": a[i, on].max(initial=0),
                      f"{s}_n50": (best >= 0.5).sum(), f"{s}_n80": (best >= 0.8).sum(),
                      f"{s}_ntr": ((x[on] >= p[:, 0].min() - 30) & (x[on] <= p[:, 0].max() + 30)).sum(), f"{s}_nw": on.sum()})
        groups = np.flatnonzero(on)
        g = found[groups[np.argsort(-f[i, on])[0]]] if best[0] > 0.1 else None
        r.update(G_p=g.p if g else np.nan, G_kept=g.kept if g else np.nan, G_k=g.k if g else np.nan, G_L=g.length if g else np.nan,
                 G_psum=sum(a[i, j] * found[j].p for j in groups))
        out.append(r)
    return out


def with_context(s, ya, curve):
    """the support, and its relation to the rest of the window, to the other windows of the curve, and to the windows above and below"""
    f1 = s[["B_f1", "D_f1", "T_f1"]].to_numpy()
    s = s.assign(agree=f1.min(1), agree2=np.sort(f1, 1)[:, 1], **{f"{c}_def": s[f"{c}_ntr"] - ya.groupby(ya).transform("size") for c in "BDT"})
    f = {}
    for c in ("D_f1", "T_f1", "B_f1", "G_p", "G_psum", "agree", "agree2", "D_n50", "T_n50", "B_n50"):
        here, along = s[c].groupby(ya), s[c].groupby(curve)
        f.update({f"{c}_wr": s[c] - here.transform("mean"), f"{c}_wmin": here.transform("min"), f"{c}_om": along.transform("mean"),
                  f"{c}_omin": along.transform("min")})
    for c in ("agree", "agree2", "G_p"):
        v = pd.Series(s[c].to_numpy(), pd.MultiIndex.from_arrays([curve, ya]))
        f.update({f"{c}_{n}": v.reindex(list(zip(curve, ya + d))).to_numpy() for n, d in (("prev", -WINDOW), ("next", WINDOW))})
    return pd.concat([s, pd.DataFrame(f)], axis=1)


def well(task, name):
    """rows of a well: KEYS, then 262 inputs; y: 1 no annotated curve belongs to the piece, 0 one does, -1 unknown"""
    wid, cell, route = task
    curves = base_curves(wid, name, cell, route)
    d = well_features(wid, name, curves)
    if not len(d):
        return d
    found, s = source_curves(wid, name), []
    for w, parts in by_window(curves).items():
        pieces = {k: p for k, a in sorted(parts.items()) if len(p := samples(a, w)) >= 20}
        s += [dict(ya=w * WINDOW, **r) for r in support(pieces, found.get(w, []))] if pieces else []
    s = d[["ya", "curve"]].merge(pd.DataFrame(s), on=["ya", "curve"], how="left")
    X = pd.concat([d.drop(columns=["ya", "curve", "lane", "pipe_b", "near"]), with_context(s.drop(columns=["ya", "curve"]), s.ya, s.curve)], axis=1)
    keys = pd.DataFrame(dict(id=wid, ya=d.ya, curve=d.curve, solo=[not v for v in d.near], y=labels(wid, name, curves, d)))
    return pd.concat([keys, X.astype(np.float32)], axis=1)


def labels(wid, name, curves, d):
    y = {}
    if name in FOLDS:
        annotated, zone = load_annotation(wid)
        annotated = [Sampled(c) for c in annotated if c]
        for ya, rects in windows(zone):
            G = [g for _, g in clip_all(annotated, rects)]
            rows = {k: r for k, r in enumerate(f_rows(curves, G, rects)) if r is not None} if G else {}
            if rows:
                paired = set(assign(np.array(list(rows.values())))[1])
                y.update({(ya, k): int(i not in paired) for i, k in enumerate(rows)})
    return [y.get(k, -1) for k in zip(d.ya, d.curve)]


# --------------------------------------------------------------------------------------------------------------- models
def fit_one(member, X, y, draw):
    if member is None:
        return xgb.train(XGBOOST, xgb.QuantileDMatrix(X, y, max_bin=256), 2500)
    least, seed, n = member
    use = (y == 1) | (draw % n == 0)
    model = LGBMClassifier(**LIGHTGBM, min_child_samples=least, random_state=seed)
    return model.fit(X[use], y[use], sample_weight=np.where(y[use] == 1, 1.0, n)).booster_


def predict(model, X):
    return model.inplace_predict(X) if isinstance(model, xgb.Booster) else model.predict(X, num_threads=32)


def mean_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.mean([np.log(q / (1 - q)) for q in p], 0)))


def table(name):
    cells, route = {} if name in FOLDS else read_answers(f"{WORK}/answers/{name}/copies.csv.zip"), load_route(f"{name}_v2")
    d = pd.concat(run_pool(partial(well, name=name), [(w, cells.get(w), route.get(w, {})) for w in well_ids(name)]), ignore_index=True)
    return d[KEYS].assign(set=name), d.drop(columns=KEYS).to_numpy(np.float32)


def save(d):
    for name, g in d.groupby("set"):
        save_pickle(f"judge/{name}/removal.pkl", g.drop(columns=["set", "y"]))


def fit():
    d, X = zip(*map(table, FOLDS))
    d, X = pd.concat(d, ignore_index=True), np.concatenate(X)
    part, y = d.id.map(fifth).to_numpy(), d.y.to_numpy()
    draw, models, p = np.array([zlib.crc32(f"{i}_{ya}_{k}".encode()) for i, ya, k in zip(d.id, d.ya, d.curve)]), [], np.zeros((len(MEMBERS), len(d)))
    for member, q in zip(MEMBERS, p):
        for k in range(6):  # the last model sees all wells
            use = (y >= 0) & (part != k)
            model = fit_one(member, X[use], y[use], draw[use])
            if k < 5:
                q[part == k] = predict(model, X[part == k])
        models.append(model)
        print("removal model", member or "XGBoost", "done", flush=True)
    save(d.assign(p=mean_logit(p)))
    save_pickle("models/removal.pkl", models)


def removed(name):
    """{id: {(first row of the window, curve)}}: in the drawn image types, pieces with p >= 0.65 and no other piece on the same line; the best piece of
    a window stays"""
    d = load_pickle(f"judge/{name}/removal.pkl")
    out = (d.p >= 0.65) & d.solo & d.id.map(load_families()).isin(DRAWN)
    emptied = d[out.groupby([d.id, d.ya]).transform("all")]
    out[emptied.sort_values("p").drop_duplicates(["id", "ya"]).index] = False
    return {w: set(zip(g.ya, g.curve)) for w, g in d[out].groupby("id")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fit", "test", "b12"])
    name = ap.parse_args().what
    if name == "fit":
        return fit()
    d, X = table(name)
    save(d.assign(p=mean_logit(np.array([predict(m, X) for m in load_model("removal")], dtype=float))))


if __name__ == "__main__":
    main()
