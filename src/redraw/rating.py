"""The expected precision of every segment: the mean of the critic's score and of a gradient boosting model on 45 numbers of the segment.

    python -m redraw.rating fit         models/rating.pkl              five models that do not see a fifth of the fold wells each, and the final one
    python -m redraw.rating SET STEP    quality/SET/STEP/<id>.npy      rating and critic score of every segment of answers/SET/STEP.csv.zip"""
import argparse
import os
from functools import partial

import lightgbm as lgb
import numpy as np

from chain.lines import by_window, piece_sources
from common import FOLDS, WORK, fifth, load_annotation, load_families, load_model, load_pickle, load_sources, parse_curves, read_answers, run_pool, save_pickle
from dedup.windows import RoutedWindow, routed_curves
from matching import WINDOW
from redraw.critic import on_segments, split
from redraw.drawing import Drawing, rate, segment_features
from router.route import load_route

SETTINGS = dict(objective="cross_entropy", learning_rate=0.05, num_leaves=127, min_data_in_leaf=400, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, num_threads=16, deterministic=True, force_col_wise=True, seed=0, verbose=-1)
CATEGORIES = [34, 44]  # source and image type


def features(wid, name, d, route, edited=None):
    """edited: {(curve, window): source} of pieces that the judge put in"""
    routed = {ya: RoutedWindow(s, ya, route) for ya, s in load_sources(name, wid).items()}
    curves = routed_curves(wid, name, "v2", route) if name in FOLDS else d.curves  # the same pieces before they were filled
    sources = {(k, w): s for w, pieces in by_window(curves).items() for k, s in piece_sources(pieces, routed.get(w * WINDOW)).items()}
    prob = np.load(f"{WORK}/maps/{name}/{wid}.npy", mmap_mode="r")
    return segment_features(d, prob, sources | (edited or {}), load_families()[wid])


def training_rows(task):
    """features and share of right points of at most 2,500 segments, drawn with the number of their points that count"""
    wid, name, cell, route = task
    d = Drawing(parse_curves(cell))
    right, counted = np.zeros((2, len(d.piece)))
    for k, c in enumerate(rate(d, *load_annotation(wid))):
        if c is not None:
            right += np.bincount(d.segment_of(k), c[0], len(d.piece))
            counted += np.bincount(d.segment_of(k), c[1], len(d.piece))
    right, counted = right[d.piece >= 0], counted[d.piece >= 0]
    use = np.flatnonzero(counted)
    if len(use) > 2500:
        use = np.sort(np.random.default_rng(int(wid, 16)).choice(use, 2500, replace=False, p=counted[use] / counted[use].sum()))
    return (features(wid, name, d, route)[use], right[use] / counted[use]) if len(use) else None


def fit():
    routes = {f: load_route(f"{f}_v2") for f in FOLDS}
    tasks = sorted((w, f, c, routes[f].get(w, {})) for f in FOLDS for w, c in read_answers(f"{WORK}/answers/{f}/filled.csv.zip").items())
    rows = {t[0]: r for t, r in zip(tasks, run_pool(training_rows, tasks)) if r is not None}

    def data(wells, **more):
        return lgb.Dataset(np.concatenate([rows[w][0] for w in wells]), np.concatenate([rows[w][1] for w in wells]), categorical_feature=CATEGORIES, **more)

    models = []
    for k in range(5):
        wells, valid = split(rows, k)
        train = data(wells)
        models.append(lgb.train(SETTINGS, train, 3000, data(valid, reference=train), callbacks=[lgb.early_stopping(100, verbose=False)]))
        print(f"rating model {k}: {models[-1].best_iteration} rounds, loss {models[-1].best_score['valid_0']['cross_entropy']:.4f}", flush=True)
    models.append(lgb.train(SETTINGS, data(rows), int(np.median([m.best_iteration for m in models]) * 1.1)))
    save_pickle("models/rating.pkl", models)


def rate_well(task, name, step):
    """old_cell: the answer `filled` for a trial of the judge, whose ratings stay in the windows that did not change"""
    wid, cell, old_cell, route, edited = task
    d = Drawing(parse_curves(cell))
    critic = on_segments(d, np.load(f"{WORK}/critic/{name}/{step}/{wid}.npy"))
    q, at = np.full(len(critic), np.nan), d.piece >= 0
    if at.any():
        model = load_model("rating")[fifth(wid) if name in FOLDS else -1]
        q[at] = 0.5 * (model.predict(features(wid, name, d, route, edited), num_threads=1) + critic[at])
    if old_cell is not None:
        old, known = Drawing(parse_curves(old_cell)), np.load(f"{WORK}/quality/{name}/filled/{wid}.npy")
        for i, j in d.unchanged(old, d.first, old.first):
            q[i] = known[0, j]
    np.save(f"{WORK}/quality/{name}/{step}/{wid}.npy", np.stack([q, critic]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="fit, or a set of wells")
    ap.add_argument("step", nargs="?")
    a = ap.parse_args()
    if a.name == "fit":
        return fit()
    os.makedirs(f"{WORK}/quality/{a.name}/{a.step}", exist_ok=True)
    cells, route, old, edited = read_answers(f"{WORK}/answers/{a.name}/{a.step}.csv.zip"), load_route(f"{a.name}_v2"), {}, {}
    if a.step != "filled":
        edited = load_pickle(f"judge/{a.name}/{a.step}.pkl")
    if a.step not in ("filled", "edited"):
        old = read_answers(f"{WORK}/answers/{a.name}/filled.csv.zip")
    run_pool(partial(rate_well, name=a.name, step=a.step), [(w, c, old.get(w), route.get(w, {}), edited.get(w)) for w, c in cells.items()])


if __name__ == "__main__":
    main()
