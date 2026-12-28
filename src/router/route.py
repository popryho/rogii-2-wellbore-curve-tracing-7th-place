"""Which source draws a track? Gradient boosting predicts the gain of D and of T over B; the larger one is taken if it is positive.

python -m router.route fit    models/router.pkl for the test set, and out-of-fold routes for all wells with an annotation
python -m router.route test   routes/test_v2.csv
routes/SET_v2.csv come from the full model. routes/SET_v1.csv come from the first, simpler one; the wells with these routes
are the training data of the steps that follow the router."""
import argparse
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from common import FOLDS, WORK, load_pickle, save_pickle
from router.tracks import CROSS, IDENTITY, PATH, SHAPE

THREADS = 8
MEMBERS = dict(
    hgb=(HistGradientBoostingRegressor, dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)),
    lgb=(LGBMRegressor, dict(num_leaves=31, n_estimators=600, learning_rate=0.05, min_child_samples=100, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=THREADS)),
    xgb=(XGBRegressor, dict(objective="reg:pseudohubererror", huber_slope=0.1, tree_method="hist", max_depth=10, learning_rate=0.02,
                            n_estimators=2000, min_child_weight=50.0, colsample_bytree=0.6, reg_lambda=5.0, n_jobs=THREADS)))
FULL = SHAPE + PATH + IDENTITY + CROSS


def load(name):
    """{alternative: rows of a table where it differs from B}"""
    d = pd.read_csv(f"{WORK}/tracks/{name}.csv", dtype={"id": str}).replace([np.inf, -np.inf], np.nan).fillna(0)
    return {alt: d[(d.alt == alt) & (d.same == 0)] for alt in "DT"}


def fit(tables, columns, members=tuple(MEMBERS)):
    d = pd.concat(tables)
    return [MEMBERS[m][0](random_state=0, **MEMBERS[m][1]).fit(d[columns].to_numpy(), d.gain) for m in members]


def predict(models, d, columns):
    return d[["id", "ya", "comp", "alt"]].assign(p=np.mean([m.predict(d[columns].to_numpy()) for m in models], 0) if len(d) else [])


def write(predictions, name):
    """the alternative with the largest predicted gain p on every track where one is positive"""
    d = pd.concat(predictions).sort_values(["id", "ya", "comp", "p"], ascending=[True, True, True, False], kind="stable")
    d = d.drop_duplicates(["id", "ya", "comp"])
    os.makedirs(f"{WORK}/routes", exist_ok=True)
    d[d.p > 0].rename(columns={"alt": "source"}).to_csv(f"{WORK}/routes/{name}.csv", index=False)


def fit_all():
    b12, first = load("b12_v2"), {f: load(f"{f}_v1") for f in ("f4", "f1", "f2", "f3")}
    save_pickle("models/router.pkl", {alt: fit([b12[alt]] + [t[alt] for t in first.values()], FULL) for alt in "DT"})
    for version, columns in (("v1", SHAPE), ("v2", FULL)):
        out = []
        for alt, d in b12.items():
            for train, held in GroupKFold(5).split(d, groups=d.id):
                out.append(predict(fit([d.iloc[train]] + [t[alt] for t in first.values()], columns), d.iloc[held], columns))
        write(out, f"b12_{version}")
    for f in FOLDS:
        write([predict(fit([first[g][alt] for g in FOLDS if g != f], SHAPE, ["hgb"]), d, SHAPE) for alt, d in first[f].items()], f"{f}_v1")
        write([predict(fit([b12[alt]] + [t[alt] for g, t in first.items() if g != f], FULL), d, FULL) for alt, d in load(f"{f}_v2").items()], f"{f}_v2")


def load_route(name):
    """{id: {(first row of the window, track): (source, predicted gain)}}"""
    out = {}
    for i, ya, comp, source, p in pd.read_csv(f"{WORK}/routes/{name}.csv", dtype={"id": str}).itertuples(index=False):
        out.setdefault(i, {})[ya, comp] = source, p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "test"])
    if ap.parse_args().cmd == "fit":
        return fit_all()
    models = load_pickle("models/router.pkl")
    write([predict(models[alt], d, FULL) for alt, d in load("test_v2").items()], "test_v2")


if __name__ == "__main__":
    main()
