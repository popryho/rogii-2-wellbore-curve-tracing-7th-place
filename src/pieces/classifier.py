"""Which groups of lines are annotated curves? Gradient boosting on the groups of the validation batch.

python -m pieces.classifier pair|cnx   ->   models/pieces_NAME.pkl  and the out-of-fold probabilities  pieces/pieces_NAME_oof.csv
pair: mean maps of the ConvNeXt and the ResNet networks (maps/b12), for the test set and b12;  cnx: ConvNeXt alone (maps/b12_cnx), for the folds"""
import argparse
import os
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from common import WORK, load_annotation, run_pool, save_pickle, well_ids
from matching import Sampled, assign, clip_all, f_matrix, window_rects
from pieces.groups import CONTEXT, FAMILIES, FEATURES, feature_table, well_groups

COLUMNS = FEATURES + [f"fam_{f}" for f in FAMILIES] + CONTEXT
P_MIN = 0.4  # 0.3 and 0.4 score the same on the validation batch


def labelled_groups(wid, maps):
    """feature table of a well with the labels in_zone and annotated (paired with an annotated curve)"""
    _, found = well_groups(wid, maps)
    curves, zone = load_annotation(wid)
    curves, label = [Sampled(c) for c in curves if c], {}
    for ya, groups in list(found.items()):
        rects = window_rects(zone, ya)
        G = clip_all(curves, rects) if len(rects) else []
        if G:
            P = clip_all([Sampled(g["parts"]) for g in groups], rects)
            copies = np.repeat(np.arange(len(P)), [groups[i]["k"] for i, _ in P])
            F = f_matrix([p for _, p in P], [g for _, g in G])
            paired = set(copies[assign(F[copies])[1]])
            label.update({(ya, i): j in paired for j, (i, _) in enumerate(P)})
        elif len(rects):
            del found[ya]  # annotated depth without a curve
    d = feature_table(wid, found)
    keys = list(zip(d.ya, d.gi)) if len(d) else []
    return d.assign(in_zone=[k in label for k in keys], annotated=[label.get(k, False) for k in keys])


def fit(d):
    d = d[d.in_zone]
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    return m.fit(d[COLUMNS], d.annotated)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["pair", "cnx"])
    name = ap.parse_args().name
    maps = f"{WORK}/maps/{'b12' if name == 'pair' else 'b12_cnx'}"
    d = pd.concat([t for t in run_pool(partial(labelled_groups, maps=maps), well_ids("b12")) if len(t)], ignore_index=True)
    p = np.zeros(len(d))
    for train, held in GroupKFold(5).split(d, groups=d.id):
        p[held] = fit(d.iloc[train]).predict_proba(d.iloc[held][COLUMNS])[:, 1]
    os.makedirs(f"{WORK}/pieces", exist_ok=True)
    d[["id", "ya", "gi"]].assign(p=p).to_csv(f"{WORK}/pieces/pieces_{name}_oof.csv", index=False)
    save_pickle(f"models/pieces_{name}.pkl", dict(model=fit(d), features=COLUMNS, p_min=P_MIN))


if __name__ == "__main__":
    main()
