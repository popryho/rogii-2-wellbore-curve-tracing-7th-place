"""First set of curves: the pieces that the classifier keeps.

python -m pieces.route SET   ->   pieces/SET/<id>.pkl  {ya: dict(groups, kept)}  and the list of windows  pieces/SET_windows.csv
  groups  every group of the window with its probability and status (kept, dropped, short)
  kept    [(x, length, parts)] of the kept ones, a line with k curves k times"""
import argparse
from functools import partial

import numpy as np
import pandas as pd

from common import FOLDS, WORK, load_annotation, load_model, run_pool, save_pickle, well_ids
from matching import WINDOW, Sampled, clip_all, windows
from pieces.extract import simplify
from pieces.groups import CONTEXT, FEATURES, MIN_LENGTH, feature_table, spread, well_groups


def route(task, name):
    wid, known = task
    prob, found = well_groups(wid, f"{WORK}/maps/{name}")
    d = feature_table(wid, found)
    H = len(prob)
    scored = []
    if name != "test":
        curves, zone = load_annotation(wid)
        H = min(H, (int(zone[:, 3].max() // WINDOW) + 1) * WINDOW)
        curves = [Sampled(c) for c in curves if c]
        scored = [ya for ya, rects in windows(zone) if clip_all(curves, rects)]
        found = {ya: g for ya, g in found.items() if zone[:, 1].min() // WINDOW * WINDOW <= ya < H}
    model = load_model(f"pieces_{'cnx' if name in FOLDS else 'pair'}")
    if name == "b12":
        p = [known.get((ya, i), 1.0) for ya, i in zip(d.ya, d.gi)] if len(d) else []
    else:
        p = model["model"].predict_proba(d[model["features"]])[:, 1] if len(d) else []
    out, row = {}, {(ya, i): (q, f) for ya, i, q, f in zip(d.ya, d.gi, p, d[FEATURES + CONTEXT].to_dict("records"))} if len(d) else {}
    for ya, groups in found.items():
        kept = []
        for i, g in enumerate(groups):
            g["p"], g["f"] = float(row[ya, i][0]), row[ya, i][1]
            g["status"] = "short" if g["length"] < MIN_LENGTH else "kept" if g["p"] >= model["p_min"] else "dropped"
            if g["status"] == "kept":
                kept += [(g["x"], g["length"], c) for c in (spread(g["parts"], g["k"], prob) if g["k"] > 1 else [g["parts"]])]
            g["parts"] = [q for q in (simplify(a).astype(np.int32) for a in g["parts"]) if len(q) >= 2]
        out[ya] = dict(groups=groups, kept=sorted(kept, key=lambda t: t[0]))
    save_pickle(f"pieces/{name}/{wid}.pkl", out)
    return [(wid, ya, ya in scored or name == "test") for ya in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    name = ap.parse_args().set
    known = {}
    if name == "b12":  # the classifier was fitted on these wells: out-of-fold probabilities
        for wid, ya, i, p in pd.read_csv(f"{WORK}/pieces/pieces_pair_oof.csv", dtype={"id": str}).itertuples(index=False):
            known.setdefault(wid, {})[ya, i] = p
    rows = run_pool(partial(route, name=name), [(wid, known.get(wid, {})) for wid in well_ids(name)])
    pd.DataFrame([r for w in rows for r in w], columns=["id", "ya", "scored"]).to_csv(f"{WORK}/pieces/{name}_windows.csv", index=False)


if __name__ == "__main__":
    main()
