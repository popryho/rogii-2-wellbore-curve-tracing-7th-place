"""Writes the routed curves of a set as an answer file, without and with the removal of repeated curves.

python -m dedup.apply SET VERSION   ->   dedup/SET_VERSION_drops.pkl, and for v2 answers/SET/{routed,dedup}.csv.zip"""
import argparse
from functools import partial

import numpy as np

from common import WORK, curves_to_json, load_model, load_pickle, load_sources, run_pool, save_pickle, well_ids, write_answers
from dedup.models import COLUMNS, probability, read
from dedup.windows import RoutedWindow
from pieces.extract import pack_windows
from router.route import load_route


def partial_drops(w, d, p, gone):
    """curves removed one after the other, the surest first, while others still cover them and the count map shows fewer curves"""
    X, alive, out = np.round(w.X * 2) / 2, np.ones(len(w.X), bool), []
    alive[list(gone)] = False
    for k in np.argsort(-p, kind="stable"):
        i, count = d["index"].iloc[k], d["count"].iloc[k]
        if p[k] < 0.5:
            break
        alive[i] = False
        r = np.isfinite(X[i])
        near = np.abs(X[alive][:, r] - X[i, r]) <= 4
        if len(near) and near.any(0).mean() >= 0.5 and (1 + near.sum(0) > count).mean() >= 0.5:
            out.append(int(i))
        else:
            alive[i] = True
    return out


def well(task, name, version):
    wid, route, p = task
    windows = {ya: RoutedWindow(s, ya, route) for ya, s in load_sources(name, wid, version).items()}
    kept = {ya: w["kept"] for ya, w in load_pickle(f"pieces/{name}/{wid}.pkl").items()}
    drops = {ya: [] for ya in windows}
    for kind, d in read((f"{name}_{version}", wid)).items():
        if not len(d):
            continue
        q = p[kind] if name == "b12" else probability(load_model("dedup")[kind], d, COLUMNS[kind])
        if kind == "copies":
            for (ya, _), g in d.assign(p=q).groupby(["ya", "group"], sort=False):
                drops[ya] += list(g["index"][(g.p < 0.5).cummax()])
        else:
            for ya, i in d.groupby("ya").indices.items():
                drops[ya] += partial_drops(windows[ya], d.iloc[i], q[i], drops[ya])
    routed = curves_to_json(pack_windows([w.pieces(kept[ya]) for ya, w in windows.items()]))
    return drops, routed, curves_to_json(pack_windows([w.pieces(kept[ya], drops[ya]) for ya, w in windows.items()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("version", choices=["v1", "v2"])
    a = ap.parse_args()
    ids, route, oof = well_ids(a.set), load_route(f"{a.set}_{a.version}"), {}
    if a.set == "b12":
        oof = load_pickle(f"dedup/b12_{a.version}_oof.pkl")
    rows = run_pool(partial(well, name=a.set, version=a.version), [(wid, route.get(wid, {}), oof.get(wid)) for wid in ids])
    drops, routed, clean = (dict(zip(ids, c)) for c in zip(*rows))
    save_pickle(f"dedup/{a.set}_{a.version}_drops.pkl", drops)
    if a.version == "v2":
        write_answers(f"{WORK}/answers/{a.set}/routed.csv.zip", routed)
        write_answers(f"{WORK}/answers/{a.set}/dedup.csv.zip", clean)


if __name__ == "__main__":
    main()
