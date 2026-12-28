"""Which edits raise the score of a window? One LightGBM classifier for every kind of edit.

python -m identity.models table SET   ->   identity/SET/<id>.pkl   the candidates in the annotated windows (folds: in a sample) with their gain
python -m identity.models fit         ->   models/identity.pkl, and models/identity_b12.pkl for b12: five models with the wells they never saw"""
import argparse
import zlib
from functools import partial

import cv2
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from common import load_annotation, load_families, load_pickle, load_sources, run_pool, save_pickle, well_ids
from dedup.windows import RoutedWindow
from identity.features import Evidence, features
from identity.swaps import Lines, touched
from maps import Images
from matching import Sampled, clip_all, f_rows, score, window_rects
from pieces.extract import longest, simplified
from router.route import load_route

SHARE = dict(b12=1.0, f1=0.25, f2=0.12, f4=0.25)  # share of the windows in the training table
KEYS = ["id", "ya", "kind", "gain", "weight"]


def well_windows(wid, name, version, route, drops):
    """[(ya, pieces of the answer, Lines, source and route of every line)]"""
    kept = {ya: w["kept"] for ya, w in load_pickle(f"pieces/{name}/{wid}.pkl").items()}
    out = []
    for ya, sources in load_sources(name, wid, version).items():
        w = RoutedWindow(sources, ya, route)
        pieces = longest(w.pieces(kept[ya], drops.get(ya, ())))
        keys = [p[3] for p in pieces if p[2]]
        rest = {(s, i): q for s, cs in sources.items() for i, parts in enumerate(cs) if (s, i) not in keys and (q := simplified(parts))}
        info = []
        for s, i in keys + list(rest):
            track = w.track[s].get(i, -1)
            info.append(dict(source=s, track=track, p=route.get((ya, track), ("", np.nan))[1], switched=int((ya, track) in route)))
        out.append((ya, pieces, Lines(ya, [p[2] for p in pieces if p[2]], list(rest.values())), info))
    return out


def evidence(lines, images):
    img, prob, counts = images.window(lines.ya)
    table = images.tables[0]
    return Evidence(lines, img, prob, counts, table.mask(lines.ya, lines.ya + 1600), table.embeddings(lines.ya, lines.ya + 1600), table.scale)


def label(task, name):
    wid, route, drops = task
    cv2.setNumThreads(1)
    images, out, n_scored = Images(wid, name), [], 0
    annotated, zone = load_annotation(wid)
    annotated = [Sampled(c) for c in annotated if c]
    for ya, _, lines, info in well_windows(wid, name, "v1", route, drops):
        rects = window_rects(zone, ya)
        G = [g for _, g in clip_all(annotated, rects)] if len(rects) else []
        n_scored += len(G) > 0
        if not G or zlib.crc32(f"{wid}:{ya}".encode()) % 10000 >= SHARE[name] * 10000:
            continue
        found = lines.candidates(500)
        if not found:
            continue
        edited = [list(lines.curves) for _ in found]
        for curves, c in zip(edited, found):
            lines.edit(curves, c)
        base = f_rows(lines.curves, G, rects)
        changed = iter(f_rows([curves[k] for curves, c in zip(edited, found) for k in touched(c)], G, rects))
        rows = features(evidence(lines, images), found, info, load_families().get(wid))
        for f, c in zip(rows, found):
            new = list(base)
            for k in touched(c):
                new[k] = next(changed)
            f.update(id=wid, ya=ya, kind=c["kind"], gain=score(new) - score(base))
        out += rows
    d = pd.DataFrame(out).assign(weight=1 / max(1, n_scored))
    save_pickle(f"identity/{name}/{wid}.pkl", d.astype({c: np.float32 for c in d.columns if c not in KEYS}))


def load(name):
    d = pd.concat([load_pickle(f"identity/{name}/{wid}.pkl") for wid in well_ids(name)], ignore_index=True)
    if name != "b12":  # the folds have one network only
        d[[c for c in d.columns if "_cd_" in c]] = np.nan
    return d


def fit(d, columns, seeds):
    settings = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.7, reg_lambda=1.0, verbose=-1, n_jobs=8, deterministic=True, force_row_wise=True)
    return [LGBMClassifier(random_state=s, **settings).fit(d[columns].to_numpy(np.float32), d.gain > 1e-9,
                                                          sample_weight=d.weight * d.gain.abs() * 100) for s in range(seeds)]


def fit_all():
    d = pd.concat([load(name).assign(fold=name != "b12") for name in SHARE], ignore_index=True)
    skip = d.fold & (d.gain <= 1e-9)  # three tenths of the useless edits on the folds, with the weight of all of them
    d.loc[skip, "weight"] /= 0.3
    d = d[~skip | (np.random.default_rng(7).random(len(d)) < 0.3)]
    final, held_out = {}, {}
    for kind, other in (("X", ("kp_",)), ("R", ("ab_", "ba_"))):
        k = d[d.kind == kind]
        columns = [c for c in d.columns if c not in [*KEYS, "fold"] and not c.startswith(other) and k.loc[~k.fold, c].notna().any()]
        final[kind] = columns, fit(k, columns, 3)
        b12 = k[~k.fold]
        held_out[kind] = columns, [(set(b12.id.iloc[held]), fit(pd.concat([b12.iloc[train], k[k.fold]]), columns, 1))
                                   for train, held in GroupKFold(5).split(b12, groups=b12.id)]
    for name, m in (("identity", final), ("identity_b12", held_out)):
        save_pickle(f"models/{name}.pkl", m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["table", "fit"])
    ap.add_argument("set", nargs="?", choices=list(SHARE))
    a = ap.parse_args()
    if a.command == "fit":
        return fit_all()
    route = load_route(f"{a.set}_v1")
    drops = load_pickle(f"dedup/{a.set}_v1_drops.pkl")
    run_pool(partial(label, name=a.set), [(wid, route.get(wid, {}), drops[wid]) for wid in well_ids(a.set)])


if __name__ == "__main__":
    main()
